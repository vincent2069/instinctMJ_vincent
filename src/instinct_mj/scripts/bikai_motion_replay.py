"""Replay Bikai/GMR-style G1 motion npz files directly in MuJoCo.

This utility is intentionally independent of RL policy / AMP training. It is
used to visually check whether a motion file's root pose and joint order are
correct before using it as a motion prior.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
import tyro

from instinct_mj.assets.unitree_g1 import G1_MJCF_PATH
from instinct_mj.motion_reference.motion_files.bikai_step_motion_cfg import BIKAI_GMR_JOINT_NAMES


@dataclass(frozen=True)
class ReplayConfig:
    motion_file: str
    viewer: Literal["native", "none"] = "native"
    replay_mode: Literal["reference", "pd"] = "reference"
    """``reference`` teleports to the AMP reference poses; ``pd`` simulates MuJoCo with joint PD torques."""
    loop: bool = True
    speed: float = 1.0
    start_frame: int = 0
    end_frame: int | None = None
    root_body_index: int = 0
    remap_joints: bool = True
    align_heading_to_x: bool = True
    freeze_arms: bool = False
    pd_track_arms: bool = False
    print_stats: bool = True
    model_path: str = G1_MJCF_PATH
    add_floor: bool = True
    add_obstacle_marker: bool = True
    obstacle_collision: bool = False
    video: str | None = None
    video_width: int = 640
    video_height: int = 480
    pd_kp_scale: float = 1.0
    pd_kd_scale: float = 1.0
    pd_torque_scale: float = 1.0


def _sim_joint_names(model: mujoco.MjModel) -> list[str]:
    joint_names = []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name != "floating_base_joint":
            joint_names.append(name)
    return joint_names


def _load_motion(
    cfg: ReplayConfig,
    sim_joint_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    motion = np.load(os.path.expanduser(cfg.motion_file), allow_pickle=True)
    fps = float(np.asarray(motion["fps"]).item())
    joint_pos = np.asarray(motion["joint_pos"], dtype=np.float64)
    joint_vel = np.asarray(motion["joint_vel"], dtype=np.float64)
    base_pos = np.asarray(motion["body_pos_w"][:, cfg.root_body_index, :], dtype=np.float64)
    base_quat = np.asarray(motion["body_quat_w"][:, cfg.root_body_index, :], dtype=np.float64)
    base_lin_vel = np.asarray(motion["body_lin_vel_w"][:, cfg.root_body_index, :], dtype=np.float64)
    base_ang_vel = np.asarray(motion["body_ang_vel_w"][:, cfg.root_body_index, :], dtype=np.float64)

    if cfg.remap_joints:
        source_joint_names = list(BIKAI_GMR_JOINT_NAMES)
        source_to_sim = [source_joint_names.index(name) for name in sim_joint_names]
        joint_pos = joint_pos[:, source_to_sim]
        joint_vel = joint_vel[:, source_to_sim]

    if cfg.freeze_arms:
        arm_mask = np.array(["shoulder" in name or "elbow" in name or "wrist" in name for name in sim_joint_names])
        joint_pos[:, arm_mask] = 0.0
        joint_vel[:, arm_mask] = 0.0

    if cfg.align_heading_to_x:
        base_pos, base_quat, base_lin_vel, base_ang_vel = _align_heading_to_x(
            base_pos,
            base_quat,
            base_lin_vel,
            base_ang_vel,
        )

    return base_pos, base_quat, base_lin_vel, base_ang_vel, joint_pos, joint_vel, fps


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw * 0.5), 0.0, 0.0, np.sin(yaw * 0.5)], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(q1, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(q2, -1, 0)
    return np.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


def _align_heading_to_x(
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    base_lin_vel: np.ndarray | None = None,
    base_ang_vel: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    root_delta_xy = base_pos[-1, :2] - base_pos[0, :2]
    if np.linalg.norm(root_delta_xy) < 1.0e-6:
        return base_pos, base_quat, base_lin_vel, base_ang_vel

    align_yaw = -float(np.arctan2(root_delta_xy[1], root_delta_xy[0]))
    cos_yaw = np.cos(align_yaw)
    sin_yaw = np.sin(align_yaw)
    rot_mat = np.array(((cos_yaw, -sin_yaw), (sin_yaw, cos_yaw)), dtype=np.float64)

    base_pos = base_pos.copy()
    base_pos[:, :2] = base_pos[:, :2] @ rot_mat.T
    if base_lin_vel is not None:
        base_lin_vel = base_lin_vel.copy()
        base_lin_vel[:, :2] = base_lin_vel[:, :2] @ rot_mat.T
    if base_ang_vel is not None:
        base_ang_vel = base_ang_vel.copy()
        base_ang_vel[:, :2] = base_ang_vel[:, :2] @ rot_mat.T
    align_quat = np.broadcast_to(_yaw_quat(align_yaw), base_quat.shape)
    base_quat = _quat_mul(align_quat, base_quat)
    base_quat /= np.linalg.norm(base_quat, axis=-1, keepdims=True)
    return base_pos, base_quat, base_lin_vel, base_ang_vel


def _print_stats(base_pos: np.ndarray, base_quat: np.ndarray, joint_pos: np.ndarray, fps: float) -> None:
    quat_norm = np.linalg.norm(base_quat, axis=-1)
    print(f"[INFO] frames={joint_pos.shape[0]} fps={fps:.1f} duration={joint_pos.shape[0] / fps:.2f}s")
    print(
        "[INFO] root xyz start/end: "
        f"{np.round(base_pos[0], 3).tolist()} -> {np.round(base_pos[-1], 3).tolist()}"
    )
    root_delta_xy = base_pos[-1, :2] - base_pos[0, :2]
    root_heading = np.rad2deg(np.arctan2(root_delta_xy[1], root_delta_xy[0]))
    print(f"[INFO] root xy displacement: {np.round(root_delta_xy, 3).tolist()}, heading={root_heading:.2f} deg")
    print(
        "[INFO] root z min/mean/max: "
        f"{base_pos[:, 2].min():.3f} / {base_pos[:, 2].mean():.3f} / {base_pos[:, 2].max():.3f}"
    )
    print(f"[INFO] quat norm min/max: {quat_norm.min():.6f} / {quat_norm.max():.6f}")
    print(
        "[INFO] joint abs max mean/max: "
        f"{np.max(np.abs(joint_pos), axis=0).mean():.3f} / {np.max(np.abs(joint_pos)):.3f}"
    )


def _apply_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray | None,
    frame: int,
) -> None:
    data.qpos[:3] = base_pos[frame]
    data.qpos[3:7] = base_quat[frame]
    data.qpos[7 : 7 + joint_pos.shape[1]] = joint_pos[frame]
    data.qvel[:] = 0.0
    if joint_vel is not None:
        data.qvel[6 : 6 + joint_vel.shape[1]] = joint_vel[frame]
    mujoco.mj_forward(model, data)


def _export_video(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    fps: float,
    output_path: str,
    width: int,
    height: int,
) -> None:
    import mediapy as media

    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(model, height=height, width=width)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    frames = []
    for frame in range(joint_pos.shape[0]):
        _apply_frame(model, data, base_pos, base_quat, joint_pos, joint_vel, frame)
        root = base_pos[frame]
        camera.lookat[:] = root
        camera.lookat[2] = 0.45
        camera.distance = 3.5
        camera.azimuth = 135.0
        camera.elevation = -28.0
        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render())
    media.write_video(output_path, frames, fps=fps)
    renderer.close()
    print(f"[INFO] Wrote video: {output_path}")


def _joint_pd_gains(sim_joint_names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kp = np.zeros(len(sim_joint_names), dtype=np.float64)
    kd = np.zeros(len(sim_joint_names), dtype=np.float64)
    torque_limit = np.zeros(len(sim_joint_names), dtype=np.float64)

    rules = (
        ((".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"), 40.17923847137318, 2.5578897650279457, 88.0),
        ((".*_hip_roll_joint", ".*_knee_joint"), 99.09842777666113, 6.3088018534966395, 139.0),
        ((".*_ankle_pitch_joint", ".*_ankle_roll_joint"), 28.50124619574858, 1.814445686584846, 50.0),
        (("waist_roll_joint", "waist_pitch_joint"), 28.50124619574858, 1.814445686584846, 50.0),
        (
            (
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
            ),
            14.25062309787429,
            0.907222843292423,
            25.0,
        ),
        ((".*_wrist_pitch_joint", ".*_wrist_yaw_joint"), 16.77832748089279, 1.06814150219, 5.0),
    )
    for joint_id, joint_name in enumerate(sim_joint_names):
        for patterns, rule_kp, rule_kd, rule_torque_limit in rules:
            if any(re.fullmatch(pattern, joint_name) for pattern in patterns):
                kp[joint_id] = rule_kp
                kd[joint_id] = rule_kd
                torque_limit[joint_id] = rule_torque_limit
                break
    return kp, kd, torque_limit


def _joint_addresses(model: mujoco.MjModel, sim_joint_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    qpos_addresses = []
    qvel_addresses = []
    for joint_name in sim_joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        qpos_addresses.append(model.jnt_qposadr[joint_id])
        qvel_addresses.append(model.jnt_dofadr[joint_id])
    return np.asarray(qpos_addresses, dtype=np.int64), np.asarray(qvel_addresses, dtype=np.int64)


def _apply_joint_pd(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos_addresses: np.ndarray,
    qvel_addresses: np.ndarray,
    target_joint_pos: np.ndarray,
    target_joint_vel: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    torque_limit: np.ndarray,
) -> None:
    pos_error = target_joint_pos - data.qpos[qpos_addresses]
    vel_error = target_joint_vel - data.qvel[qvel_addresses]
    torque = kp * pos_error + kd * vel_error
    torque = np.clip(torque, -torque_limit, torque_limit)
    data.qfrc_applied[:] = 0.0
    data.qfrc_applied[qvel_addresses] = torque


def _export_pd_video(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sim_joint_names: list[str],
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    base_lin_vel: np.ndarray,
    base_ang_vel: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    fps: float,
    cfg: ReplayConfig,
    output_path: str,
    width: int,
    height: int,
) -> None:
    import mediapy as media

    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(model, height=height, width=width)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE

    qpos_addresses, qvel_addresses = _joint_addresses(model, sim_joint_names)
    kp, kd, torque_limit = _joint_pd_gains(sim_joint_names)
    kp *= cfg.pd_kp_scale
    kd *= cfg.pd_kd_scale
    torque_limit *= cfg.pd_torque_scale

    target_joint_pos = joint_pos.copy()
    target_joint_vel = joint_vel.copy()
    if not cfg.pd_track_arms:
        arm_mask = np.array(["shoulder" in name or "elbow" in name or "wrist" in name for name in sim_joint_names])
        target_joint_pos[:, arm_mask] = 0.0
        target_joint_vel[:, arm_mask] = 0.0

    data.qpos[:3] = base_pos[0]
    data.qpos[3:7] = base_quat[0]
    data.qpos[qpos_addresses] = target_joint_pos[0]
    data.qvel[:] = 0.0
    data.qvel[:3] = base_lin_vel[0]
    data.qvel[3:6] = base_ang_vel[0]
    data.qvel[qvel_addresses] = target_joint_vel[0]
    mujoco.mj_forward(model, data)

    substeps = max(1, int(round((1.0 / fps) / model.opt.timestep)))
    frames = []
    root_error = []
    root_z = []
    for frame in range(joint_pos.shape[0]):
        for _ in range(substeps):
            _apply_joint_pd(
                model,
                data,
                qpos_addresses,
                qvel_addresses,
                target_joint_pos[frame],
                target_joint_vel[frame],
                kp,
                kd,
                torque_limit,
            )
            mujoco.mj_step(model, data)

        root_error.append(float(np.linalg.norm(data.qpos[:3] - base_pos[frame])))
        root_z.append(float(data.qpos[2]))
        camera.lookat[:] = data.qpos[:3]
        camera.lookat[2] = 0.45
        camera.distance = 3.5
        camera.azimuth = 135.0
        camera.elevation = -28.0
        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render())

    media.write_video(output_path, frames, fps=fps)
    renderer.close()
    print(f"[INFO] Wrote video: {output_path}")
    print(
        "[INFO] PD replay root error mean/max: "
        f"{np.mean(root_error):.3f} / {np.max(root_error):.3f}; "
        f"root z min/max: {np.min(root_z):.3f} / {np.max(root_z):.3f}"
    )


def _disable_collision(geom) -> None:
    geom.contype = 0
    geom.conaffinity = 0


def _add_replay_visuals(spec: mujoco.MjSpec, cfg: ReplayConfig) -> None:
    floor = spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(20.0, 20.0, 0.02),
        pos=(0.0, 0.0, 0.0),
    )
    floor.name = "replay_floor"
    floor.group = 2
    floor.rgba = (0.45, 0.45, 0.45, 1.0)

    for value in np.arange(-5.0, 5.01, 0.5):
        x_line = spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(5.0, 0.006, 0.003),
            pos=(0.0, float(value), 0.003),
        )
        x_line.name = f"replay_grid_x_{value:.1f}"
        x_line.group = 2
        _disable_collision(x_line)
        x_line.rgba = (0.18, 0.18, 0.18, 1.0)
        y_line = spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.006, 5.0, 0.003),
            pos=(float(value), 0.0, 0.004),
        )
        y_line.name = f"replay_grid_y_{value:.1f}"
        y_line.group = 2
        _disable_collision(y_line)
        y_line.rgba = (0.18, 0.18, 0.18, 1.0)

    x_axis = spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(5.0, 0.018, 0.006),
        pos=(0.0, 0.0, 0.008),
    )
    x_axis.name = "replay_x_axis"
    x_axis.group = 2
    _disable_collision(x_axis)
    x_axis.rgba = (0.9, 0.1, 0.1, 1.0)
    y_axis = spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.018, 5.0, 0.006),
        pos=(0.0, 0.0, 0.009),
    )
    y_axis.name = "replay_y_axis"
    y_axis.group = 2
    _disable_collision(y_axis)
    y_axis.rgba = (0.1, 0.7, 0.1, 1.0)

    if cfg.add_obstacle_marker:
        obstacle = spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.125, 2.5, 0.09),
            pos=(0.0, 0.0, 0.09),
        )
        obstacle.name = "replay_step_over_marker"
        obstacle.group = 2
        if not cfg.obstacle_collision:
            _disable_collision(obstacle)
        obstacle.rgba = (1.0, 0.45, 0.05, 1.0)

    light = spec.worldbody.add_light()
    light.name = "replay_key_light"
    light.pos = (0.0, -4.0, 5.0)
    light.dir = (0.0, 0.7, -1.0)
    light.diffuse = (0.9, 0.9, 0.9)
    light.ambient = (0.35, 0.35, 0.35)

    fill_light = spec.worldbody.add_light()
    fill_light.name = "replay_fill_light"
    fill_light.pos = (-3.0, 3.0, 4.0)
    fill_light.dir = (0.6, -0.6, -1.0)
    fill_light.diffuse = (0.45, 0.45, 0.45)
    fill_light.ambient = (0.2, 0.2, 0.2)


def run_replay(cfg: ReplayConfig) -> None:
    if cfg.add_floor:
        spec = mujoco.MjSpec.from_file(os.path.expanduser(cfg.model_path))
        _add_replay_visuals(spec, cfg)
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(os.path.expanduser(cfg.model_path))
    data = mujoco.MjData(model)
    sim_joint_names = _sim_joint_names(model)
    base_pos, base_quat, base_lin_vel, base_ang_vel, joint_pos, joint_vel, fps = _load_motion(cfg, sim_joint_names)

    start = max(0, int(cfg.start_frame))
    end = joint_pos.shape[0] if cfg.end_frame is None else min(joint_pos.shape[0], int(cfg.end_frame))
    if end <= start:
        raise ValueError(f"Invalid frame range: start={start}, end={end}")

    base_pos = base_pos[start:end]
    base_quat = base_quat[start:end]
    base_lin_vel = base_lin_vel[start:end]
    base_ang_vel = base_ang_vel[start:end]
    joint_pos = joint_pos[start:end]
    joint_vel = joint_vel[start:end]

    if cfg.print_stats:
        _print_stats(base_pos, base_quat, joint_pos, fps)
        print("[INFO] sim joint order:")
        for idx, name in enumerate(sim_joint_names):
            print(f"  {idx:02d}: {name}")

    if cfg.viewer == "none":
        if cfg.video is not None:
            if cfg.replay_mode == "reference":
                _export_video(
                    model,
                    data,
                    base_pos,
                    base_quat,
                    joint_pos,
                    joint_vel,
                    fps,
                    os.path.expanduser(cfg.video),
                    cfg.video_width,
                    cfg.video_height,
                )
            elif cfg.replay_mode == "pd":
                _export_pd_video(
                    model,
                    data,
                    sim_joint_names,
                    base_pos,
                    base_quat,
                    base_lin_vel,
                    base_ang_vel,
                    joint_pos,
                    joint_vel,
                    fps,
                    cfg,
                    os.path.expanduser(cfg.video),
                    cfg.video_width,
                    cfg.video_height,
                )
            else:
                raise ValueError(f"Unknown replay_mode: {cfg.replay_mode}")
        return

    if cfg.video is not None:
        if cfg.replay_mode == "reference":
            _export_video(
                model,
                data,
                base_pos,
                base_quat,
                joint_pos,
                joint_vel,
                fps,
                os.path.expanduser(cfg.video),
                cfg.video_width,
                cfg.video_height,
            )
        elif cfg.replay_mode == "pd":
            _export_pd_video(
                model,
                data,
                sim_joint_names,
                base_pos,
                base_quat,
                base_lin_vel,
                base_ang_vel,
                joint_pos,
                joint_vel,
                fps,
                cfg,
                os.path.expanduser(cfg.video),
                cfg.video_width,
                cfg.video_height,
            )
        else:
            raise ValueError(f"Unknown replay_mode: {cfg.replay_mode}")

    from mujoco import viewer as mujoco_viewer

    if cfg.replay_mode == "pd":
        raise ValueError("Native viewer for replay_mode='pd' is not implemented yet. Use --viewer none --video ...")

    frame_dt = 1.0 / (fps * max(float(cfg.speed), 1.0e-6))
    with mujoco_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for frame in range(joint_pos.shape[0]):
                if not viewer.is_running():
                    break
                step_start = time.time()
                _apply_frame(model, data, base_pos, base_quat, joint_pos, joint_vel, frame)
                viewer.sync()
                sleep_time = frame_dt - (time.time() - step_start)
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
            if not cfg.loop:
                break


def main() -> None:
    run_replay(tyro.cli(ReplayConfig))


if __name__ == "__main__":
    main()
