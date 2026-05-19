"""Play Instinct-RL policies on mjlab tasks."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mjlab
import numpy as np
import torch
import tyro
import viser
from instinct_rl.runners import OnPolicyRunner
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.base import VerbosityLevel

import instinct_mj.tasks  # noqa: F401
from instinct_mj.envs import InstinctRlEnv
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.registry import list_tasks, load_env_cfg, load_instinct_rl_cfg, load_runner_cls
from instinct_mj.utils.motion_validation import validate_tracking_motion_file


@dataclass(frozen=True)
class PlayConfig:
    agent: Literal["zero", "random", "trained"] = "trained"
    motion_file: str | None = None
    registry_name: str | None = None
    checkpoint_file: str | None = None
    load_run: str | None = None
    checkpoint_pattern: str | None = None
    num_envs: int | None = None
    device: str | None = None
    viewer: Literal["auto", "native", "viser", "none"] = "auto"
    viser_port: int = 8080
    max_steps: int | None = None
    video: bool = False
    video_length: int = 400
    video_dir: str | None = None
    video_height: int | None = None
    video_width: int | None = None
    export_onnx: bool = False
    onnx_output_dir: str | None = None
    use_onnx: bool = False
    onnx_model_dir: str | None = None
    no_resume: bool = False
    no_terminations: bool = False


class _ViewerEnvAdapter:
    """Adapter so mjlab viewers can consume instinct_rl vec envs."""

    def __init__(self, vec_env: InstinctRlVecEnvWrapper):
        self._vec_env = vec_env
        self.num_envs = vec_env.num_envs

    @property
    def device(self):
        return self._vec_env.device

    @property
    def cfg(self):
        return self._vec_env.cfg

    @property
    def unwrapped(self):
        return self._vec_env.unwrapped

    def get_observations(self):
        obs, _ = self._vec_env.get_observations()
        return obs

    def step(self, actions):
        return self._vec_env.step(actions)

    def reset(self):
        return self._vec_env.reset()

    def close(self):
        return self._vec_env.close()


class _InstinctViserPlayViewer(ViserPlayViewer):
    """Viser viewer with an eager first scene push for InstinctMJ play.

    mjlab's generic Viser viewer relies on the render loop to submit the first
    scene update.  For reference-only debugging this can leave the browser
    connected but visually empty until a later update request.  Push one reset
    frame immediately after setup so the page always receives the MuJoCo scene.
    """

    def __init__(self, *args, reference_only: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._reference_only = reference_only
        self._depth_obs_slice: slice | None = None
        self._depth_obs_shape: tuple[int, ...] | None = None
        self._depth_obs_image = None
        self._depth_obs_scale_slider = None
        self._depth_obs_channel_slider = None
        self._depth_obs_display_shape: tuple[int, int] | None = None

    def setup(self) -> None:
        print("[INFO] Setting up Viser scene...")
        if self._reference_only:
            print("[INFO] Viser reference-only playback enabled: physics env.step is disabled.")
        super().setup()
        mesh_groups = len(getattr(self._scene, "_mesh_groups", ()))
        fixed_geoms = len(getattr(self._scene, "_fixed_geom_handles", ()))
        print(f"[INFO] Viser mesh handles: dynamic={mesh_groups}, fixed={fixed_geoms}")
        self._setup_depth_observation_gui()

        @self._server.on_client_connect
        def _(_) -> None:
            print("[INFO] Viser client connected. Re-pushing scene frame...")
            sim = self.env.unwrapped.sim
            with self._sim_lock:
                self._scene.update(sim.data)
                self._server.flush()

        print("[INFO] Viser scene setup complete. Pushing initial frame...")
        self.reset_environment()
        sim = self.env.unwrapped.sim
        self._scene.update(sim.data)
        self._server.flush()
        self._scene.needs_update = True
        print("[INFO] Initial Viser frame pushed.")

    def _setup_depth_observation_gui(self) -> None:
        vec_env = getattr(self.env, "_vec_env", None)
        if vec_env is None or not hasattr(vec_env, "get_obs_segments"):
            return
        obs_segments = vec_env.get_obs_segments("policy")
        if "depth_image" not in obs_segments:
            return

        offset = 0
        for term_name, term_shape in obs_segments.items():
            term_size = int(np.prod(term_shape))
            if term_name == "depth_image":
                self._depth_obs_slice = slice(offset, offset + term_size)
                self._depth_obs_shape = tuple(int(dim) for dim in term_shape)
                break
            offset += term_size

        if self._depth_obs_shape is None:
            return

        channels = int(self._depth_obs_shape[0]) if len(self._depth_obs_shape) == 3 else 1
        height = int(self._depth_obs_shape[-2])
        width = int(self._depth_obs_shape[-1])
        scale = max(1, min(12, 256 // max(height, width)))
        display_height = height * scale
        display_width = width * scale
        self._depth_obs_display_shape = (display_height, display_width)

        with self._server.gui.add_folder("Depth Observation"):
            self._depth_obs_scale_slider = self._server.gui.add_slider(
                label="Depth Scale",
                min=0.1,
                max=10.0,
                step=0.1,
                initial_value=2.0,
            )
            if channels > 1:
                self._depth_obs_channel_slider = self._server.gui.add_slider(
                    label="Channel",
                    min=0,
                    max=channels - 1,
                    step=1,
                    initial_value=channels - 1,
                )
            self._depth_obs_image = self._server.gui.add_image(
                image=np.zeros((display_height, display_width, 3), dtype=np.uint8),
                label="policy_depth_image",
                format="jpeg",
            )
        print(f"[INFO] Viser depth observation GUI enabled: shape={self._depth_obs_shape}")

    def _update_depth_observation_gui(self) -> None:
        if self._depth_obs_image is None or self._depth_obs_slice is None or self._depth_obs_shape is None:
            return

        try:
            env = self.env.unwrapped
            # Reference-only playback updates the sim without calling env.step(),
            # so invalidate the cached observation buffer before recomputing.
            if self._reference_only and hasattr(env.observation_manager, "_obs_buffer"):
                env.observation_manager._obs_buffer = None
            obs = self.env.get_observations()
            depth = obs[self._scene.env_idx, self._depth_obs_slice].reshape(self._depth_obs_shape)
            depth_np = depth.detach().float().cpu().numpy()
            if depth_np.ndim == 3:
                channel = (
                    int(self._depth_obs_channel_slider.value)
                    if self._depth_obs_channel_slider is not None
                    else depth_np.shape[0] - 1
                )
                depth_np = depth_np[channel]
            depth_scale = float(self._depth_obs_scale_slider.value) if self._depth_obs_scale_slider is not None else 2.0
            depth_uint8 = (np.clip(depth_np / max(depth_scale, 1.0e-6), 0.0, 1.0) * 255).astype(np.uint8)
            image = np.repeat(depth_uint8[:, :, np.newaxis], 3, axis=-1)
            target_height, target_width = self._depth_obs_display_shape or image.shape[:2]
            scale_y = max(target_height // max(image.shape[0], 1), 1)
            scale_x = max(target_width // max(image.shape[1], 1), 1)
            self._depth_obs_image.image = np.repeat(np.repeat(image, scale_y, axis=0), scale_x, axis=1)
        except Exception as exc:
            print(f"[WARN] Failed to update Viser depth observation GUI: {exc}")
            self._depth_obs_image = None

    def _sync_reference_only_state(self) -> None:
        env = self.env.unwrapped
        motion_reference = env.scene["motion_reference"]
        reference_frame = motion_reference.reference_frame
        env_ids = motion_reference.ALL_INDICES

        robot_pos_w = reference_frame.base_pos_w[env_ids, 0].clone()
        robot_quat_w = reference_frame.base_quat_w[env_ids, 0]
        robot_joint_pos = reference_frame.joint_pos[env_ids, 0]
        root_pose_w = torch.cat([robot_pos_w, robot_quat_w], dim=-1)

        # Keep the hidden controlled robot at the reference pose as well.  This
        # prevents the zero-action robot from falling/resetting and keeps any
        # sensors attached to "robot" aligned with the visible reference.
        robot = env.scene["robot"]
        robot.write_root_link_pose_to_sim(root_pose_w, env_ids=env_ids)
        robot.write_root_link_velocity_to_sim(torch.zeros_like(root_pose_w[..., :6]), env_ids=env_ids)
        robot.write_joint_position_to_sim(robot_joint_pos, env_ids=env_ids)
        robot.write_joint_velocity_to_sim(torch.zeros_like(robot_joint_pos), env_ids=env_ids)

        if getattr(motion_reference, "_reference_entity", None) is None:
            motion_reference._find_reference_view()
        motion_reference._set_reference_view_state()
        env.sim.forward()
        env.sim.sense()

    def reset_environment(self) -> None:
        if not self._reference_only:
            super().reset_environment()
            return

        print("[INFO] Reference-only reset: rewind motion timestamp without env.reset/resampling.")
        with self._sim_lock:
            env = self.env.unwrapped
            motion_reference = env.scene["motion_reference"]
            motion_reference._timestamp[:] = 0.0
            motion_reference._timestamp_last_update[:] = 0.0
            motion_reference._data_timestamp_last_update[:] = 0.0
            motion_reference._reference_frame_timestamp[:] = 0.0
            motion_reference._is_outdated[:] = True
            self._sync_reference_only_state()

        reset_fn = getattr(self.policy, "reset", None)
        if reset_fn is not None:
            reset_fn()
        self._step_count = 0
        self._sim_budget = 0.0
        self._last_error = None
        self._last_tick_time = time.perf_counter()
        self._scene.needs_update = True

    def _execute_step(self) -> bool:
        if not self._reference_only:
            return super()._execute_step()

        try:
            env = self.env.unwrapped
            motion_reference = env.scene["motion_reference"]
            with self._sim_lock:
                motion_reference.update(env.step_dt)
                self._sync_reference_only_state()
            self._scene.needs_update = True
            self._step_count += 1
            self._stats_steps += 1
            return True
        except Exception:
            import traceback

            self._last_error = traceback.format_exc()
            self.log(
                f"[ERROR] Exception during reference-only step:\n{self._last_error}",
                VerbosityLevel.SILENT,
            )
            self.pause()
            return False

    def sync_env_to_viewer(self) -> None:
        super().sync_env_to_viewer()
        self._update_depth_observation_gui()


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _resolve_viewer_backend(viewer: str) -> str:
    if viewer != "auto":
        return viewer
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return "native" if has_display else "viser"


def _disable_headless_debug_visualization(env_cfg) -> None:
    """Disable GUI-dependent debug visualizations for headless play runs."""
    scene = getattr(env_cfg, "scene", None)
    if scene is not None:
        sensors = getattr(scene, "sensors", ())
        for sensor_cfg in sensors:
            if getattr(sensor_cfg, "debug_vis", None) is not None:
                sensor_cfg.debug_vis = False

    commands = getattr(env_cfg, "commands", None)
    if isinstance(commands, dict):
        for command_cfg in commands.values():
            if getattr(command_cfg, "debug_vis", None) is not None:
                command_cfg.debug_vis = False

    observations = getattr(env_cfg, "observations", None)
    if isinstance(observations, dict):
        for group_cfg in observations.values():
            if group_cfg is None:
                continue
            terms = getattr(group_cfg, "terms", None)
            if not isinstance(terms, dict):
                continue
            for term_cfg in terms.values():
                params = getattr(term_cfg, "params", None)
                if isinstance(params, dict) and "debug_vis" in params:
                    params["debug_vis"] = False


def _resolve_rollout_steps(cfg: PlayConfig) -> int | None:
    if cfg.max_steps is not None:
        return cfg.max_steps
    if cfg.viewer == "none":
        return cfg.video_length if cfg.video else 300
    return None


def _force_viewer_realtime_1x(viewer) -> None:
    """Set viewer playback speed to 1x at startup."""
    multipliers = list(getattr(viewer, "SPEED_MULTIPLIERS", ()))
    if len(multipliers) == 0:
        return
    if 1.0 in multipliers:
        speed_index = multipliers.index(1.0)
    else:
        speed_index = min(range(len(multipliers)), key=lambda i: abs(multipliers[i] - 1.0))
    viewer._speed_index = int(speed_index)
    viewer._time_multiplier = float(multipliers[speed_index])


def _patch_world_free_camera(viewer: NativeMujocoViewer) -> None:
    cfg = getattr(viewer, "cfg", None)
    if cfg is None or not hasattr(cfg, "OriginType"):
        return
    if cfg.origin_type != cfg.OriginType.WORLD:
        return
    if not hasattr(viewer, "_setup_camera") or not hasattr(viewer, "_set_camera_world"):
        return

    original_setup_camera = viewer._setup_camera

    def _wrapped_setup_camera() -> None:
        original_setup_camera()
        if getattr(viewer, "viewer", None) is not None:
            viewer._set_camera_world()

    viewer._setup_camera = _wrapped_setup_camera


def _resolve_tracking_motion(_task_id: str, cfg: PlayConfig, env_cfg) -> None:
    is_tracking_task = "motion" in env_cfg.commands and isinstance(env_cfg.commands["motion"], MotionCommandCfg)
    if not is_tracking_task:
        return

    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    if cfg.motion_file is not None:
        motion_path = Path(cfg.motion_file).expanduser().resolve()
        validate_tracking_motion_file(motion_path)
        motion_cmd.motion_file = str(motion_path)
        return

    if cfg.registry_name:
        registry_name = cfg.registry_name
        if ":" not in registry_name:
            registry_name = registry_name + ":latest"
        import wandb

        api = wandb.Api()
        artifact = api.artifact(registry_name)
        motion_path = (Path(artifact.download()) / "motion.npz").resolve()
        validate_tracking_motion_file(motion_path)
        motion_cmd.motion_file = str(motion_path)
        return

    configured_motion = str(getattr(motion_cmd, "motion_file", "")).strip()
    if configured_motion:
        configured_path = Path(configured_motion).expanduser().resolve()
        validate_tracking_motion_file(configured_path)
        motion_cmd.motion_file = str(configured_path)
        print(f"[INFO] Using motion file from env config: {configured_path}")
        return

    raise ValueError("Tracking play requires a motion file.\n  --motion-file /path/to/motion.npz")


def _build_dummy_policy(agent_mode: str, action_shape: tuple[int, ...], device: str):
    if agent_mode == "zero":

        def zero_policy(_obs: torch.Tensor) -> torch.Tensor:
            return torch.zeros(action_shape, device=device)

        return zero_policy

    def random_policy(_obs: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.rand(action_shape, device=device) - 1.0

    return random_policy


def _resolve_checkpoint(
    task_id: str,
    cfg: PlayConfig,
    agent_cfg,
) -> Path:
    if cfg.checkpoint_file is not None:
        checkpoint = Path(cfg.checkpoint_file).expanduser().resolve()
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    log_root_path = Path("logs") / "instinct_rl" / agent_cfg.experiment_name
    run_regex = cfg.load_run if cfg.load_run not in (None, "") else agent_cfg.load_run
    if run_regex in (None, ""):
        run_regex = ".*"
    checkpoint_regex = cfg.checkpoint_pattern if cfg.checkpoint_pattern is not None else agent_cfg.load_checkpoint
    if checkpoint_regex in (None, ""):
        checkpoint_regex = "model_.*.pt"

    if not log_root_path.exists():
        raise ValueError(f"Log path does not exist: {log_root_path}")

    candidate_runs: list[Path] = []
    for run in log_root_path.iterdir():
        if not run.is_dir():
            continue
        if run.name == "wandb_checkpoints":
            continue
        # Keep play artifacts out of auto checkpoint lookup by default.
        if run_regex == ".*" and run.name == "_play":
            continue
        if re.match(run_regex, run.name):
            candidate_runs.append(run)

    if len(candidate_runs) == 0:
        raise ValueError(f"No run directories found in {log_root_path} matching '{run_regex}'")
    candidate_runs.sort()

    for run_path in reversed(candidate_runs):
        checkpoints = [
            file.name for file in run_path.iterdir() if file.is_file() and re.match(checkpoint_regex, file.name)
        ]
        if len(checkpoints) == 0:
            continue
        checkpoints.sort(key=lambda name: f"{name:0>15}")
        checkpoint = run_path / checkpoints[-1]
        print(f"[INFO] Auto-selected checkpoint for {task_id}: {checkpoint}")
        return checkpoint

    raise ValueError(
        "No checkpoint file found in matching runs.\n"
        f"  log_path: {log_root_path}\n"
        f"  run_regex: {run_regex}\n"
        f"  checkpoint_regex: {checkpoint_regex}"
    )


def _resolve_video_dir(
    *,
    cfg: PlayConfig,
    task_id: str,
    agent_cfg,
    checkpoint: Path | None,
) -> Path:
    if cfg.video_dir is not None:
        return Path(cfg.video_dir).expanduser().resolve()
    if checkpoint is not None:
        return checkpoint.parent / "videos" / "play"
    return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / task_id / "videos" / "play"


def _resolve_onnx_output_dir(
    *,
    cfg: PlayConfig,
    task_id: str,
    agent_cfg,
    checkpoint: Path | None,
) -> Path:
    if cfg.onnx_output_dir is not None:
        return Path(cfg.onnx_output_dir).expanduser().resolve()
    if checkpoint is not None:
        return checkpoint.parent / "exported"
    return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / task_id / "exported"


def _resolve_onnx_model_dir(
    *,
    cfg: PlayConfig,
    agent_cfg,
    checkpoint: Path | None,
) -> Path:
    if cfg.onnx_model_dir is not None:
        return Path(cfg.onnx_model_dir).expanduser().resolve()
    if checkpoint is not None:
        return checkpoint.parent / "exported"
    if cfg.load_run:
        load_run = Path(cfg.load_run).expanduser()
        if load_run.is_absolute():
            return load_run.resolve() / "exported"
        return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / cfg.load_run / "exported"
    run_name = str(getattr(agent_cfg, "run_name", "") or "")
    return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / f"{run_name}_play" / "exported"


def _build_parkour_onnx_policy(
    *,
    vec_env: InstinctRlVecEnvWrapper,
    agent_cfg,
    model_dir: Path,
):
    from instinct_rl.utils.utils import get_subobs_by_components, get_subobs_size

    from instinct_mj.tasks.parkour.scripts.onnxer import load_parkour_onnx_model

    encoder_path = model_dir / "0-depth_encoder.onnx"
    actor_path = model_dir / "actor.onnx"
    missing_files = [str(path) for path in (encoder_path, actor_path) if not path.exists()]
    if missing_files:
        missing_lines = "\n".join(f"  - {path}" for path in missing_files)
        raise FileNotFoundError(f"Missing ONNX model files:\n{missing_lines}")

    obs_segments = vec_env.get_obs_format()["policy"]
    if "depth_image" not in obs_segments:
        raise ValueError("Parkour ONNX inference requires `depth_image` in policy observations.")

    depth_components = agent_cfg.policy.encoder_configs.depth_encoder.component_names

    proprio_components = [
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "velocity_commands",
        "joint_pos",
        "joint_vel",
        "actions",
    ]
    return load_parkour_onnx_model(
        model_dir=str(model_dir),
        get_subobs_func=lambda obs: get_subobs_by_components(
            obs,
            depth_components,
            obs_segments,
            temporal=True,
        ),
        depth_shape=obs_segments["depth_image"],
        proprio_slice=slice(
            0,
            get_subobs_size(obs_segments, proprio_components),
        ),
    )


def _export_policy_to_onnx(
    *,
    runner,
    vec_env: InstinctRlVecEnvWrapper,
    task_id: str,
    export_dir: Path,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    observations, _ = vec_env.get_observations()
    runner.export_as_onnx(obs=observations, export_model_dir=str(export_dir))

    metadata = {
        "task_id": task_id,
        "obs_format": vec_env.get_obs_format(),
        "num_actions": vec_env.num_actions,
        "num_rewards": vec_env.num_rewards,
    }
    metadata_path = export_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[INFO] Exported ONNX artifacts to: {export_dir}")


def _run_headless_rollout(
    env: _ViewerEnvAdapter,
    policy,
    *,
    num_steps: int | None,
) -> None:
    steps = num_steps if num_steps is not None else 300
    observations = env.get_observations()
    for _ in range(steps):
        with torch.no_grad():
            actions = policy(observations)
            observations, _, _, _ = env.step(actions)


def run_play(task_id: str, cfg: PlayConfig) -> None:
    if InstinctRlVecEnvWrapper is None:
        raise ImportError(
            "InstinctRlVecEnvWrapper is unavailable. Please install runtime deps:\n"
            '  pip install -e "git+https://github.com/mujocolab/mjlab.git#egg=mjlab"\n'
            '  pip install -e "git+https://github.com/project-instinct/instinct_rl.git#egg=instinct_rl"'
        )
    configure_torch_backends()
    viewer_backend = _resolve_viewer_backend(cfg.viewer)
    # Native viewer should use glfw; headless/video paths should use egl.
    if viewer_backend == "native":
        os.environ["MUJOCO_GL"] = "glfw"
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")

    env_cfg = load_env_cfg(task_id, play=True)
    agent_cfg = load_instinct_rl_cfg(task_id)
    device = _resolve_device(cfg.device)
    checkpoint: Path | None = None

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if viewer_backend != "native" or not has_display:
        _disable_headless_debug_visualization(env_cfg)

    if cfg.num_envs is not None:
        env_cfg.scene.num_envs = cfg.num_envs
    if cfg.video_height is not None:
        env_cfg.viewer.height = cfg.video_height
    if cfg.video_width is not None:
        env_cfg.viewer.width = cfg.video_width
    if cfg.no_terminations:
        env_cfg.terminations = {}
        print("[INFO] All terminations are disabled for play.")
    elif cfg.agent == "zero" and "Shadowing" in task_id:
        # Reference-only playback uses a hidden, uncontrolled robot.  If its
        # contacts or dataset exhaustion trigger resets, the visible reference
        # robot jumps to a freshly reset pose.  Keep the timeline continuous for
        # motion inspection; users can still reset manually from the viewer.
        env_cfg.terminations = {}
        print("[INFO] Terminations are disabled for zero-agent shadowing play.")

    _resolve_tracking_motion(task_id, cfg, env_cfg)
    if cfg.use_onnx and "Parkour" not in task_id:
        raise ValueError("`--use-onnx` currently only supports parkour tasks.")
    if cfg.use_onnx and cfg.agent != "trained":
        raise ValueError("`--use-onnx` only supports `--agent trained`.")

    if cfg.agent == "trained":
        if cfg.no_resume:
            if cfg.export_onnx:
                raise ValueError("`--no-resume` cannot be combined with `--export-onnx`.")
            if not cfg.use_onnx:
                raise ValueError("`--no-resume` with `--agent trained` requires `--use-onnx True`.")
            print("[INFO] No-resume mode is enabled. Skip checkpoint loading and use ONNX policy.")
        else:
            checkpoint = _resolve_checkpoint(task_id, cfg, agent_cfg)
    elif cfg.export_onnx:
        raise ValueError("`--export-onnx` only supports `--agent trained`.")

    env = InstinctRlEnv(
        cfg=env_cfg,
        device=device,
        render_mode="rgb_array" if cfg.video else None,
    )
    if cfg.video:
        video_dir = _resolve_video_dir(
            cfg=cfg,
            task_id=task_id,
            agent_cfg=agent_cfg,
            checkpoint=checkpoint,
        )
        env = VideoRecorder(
            env,
            video_folder=video_dir,
            step_trigger=lambda step: step == 0,
            video_length=cfg.video_length,
            disable_logger=True,
            name_prefix=task_id.replace("/", "_"),
        )
        print(f"[INFO] Recording play video to: {video_dir}")

    vec_env = InstinctRlVecEnvWrapper(
        env,
        policy_group=agent_cfg.policy_observation_group,
        critic_group=agent_cfg.critic_observation_group,
    )

    viewer_env = _ViewerEnvAdapter(vec_env)

    if cfg.agent in {"zero", "random"}:
        policy = _build_dummy_policy(cfg.agent, (vec_env.num_envs, vec_env.num_actions), device)
    else:
        runner = None
        if checkpoint is not None or cfg.export_onnx:
            runner_cls = load_runner_cls(task_id) or OnPolicyRunner
            agent_cfg_dict = agent_cfg.to_dict()
            runner = runner_cls(
                vec_env,
                agent_cfg_dict,
                log_dir=None,
                device=device,
            )

        if checkpoint is not None:
            if runner is None:
                raise RuntimeError("Runner is not initialized.")
            runner.load(str(checkpoint))
            print(f"[INFO] Loaded checkpoint: {checkpoint}")

        if cfg.export_onnx:
            if checkpoint is None:
                raise RuntimeError("checkpoint must be provided when export_onnx is enabled.")
            if runner is None:
                raise RuntimeError("Runner is not initialized.")
            onnx_output_dir = _resolve_onnx_output_dir(
                cfg=cfg,
                task_id=task_id,
                agent_cfg=agent_cfg,
                checkpoint=checkpoint,
            )
            _export_policy_to_onnx(
                runner=runner,
                vec_env=vec_env,
                task_id=task_id,
                export_dir=onnx_output_dir,
            )

        if cfg.use_onnx:
            onnx_model_dir = _resolve_onnx_model_dir(
                cfg=cfg,
                agent_cfg=agent_cfg,
                checkpoint=checkpoint,
            )
            policy = _build_parkour_onnx_policy(
                vec_env=vec_env,
                agent_cfg=agent_cfg,
                model_dir=onnx_model_dir,
            )
            print(f"[INFO] Loaded ONNX policy from: {onnx_model_dir}")
        else:
            if runner is None:
                raise RuntimeError("Runner is not initialized.")
            policy = runner.get_inference_policy(device=device)

    rollout_steps = _resolve_rollout_steps(cfg)

    if viewer_backend == "native":
        viewer = NativeMujocoViewer(viewer_env, policy)
        _patch_world_free_camera(viewer)
        _force_viewer_realtime_1x(viewer)
        viewer.run(num_steps=rollout_steps)
    elif viewer_backend == "viser":
        viser_server = viser.ViserServer(port=cfg.viser_port, label="mjlab")
        viewer = _InstinctViserPlayViewer(
            viewer_env,
            policy,
            viser_server=viser_server,
            reference_only=cfg.agent == "zero" and "Shadowing" in task_id,
        )
        _force_viewer_realtime_1x(viewer)
        viewer.run(num_steps=rollout_steps)
    elif viewer_backend == "none":
        _run_headless_rollout(
            viewer_env,
            policy,
            num_steps=rollout_steps,
        )
    else:
        raise RuntimeError(f"Unsupported viewer backend: {viewer_backend}")

    viewer_env.close()


def main() -> None:
    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )

    args = tyro.cli(
        PlayConfig,
        args=remaining_args,
        default=PlayConfig(),
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
    )
    run_play(chosen_task, args)


if __name__ == "__main__":
    main()
