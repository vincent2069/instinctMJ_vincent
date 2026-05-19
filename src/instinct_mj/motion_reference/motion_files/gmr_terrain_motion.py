from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.utils.lab_api import math as math_utils

from instinct_mj.motion_reference import MotionSequence
from instinct_mj.motion_reference.utils import estimate_angular_velocity, estimate_velocity

from .terrain_motion import TerrainMotion

if TYPE_CHECKING:
    from .gmr_terrain_motion_cfg import GmrTerrainMotionCfg


class GmrTerrainMotion(TerrainMotion):
    """Terrain-matched motion reader for GMR-exported G1 npz files."""

    cfg: GmrTerrainMotionCfg

    def _align_heading_to_x(
        self,
        base_pos_w: torch.Tensor,
        base_quat_w: torch.Tensor,
        base_lin_vel_w: torch.Tensor,
        base_ang_vel_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        root_delta_xy = base_pos_w[-1, :2] - base_pos_w[0, :2]
        if torch.linalg.norm(root_delta_xy) < 1.0e-6:
            return base_pos_w, base_quat_w, base_lin_vel_w, base_ang_vel_w

        heading = torch.atan2(root_delta_xy[1], root_delta_xy[0])
        align_yaw = -heading
        cos_yaw = torch.cos(align_yaw)
        sin_yaw = torch.sin(align_yaw)
        rot_mat = torch.stack(
            (
                torch.stack((cos_yaw, -sin_yaw)),
                torch.stack((sin_yaw, cos_yaw)),
            )
        ).to(device=self.buffer_device, dtype=torch.float)

        base_pos_w = base_pos_w.clone()
        base_pos_w[:, :2] = base_pos_w[:, :2] @ rot_mat.T
        base_lin_vel_w = base_lin_vel_w.clone()
        base_lin_vel_w[:, :2] = base_lin_vel_w[:, :2] @ rot_mat.T
        base_ang_vel_w = base_ang_vel_w.clone()
        base_ang_vel_w[:, :2] = base_ang_vel_w[:, :2] @ rot_mat.T

        align_quat = math_utils.quat_from_euler_xyz(
            torch.zeros(1, device=self.buffer_device),
            torch.zeros(1, device=self.buffer_device),
            align_yaw.reshape(1),
        ).expand_as(base_quat_w)
        base_quat_w = math_utils.quat_mul(align_quat, base_quat_w)

        return base_pos_w, base_quat_w, base_lin_vel_w, base_ang_vel_w

    def _read_motion_file(self, motion_file_idx: int) -> MotionSequence:
        filepath = self._all_motion_files[motion_file_idx]
        motion_data = np.load(filepath, mmap_mode="r", allow_pickle=True)

        required_keys = (
            "fps",
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
        )
        missing_keys = [key for key in required_keys if key not in motion_data]
        if len(missing_keys) > 0:
            raise KeyError(f"GMR motion file {filepath} is missing required keys: {missing_keys}")

        framerate = motion_data["fps"].item()
        joint_pos = torch.as_tensor(motion_data["joint_pos"], device=self.buffer_device, dtype=torch.float)
        joint_vel = torch.as_tensor(motion_data["joint_vel"], device=self.buffer_device, dtype=torch.float)

        source_joint_names = list(self.cfg.joint_names)
        joint_pos = joint_pos.clone()
        joint_vel = joint_vel.clone()
        for joint_name in self.cfg.reverse_joint_sign_names:
            joint_index = source_joint_names.index(joint_name)
            joint_pos[:, joint_index] *= -1.0
            joint_vel[:, joint_index] *= -1.0

        source_to_sim_joint_ids = [source_joint_names.index(joint_name) for joint_name in self.sim_joint_names]
        joint_pos = joint_pos[:, source_to_sim_joint_ids]
        joint_vel = joint_vel[:, source_to_sim_joint_ids]

        if self.cfg.base_body_name is not None:
            base_body_index = list(self.cfg.body_names).index(self.cfg.base_body_name)
        else:
            base_body_index = int(self.cfg.base_body_index)
        base_pos_w = torch.as_tensor(
            motion_data["body_pos_w"][:, base_body_index, :],
            device=self.buffer_device,
            dtype=torch.float,
        )
        base_quat_w = torch.as_tensor(
            motion_data["body_quat_w"][:, base_body_index, :],
            device=self.buffer_device,
            dtype=torch.float,
        )
        base_lin_vel_w = torch.as_tensor(
            motion_data["body_lin_vel_w"][:, base_body_index, :],
            device=self.buffer_device,
            dtype=torch.float,
        )
        base_ang_vel_w = torch.as_tensor(
            motion_data["body_ang_vel_w"][:, base_body_index, :],
            device=self.buffer_device,
            dtype=torch.float,
        )

        if self.cfg.align_heading_to_x:
            base_pos_w, base_quat_w, base_lin_vel_w, base_ang_vel_w = self._align_heading_to_x(
                base_pos_w,
                base_quat_w,
                base_lin_vel_w,
                base_ang_vel_w,
            )

        if self.cfg.zero_start_xy:
            base_pos_w = base_pos_w.clone()
            base_pos_w[:, :2] -= base_pos_w[0:1, :2]

        link_pos_quat_b = self.forward_kinematics_func(joint_pos)
        link_pos_b = link_pos_quat_b[..., :3]
        link_quat_b = link_pos_quat_b[..., 3:]
        link_pos_w, link_quat_w = math_utils.combine_frame_transforms(
            base_pos_w.unsqueeze(1).expand(-1, link_pos_b.shape[1], -1),
            base_quat_w.unsqueeze(1).expand(-1, link_pos_b.shape[1], -1),
            link_pos_b,
            link_quat_b,
        )

        if self.cfg.ground_reference:
            min_link_height = link_pos_w[..., 2].min(dim=-1).values
            base_pos_w = base_pos_w.clone()
            link_pos_w = link_pos_w.clone()
            base_pos_w[..., 2] -= min_link_height
            link_pos_w[..., 2] -= min_link_height.unsqueeze(-1)

        if self.cfg.ground_height_offset != 0.0:
            base_pos_w = base_pos_w.clone()
            link_pos_w = link_pos_w.clone()
            base_pos_w[..., 2] += self.cfg.ground_height_offset
            link_pos_w[..., 2] += self.cfg.ground_height_offset

        link_lin_vel_b = estimate_velocity(
            link_pos_b.permute(1, 0, 2),
            1 / framerate,
            "frontward",
        ).permute(1, 0, 2)
        link_ang_vel_b = estimate_angular_velocity(
            link_quat_b.permute(1, 0, 2),
            1 / framerate,
            "frontward",
        ).permute(1, 0, 2)
        link_lin_vel_w = estimate_velocity(
            link_pos_w.permute(1, 0, 2),
            1 / framerate,
            "frontward",
        ).permute(1, 0, 2)
        link_ang_vel_w = estimate_angular_velocity(
            link_quat_w.permute(1, 0, 2),
            1 / framerate,
            "frontward",
        ).permute(1, 0, 2)

        return MotionSequence(
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            base_pos_w=base_pos_w,
            base_lin_vel_w=base_lin_vel_w,
            base_quat_w=base_quat_w,
            base_ang_vel_w=base_ang_vel_w,
            link_pos_b=link_pos_b,
            link_quat_b=link_quat_b,
            link_pos_w=link_pos_w,
            link_quat_w=link_quat_w,
            link_lin_vel_b=link_lin_vel_b,
            link_ang_vel_b=link_ang_vel_b,
            link_lin_vel_w=link_lin_vel_w,
            link_ang_vel_w=link_ang_vel_w,
            framerate=torch.as_tensor(framerate),
            buffer_length=torch.as_tensor(joint_pos.shape[0]),
        )
