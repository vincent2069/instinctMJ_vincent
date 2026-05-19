from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .gmr_terrain_motion import GmrTerrainMotion
from .terrain_motion_cfg import TerrainMotionCfg


BEYONDMIMIC_G1_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]


BEYONDMIMIC_G1_BODY_NAMES = [
    "pelvis",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "waist_yaw_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "waist_roll_link",
    "left_hip_yaw_link",
    "right_hip_yaw_link",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_shoulder_yaw_link",
    "right_shoulder_yaw_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_roll_link",
    "right_wrist_roll_link",
    "left_wrist_pitch_link",
    "right_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
]


@dataclass(kw_only=True)
class GmrTerrainMotionCfg(TerrainMotionCfg):
    """Terrain-matched reader for BeyondMimic/GMR-exported Unitree G1 npz files.

    The npz files used here contain pre-retargeted robot states with keys:
    ``fps``, ``joint_pos``, ``joint_vel``, ``body_pos_w``, ``body_quat_w``,
    ``body_lin_vel_w`` and ``body_ang_vel_w``.  Both joint and body arrays
    follow IsaacLab's runtime articulation order, which is breadth-first from
    pelvis and differs from the depth-first MJCF/URDF declaration order.  They
    are converted to the InstinctMJ torso-base MuJoCo order at load time.
    """

    class_type: type = GmrTerrainMotion
    supported_file_endings: Sequence[str] = field(default_factory=lambda: [".npz"])

    base_body_index: int = 9
    """Body index in ``body_*_w`` arrays used as the robot root/base state."""

    base_body_name: str = "torso_link"
    """Body name in BeyondMimic npz used as the InstinctMJ torso-base root."""

    body_names: Sequence[str] = field(default_factory=lambda: list(BEYONDMIMIC_G1_BODY_NAMES))
    """Body order used by BeyondMimic / whole_body_tracking G1 npz files."""

    joint_names: Sequence[str] = field(default_factory=lambda: list(BEYONDMIMIC_G1_JOINT_NAMES))
    """Joint order used by BeyondMimic / whole_body_tracking G1 npz files."""

    reverse_joint_sign_names: Sequence[str] = field(
        default_factory=lambda: ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    )
    """Joints whose signs differ between pelvis-base BeyondMimic and torso-base InstinctMJ."""

    align_heading_to_x: bool = True
    """Rotate each trajectory around world z so root displacement points to +x."""

    zero_start_xy: bool = False
    """Translate each trajectory so the first root frame starts at world xy=(0, 0)."""

    ground_reference: bool = True
    """Shift each reference frame vertically so the lowest FK link is on the ground."""

    ground_height_offset: float = 0.0
    """Additional z offset after ground alignment, useful for avoiding slight visual/collision penetration."""
