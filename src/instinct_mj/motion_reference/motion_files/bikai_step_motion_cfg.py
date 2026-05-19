from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .amass_motion_cfg import AmassMotionCfg
from .bikai_step_motion import BikaiStepMotion


BIKAI_GMR_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


@dataclass(kw_only=True)
class BikaiStepMotionCfg(AmassMotionCfg):
    """Configuration for Bikai step-over motion npz files."""

    class_type: type = BikaiStepMotion
    supported_file_endings: Sequence[str] = field(default_factory=lambda: [".npz"])
    base_body_index: int = 0
    """Body index in ``body_*_w`` arrays used as the robot root/base state."""

    joint_names: Sequence[str] = field(default_factory=lambda: list(BIKAI_GMR_JOINT_NAMES))
    """Joint order used by the Bikai/GMR npz files before remapping to simulation order."""

    align_heading_to_x: bool = True
    """Rotate the whole reference trajectory around world z so its root displacement points to ``+x``."""

    ground_reference: bool = True
    """Shift each reference frame vertically so the lowest reference link is on the ground."""
