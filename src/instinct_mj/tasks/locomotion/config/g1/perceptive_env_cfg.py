"""Future-proof G1 locomotion task with parkour-compatible observations."""

from __future__ import annotations

import copy
import math

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg as CurrTerm
from mjlab.managers import EventTermCfg as Event
from mjlab.managers import ObservationGroupCfg as ObsGroup
from mjlab.managers import ObservationTermCfg as ObsTerm
from mjlab.managers import RewardTermCfg as RewTerm
from mjlab.managers import SceneEntityCfg
from mjlab.managers import TerminationTermCfg as DoneTerm
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    PinholeCameraPatternCfg,
    RayCastSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer.viewer_config import ViewerConfig

import instinct_mj.envs.mdp as instinct_mdp
import instinct_mj.tasks.locomotion.mdp as locomotion_mdp
from instinct_mj.assets.unitree_g1 import (
    G1_29DOF_TORSOBASE_POPSICLE_CFG,
    beyondmimic_action_scale,
    beyondmimic_g1_29dof_delayed_actuator_cfgs,
)
from instinct_mj.sensors.noisy_camera import NoisyGroupedRayCasterCameraCfg
from instinct_mj.sensors.volume_points import Grid3dPointsGeneratorCfg, VolumePointsCfg
from instinct_mj.terrains.height_field.hf_terrains_cfg import PerlinPlaneTerrainCfg
from instinct_mj.terrains.terrain_generator_cfg import FiledTerrainGeneratorCfg
from instinct_mj.terrains.terrain_importer_cfg import TerrainImporterCfg as InstinctTerrainImporterCfg
from instinct_mj.utils.noise import CropAndResizeCfg, DepthNormalizationCfg, GaussianBlurNoiseCfg

G1_CFG = G1_29DOF_TORSOBASE_POPSICLE_CFG

TASK_ID_SIZE = 5
NAVIGATION_COMMAND_SIZE = 16
TASK_PRIVILEGED_STATE_SIZE = 32


LOCOMOTION_PERCEPTIVE_TERRAINS_CFG = FiledTerrainGeneratorCfg(
    seed=0,
    size=(8.0, 8.0),
    border_width=2.5,
    num_rows=10,
    num_cols=12,
    horizontal_scale=0.07,
    vertical_scale=0.005,
    slope_threshold=1.0,
    curriculum=True,
    add_lights=True,
    sub_terrains={
        "flat": PerlinPlaneTerrainCfg(
            proportion=0.30,
            noise_scale=[0.0, 0.0],
            noise_frequency=20,
            fractal_octaves=2,
            fractal_lacunarity=2.0,
            fractal_gain=0.25,
            centering=True,
            border_width=1.0,
            wall_prob=[0.0, 0.0, 0.0, 0.0],
        ),
        "rough_low": PerlinPlaneTerrainCfg(
            proportion=0.35,
            noise_scale=[0.0, 0.04],
            noise_frequency=20,
            fractal_octaves=2,
            fractal_lacunarity=2.0,
            fractal_gain=0.25,
            centering=True,
            border_width=1.0,
            wall_prob=[0.0, 0.0, 0.0, 0.0],
        ),
        "rough": PerlinPlaneTerrainCfg(
            proportion=0.35,
            noise_scale=[0.02, 0.08],
            noise_frequency=20,
            fractal_octaves=2,
            fractal_lacunarity=2.0,
            fractal_gain=0.25,
            centering=True,
            border_width=1.0,
            wall_prob=[0.0, 0.0, 0.0, 0.0],
        ),
    },
)


def _scene_cfg(play: bool) -> SceneCfg:
    robot_cfg = copy.deepcopy(G1_CFG)
    robot_cfg.articulation.actuators = copy.deepcopy(beyondmimic_g1_29dof_delayed_actuator_cfgs)

    feet_contact_forces = ContactSensorCfg(
        name="feet_contact_forces",
        primary=ContactMatch(
            mode="body",
            pattern=("left_ankle_roll_link", "right_ankle_roll_link"),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="maxforce",
        track_air_time=True,
        history_length=3,
    )
    base_contact_forces = ContactSensorCfg(
        name="base_contact_forces",
        primary=ContactMatch(
            mode="body",
            pattern=(
                "torso_link",
                ".*_shoulder_.*",
                ".*_elbow_.*",
                ".*_wrist_.*",
                ".*_hip_.*",
                ".*_knee_.*",
            ),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="maxforce",
        track_air_time=False,
        history_length=3,
    )

    terrain_cfg = InstinctTerrainImporterCfg(
        terrain_type="hacked_generator",
        terrain_generator=copy.deepcopy(LOCOMOTION_PERCEPTIVE_TERRAINS_CFG),
        max_init_terrain_level=2 if play else 3,
    )

    return SceneCfg(
        num_envs=64 if play else 2048,
        env_spacing=4.0 if play else 2.5,
        terrain=terrain_cfg,
        entities={"robot": robot_cfg},
        sensors=(
            feet_contact_forces,
            base_contact_forces,
            VolumePointsCfg(
                name="leg_volume_points",
                entity_name="robot",
                body_names=".*_ankle_roll_link",
                points_generator=Grid3dPointsGeneratorCfg(
                    x_min=-0.025,
                    x_max=0.12,
                    x_num=10,
                    y_min=-0.03,
                    y_max=0.03,
                    y_num=5,
                    z_min=-0.04,
                    z_max=0.0,
                    z_num=2,
                ),
                debug_vis=False,
            ),
            RayCastSensorCfg(
                name="left_height_scanner",
                frame=ObjRef(type="body", name="left_ankle_roll_link", entity="robot"),
                pattern=GridPatternCfg(resolution=0.12, size=(0.12, 0.0)),
                ray_alignment="yaw",
                max_distance=10.0,
                debug_vis=False,
            ),
            RayCastSensorCfg(
                name="right_height_scanner",
                frame=ObjRef(type="body", name="right_ankle_roll_link", entity="robot"),
                pattern=GridPatternCfg(resolution=0.12, size=(0.12, 0.0)),
                ray_alignment="yaw",
                max_distance=10.0,
                debug_vis=False,
            ),
            RayCastSensorCfg(
                name="overhead_clearance_scanner",
                frame=ObjRef(type="body", name="torso_link", entity="robot"),
                pattern=GridPatternCfg(resolution=0.2, size=(0.8, 0.4), direction=(0.0, 0.0, 1.0)),
                ray_alignment="yaw",
                max_distance=1.5,
                debug_vis=False,
            ),
            RayCastSensorCfg(
                name="left_side_clearance_scanner",
                frame=ObjRef(type="body", name="torso_link", entity="robot"),
                pattern=GridPatternCfg(resolution=0.2, size=(0.8, 0.2), direction=(0.0, 1.0, 0.0)),
                ray_alignment="yaw",
                max_distance=1.0,
                debug_vis=False,
            ),
            RayCastSensorCfg(
                name="right_side_clearance_scanner",
                frame=ObjRef(type="body", name="torso_link", entity="robot"),
                pattern=GridPatternCfg(resolution=0.2, size=(0.8, 0.2), direction=(0.0, -1.0, 0.0)),
                ray_alignment="yaw",
                max_distance=1.0,
                debug_vis=False,
            ),
            RayCastSensorCfg(
                name="front_clearance_scanner",
                frame=ObjRef(type="body", name="torso_link", entity="robot"),
                pattern=GridPatternCfg(resolution=0.2, size=(0.8, 0.2), direction=(1.0, 0.0, 0.0)),
                ray_alignment="yaw",
                max_distance=1.0,
                debug_vis=False,
            ),
            RayCastSensorCfg(
                name="rear_clearance_scanner",
                frame=ObjRef(type="body", name="torso_link", entity="robot"),
                pattern=GridPatternCfg(resolution=0.2, size=(0.8, 0.2), direction=(-1.0, 0.0, 0.0)),
                ray_alignment="yaw",
                max_distance=1.0,
                debug_vis=False,
            ),
            NoisyGroupedRayCasterCameraCfg(
                name="camera",
                frame=ObjRef(type="body", name="torso_link", entity="robot"),
                pattern=PinholeCameraPatternCfg(
                    width=64,
                    height=36,
                    fovy=58.29,
                ),
                focal_length=1.0,
                horizontal_aperture=2 * math.tan(math.radians(89.51) / 2.0),
                vertical_aperture=2 * math.tan(math.radians(58.29) / 2.0),
                ray_alignment="yaw",
                offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
                    pos=(
                        0.0487988662332928,
                        0.01,
                        0.4378029937970051,
                    ),
                    rot=(
                        0.9135367613482678,
                        0.004363309284746571,
                        0.4067366430758002,
                        0.0,
                    ),
                    convention="world",
                ),
                data_types=["distance_to_image_plane"],
                depth_clipping_behavior="max",
                noise_pipeline={
                    "crop_and_resize": CropAndResizeCfg(
                        crop_region=(0, 0, 16, 16),
                        resize_shape=(18, 32),
                    ),
                    "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=1),
                    "depth_normalization": DepthNormalizationCfg(
                        depth_range=(0.0, 2.5),
                        normalize=True,
                        output_range=(0.0, 1.0),
                    ),
                },
                data_histories={"distance_to_image_plane_noised": 37},
                min_distance=0.1,
                max_distance=2.5,
                debug_vis=False,
            ),
        ),
        extent=4.0,
    )


def _actions_cfg() -> dict[str, JointPositionActionCfg]:
    return {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=0.5,
            use_default_offset=True,
        )
    }


def _commands_cfg() -> dict[str, UniformVelocityCommandCfg]:
    return {
        "base_velocity": UniformVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(6.0, 10.0),
            rel_standing_envs=0.15,
            rel_heading_envs=0.5,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=False,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.4, 1.0),
                lin_vel_y=(-0.35, 0.35),
                ang_vel_z=(-1.2, 1.2),
                heading=(-math.pi, math.pi),
            ),
        ),
    }


def _observations_cfg() -> dict[str, ObsGroup]:
    proprio_history_kwargs = {
        "history_length": 8,
        "flatten_history_dim": True,
    }
    policy_terms = {
        "base_ang_vel": ObsTerm(
            func=instinct_mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            scale=0.25,
            **proprio_history_kwargs,
        ),
        "projected_gravity": ObsTerm(
            func=instinct_mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            **proprio_history_kwargs,
        ),
        "velocity_commands": ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            **proprio_history_kwargs,
        ),
        "navigation_command": ObsTerm(
            func=locomotion_mdp.navigation_command,
            params={"command_name": "base_velocity", "target_time_s": 2.0},
        ),
        "joint_pos": ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            **proprio_history_kwargs,
        ),
        "joint_vel": ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
            noise=Unoise(n_min=-0.5, n_max=0.5),
            scale=0.05,
            **proprio_history_kwargs,
        ),
        "actions": ObsTerm(
            func=instinct_mdp.last_action,
            **proprio_history_kwargs,
        ),
        "feet_contact_binary": ObsTerm(
            func=locomotion_mdp.contact_binary,
            params={"sensor_name": "feet_contact_forces", "threshold": 1.0},
        ),
        "feet_contact_force_norm": ObsTerm(
            func=locomotion_mdp.contact_force_norm,
            params={"sensor_name": "feet_contact_forces"},
            scale=0.05,
        ),
        "feet_air_time": ObsTerm(
            func=locomotion_mdp.contact_air_time,
            params={"sensor_name": "feet_contact_forces"},
        ),
        "left_foot_height_scan": ObsTerm(
            func=mdp.height_scan,
            params={"sensor_name": "left_height_scanner"},
            clip=[0.0, 2.0],
        ),
        "right_foot_height_scan": ObsTerm(
            func=mdp.height_scan,
            params={"sensor_name": "right_height_scanner"},
            clip=[0.0, 2.0],
        ),
        "overhead_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "overhead_clearance_scanner", "miss_value": 1.5, "normalize_by": 1.5},
        ),
        "left_side_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "left_side_clearance_scanner", "miss_value": 1.0, "normalize_by": 1.0},
        ),
        "right_side_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "right_side_clearance_scanner", "miss_value": 1.0, "normalize_by": 1.0},
        ),
        "front_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "front_clearance_scanner", "miss_value": 1.0, "normalize_by": 1.0},
        ),
        "rear_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "rear_clearance_scanner", "miss_value": 1.0, "normalize_by": 1.0},
        ),
        "leg_penetration_summary": ObsTerm(
            func=locomotion_mdp.volume_points_penetration_summary,
            params={"sensor_name": "leg_volume_points", "tolerance": 0.0},
        ),
        "task_id": ObsTerm(
            func=locomotion_mdp.task_id_onehot,
            params={"index": 0, "size": TASK_ID_SIZE},
        ),
        "depth_image": ObsTerm(
            func=instinct_mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 8,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
        ),
    }

    critic_terms = {
        "base_lin_vel": ObsTerm(
            func=mdp.base_lin_vel,
            **proprio_history_kwargs,
        ),
        "base_ang_vel": ObsTerm(
            func=instinct_mdp.base_ang_vel,
            scale=0.25,
            **proprio_history_kwargs,
        ),
        "projected_gravity": ObsTerm(
            func=instinct_mdp.projected_gravity,
            **proprio_history_kwargs,
        ),
        "velocity_commands": ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            **proprio_history_kwargs,
        ),
        "navigation_command": ObsTerm(
            func=locomotion_mdp.navigation_command,
            params={"command_name": "base_velocity", "target_time_s": 2.0},
        ),
        "joint_pos": ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
            **proprio_history_kwargs,
        ),
        "joint_vel": ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
            scale=0.05,
            **proprio_history_kwargs,
        ),
        "actions": ObsTerm(
            func=instinct_mdp.last_action,
            **proprio_history_kwargs,
        ),
        "feet_contact_binary": ObsTerm(
            func=locomotion_mdp.contact_binary,
            params={"sensor_name": "feet_contact_forces", "threshold": 1.0},
        ),
        "feet_contact_force_norm": ObsTerm(
            func=locomotion_mdp.contact_force_norm,
            params={"sensor_name": "feet_contact_forces"},
            scale=0.05,
        ),
        "feet_air_time": ObsTerm(
            func=locomotion_mdp.contact_air_time,
            params={"sensor_name": "feet_contact_forces"},
        ),
        "left_foot_height_scan": ObsTerm(
            func=mdp.height_scan,
            params={"sensor_name": "left_height_scanner"},
            clip=[0.0, 2.0],
        ),
        "right_foot_height_scan": ObsTerm(
            func=mdp.height_scan,
            params={"sensor_name": "right_height_scanner"},
            clip=[0.0, 2.0],
        ),
        "overhead_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "overhead_clearance_scanner", "miss_value": 1.5, "normalize_by": 1.5},
        ),
        "left_side_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "left_side_clearance_scanner", "miss_value": 1.0, "normalize_by": 1.0},
        ),
        "right_side_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "right_side_clearance_scanner", "miss_value": 1.0, "normalize_by": 1.0},
        ),
        "front_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "front_clearance_scanner", "miss_value": 1.0, "normalize_by": 1.0},
        ),
        "rear_clearance_scan": ObsTerm(
            func=locomotion_mdp.raycast_distances,
            params={"sensor_name": "rear_clearance_scanner", "miss_value": 1.0, "normalize_by": 1.0},
        ),
        "leg_penetration_summary": ObsTerm(
            func=locomotion_mdp.volume_points_penetration_summary,
            params={"sensor_name": "leg_volume_points", "tolerance": 0.0},
        ),
        "task_id": ObsTerm(
            func=locomotion_mdp.task_id_onehot,
            params={"index": 0, "size": TASK_ID_SIZE},
        ),
        "task_privileged_state": ObsTerm(
            func=locomotion_mdp.task_privileged_state_placeholder,
            params={
                "size": TASK_PRIVILEGED_STATE_SIZE,
                "command_name": "base_velocity",
            },
        ),
        "terrain_level": ObsTerm(
            func=locomotion_mdp.terrain_level,
            params={"normalize_by": 9.0},
        ),
        "terrain_type": ObsTerm(
            func=locomotion_mdp.terrain_type_onehot,
            params={"num_classes": 5},
        ),
        "depth_image": ObsTerm(
            func=instinct_mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 8,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
        ),
    }

    return {
        "policy": ObsGroup(
            terms=policy_terms,
            enable_corruption=True,
            concatenate_terms=False,
        ),
        "critic": ObsGroup(
            terms=critic_terms,
            enable_corruption=False,
            concatenate_terms=False,
        ),
    }


def _rewards_cfg() -> dict[str, RewTerm]:
    return {
        "termination_penalty": RewTerm(func=mdp.is_terminated, weight=-200.0),
        "track_lin_vel_xy_exp": RewTerm(
            func=locomotion_mdp.track_lin_vel_xy_yaw_frame_exp,
            weight=1.5,
            params={"command_name": "base_velocity", "std": 0.5},
        ),
        "track_ang_vel_z_exp": RewTerm(
            func=locomotion_mdp.track_ang_vel_z_world_exp,
            weight=1.0,
            params={"command_name": "base_velocity", "std": 0.5},
        ),
        "feet_air_time": RewTerm(
            func=locomotion_mdp.feet_air_time_positive_biped,
            weight=0.8,
            params={
                "command_name": "base_velocity",
                "sensor_name": "feet_contact_forces",
                "threshold": 0.5,
            },
        ),
        "feet_slide": RewTerm(
            func=instinct_mdp.contact_slide,
            weight=-0.1,
            params={
                "sensor_cfg": SceneEntityCfg("feet_contact_forces"),
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                ),
            },
        ),
        "flat_orientation_l2": RewTerm(func=mdp.flat_orientation_l2, weight=-1.0),
        "stand_still": RewTerm(
            func=locomotion_mdp.stand_still,
            weight=-0.6,
            params={"command_name": "base_velocity"},
        ),
        "dof_pos_limits": RewTerm(
            func=mdp.joint_pos_limits,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"))},
        ),
        "joint_deviation_hip": RewTerm(
            func=locomotion_mdp.joint_deviation_l1,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_yaw_joint", ".*_hip_roll_joint"))},
        ),
        "joint_deviation_arms": RewTerm(
            func=locomotion_mdp.joint_deviation_l1,
            weight=-0.1,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=(
                        ".*_shoulder_pitch_joint",
                        ".*_shoulder_roll_joint",
                        ".*_shoulder_yaw_joint",
                        ".*_elbow_joint",
                        ".*_wrist_roll_joint",
                        ".*_wrist_pitch_joint",
                        ".*_wrist_yaw_joint",
                    ),
                )
            },
        ),
        "joint_deviation_torso": RewTerm(
            func=locomotion_mdp.joint_deviation_l1,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=("waist_.*",))},
        ),
        "joint_deviation_knee": RewTerm(
            func=locomotion_mdp.joint_deviation_l1,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_knee_joint",))},
        ),
        "dof_vel_l2": RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-4),
        "dof_acc_l2": RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7),
        "action_rate_l2": RewTerm(func=mdp.action_rate_l2, weight=-0.01),
    }


def _terminations_cfg() -> dict[str, DoneTerm]:
    return {
        "time_out": DoneTerm(func=mdp.time_out, time_out=True),
        "base_contact": DoneTerm(
            func=locomotion_mdp.illegal_contact,
            time_out=False,
            params={
                "sensor_name": "base_contact_forces",
                "threshold": 1.0,
            },
        ),
    }


def _events_cfg() -> dict[str, Event]:
    return {
        "physics_material": Event(
            func=locomotion_mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(".*",)),
                "static_friction_range": (0.25, 0.9),
                "dynamic_friction_range": (0.2, 0.8),
            },
        ),
        "add_base_mass": Event(
            func=locomotion_mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                "mass_distribution_params": (-5.0, 5.0),
                "operation": "add",
            },
        ),
        "base_external_force_torque": Event(
            func=mdp.apply_external_force_torque,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                "force_range": (0.0, 0.0),
                "torque_range": (-0.0, 0.0),
            },
        ),
        "reset_base": Event(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-3.14, 3.14)},
                "velocity_range": {
                    "x": (-0.3, 0.3),
                    "y": (-0.3, 0.3),
                    "z": (-0.1, 0.1),
                    "roll": (-0.4, 0.4),
                    "pitch": (-0.4, 0.4),
                    "yaw": (-0.4, 0.4),
                },
            },
        ),
        "reset_robot_joints": Event(
            func=locomotion_mdp.reset_joints_by_scale,
            mode="reset",
            params={
                "position_range": (0.85, 1.15),
                "velocity_range": (-0.5, 0.5),
            },
        ),
        "push_robot": Event(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={"velocity_range": {"x": (-0.4, 0.4), "y": (-0.4, 0.4)}},
        ),
    }


def _curriculum_cfg() -> dict[str, CurrTerm]:
    return {
        "terrain_levels": CurrTerm(func=locomotion_mdp.terrain_levels_vel),
    }


def instinct_g1_locomotion_perceptive_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build parkour-prep locomotion config with fixed future observation interfaces."""
    cfg = ManagerBasedRlEnvCfg(
        scene=_scene_cfg(play=play),
        actions=_actions_cfg(),
        commands=_commands_cfg(),
        observations=_observations_cfg(),
        rewards=_rewards_cfg(),
        terminations=_terminations_cfg(),
        events=_events_cfg(),
        curriculum=_curriculum_cfg(),
        viewer=ViewerConfig(
            lookat=(0.0, 0.0, 0.0),
            distance=3.2,
            elevation=-10.0,
            azimuth=45.0,
            origin_type=ViewerConfig.OriginType.ASSET_ROOT,
            entity_name="robot",
        ),
        sim=SimulationCfg(
            mujoco=MujocoCfg(
                timestep=0.005,
                solver="newton",
                iterations=10,
                ls_iterations=20,
                ccd_iterations=500 if not play else 50,
            ),
        ),
        decimation=4,
        episode_length_s=20.0,
    )
    cfg.monitors = {}
    cfg.sim.nconmax = 128
    cfg.sim.njmax = 700

    joint_pos_action: JointPositionActionCfg = cfg.actions["joint_pos"]
    joint_pos_action.scale = copy.deepcopy(beyondmimic_action_scale)

    cfg.run_name = "G1PerceptiveLoco_obs860_critic922_depth8x18x32"

    if play:
        base_velocity_cmd: UniformVelocityCommandCfg = cfg.commands["base_velocity"]
        base_velocity_cmd.resampling_time_range = (2.0, 2.0)
        cfg.events["base_external_force_torque"] = None
        cfg.events["push_robot"] = None

    return cfg
