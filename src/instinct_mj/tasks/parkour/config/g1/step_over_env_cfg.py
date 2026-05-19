"""G1 step-over parkour task derived from perceptive locomotion pretraining."""

from __future__ import annotations

import copy
import os

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationGroupCfg as ObsGroup
from mjlab.managers import ObservationTermCfg as ObsTerm
from mjlab.managers import RewardTermCfg as RewTerm
from mjlab.managers import SceneEntityCfg
from mjlab.managers import TerminationTermCfg as DoneTerm
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.spec_config import CollisionCfg

import instinct_mj.envs.mdp as instinct_mdp
import instinct_mj.tasks.parkour.mdp as parkour_mdp
from instinct_mj.assets.unitree_g1 import (
    G1_MJCF_PATH,
    G1_29Dof_TorsoBase_symmetric_augmentation_joint_mapping,
    G1_29Dof_TorsoBase_symmetric_augmentation_joint_reverse_buf,
)
from instinct_mj.motion_reference import MotionReferenceManagerCfg
from instinct_mj.motion_reference.motion_files.bikai_step_motion_cfg import BikaiStepMotionCfg
from instinct_mj.tasks.locomotion.config.g1.perceptive_env_cfg import (
    TASK_ID_SIZE,
    instinct_g1_locomotion_perceptive_env_cfg,
)
from instinct_mj.tasks.locomotion.config.g1.rl_cfgs import g1_locomotion_perceptive_instinct_rl_cfg
from instinct_mj.tasks.mdp import (
    parkour_amp_reference_base_ang_vel,
    parkour_amp_reference_base_lin_vel,
    parkour_amp_reference_joint_pos_rel,
    parkour_amp_reference_joint_vel_rel,
    parkour_amp_reference_projected_gravity,
)
from instinct_mj.terrains.height_field.hf_terrains_cfg import PerlinParapetTerrainCfg, PerlinPlaneTerrainCfg
from instinct_mj.terrains.terrain_generator_cfg import FiledTerrainGeneratorCfg

__file_dir__ = os.path.dirname(os.path.realpath(__file__))

STEPOVER_MOTION_DIR = "/home/jzhan/zyw/motions"
STEPOVER_MOTION_SELECTION_FILE = os.path.join(__file_dir__, "step_over_motion_selection.yaml")


STEPOVER_TERRAINS_CFG = FiledTerrainGeneratorCfg(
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
        "low_parapet": PerlinParapetTerrainCfg(
            proportion=1.0,
            parapet_height=(0.06, 0.28),
            parapet_length=(0.10, 0.25),
            parapet_width=None,
            parapet_axis="x",
            curved_top_rate=0.0,
            border_width=1.0,
            wall_prob=[0.0, 0.0, 0.0, 0.0],
            perlin_cfg=PerlinPlaneTerrainCfg(
                noise_scale=[0.0, 0.02],
                noise_frequency=20,
                fractal_octaves=2,
                fractal_lacunarity=2.0,
                fractal_gain=0.25,
                centering=True,
            ),
        ),
    },
)

STEPOVER_MOTION_REFERENCE_CFG = MotionReferenceManagerCfg(
    name="motion_reference",
    entity_name="robot",
    robot_model_path=G1_MJCF_PATH,
    link_of_interests=[
        "pelvis",
        "torso_link",
        "left_shoulder_roll_link",
        "right_shoulder_roll_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
        "left_hip_roll_link",
        "right_hip_roll_link",
        "left_knee_link",
        "right_knee_link",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    ],
    symmetric_augmentation_link_mapping=[0, 1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12],
    symmetric_augmentation_joint_mapping=list(G1_29Dof_TorsoBase_symmetric_augmentation_joint_mapping),
    symmetric_augmentation_joint_reverse_buf=list(G1_29Dof_TorsoBase_symmetric_augmentation_joint_reverse_buf),
    frame_interval_s=0.02,
    update_period=0.02,
    num_frames=10,
    motion_buffers={
        "step_over": BikaiStepMotionCfg(
            path=STEPOVER_MOTION_DIR,
            filtered_motion_selection_filepath=STEPOVER_MOTION_SELECTION_FILE,
            motion_start_from_middle_range=(0.0, 0.0),
            motion_start_height_offset=0.0,
            ensure_link_below_zero_ground=False,
            buffer_device="output_device",
            velocity_estimation_method=None,
        ),
    },
    mp_split_method="Even",
)


def _set_task_id(cfg: ManagerBasedRlEnvCfg, index: int) -> None:
    for group_name in ("policy", "critic"):
        group_cfg = cfg.observations[group_name]
        group_cfg.terms["task_id"].params["index"] = index
        group_cfg.terms["task_id"].params["size"] = TASK_ID_SIZE


def _configure_step_over_commands(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    base_velocity_cmd: UniformVelocityCommandCfg = cfg.commands["base_velocity"]
    base_velocity_cmd.resampling_time_range = (4.0, 8.0) if not play else (2.0, 2.0)
    base_velocity_cmd.rel_standing_envs = 0.0
    base_velocity_cmd.rel_heading_envs = 0.0
    base_velocity_cmd.rel_forward_envs = 0.5
    base_velocity_cmd.init_velocity_prob = 0.10
    base_velocity_cmd.heading_command = False
    base_velocity_cmd.heading_control_stiffness = 0.0
    base_velocity_cmd.ranges = UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(0.35, 0.85),
        lin_vel_y=(-0.1, 0.1) if play else (0.0, 0.0),
        ang_vel_z=(-0.25, 0.25),
        heading=None,
    )


def _configure_step_over_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["track_lin_vel_xy_exp"].weight = 2.0
    cfg.rewards["track_lin_vel_xy_exp"].params["std"] = 0.45
    cfg.rewards["track_ang_vel_z_exp"].weight = 0.8
    cfg.rewards["feet_air_time"].weight = 1.0
    cfg.rewards["feet_slide"].weight = -0.15
    cfg.rewards["stand_still"].weight = -0.2
    cfg.rewards["joint_deviation_arms"].weight = -0.3
    cfg.rewards["leg_volume_points_penetration"] = RewTerm(
        func=parkour_mdp.volume_points_penetration,
        weight=-1.0,
        params={
            "sensor_name": "leg_volume_points",
            "tolerance": 0.005,
        },
    )


def _attach_step_over_motion_reference(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    motion_reference_sensor_cfg = copy.deepcopy(STEPOVER_MOTION_REFERENCE_CFG)
    if play:
        robot_reference_cfg = copy.deepcopy(cfg.scene.entities["robot"])
        robot_reference_cfg.collisions = (
            CollisionCfg(
                geom_names_expr=(".*",),
                contype=0,
                conaffinity=0,
            ),
        )
        cfg.scene.entities["robot_reference"] = robot_reference_cfg
        motion_reference_sensor_cfg.debug_vis = True
        motion_reference_sensor_cfg.reference_entity_name = "robot_reference"
        motion_reference_sensor_cfg.visualizing_robot_from = "reference_frame"
        motion_reference_sensor_cfg.visualizing_robot_offset = (0.0, 1.5, 0.0)
        motion_reference_sensor_cfg.visualizing_marker_types = []
        cfg.viewer.origin_type = cfg.viewer.OriginType.ASSET_ROOT
        cfg.viewer.entity_name = "robot_reference"
        cfg.viewer.body_name = None

    existing_sensors = tuple(
        sensor_cfg for sensor_cfg in cfg.scene.sensors if sensor_cfg.name != motion_reference_sensor_cfg.name
    )
    cfg.scene.sensors = existing_sensors + (motion_reference_sensor_cfg,)


def _configure_step_over_amp_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    amp_joint_cfg = SceneEntityCfg(
        name="robot",
        joint_names=("waist_.*", ".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"),
    )
    amp_reference_joint_cfg = SceneEntityCfg(
        name="motion_reference",
        joint_names=("waist_.*", ".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"),
    )
    amp_policy_terms = {
        "projected_gravity": ObsTerm(
            func=mdp.projected_gravity,
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_pos_rel": ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": amp_joint_cfg},
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_vel": ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": amp_joint_cfg},
            scale=0.05,
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_lin_vel": ObsTerm(
            func=mdp.base_lin_vel,
            params={"asset_cfg": SceneEntityCfg(name="robot")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_ang_vel": ObsTerm(
            func=mdp.base_ang_vel,
            params={"asset_cfg": SceneEntityCfg(name="robot")},
            history_length=10,
            flatten_history_dim=True,
        ),
    }
    amp_reference_terms = {
        "projected_gravity": ObsTerm(
            func=parkour_amp_reference_projected_gravity,
            params={"asset_cfg": SceneEntityCfg(name="motion_reference")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_pos_rel": ObsTerm(
            func=parkour_amp_reference_joint_pos_rel,
            params={"asset_cfg": amp_reference_joint_cfg},
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_vel": ObsTerm(
            func=parkour_amp_reference_joint_vel_rel,
            params={"asset_cfg": amp_reference_joint_cfg},
            scale=0.05,
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_lin_vel": ObsTerm(
            func=parkour_amp_reference_base_lin_vel,
            params={"asset_cfg": SceneEntityCfg(name="motion_reference")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_ang_vel": ObsTerm(
            func=parkour_amp_reference_base_ang_vel,
            params={"asset_cfg": SceneEntityCfg(name="motion_reference")},
            history_length=10,
            flatten_history_dim=True,
        ),
    }
    cfg.observations["amp_policy"] = ObsGroup(
        terms=amp_policy_terms,
        concatenate_terms=False,
        enable_corruption=False,
    )
    cfg.observations["amp_reference"] = ObsGroup(
        terms=amp_reference_terms,
        concatenate_terms=False,
        enable_corruption=False,
    )


def _configure_step_over_terminations(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.terminations["dataset_exhausted"] = DoneTerm(
        func=instinct_mdp.dataset_exhausted,
        time_out=True,
        params={
            "reference_cfg": SceneEntityCfg(name="motion_reference"),
            "print_reason": False,
            "reset_without_notice": True,
        },
    )


def instinct_g1_parkour_step_over_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build step-over task while preserving the perceptive locomotion actor interface."""
    cfg = instinct_g1_locomotion_perceptive_env_cfg(play=play)

    cfg.scene.terrain.terrain_generator = copy.deepcopy(STEPOVER_TERRAINS_CFG)
    cfg.scene.terrain.max_init_terrain_level = 1 if play else 0
    if play:
        cfg.sim.nconmax = None
        cfg.sim.njmax = None

    _attach_step_over_motion_reference(cfg, play=play)
    _set_task_id(cfg, index=1)
    _configure_step_over_commands(cfg, play=play)
    _configure_step_over_amp_observations(cfg)
    _configure_step_over_rewards(cfg)
    _configure_step_over_terminations(cfg)

    cfg.run_name = "G1ParkourStepOver_obs860_critic922_depth8x18x32"
    return cfg


def g1_parkour_step_over_instinct_rl_cfg():
    cfg = g1_locomotion_perceptive_instinct_rl_cfg()
    cfg.experiment_name = "g1_parkour_step_over"
    cfg.run_name = "step_over_from_loco"
    cfg.max_iterations = 20_000
    cfg.save_interval = 500
    cfg.algorithm.learning_rate = 5.0e-4
    cfg.algorithm.entropy_coef = 0.003
    cfg.algorithm.desired_kl = 0.008
    cfg.algorithm.class_name = "WasabiPPO"
    cfg.algorithm.actor_state_key = "amp_policy"
    cfg.algorithm.reference_state_key = "amp_reference"
    cfg.algorithm.discriminator_class_name = "Discriminator"
    cfg.algorithm.discriminator_kwargs = {
        "hidden_sizes": [1024, 512],
        "nonlinearity": "ReLU",
    }
    cfg.algorithm.discriminator_reward_coef = 0.25
    cfg.algorithm.discriminator_reward_type = "quad"
    cfg.algorithm.discriminator_loss_func = "MSELoss"
    cfg.algorithm.discriminator_gradient_penalty_coef = 5.0
    cfg.algorithm.discriminator_optimizer_class_name = "AdamW"
    cfg.algorithm.discriminator_weight_decay_coef = 3.0e-4
    cfg.algorithm.discriminator_logit_weight_decay_coef = 0.04
    cfg.algorithm.discriminator_optimizer_kwargs = {
        "lr": 1.0e-4,
        "betas": [0.9, 0.999],
    }
    return cfg
