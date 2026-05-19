from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

from mjlab.viewer.viewer_config import ViewerConfig

import instinct_mj.tasks.shadowing.perceptive.perceptive_env_cfg as perceptual_cfg
from instinct_mj.motion_reference.motion_files.gmr_terrain_motion_cfg import GmrTerrainMotionCfg
from instinct_mj.tasks.shadowing.perceptive.config.g1 import perceptive_shadowing_cfg
from instinct_mj.tasks.shadowing.perceptive.config.g1.perceptive_shadowing_cfg import (
    G1PerceptiveShadowingEnvCfg,
    G1PerceptiveShadowingEnvCfg_PLAY,
    G1_CFG,
)
from instinct_mj.tasks.shadowing.perceptive.config.g1.rl_cfgs import (
    g1_perceptive_shadowing_instinct_rl_cfg,
)

__file_dir__ = os.path.dirname(os.path.realpath(__file__))

FOUR_TASKS_METADATA = os.path.join(__file_dir__, "four_tasks_shadowing_metadata.yaml")
SIDE_PASS_METADATA = os.path.join(__file_dir__, "side_pass_shadowing_metadata.yaml")
DUCK_UNDER_METADATA = os.path.join(__file_dir__, "duck_under_shadowing_metadata.yaml")
STEP_OVER_METADATA = os.path.join(__file_dir__, "step_over_shadowing_metadata.yaml")
GOAROUND_METADATA = os.path.join(__file_dir__, "goaround_shadowing_metadata.yaml")


def _hide_main_robot_scene_spec(spec) -> None:
    """Apply perceptive visual style, then hide the controlled robot.

    This is intended for ``--agent zero`` reference-alignment playback where the
    controlled robot is not informative and only the motion-reference robot
    should be visible in the STL scene.
    """
    perceptual_cfg._edit_perceptive_scene_spec(spec)
    for geom in spec.geoms:
        parent = geom.parent
        body_name = parent.name or ""
        is_robot_body = body_name == "robot" or body_name.startswith("robot/") or "/robot/" in body_name
        is_reference_body = (
            body_name == "robot_reference"
            or body_name.startswith("robot_reference/")
            or "/robot_reference/" in body_name
        )
        if is_robot_body and not is_reference_body:
            geom.group = 4
        elif is_reference_body and int(geom.group) == 1:
            # Keep reference visual geoms in a default visible group for Viser.
            geom.group = 0


@dataclass(kw_only=True)
class ParkourGmrTerrainMotionCfg(GmrTerrainMotionCfg):
    path: str = "/"
    metadata_yaml: str = FOUR_TASKS_METADATA
    max_origins_per_motion: int = 64
    ensure_link_below_zero_ground: bool = False
    motion_start_from_middle_range: list[float] = field(default_factory=lambda: [0.0, 0.0])
    motion_start_height_offset: float = 0.0
    motion_bin_length_s: float | None = 1.0
    buffer_device: str = "output_device"
    velocity_estimation_method: str | None = None
    env_starting_stub_sampling_strategy: str = "concat_motion_bins"
    align_heading_to_x: bool = True
    zero_start_xy: bool = True
    ground_reference: bool = True
    ground_height_offset: float = 0.04


def _parkour_motion_reference_cfg(metadata_yaml: str, *, play: bool) -> object:
    motion_reference_cfg = copy.deepcopy(
        perceptive_shadowing_cfg.motion_reference_cfg_play
        if play
        else perceptive_shadowing_cfg.motion_reference_cfg
    )
    motion_buffer_cfg = ParkourGmrTerrainMotionCfg(
        path="/",
        metadata_yaml=metadata_yaml,
    )
    if play:
        # Deterministic reference inspection: start from frame 0 instead of a
        # random motion bin, otherwise --agent zero may open halfway through
        # the clip and make motion/obstacle alignment hard to judge.
        motion_buffer_cfg.motion_bin_length_s = None
        motion_buffer_cfg.env_starting_stub_sampling_strategy = "independent"
    motion_reference_cfg.motion_buffers = {
        "GmrTerrainMotion": motion_buffer_cfg,
    }
    if play:
        # For alignment/debug play, draw the reference robot at the actual
        # reference pose in the STL scene instead of moving it aside.
        motion_reference_cfg.visualizing_robot_offset = (0.0, 0.0, 0.0)
        motion_reference_cfg.visualizing_robot_from = "reference_frame"
        motion_reference_cfg.visualizing_marker_types = []
    return motion_reference_cfg


def _parkour_scene_cfg(metadata_yaml: str, *, play: bool, four_tasks: bool) -> perceptual_cfg.PerceptiveShadowingSceneCfg:
    entities = {"robot": copy.deepcopy(G1_CFG)}
    if play:
        entities["robot_reference"] = copy.deepcopy(G1_CFG)

    scene = perceptual_cfg.PerceptiveShadowingSceneCfg(
        num_envs=1 if play else 3072,
        env_spacing=2.5 if play else 4.0,
        entities=entities,
        sensors=perceptual_cfg.make_perceptive_scene_sensors(
            motion_reference=_parkour_motion_reference_cfg(metadata_yaml, play=play),
        ),
    )
    if play:
        scene.spec_fn = _hide_main_robot_scene_spec

    terrain_generator = scene.terrain.terrain_generator
    terrain_generator.size = (16.0, 8.0)
    terrain_generator.num_rows = 4 if four_tasks else 1
    terrain_generator.num_cols = 4 if four_tasks else (1 if play else 8)
    terrain_generator.border_width = 0.0
    terrain_generator.border_height = 0.0

    terrain_cfg = terrain_generator.sub_terrains["motion_matched"]
    terrain_cfg.path = "/"
    terrain_cfg.metadata_yaml = metadata_yaml
    terrain_cfg.collision_coacd = True
    # Render the user's original STL directly.  CoACD hulls are kept only as
    # invisible collision geometry, so Viser/native show the actual STL instead
    # of the decomposed hull approximation.
    terrain_cfg.collision_coacd_visualize_collision_hulls = False
    terrain_cfg.collision_coacd_hide_source_visual_mesh = False
    terrain_cfg.collision_coacd_threshold = 0.04
    terrain_cfg.collision_coacd_decimate = False
    terrain_cfg.collision_coacd_max_ch_vertex = 256
    terrain_cfg.collision_coacd_resolution = 3000
    terrain_cfg.collision_coacd_log_level = "off"
    terrain_cfg.collision_coacd_use_disk_cache = True
    terrain_cfg.collision_coacd_prewarm_all = True
    terrain_cfg.collision_coacd_prewarm_workers = 0
    terrain_cfg.collision_coacd_geom_margin = 0.0
    terrain_cfg.collision_coacd_z_offset = 0.0
    terrain_cfg.collision_coacd_auto_align_top_surface = True

    return scene


def _apply_parkour_shadowing_overrides(
    cfg,
    metadata_yaml: str,
    run_name: str,
    *,
    play: bool,
    four_tasks: bool,
) -> None:
    motion_reference_cfg = next(
        sensor_cfg for sensor_cfg in cfg.scene.sensors if sensor_cfg.name == "motion_reference"
    )
    motion_name = list(motion_reference_cfg.motion_buffers.keys())[0]
    motion_buffer = motion_reference_cfg.motion_buffers[motion_name]
    motion_buffer.path = "/"
    motion_buffer.metadata_yaml = metadata_yaml

    if cfg.scene.terrain.terrain_type == "hacked_generator":
        terrain_generator = cfg.scene.terrain.terrain_generator
        terrain_generator.size = (16.0, 8.0)
        terrain_generator.num_rows = 4 if four_tasks else 1
        terrain_generator.num_cols = 4 if four_tasks else (1 if play else 8)
        terrain_generator.border_width = 0.0
        terrain_generator.border_height = 0.0
        terrain_cfg = cfg.scene.terrain.terrain_generator.sub_terrains["motion_matched"]
        terrain_cfg.path = "/"
        terrain_cfg.metadata_yaml = metadata_yaml

    if play:
        cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_BODY
        cfg.viewer.entity_name = "robot_reference"
        cfg.viewer.body_name = "torso_link"

    cfg.run_name = run_name


@dataclass(kw_only=True)
class G1ParkourFourTasksShadowingEnvCfg(G1PerceptiveShadowingEnvCfg):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(FOUR_TASKS_METADATA, play=False, four_tasks=True)
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            FOUR_TASKS_METADATA,
            "g1ParkourFourTasksGmrShadowing",
            play=False,
            four_tasks=True,
        )


@dataclass(kw_only=True)
class G1ParkourFourTasksShadowingEnvCfg_PLAY(G1PerceptiveShadowingEnvCfg_PLAY):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(FOUR_TASKS_METADATA, play=True, four_tasks=True)
    )

    viewer: ViewerConfig = field(
        default_factory=lambda: ViewerConfig(
            lookat=(0.0, 0.0, 0.0),
            distance=2.1213,
            elevation=45.0,
            azimuth=0.0,
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot_reference",
            body_name="torso_link",
        )
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            FOUR_TASKS_METADATA,
            "g1ParkourFourTasksGmrShadowing_PLAY",
            play=True,
            four_tasks=True,
        )


@dataclass(kw_only=True)
class G1ParkourSidePassShadowingEnvCfg(G1PerceptiveShadowingEnvCfg):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(SIDE_PASS_METADATA, play=False, four_tasks=False)
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            SIDE_PASS_METADATA,
            "g1ParkourSidePassGmrShadowing",
            play=False,
            four_tasks=False,
        )


@dataclass(kw_only=True)
class G1ParkourSidePassShadowingEnvCfg_PLAY(G1PerceptiveShadowingEnvCfg_PLAY):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(SIDE_PASS_METADATA, play=True, four_tasks=False)
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            SIDE_PASS_METADATA,
            "g1ParkourSidePassGmrShadowing_PLAY",
            play=True,
            four_tasks=False,
        )


@dataclass(kw_only=True)
class G1ParkourDuckUnderShadowingEnvCfg(G1PerceptiveShadowingEnvCfg):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(DUCK_UNDER_METADATA, play=False, four_tasks=False)
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            DUCK_UNDER_METADATA,
            "g1ParkourDuckUnderGmrShadowing",
            play=False,
            four_tasks=False,
        )


@dataclass(kw_only=True)
class G1ParkourDuckUnderShadowingEnvCfg_PLAY(G1PerceptiveShadowingEnvCfg_PLAY):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(DUCK_UNDER_METADATA, play=True, four_tasks=False)
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            DUCK_UNDER_METADATA,
            "g1ParkourDuckUnderGmrShadowing_PLAY",
            play=True,
            four_tasks=False,
        )


@dataclass(kw_only=True)
class G1ParkourStepOverShadowingEnvCfg(G1PerceptiveShadowingEnvCfg):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(STEP_OVER_METADATA, play=False, four_tasks=False)
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            STEP_OVER_METADATA,
            "g1ParkourStepOverGmrShadowing",
            play=False,
            four_tasks=False,
        )


@dataclass(kw_only=True)
class G1ParkourStepOverShadowingEnvCfg_PLAY(G1PerceptiveShadowingEnvCfg_PLAY):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(STEP_OVER_METADATA, play=True, four_tasks=False)
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            STEP_OVER_METADATA,
            "g1ParkourStepOverGmrShadowing_PLAY",
            play=True,
            four_tasks=False,
        )


@dataclass(kw_only=True)
class G1ParkourGoAroundShadowingEnvCfg(G1PerceptiveShadowingEnvCfg):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(GOAROUND_METADATA, play=False, four_tasks=False)
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            GOAROUND_METADATA,
            "g1ParkourGoAroundGmrShadowing",
            play=False,
            four_tasks=False,
        )


@dataclass(kw_only=True)
class G1ParkourGoAroundShadowingEnvCfg_PLAY(G1PerceptiveShadowingEnvCfg_PLAY):
    scene: perceptual_cfg.PerceptiveShadowingSceneCfg = field(
        default_factory=lambda: _parkour_scene_cfg(GOAROUND_METADATA, play=True, four_tasks=False)
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour_shadowing_overrides(
            self,
            GOAROUND_METADATA,
            "g1ParkourGoAroundGmrShadowing_PLAY",
            play=True,
            four_tasks=False,
        )


def g1_parkour_gmr_shadowing_instinct_rl_cfg():
    cfg = g1_perceptive_shadowing_instinct_rl_cfg()
    cfg.experiment_name = "g1_parkour_gmr_shadowing"
    cfg.max_iterations = 30_000
    cfg.save_interval = 500
    return cfg
