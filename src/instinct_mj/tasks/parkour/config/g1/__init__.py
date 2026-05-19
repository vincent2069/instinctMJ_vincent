"""Register Instinct Mj parkour G1 tasks."""

# Copyright (c) 2022-2025, The Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from instinct_mj.tasks.registry import register_instinct_task

from .agents.instinct_rl_amp_cfg import G1ParkourPPORunnerCfg
from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_final_cfg
from .perceptive_gmr_shadowing_cfg import (
    G1ParkourGoAroundShadowingEnvCfg,
    G1ParkourGoAroundShadowingEnvCfg_PLAY,
    G1ParkourDuckUnderShadowingEnvCfg,
    G1ParkourDuckUnderShadowingEnvCfg_PLAY,
    G1ParkourFourTasksShadowingEnvCfg,
    G1ParkourFourTasksShadowingEnvCfg_PLAY,
    G1ParkourSidePassShadowingEnvCfg,
    G1ParkourSidePassShadowingEnvCfg_PLAY,
    G1ParkourStepOverShadowingEnvCfg,
    G1ParkourStepOverShadowingEnvCfg_PLAY,
    g1_parkour_gmr_shadowing_instinct_rl_cfg,
)
from .step_over_env_cfg import g1_parkour_step_over_instinct_rl_cfg, instinct_g1_parkour_step_over_env_cfg

register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-v0",
    env_cfg_factory=lambda: instinct_g1_parkour_amp_final_cfg(play=False, shoe=True),
    play_env_cfg_factory=lambda: instinct_g1_parkour_amp_final_cfg(play=True, shoe=True),
    instinct_rl_cfg_factory=G1ParkourPPORunnerCfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Play-v0",
    env_cfg_factory=lambda: instinct_g1_parkour_amp_final_cfg(play=True, shoe=True),
    play_env_cfg_factory=lambda: instinct_g1_parkour_amp_final_cfg(play=True, shoe=True),
    instinct_rl_cfg_factory=G1ParkourPPORunnerCfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-StepOver-G1-v0",
    env_cfg_factory=lambda: instinct_g1_parkour_step_over_env_cfg(play=False),
    play_env_cfg_factory=lambda: instinct_g1_parkour_step_over_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_step_over_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-StepOver-G1-Play-v0",
    env_cfg_factory=lambda: instinct_g1_parkour_step_over_env_cfg(play=True),
    play_env_cfg_factory=lambda: instinct_g1_parkour_step_over_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_step_over_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-FourTasks-Shadowing-G1-v0",
    env_cfg_factory=G1ParkourFourTasksShadowingEnvCfg,
    play_env_cfg_factory=G1ParkourFourTasksShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-FourTasks-Shadowing-G1-Play-v0",
    env_cfg_factory=G1ParkourFourTasksShadowingEnvCfg_PLAY,
    play_env_cfg_factory=G1ParkourFourTasksShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-SidePass-Shadowing-G1-v0",
    env_cfg_factory=G1ParkourSidePassShadowingEnvCfg,
    play_env_cfg_factory=G1ParkourSidePassShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-SidePass-Shadowing-G1-Play-v0",
    env_cfg_factory=G1ParkourSidePassShadowingEnvCfg_PLAY,
    play_env_cfg_factory=G1ParkourSidePassShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-DuckUnder-Shadowing-G1-v0",
    env_cfg_factory=G1ParkourDuckUnderShadowingEnvCfg,
    play_env_cfg_factory=G1ParkourDuckUnderShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-DuckUnder-Shadowing-G1-Play-v0",
    env_cfg_factory=G1ParkourDuckUnderShadowingEnvCfg_PLAY,
    play_env_cfg_factory=G1ParkourDuckUnderShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-StepOver-Shadowing-G1-v0",
    env_cfg_factory=G1ParkourStepOverShadowingEnvCfg,
    play_env_cfg_factory=G1ParkourStepOverShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-StepOver-Shadowing-G1-Play-v0",
    env_cfg_factory=G1ParkourStepOverShadowingEnvCfg_PLAY,
    play_env_cfg_factory=G1ParkourStepOverShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-GoAround-Shadowing-G1-v0",
    env_cfg_factory=G1ParkourGoAroundShadowingEnvCfg,
    play_env_cfg_factory=G1ParkourGoAroundShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Parkour-GoAround-Shadowing-G1-Play-v0",
    env_cfg_factory=G1ParkourGoAroundShadowingEnvCfg_PLAY,
    play_env_cfg_factory=G1ParkourGoAroundShadowingEnvCfg_PLAY,
    instinct_rl_cfg_factory=g1_parkour_gmr_shadowing_instinct_rl_cfg,
)
