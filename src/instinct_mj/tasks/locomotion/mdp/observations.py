"""Common functions that can be used to define observations for locomotion."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from mjlab.entity import Entity
from mjlab.managers import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor


def joint_vel(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Joint velocity in the articulation frame."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids]


def contact_binary(
    env,
    sensor_name: str,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Binary contact state for each body tracked by a contact sensor."""
    sensor: ContactSensor = env.scene[sensor_name]
    force_norm = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    return (torch.max(force_norm, dim=2)[0] > threshold).float()


def contact_force_norm(
    env,
    sensor_name: str,
) -> torch.Tensor:
    """Maximum contact force norm over the sensor history window."""
    sensor: ContactSensor = env.scene[sensor_name]
    force_norm = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    return torch.max(force_norm, dim=2)[0]


def contact_air_time(
    env,
    sensor_name: str,
) -> torch.Tensor:
    """Current air time for each body tracked by a contact sensor."""
    sensor: ContactSensor = env.scene[sensor_name]
    return sensor.data.current_air_time


def raycast_distances(
    env,
    sensor_name: str,
    miss_value: float | None = None,
    normalize_by: float | None = None,
) -> torch.Tensor:
    """Ray distances with misses replaced by a configurable value."""
    sensor: RayCastSensor = env.scene[sensor_name]
    distances = sensor.data.distances.clone()
    if miss_value is None:
        miss_value = sensor.cfg.max_distance
    distances = torch.where(distances < 0.0, torch.full_like(distances, miss_value), distances)
    if normalize_by is not None:
        distances = distances / normalize_by
    return distances


def navigation_command(
    env,
    command_name: str,
    target_time_s: float = 2.0,
) -> torch.Tensor:
    """Fixed 16D navigation/task command shared by future perceptive tasks.

    Layout:
    ``[vx, vy, wz, target_x_b, target_y_b, lateral_error, heading_error_sin,
    heading_error_cos, phase_approach, phase_interact, phase_recover, side_sign,
    progress, obstacle_distance, obstacle_metric, reserved]``.

    Locomotion pretraining has no real target path or obstacle. It therefore
    fills these fields with bounded virtual values derived from the velocity
    command and episode progress. This keeps the actor interface and normalizer
    shape compatible with later step-over / avoidance / duck-under / side-pass
    fine-tuning tasks.
    """
    command = env.command_manager.get_command(command_name)
    navigation = torch.zeros((env.num_envs, 16), device=env.device)

    navigation[:, 0:3] = command[:, 0:3]
    navigation[:, 3] = torch.clamp(command[:, 0] * target_time_s, min=-2.0, max=2.0)
    navigation[:, 4] = torch.clamp(command[:, 1] * target_time_s, min=-1.0, max=1.0)
    navigation[:, 5] = torch.clamp(command[:, 1], min=-1.0, max=1.0)
    heading_error = torch.clamp(command[:, 2] * target_time_s, min=-math.pi, max=math.pi)
    navigation[:, 6] = torch.sin(heading_error)
    navigation[:, 7] = torch.cos(heading_error)

    progress = env.episode_length_buf.float() / max(float(env.max_episode_length), 1.0)
    progress = torch.clamp(progress, min=0.0, max=1.0)
    navigation[:, 8] = (progress < 0.5).float()
    navigation[:, 9] = ((progress >= 0.5) & (progress < 0.75)).float()
    navigation[:, 10] = (progress >= 0.75).float()
    navigation[:, 11] = torch.sign(command[:, 1])
    navigation[:, 12] = progress
    navigation[:, 13] = 1.0 - progress
    command_speed = torch.linalg.vector_norm(command[:, :2], dim=-1)
    navigation[:, 14] = torch.clamp(command_speed, max=1.0)
    navigation[:, 15] = (command_speed < 0.05).float()
    return navigation


def task_privileged_state_placeholder(
    env,
    size: int,
    command_name: str,
) -> torch.Tensor:
    """Fixed-width critic-only placeholder for future task privileged state."""
    privileged_state = torch.zeros((env.num_envs, size), device=env.device)
    navigation = navigation_command(env, command_name=command_name)
    navigation_size = min(size, navigation.shape[1])
    privileged_state[:, :navigation_size] = navigation[:, :navigation_size]
    progress = env.episode_length_buf.float() / max(float(env.max_episode_length), 1.0)
    progress = torch.clamp(progress, min=0.0, max=1.0)

    if size > 16:
        terrain = env.scene["terrain"]
        terrain_level_value = terrain.terrain_levels.float()
        privileged_state[:, 16] = terrain_level_value / 9.0
    if size > 17:
        privileged_state[:, 17] = torch.sin(2.0 * math.pi * progress)
    if size > 18:
        privileged_state[:, 18] = torch.cos(2.0 * math.pi * progress)
    return privileged_state


def volume_points_penetration_summary(
    env,
    sensor_name: str,
    tolerance: float = 0.0,
) -> torch.Tensor:
    """Compact 6D summary for ankle volume-point penetration.

    Returns ``[left_max, left_mean, left_ratio, right_max, right_mean, right_ratio]``.
    """
    sensor = env.scene.sensors[sensor_name]
    penetration = sensor.data.penetration_offset
    penetration_depth = torch.linalg.vector_norm(penetration, dim=-1)
    positive = penetration_depth > tolerance
    positive_depth = penetration_depth * positive.float()

    max_depth = torch.max(positive_depth, dim=-1)[0]
    count = positive.float().sum(dim=-1)
    mean_depth = positive_depth.sum(dim=-1) / torch.clamp(count, min=1.0)
    ratio = count / positive_depth.shape[-1]

    return torch.cat([max_depth, mean_depth, ratio], dim=1)


def task_id_onehot(
    env,
    index: int,
    size: int,
) -> torch.Tensor:
    """Constant one-hot task identifier."""
    indices = torch.full((env.num_envs,), index, device=env.device, dtype=torch.long)
    return F.one_hot(indices, num_classes=size).float()


def terrain_level(
    env,
    normalize_by: float | None = None,
) -> torch.Tensor:
    """Current terrain level as a single scalar per environment."""
    terrain = env.scene["terrain"]
    levels = terrain.terrain_levels.float()
    if normalize_by is not None and normalize_by > 0.0:
        levels = levels / normalize_by
    return levels.unsqueeze(-1)


def terrain_type_onehot(
    env,
    num_classes: int,
) -> torch.Tensor:
    """One-hot encode terrain type indices into a fixed-width vector."""
    terrain = env.scene["terrain"]
    terrain_types = terrain.terrain_types.long().clamp(min=0, max=num_classes - 1)
    return F.one_hot(terrain_types, num_classes=num_classes).float()
