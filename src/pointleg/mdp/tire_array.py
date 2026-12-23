"""Short-edge traversal, floor contacts and passive sidewall diagnostics."""

import torch

from ..terrains.mixed_obstacles import (
    RING_LANE_HALF_WIDTH, RING_NAMES, RING_ROWS, RING_SPACING,
)
from .obstacle_recovery import FOOT_CENTER_SITES
from ..robot_cfg import FOOT_BODY_NAMES


def reset_crossing(env, state, ids, rows):
    if "rows" not in state:
        state["rows"] = torch.zeros_like(rows)
        state["seen_rows"] = torch.zeros((env.num_envs, RING_ROWS), device=env.device, dtype=torch.bool)
        state["previous_rows"] = torch.zeros_like(rows)
        state["rows_supported"] = torch.zeros_like(rows)
        for key in ("outside", "inside", "exited", "full_success", "invalid_tire"):
            state[key] = torch.zeros_like(state["entered"])
        for key in ("row_bonus", "peak_compression"):
            state[key] = torch.zeros_like(state["speed"])
        state["center_ids"] = [env.scene["robot"].find_sites(site)[0][0] for site in FOOT_CENTER_SITES]
        for name in ("tire_floor_contact", "obstacle_foot_contact"):
            names = env.scene[name].primary_names
            state[name] = [next(i for i, n in enumerate(names) if n.endswith(body))
                           for body in FOOT_BODY_NAMES]
    state["rows"][ids] = rows[ids]
    for key in ("seen_rows", "previous_rows", "rows_supported", "outside", "inside",
                "exited", "full_success", "invalid_tire", "row_bonus", "peak_compression"):
        state[key][ids] = 0


def tire_contacts(env):
    """Latch simultaneous contacts within one physics sample, before auto-reset."""
    state = env._mixed_obstacles
    robot = env.scene["robot"].data
    feet = robot.site_pos_w[:, state["center_ids"]]
    origin = env.scene.env_origins
    start = state["entry_x"][:, None]
    end = state["end_x"][:, None]
    on_lane = (feet[..., 1] - origin[:, 1:2]).abs() <= RING_LANE_HALF_WIDTH
    in_rect = on_lane & (feet[..., 0] >= start) & (feet[..., 0] <= end)
    floor = env.scene["tire_floor_contact"].data
    indices = state["tire_floor_contact"]
    ground = floor.found[:, indices] > 0
    contact = floor.pos[:, indices]
    outside_y = (contact[..., 1] - origin[:, 1:2]).abs() > RING_LANE_HALF_WIDTH
    before = contact[..., 0] < start
    beyond = contact[..., 0] > end
    net = env.scene["obstacle_foot_contact"].data
    force = net.force[:, state["obstacle_foot_contact"]]
    vertical = force[..., 2].abs()
    bearing = (vertical >= 8.) & (vertical >= torch.linalg.vector_norm(force[..., :2], dim=-1))
    tire = in_rect & bearing & ~ground & (feet[..., 2] > origin[:, 2:3] + .035)
    row = ((feet[..., 0] - start) / RING_SPACING).floor().long().clamp(0, RING_ROWS - 1)
    first = (tire & (row == 0)).any(dim=1)
    state["entered"] |= first & (robot.root_link_pos_w[:, 0] <= start[:, 0] + RING_SPACING)
    state["inside"] |= state["entered"] & (feet[..., 0] >= start).all(dim=1)
    # Exempt the approach until the rear feet enter and the far apron during dismount.
    dismount = state["entered"] & (robot.root_link_pos_w[:, 0] >= end[:, 0] - .65)
    outside = ground & (outside_y | (before & state["inside"][:, None]) | (beyond & ~dismount[:, None]))
    count = outside.sum(dim=1)
    state["outside"] |= count >= 2
    state["exited"] |= dismount & (ground & beyond & ~outside_y & bearing).any(dim=1)
    row_ids = torch.arange(RING_ROWS, device=env.device)
    hits = (tire[..., None] & (row[..., None] == row_ids)).any(dim=1)
    state["seen_rows"] |= hits & (state["entered"] & ~state["outside"])[:, None]
    state["rows_supported"] = state["seen_rows"].sum(dim=1)
    return count.float()


def update_tires(env, state, fresh):
    tires = [env.scene[name].data for name in RING_NAMES]
    position = torch.stack([t.root_link_pos_w for t in tires], dim=1)
    quat = torch.stack([t.root_link_quat_w for t in tires], dim=1)
    compression = torch.stack([t.joint_pos for t in tires], dim=1)
    velocity = torch.stack([t.root_link_lin_vel_w for t in tires], dim=1)
    valid = torch.isfinite(torch.cat((position, quat, compression, velocity), dim=2)).all(dim=(1, 2))
    state["invalid_tire"] |= fresh & ~valid
    active = state["ring_active"] & valid[:, None]
    push = torch.linalg.vector_norm(position[..., :2] - state["ring_initial"][..., :2], dim=2)
    push = torch.where(active, push, 0.)
    up = 1. - 2. * quat[..., 1:3].square().sum(dim=2)
    tilt = torch.where(active, torch.rad2deg(torch.acos(up.clamp(-1., 1.))), 0.)
    compression = torch.where(active, compression.amax(dim=2), 0.)
    for key, values in (("peak_push", push), ("peak_tilt", tilt), ("peak_compression", compression)):
        state[key] = torch.where(fresh, torch.maximum(state[key], values.amax(dim=1)), state[key])
    cost = ((push - .01).clamp_min(0.) / .04).square().clamp_max(4.)
    cost += ((tilt - 5.).clamp_min(0.) / 15.).square().clamp_max(4.)
    state["push_cost"] = torch.where(fresh, cost.sum(dim=1), state["push_cost"])
    gentle = (state["peak_push"] <= .05) & (state["peak_tilt"] <= 15.)
    legal = ~state["outside"] & ~state["invalid_tire"]
    gained = state["rows_supported"] - state["previous_rows"]
    state["row_bonus"] = torch.where(fresh, gained.float() * legal * gentle, state["row_bonus"])
    state["previous_rows"] = state["rows_supported"].clone()
    return legal & state["exited"] & state["inside"] & gentle


def tire_outside(env):
    return env._mixed_obstacles["outside"]


def tire_row_bonus(env):
    return env._mixed_obstacles["row_bonus"] / env.step_dt
