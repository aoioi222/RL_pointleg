"""Fenced rough patches and movable casings with compliant upper sidewalls."""

from dataclasses import dataclass
from functools import partial
import math

import mujoco
import numpy as np

from mjlab.entity import EntityCfg
from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane


RING_HEIGHT = 0.165
RING_OUTER_RADIUS = 0.275
RING_INNER_RADIUS = 0.165
RING_MASS = 6.2
RING_ROWS = 4
RING_COLUMNS = 2
RING_SPACING = 2 * RING_OUTER_RADIUS
RING_FIRST_X = 2.8
RING_CENTER_Y = 4.0
RING_LANE_HALF_WIDTH = RING_COLUMNS * RING_SPACING / 2
RING_SECTORS = 24
PAD_COUNT = 6
PAD_HEIGHT = .026
PAD_TRAVEL = .020
PAD_MASS = .40
CASING_MASS = RING_MASS - PAD_COUNT * PAD_MASS
PAD_STIFFNESS = 5000.
PAD_DAMPING = 75.
RING_NAMES = tuple(f"tire_{i:02d}" for i in range(RING_ROWS * RING_COLUMNS))
FENCE_NAMES = ("fenced_random_rough", "fenced_random_bumps")
RING_TERRAIN = "movable_ring_array"
START_X = 1.2
FENCE_X = 4.0
REVERSE_START_X = 6.8
FENCE_APPROACH_DISTANCE = 1.0
RING_APPROACH_DISTANCE = 0.9
OBSTACLE_SPEED_RANGE = (0.25, 0.35)


def ring_centers():
    return np.asarray([
        (
            RING_FIRST_X + row * RING_SPACING,
            RING_CENTER_Y + (column - (RING_COLUMNS - 1) / 2) * RING_SPACING,
            (RING_HEIGHT - PAD_HEIGHT) / 2,
        )
        for row in range(RING_ROWS) for column in range(RING_COLUMNS)
    ])


def parking_centers():
    return np.asarray([
        (
            -100.0 + row * 0.70,
            (column - (RING_COLUMNS - 1) / 2) * 0.70,
            (RING_HEIGHT - PAD_HEIGHT) / 2,
        )
        for row in range(RING_ROWS) for column in range(RING_COLUMNS)
    ])

#生成带难度缩放的粗糙地形 + 围栏
@dataclass(kw_only=True)
class FencedRoughTerrainCfg(SubTerrainCfg):
    background: SubTerrainCfg
    fence_height: float = 0.152
    fence_thickness: float = 0.050

    def function(self, difficulty, spec, rng):
        output = self.background.function(difficulty, spec, rng)
        if hasattr(self.background, "noise_range"):
            ground = self.background.noise_range[1] * difficulty
        else:
            low, high = self.background.grid_height_range
            ground = low + difficulty * (high - low)
        body = spec.body("terrain")
        for x, half_x, half_y in (
            (FENCE_X - FENCE_APPROACH_DISTANCE, 0.55, 0.65),
            (FENCE_X + FENCE_APPROACH_DISTANCE, 0.55, 0.65),
            (FENCE_X, 0.15, 4.0),
        ):
            geom = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(x, 4.0, ground - 0.10), size=(half_x, half_y, 0.10),
            )
            output.geometries.append(TerrainGeometry(geom=geom, color=(0.45, 0.60, 0.42, 1.0)))
        height = self.fence_height * difficulty
        wall = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(FENCE_X, 4.0, ground + height / 2),
            size=(self.fence_thickness / 2, self.size[1] / 2, height / 2),
        )
        output.geometries.append(TerrainGeometry(geom=wall, color=(0.85, 0.40, 0.12, 1.0)))
        output.origin = np.asarray([START_X, 4.0, ground])
        return output

#生成轮胎阵列
@dataclass(kw_only=True)
class RingArrayFloorCfg(SubTerrainCfg):
    def function(self, difficulty, spec, rng):
        del difficulty, rng
        boxes = make_plane(spec.body("terrain"), self.size, 0.0, center_zero=False)
        return TerrainOutput(
            origin=np.asarray([START_X, RING_CENTER_Y, 0.0]),
            geometries=[TerrainGeometry(geom=box, color=(0.45, 0.52, 0.45, 1.0)) for box in boxes],
        )


def ring_section_dimensions():
    half_angle = math.pi / RING_SECTORS
    half_tangent = RING_OUTER_RADIUS * math.sin(half_angle)
    outer_face = RING_OUTER_RADIUS * math.cos(half_angle)
    return (outer_face - RING_INNER_RADIUS) / 2, half_tangent, (outer_face + RING_INNER_RADIUS) / 2


def ring_inertia(height):
    """Principal inertia of the lower casing only, about its own center."""
    radial, tangent, center = ring_section_dimensions()
    xy = CASING_MASS * ((radial ** 2 + tangent ** 2) / 6 + (height - PAD_HEIGHT) ** 2 / 12 + center ** 2 / 2)
    z = CASING_MASS * ((radial ** 2 + tangent ** 2) / 3 + center ** 2)
    return xy, xy, z


def ring_spec(position=None, height=RING_HEIGHT):
    """Approximate local sidewall compression with passive axial springs."""
    if not math.isfinite(height) or not PAD_HEIGHT + PAD_TRAVEL < height <= RING_HEIGHT:
        raise ValueError("Tire height must leave room for the full compression stroke.")
    if position is None:
        position = (0., 0., (height - PAD_HEIGHT) / 2)
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="ring", pos=position, gravcomp=1.0)
    body.add_freejoint(name="free")
    radial, tangent, center = ring_section_dimensions()
    pads = []
    for index in range(PAD_COUNT):
        pad = body.add_body(name=f"pad_{index}", pos=(0., 0., height / 2), gravcomp=1.)
        pad.add_joint(
            name=f"compression_{index}", type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=(0., 0., -1.), limited=True, range=(0., PAD_TRAVEL),
            stiffness=PAD_STIFFNESS, damping=PAD_DAMPING, armature=.30,
        )
        pads.append(pad)
    for index, pad in enumerate(pads):
        # Adjacent box fans overlap along their radial seams.
        spec.add_exclude(bodyname1=pad.name, bodyname2=pads[index - 1].name)
    per_pad = RING_SECTORS // PAD_COUNT
    for sector in range(RING_SECTORS):
        angle = 2 * math.pi * sector / RING_SECTORS
        for part, owner, thickness, mass in (
            ("casing", body, height - PAD_HEIGHT, CASING_MASS / RING_SECTORS),
            ("surface", pads[sector // per_pad], PAD_HEIGHT, PAD_MASS / per_pad),
        ):
            owner.add_geom(
                name=f"{part}_{sector}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(radial, tangent, thickness / 2),
                pos=(center * math.cos(angle), center * math.sin(angle), 0.0),
                quat=(math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)),
                mass=mass, group=0, priority=2,
                friction=(0.8, 0.01, 0.001), condim=3,
                rgba=(0.18, 0.20, 0.22, 1.0),
            )
    return spec


def ring_entity_cfg(index):
    return EntityCfg(
        spec_fn=partial(ring_spec, position=tuple(parking_centers()[index])),
        init_state=EntityCfg.InitialStateCfg(pos=tuple(parking_centers()[index])),
    )

