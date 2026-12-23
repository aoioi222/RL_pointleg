"""Exercise PointLeg playback arguments and reset selection without a simulator."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from mjlab.terrains import TerrainEntity
from pointleg import TASK_SPECS
from pointleg.run import main
from pointleg.terrains.mixed_obstacles import FENCE_NAMES, RING_TERRAIN
from pointleg.tests.test_elevation import Robot, Scene
from pointleg.tests.test_mixed_obstacles import mixed_env


def playback(task, *options):
    argv = ["pointleg", "play", task, "--viewer", "viser", *options, "--num-envs", "8"]
    with patch("sys.argv", argv), patch("mjlab.scripts.play.run_play") as run:
        main()
    run.assert_called_once()
    return run.call_args.args[1], run.call_args.kwargs["env_cfg"]


def final_env(task):
    args, cfg = playback(task, "--hardness_final", "True")
    cfg.scene.terrain.num_envs = args.num_envs
    scene = Scene(robot=Robot(args.num_envs))
    scene.terrain = TerrainEntity(cfg.scene.terrain, device="cpu")
    return SimpleNamespace(cfg=cfg, scene=scene, device="cpu", num_envs=args.num_envs)


class FinalPlaybackTests(unittest.TestCase):
    def test_all_tasks_accept_the_flag_without_changing_default_play(self):
        for task, spec in TASK_SPECS.items():
            if not spec.enabled:
                continue
            with self.subTest(task=task):
                default_args, default = playback(task)
                self.assertFalse(default_args.hardness_final)
                args, final = playback(task, "--hardness_final", "True")
                self.assertTrue(args.hardness_final)
                self.assertEqual((args.viewer, args.num_envs), ("viser", 8))
                self.assertEqual(final.curriculum, {})
                self.assertEqual(list(final.actions), list(default.actions))
                for name, group in default.observations.items():
                    self.assertEqual(list(final.observations[name].terms), list(group.terms))
                args, regular = playback(task, "--hardness_final", "False")
                self.assertEqual(args, default_args)
                self.assertEqual(regular.scene.terrain.terrain_generator, default.scene.terrain.terrain_generator)
                self.assertEqual(regular.events, default.events)
                if task in ("PointLeg-Flat-v0", "PointLeg-HighStep-v0"):
                    self.assertEqual(final.scene.terrain.terrain_generator, default.scene.terrain.terrain_generator)
                    self.assertEqual(final.events, default.events)

    def test_final_terrain_has_no_easier_tiles_or_random_reset(self):
        for task, types in (
            ("Rough", ("random_rough", "low_random_bumps")),
            ("RoughMixed", FENCE_NAMES),
            ("Crawl", ("rc_low_bar",)),
            ("TireArray", (RING_TERRAIN,)),
        ):
            with self.subTest(task=task):
                env = final_env(f"PointLeg-{task}-v0")
                generator = env.cfg.scene.terrain.terrain_generator
                self.assertEqual(generator.difficulty_range, (1., 1.))
                self.assertEqual(tuple(generator.sub_terrains), types)
                self.assertEqual(tuple(env.scene.terrain.terrain_origins.shape), (1, len(types), 3))
                self.assertNotIn("randomize_terrain", env.cfg.events)
                if task == "Crawl":
                    self.assertEqual(generator.sub_terrains["rc_low_bar"].clearance_range[0], .24)

    def test_tire_array_keeps_all_four_rows_at_full_height(self):
        _, cfg = playback("PointLeg-TireArray-v0", "--hardness_final", "True")
        env = mixed_env()
        env.scene.terrain.cfg = cfg.scene.terrain
        env.scene.terrain.terrain_types.zero_()
        env.scene.terrain.terrain_levels.zero_()
        reset = cfg.events["reset_mixed_obstacles"]
        for ids in (None, torch.tensor([1, 3])):
            reset.func(env, ids, **reset.params)
            self.assertEqual(env._mixed_obstacles["rows"].tolist(), [4] * env.num_envs)
            torch.testing.assert_close(env._mixed_obstacles["ring_height"], torch.full((env.num_envs,), .165))

    def test_elevation_resets_use_only_full_stairs_and_slopes(self):
        for task, kinds in (("Elevation", [0, 1, 2, 3]), ("Stairs", [0, 1]), ("Slope", [2, 3])):
            with self.subTest(task=task):
                env = final_env(f"PointLeg-{task}-v0")
                terrain = env.scene.terrain
                select = env.cfg.events["select_elevation_terrain"]
                reset = env.cfg.events["reset_elevation"]
                for ids in (torch.arange(8), torch.tensor([1, 4, 6])):
                    terrain.terrain_levels[ids] = 0
                    terrain.terrain_types[ids] = 5
                    select.func(env, ids, **select.params)
                    reset.func(env, ids, **reset.params)
                    self.assertEqual(terrain.terrain_types.tolist(), kinds * (8 // len(kinds)))
                    self.assertEqual(env._elevation["geometry_level"].tolist(), [4] * 8)
                    for i, kind in enumerate(terrain.terrain_types.tolist()):
                        if kind < 2:
                            self.assertAlmostEqual(env._elevation["top_height"][i].item(), .72)
                        else:
                            self.assertAlmostEqual(env._elevation["angle"][i].item(), math.radians(20))

