"""Check curriculum selection with tensor fixtures and the training launcher mocked out."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from mjlab.managers.curriculum_manager import CurriculumManager
from mjlab.tasks.registry import load_env_cfg, load_runner_cls
from mjlab.terrains import TerrainEntity
from pointleg import TASK_SPECS
from pointleg.run import main
from pointleg.tests.test_elevation import Robot, Scene
from pointleg.tests.test_rough_training import terrain_curriculum_env
from pointleg.tests.test_stepping_stones import fake_env as stone_env


def training(task, *options):
    argv = ["pointleg", "train", task, *options, "--env.scene.num-envs", "8"]
    with patch("sys.argv", argv), patch("mjlab.scripts.train.launch_training") as launch:
        main()
    launch.assert_called_once()
    return launch.call_args.args[1]


def unlocked(task):
    return training(f"PointLeg-{task}-v0", "--hardness_final", "True").env


def checkpoint_runner(task, env):
    env.unwrapped = env
    env.common_step_counter = 0
    env.reset = Mock()
    cls = load_runner_cls(f"PointLeg-{task}-v0")
    runner = object.__new__(cls)
    runner.env, runner.cfg = env, {"upload_model": False}
    runner.alg = SimpleNamespace(save=lambda: {}, load=lambda *args: True)
    runner.current_learning_iteration = 17
    return runner


def terrain_env(task, kinds):
    cfg = unlocked(task)
    env = terrain_curriculum_env([3.] * len(kinds))
    env.cfg = cfg
    terrain = env.scene.terrain
    terrain.cfg = cfg.scene.terrain
    terrain.terrain_types[:] = torch.tensor(kinds)
    terrain.get_terrain_origins = lambda levels, types: torch.stack(
        (torch.zeros_like(levels), torch.zeros_like(levels), levels), dim=1,
    ).float()
    term = cfg.curriculum["terrain_levels"]
    term.params["window_size"] = 2
    env.episode_length_buf.zero_()
    course = term.func(term, env)
    course(env, None)
    return env, course


class HighestUnlockedTests(unittest.TestCase):
    def test_cli_preserves_registered_training_defaults_and_all_terrain_types(self):
        for task, spec in TASK_SPECS.items():
            if not spec.enabled:
                continue
            with self.subTest(task=task):
                base = load_env_cfg(task)
                args = training(task, "--hardness_final", "True", "--agent.resume", "True")
                self.assertTrue(args.hardness_final and args.agent.resume)
                self.assertEqual(args.env.scene.num_envs, 8)
                self.assertEqual(args.env.scene.terrain.terrain_generator, base.scene.terrain.terrain_generator)
                self.assertEqual(args.env.events, base.events)
                for term in args.env.curriculum.values():
                    self.assertTrue(term.params["highest_unlocked"])
                for options in ((), ("--hardness_final", "False")):
                    regular = training(task, *options)
                    self.assertFalse(regular.hardness_final)
                    self.assertEqual(regular.env.curriculum, base.curriculum)

    def test_debug_keeps_all_levels_and_native_overrides(self):
        args = training("PointLeg-SteppingStones-v0", "--debug", "--hardness_final", "True",
                        "--agent.max-iterations", "3")
        self.assertEqual((args.env.scene.num_envs, args.agent.max_iterations), (8, 3))
        self.assertEqual(args.agent.num_steps_per_env, 8)
        self.assertEqual(args.env.scene.terrain.terrain_generator.num_rows, 3)

    def test_rough_uses_initial_cap_and_ignores_stale_lower_episodes(self):
        env, course = terrain_env("Rough", [0, 0, 0, 1, 1])
        terrain = env.scene.terrain
        self.assertEqual(terrain.terrain_levels.tolist(), [2] * 5)
        env.episode_length_buf.fill_(1000)
        env.reset_terminated[3:] = True
        env.reset_time_outs[3:] = False
        result = course(env, torch.tensor([0, 1, 3, 4]))
        self.assertEqual(terrain.terrain_levels.tolist(), [3, 3, 2, 2, 2])
        self.assertEqual(result["random_rough_cap"].item(), 3)
        self.assertEqual(result["low_random_bumps_cap"].item(), 2)
        course(env, torch.tensor([2]))
        self.assertEqual(len(env._terrain_level_caps.windows[0]), 0)
        self.assertEqual(terrain.terrain_levels.tolist(), [3, 3, 3, 2, 2])
        torch.testing.assert_close(terrain.env_origins[:, 2], terrain.terrain_levels.float())

    def test_manager_reports_reset_levels_and_restored_stone_count(self):
        env, _ = terrain_env("RoughMixed", [0, 1, 2, 3])
        manager = CurriculumManager(env.cfg.curriculum, env)
        env._terrain_level_caps.level_caps[:] = torch.tensor([2, 3, 4, 5])
        manager.compute()
        tags = manager.reset()
        self.assertEqual(tags["Curriculum/terrain_levels/random_rough_cap"], 2)
        self.assertEqual(tags["Curriculum/terrain_levels/fenced_random_rough_cap"], 4)
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [2, 3, 4, 5])

        cfg = unlocked("SteppingStones")
        env = stone_env(2, cfg=cfg)
        manager = CurriculumManager(cfg.curriculum, env)
        env._stepping_stone_curriculum.level_cap = 1
        env.episode_length_buf.zero_()
        manager.compute()
        tags = manager.reset()
        self.assertEqual(tags["Curriculum/stepping_stone_levels/level_cap"], 1)
        self.assertEqual(tags["Curriculum/stepping_stone_levels/level_mean"], 1)
        reset = cfg.events["reset_stepping_stones"]
        reset.func(env, None, **reset.params)
        self.assertEqual(env._stepping_stones["active_count"].tolist(), [4, 4])

    def test_fences_and_tires_require_completion_at_their_own_caps(self):
        for task, kinds, expected in (
            ("RoughMixed", [0, 0, 1, 1, 2, 2, 3, 3], [1, 1, 1, 1, 0, 0, 1, 1]),
            ("TireArray", [0, 0], [1, 1]),
        ):
            with self.subTest(task=task):
                env, course = terrain_env(task, kinds)
                env.episode_length_buf.fill_(1000)
                env._mixed_obstacles = {"complete": torch.tensor(kinds) != 2}
                course(env, None)
                self.assertEqual(env.scene.terrain.terrain_levels.tolist(), expected)
                env._mixed_obstacles["complete"].zero_()
                env.scene["robot"].data.root_link_pos_w.zero_()
                course(env, None)
                self.assertEqual(env.scene.terrain.terrain_levels.tolist(), expected)
                self.assertEqual(env.scene.terrain.terrain_types.tolist(), kinds)

    def test_crawl_promotes_only_the_type_that_crossed_half_a_tile(self):
        env, course = terrain_env("Crawl", [0, 1, 1, 2, 3])
        env.episode_length_buf.fill_(100)
        x = env.scene["robot"].data.root_link_pos_w[:, 0]
        x[:] = torch.tensor([0., 4.1, 1., 4., 2.])
        course(env, None)
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [0, 1, 1, 0, 0])
        x.zero_()
        course(env, None)
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [0, 1, 1, 0, 0])
        env._terrain_level_caps.level_caps[1] = 9
        course(env, None)
        x.fill_(5.)
        course(env, slice(1, 3))
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [0, 9, 9, 0, 0])

    def test_elevation_selects_each_unlocked_direction_and_axis(self):
        for task, kinds, caps, expected in (
            ("Elevation", [0, 1, 2, 3, 5], [0, 0, 1, 3, 0, 0], [None, None, 1, 3, 0]),
            ("Stairs", [0, 1], [1, 2, 0, 0, 0, 0], [1, 2]),
            ("Slope", [2, 3], [0, 0, 2, 4, 0, 0], [2, 4]),
        ):
            with self.subTest(task=task):
                cfg = unlocked(task)
                cfg.scene.terrain.num_envs = len(kinds)
                scene = Scene(robot=Robot(len(kinds)))
                scene.terrain = terrain = TerrainEntity(cfg.scene.terrain, device="cpu")
                env = SimpleNamespace(cfg=cfg, num_envs=len(kinds), scene=scene, device="cpu",
                                      episode_length_buf=torch.ones(len(kinds), dtype=torch.long))
                name = "elevation"
                term = cfg.curriculum[name + "_levels"]
                term.params["window_size"] = 1
                course = term.func(term, env)
                course.level_caps[:] = torch.tensor(caps)
                select = cfg.events["select_" + name + "_terrain"]
                select.func(env, None, **select.params)
                state = getattr(env, "_" + name)
                state["initialized"][:] = True
                state["failed"][:] = True
                course(env, None)
                select.func(env, None, **select.params)
                self.assertEqual(terrain.terrain_types.tolist(), kinds)
                for i, level in enumerate(expected):
                    if level is not None:
                        self.assertEqual(terrain.terrain_levels[i].item(), level)
                if task == "Elevation":
                    continue
                state["failed"][0] = False
                state["complete"][0] = True
                ids = torch.tensor([0])
                course(env, ids)
                select.func(env, ids, **select.params)
                self.assertEqual(terrain.terrain_levels.tolist(),
                                 [expected[0] + 1, expected[1]])

    def test_regular_checkpoint_can_switch_to_highest_unlocked(self):
        for task, expected in (("Rough", [5, 5]), ("Crawl", [4, 7, 0, 0])):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                original = terrain_curriculum_env([0.] * 3)
                original.cfg = load_env_cfg(f"PointLeg-{task}-v0")
                terrain = original.scene.terrain
                terrain.cfg = original.cfg.scene.terrain
                terrain.terrain_types[:] = torch.tensor([0, 1, 0])
                terrain.terrain_levels[:] = torch.tensor([4, 7, 1])
                if task == "Rough":
                    term = original.cfg.curriculum["terrain_levels"]
                    term.params["initial_level_cap"] = 5
                    term.func(term, original)
                path = Path(directory) / "ordinary.pt"
                checkpoint_runner(task, original).save(path)
                env, course = terrain_env(task, [0, 1])
                target = checkpoint_runner(task, env)
                env.reset.side_effect = lambda: course(env, None)
                target.load(path)
                self.assertEqual(env._terrain_level_caps.level_caps.tolist(), expected)
                self.assertEqual(env.scene.terrain.terrain_levels.tolist(), expected[:2])

    def test_legacy_checkpoint_without_progress_keeps_initial_levels(self):
        for task in ("Rough", "SteppingStones"):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                if task == "Rough":
                    env, _ = terrain_env(task, [0, 1])
                else:
                    env = stone_env(2, cfg=unlocked(task))
                    CurriculumManager(env.cfg.curriculum, env)
                runner = checkpoint_runner(task, env)
                path = Path(directory) / "legacy.pt"
                torch.save({"iter": 99, "infos": {}}, path)
                with self.assertWarnsRegex(UserWarning, "初始解锁等级"):
                    runner.load(path)
                self.assertEqual(runner.current_learning_iteration, 99)
                if task == "Rough":
                    self.assertEqual(env._terrain_level_caps.level_caps.tolist(), [2, 2])
                else:
                    self.assertEqual(env._stepping_stone_curriculum.level_cap, 0)

    def test_checkpoint_restores_caps_before_first_training_episode(self):
        for task in ("SteppingStones", "Rough", "Crawl", "Slope"):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                if task in ("Rough", "Crawl"):
                    env, _ = terrain_env(task, [0, 1])
                    course = env._terrain_level_caps
                else:
                    cfg = unlocked(task)
                    env = stone_env(2, cfg=cfg)
                    term = next(iter(cfg.curriculum.values()))
                    course = term.func(term, env)
                    if task == "Slope":
                        env._elevation_settings = cfg.events["reset_elevation"].params["settings"]
                if task == "SteppingStones":
                    course.level_cap = 1
                    course.window.append(True)
                elif task == "Slope":
                    course.level_caps[2:4] = torch.tensor([1, 3])
                    course.windows[2].append(False)
                else:
                    course.level_caps.fill_(1)
                    if task == "Rough":
                        course.windows[0].append(True)
                expected = course.state_dict()
                runner = checkpoint_runner(task, env)
                env.reset.side_effect = lambda: self.assertEqual(course.state_dict(), expected)
                path = Path(directory) / "sample.pt"
                runner.save(path)
                if task == "SteppingStones":
                    course.level_cap = 0
                    course.window.clear()
                else:
                    course.level_caps.zero_()
                    if task in ("Rough", "Slope"):
                        for window in course.windows:
                            window.clear()
                runner.load(path, load_cfg={"actor": True})
                env.reset.assert_not_called()
                runner.load(path)
                env.reset.assert_called_once_with()
                self.assertEqual(course.state_dict(), expected)
