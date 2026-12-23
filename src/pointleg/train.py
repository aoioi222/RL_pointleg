"""PointLeg training options on top of the native MJLab training config."""
""" train命令顶层入口 """
from dataclasses import dataclass
from typing import Annotated

import tyro

import mjlab
from mjlab.scripts import train
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from .config.debug import configure_debug_training
from .mdp.curriculums import CrawlHighestUnlocked


@dataclass(frozen=True)
class PointLegTrainConfig(train.TrainConfig):
    hardness_final: Annotated[bool, tyro.conf.arg(aliases=("--hardness_final",))] = False
    """每次重置使用各地形当前已解锁的最高等级，保留课程升级条件。"""


def run_pointleg_training(task_id: str, arguments: list[str], *, debug: bool = False) -> None:
    defaults = PointLegTrainConfig(env=load_env_cfg(task_id), agent=load_rl_cfg(task_id))
    program = f"pointleg train {task_id}"
    if debug:
        rows = defaults.env.scene.terrain.terrain_generator.num_rows
        configure_debug_training(defaults.env, defaults.agent)
        program += " --debug"
    args = tyro.cli(
        PointLegTrainConfig, args=arguments, default=defaults, prog=program, config=mjlab.TYRO_FLAGS,
    )
    if args.hardness_final and args.env.curriculum:
        if debug:
            # 缩短采样和更新时保留全部课程等级，保证检查点上限仍然有效。
            args.env.scene.terrain.terrain_generator.num_rows = rows
        if task_id == "PointLeg-Crawl-v0":
            args.env.curriculum["terrain_levels"].func = CrawlHighestUnlocked
        for name in ("terrain_levels", "stepping_stone_levels", "elevation_levels"):
            if name in args.env.curriculum:
                args.env.curriculum[name].params["highest_unlocked"] = True
    train.launch_training(task_id, args)
