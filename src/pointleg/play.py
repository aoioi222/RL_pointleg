"""PointLeg playback options and task-specific final terrain selection."""
""" play命令顶层入口 """
from dataclasses import dataclass
from typing import Annotated

import tyro

import mjlab
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.scripts import play
from mjlab.tasks.registry import load_env_cfg

from .config.stepping_stones import configure_competition_six
from .terrains.mixed_obstacles import FENCE_NAMES


@dataclass(frozen=True)
class PointLegPlayConfig(play.PlayConfig):
    hardness_final: Annotated[bool, tyro.conf.arg(aliases=("--hardness_final",))] = False
    """每次重置都使用当前任务的最高难度。"""


def configure_final_difficulty(task_id: str, cfg: ManagerBasedRlEnvCfg) -> None:
    """Pin a private play configuration to the final obstacle on every reset."""
    if task_id == "PointLeg-SteppingStones-v0":
        configure_competition_six(cfg)
        cfg.events["reset_stepping_stones"].params["randomize_levels"] = False
        return

    # 高程任务用完整地形表按等级查找出生点及障碍几何。
    for name in ("select_elevation_terrain",):
        if name in cfg.events:
            cfg.events[name].params.update(randomize_levels=False, hardness_final=True)
            return

    if task_id in ("PointLeg-Flat-v0", "PointLeg-HighStep-v0"):
        return

    terrain = cfg.scene.terrain
    generator = terrain.terrain_generator
    if task_id == "PointLeg-RoughMixed-v0":
        generator.sub_terrains = {name: generator.sub_terrains[name] for name in FENCE_NAMES}
    elif task_id == "PointLeg-Crawl-v0":
        generator.sub_terrains = {"rc_low_bar": generator.sub_terrains["rc_low_bar"]}

    # 全图使用同一难度，跨入相邻地块后仍保持最高档。
    maximum = generator.difficulty_range[1]
    generator.difficulty_range = (maximum, maximum)
    generator.num_rows = 1
    generator.num_cols = len(generator.sub_terrains)
    terrain.max_init_terrain_level = 0
    cfg.events.pop("randomize_terrain", None)


def run_pointleg_play(task_id: str, arguments: list[str]) -> None:
    args = tyro.cli(
        PointLegPlayConfig, args=arguments, prog=f"pointleg play {task_id}", config=mjlab.TYRO_FLAGS,
    )
    env_cfg = load_env_cfg(task_id, play=True)
    if args.hardness_final:
        configure_final_difficulty(task_id, env_cfg)
    play.run_play(task_id, args, env_cfg=env_cfg)
