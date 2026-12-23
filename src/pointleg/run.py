"""Launch installed point-foot tasks with the MJLab runtime.

Usage:
    python -m pointleg.run list
    python -m pointleg.run train PointLeg-Rough-v0 --hardness_final True
    python -m pointleg.run play PointLeg-Rough-v0 --checkpoint-file MODEL --hardness_final True
    python -m pointleg.run evaluate PointLeg-Rough-v0 --checkpoint-file MODEL

Set POINTLEG_XML before launch when the completed XML lives outside mjcf.
"""
from __future__ import annotations

import runpy
import sys


def run_debug_training(task_id: str, arguments: list[str]) -> None:
    """Apply debug defaults before parsing the native training overrides."""
    from pointleg.train import run_pointleg_training

    run_pointleg_training(task_id, arguments, debug=True)


def main() -> None:
    """Dispatch task listing, training, or playback to the installed MJLab scripts."""
    if len(sys.argv) < 2 or sys.argv[1] not in ("list", "train", "play", "evaluate", "transfer"):
        raise SystemExit("Usage: pointleg {list|train|play|evaluate|transfer} [task_id] [options]")
    command = sys.argv.pop(1)
    import pointleg
    task_specs = pointleg.TASK_SPECS

    if command == "list":
        from mjlab.tasks.registry import list_tasks

        for task_id in list_tasks():
            if task_id.startswith("PointLeg-"):
                print(task_id)
        for task_id, task_spec in task_specs.items():
            if not task_spec.enabled:
                print(f"{task_id} [占位，未启用] {task_spec.description}")
        return
    if len(sys.argv) > 1:
        task_spec = task_specs.get(sys.argv[1])
        if task_spec is not None and not task_spec.enabled:
            raise SystemExit(
                f"{sys.argv[1]} 是占位任务，尚不能训练或回放。"
                f"请实现 config/env_cfgs.py 中的 {task_spec.env_cfg_factory.__name__}，"
                "再将 __init__.py 中该任务的 enabled 改为 True。"
            )
    if command == "transfer":
        if len(sys.argv) < 2:
            raise SystemExit("Usage: pointleg transfer TASK_ID --checkpoint-file PATH")
        from pointleg.transfer import main as run_transfer

        run_transfer(sys.argv[1], sys.argv[2:])
        return
    if command == "evaluate":
        if len(sys.argv) < 2:
            raise SystemExit("Usage: pointleg evaluate TASK_ID --checkpoint-file PATH")
        from pointleg.terrains.elevation import ELEVATION_TASK_TERRAINS

        if sys.argv[1] in ELEVATION_TASK_TERRAINS:
            from pointleg.evaluate_elevation import main as run_evaluate
        else:
            from pointleg.evaluate import main as run_evaluate

        run_evaluate(sys.argv[1], sys.argv[2:])
        return
    for flag in ("--competition-six", "--competition-six-curriculum"):
        if flag in sys.argv[1:]:
            raise SystemExit(
                f"{flag} 已停用。请使用 --hardness_final True，训练跟随当前解锁上限，回放固定最终难度。"
            )
    if "--debug" in sys.argv[1:]:
        if command != "train" or len(sys.argv) < 2 or sys.argv[1] not in task_specs:
            raise SystemExit("--debug requires: pointleg train PointLeg-<task>-v0 --debug")
        arguments = [argument for argument in sys.argv[2:] if argument != "--debug"]
        run_debug_training(sys.argv[1], arguments)
        return
    if command == "train" and len(sys.argv) > 1 and sys.argv[1] in task_specs:
        from pointleg.train import run_pointleg_training

        run_pointleg_training(sys.argv[1], sys.argv[2:])
        return
    if command == "play" and len(sys.argv) > 1 and sys.argv[1] in task_specs:
        from pointleg.play import run_pointleg_play

        run_pointleg_play(sys.argv[1], sys.argv[2:])
        return
    runpy.run_module(f"mjlab.scripts.{command}", run_name="__main__")


if __name__ == "__main__":
    main()
