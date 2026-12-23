"""Persist terrain progress for rough, tire and crawl training."""

import warnings

from mjlab.rl import MjlabOnPolicyRunner


class TerrainOnPolicyRunner(MjlabOnPolicyRunner):
    def save(self, path, infos=None):
        raw = self.env.unwrapped
        extra = dict(infos or {})
        if hasattr(raw, "_terrain_level_caps"):
            extra["terrain_curriculum"] = raw._terrain_level_caps.state_dict()
        elif "terrain_levels" in raw.cfg.curriculum:
            terrain = raw.scene.terrain
            names = tuple(terrain.cfg.terrain_generator.sub_terrains)
            if hasattr(raw, "_rough_curriculum"):
                # 普通崎岖课程共享上限，切换到分地形统计时重新累计各自的窗口。
                levels = [raw._rough_curriculum._level_cap] * len(names)
            else:
                # 普通匍匐课程按环境升降，保存各类地形当前最高档。
                levels = []
                for i in range(len(names)):
                    rows = terrain.terrain_levels[terrain.terrain_types == i]
                    levels.append(int(rows.max()) if rows.numel() else 0)
            extra["terrain_curriculum"] = {
                "names": names, "level_caps": levels, "windows": [[] for _ in names],
            }
        super().save(path, infos=extra)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        raw = self.env.unwrapped
        if (load_cfg is None or load_cfg.get("iteration", False)) and hasattr(raw, "_terrain_level_caps"):
            saved = (infos or {}).get("terrain_curriculum")
            if saved is None:
                warnings.warn("检查点未保存地形上限，使用当前任务的初始解锁等级。", stacklevel=2)
            else:
                raw._terrain_level_caps.load_state_dict(saved)
                # 训练包装器在加载检查点前已重置过一次，重新定位首回合。
                self.env.reset()
        return infos
