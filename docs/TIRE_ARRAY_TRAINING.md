# 轮胎阵专项训练

`PointLeg-TireArray-v0` 只训练轮胎阵。独立日志在 `logs/rsl_rl/pointleg_tire_array/`，每 100 轮保存。沿用 Rough 的 Actor 45 维、Critic 325 维和动作 12 维。机器人没有新的主动关节或直接感知轮胎的输入。

## 赛道和判定

按用户提供的《2027年足式机器人挑战赛 V1.0 规则详细解读》第 5.7 节，165/70R13 外胎平放，两列四排，外径约 550 mm，孔径约 330 mm，高 165 mm。中心距 550 mm，矩形约 1.10 × 2.20 m，平地上无围栏。正对两胎短边沿正 X 进入，从对侧短边迈下。每次重置恢复轮胎位置、速度和压缩关节，出生点距首排前沿随机 0.60～1.20 m。训练指令每回合固定 0.25～0.35 m/s，无侧移、偏航或外部推力，限时 30 秒。

规则要求四足中至少两足踩到阵外地面时重新越障。程序在物理子步按足统计实际地面接触点，同一子步达到两足就锁存失败。两个不同时间的单足接触不会累加。暂以初始摆放矩形为边界，孔内地面不算阵外。

进出过渡采用如下暂定口径，须向裁判确认。

- 正常接近时允许后足留在入口前。首排有足承重后，四足均越过入口才进入阵内状态。此后退回入口外也计阵外。全程两侧的阵外地面均计入。
- 进入后机身距出口不超过 0.65 m 才允许前足落在正前方的出口外。须有足在对侧短边外承重。越界、从侧面绕行或只把机身探出去均不能完成。
- 训练增加稳定要求。四足越过末端 0.10 m、机身中心越过 0.60 m，横向偏差小于 0.45 m，至少两足支撑、机身未触地、倾角小于 15°，连续保持 0.5 秒。机身偏离中线超过 0.55 m、反向偏移超过 0.35 m、8 秒无足够进展或轮胎状态异常会终止。
- 延续避免推胎的训练要求。任一活动轮胎水平位移峰值超过 50 mm 或倾角峰值超过 15° 时，该回合不计成功。这两项是训练约束，规则文件没有给出这些阈值。

## 轮胎模型和标定

每胎沿用用户给出的 6.2 kg。下部为 3.8 kg 的自由环形胎体，允许滑动、旋转和翻转。上侧胎壁由六个独立 0.4 kg 扇区承载，沿胎体轴向被动压缩并回弹，行程 20 mm。上下各用 24 个碰撞盒近似环面，保留真实通孔。完整阵列多出 48 个被动滑动关节。该近似能表现局部踩陷与整胎移动，不能表现橡胶连续弯曲、横向鼓包、扇区间弹性耦合和真实滞回。

| 参数 | 标称 | 训练与 robust |
|---|---:|---:|
| 单扇区刚度 | 5000 N/m | 每胎独立 4000～6000 N/m |
| 单扇区阻尼 | 75 N·s/m | 同标称 |
| 滑动摩擦系数 | 0.80 | 每胎独立 0.65～1.00 |

这些是开发初值。单区额外静载 50 N 对应约 10 mm 的理想弹簧压缩量。实测时用同一足端分别在外缘、中间和内缘加载，测量力与下陷量、卸载回弹时间、开始滑动的水平力。用实测曲线修订刚度、行程、阻尼与摩擦。轮胎是否固定以及孔内落脚判罚仍需确认。当前尚无实测或动态仿真数据。

## 难度与奖励

| 课程等级 | 排数 | 名义高度 |
|---|---:|---:|
| 0～2 | 1 | 55～79 mm |
| 3～4 | 2 | 92～104 mm |
| 5～6 | 3 | 116～128 mm |
| 7～9 | 4 | 141～165 mm |

高度随等级线性增加，列数、孔径、中心距和质量保持不变。只有当前上限等级最近 100 个有效回合中至少 80 个完成才解锁下一级，较低等级不参与解锁。单环境失败降一级，完成升一级，不超过已解锁上限。Viser 和固定评估直接使用四排全高。

沿用速度跟踪、稳定性和[受阻抬脚恢复](ROUGH_MIXED_TRAINING.md)等反馈。首排承重进入后，每排第一次有效承重奖励 1，每排最多一次，无须每排都踩到。完整稳定通过奖励 5。胎体偏移超过 10 mm 或倾角超过 5° 开始扣分，推移代价权重 −0.5。

## Windows PowerShell

在 `rc_mjlab` 根目录执行。只查看地形时可用零动作。

```powershell
uv run --locked --no-sync pointleg play PointLeg-TireArray-v0 --agent zero --num-envs 1 --viewer viser
```

下面以原混合任务的一个已有检查点为例。迁移仅复制 Actor、Critic，优化器、步数及课程重新开始。首次执行生成独立的 model_0.pt，同名目录存在时拒绝覆盖。32 环境是保守起点，显存占用仍需测量。

```powershell
uv run --locked --no-sync pointleg transfer PointLeg-TireArray-v0 --checkpoint-file ".\logs\rsl_rl\pointleg_rough\2026-10-26_10-30-32\model_3500.pt" --output-run mixed_3500_pretrained
uv run --locked --no-sync pointleg train PointLeg-TireArray-v0 --env.scene.num-envs 32 --agent.resume True --agent.load-run mixed_3500_pretrained --agent.load-checkpoint model_0.pt --agent.max-iterations 1000 --agent.logger tensorboard --agent.upload-model False
```

将 `$model` 设为待评估检查点路径，固定正 X 0.25 m/s，平均速度误差上限 0.25 m/s。nominal 使用标称轮胎，robust 随机化材料和机器人参数，两者均保留起点变化。项目验收目标分别为 90% 和 80%，每组至少 100 次。

```powershell
uv run --locked --no-sync pointleg evaluate PointLeg-TireArray-v0 --checkpoint-file "$model" --profile nominal --episodes-per-case 100 --output tire_nominal.json
uv run --locked --no-sync pointleg evaluate PointLeg-TireArray-v0 --checkpoint-file "$model" --profile robust --episodes-per-case 100 --output tire_robust.json
```

TensorBoard 看 `Curriculum/terrain_levels/level_cap` 与 `Curriculum/terrain_levels/success_rate`。前者目标为 9，后者是当前上限窗口的完成率。结合 `Episode_Metrics/tire_active_rows` 和 `Episode_Metrics/tire_height_m` 读难度。`Episode_Metrics/tire_full_success` 是所有结束回合中全高完成所占比例，低级别为零属正常。最终验收使用独立评估报告。

任务配置在 `src/pointleg/config/mixed_obstacles.py`，模型在 `src/pointleg/terrains/mixed_obstacles.py`，重置和通过判定在 `src/pointleg/mdp/mixed_obstacles.py` 及 `src/pointleg/mdp/tire_array.py`。
