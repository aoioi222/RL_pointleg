# 验证与排查

## 2026-12-15 六桩终点台停稳

rc_mjlab 下使用当前 `.venv/Scripts/python.exe`，设置进程级 PYTHONPATH 为 src、mjlab/src 和项目根目录，执行 `-B -m unittest -q pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_low_clearance pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_stones.SteppingStoneLogicTests.test_partial_reset_only_clears_selected_exit_holds pointleg.tests.test_stepping_leg_follow pointleg.tests.test_stepping_startup_hold`，222 项通过。包括分开确认四足上台、未全覆盖、弱支撑、回合地面失败、世界偏移、正常站高、静止速度、支持中断、1 s 成功、5 s 超时、无自动回放重置。训练与两套回放入口及回放测试文件共 8 项 AST 解析通过。未运行需要实际模型场景的回放测试、训练或物理仿真。

## 2026-12-14 向前摆动与进台下台反馈

rc_mjlab 目录使用进程级 PYTHONPATH 指向 src、mjlab/src、当前目录。执行 `.venv/Scripts/python.exe -B -m unittest -q pointleg.tests.test_stepping_low_clearance pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_stones.SteppingStoneLogicTests.test_partial_reset_only_clears_selected_exit_holds pointleg.tests.test_stepping_leg_follow pointleg.tests.test_stepping_startup_hold`，223 项 CPU 测试通过。覆盖足端向后回撤、落脚下降速度、双后足进台进展不重复奖励、上台门槛、进台与下台失败金额、部分重置、现有首步及终点成功条件。未启动物理仿真或训练。

## 2026-12-14 摆动高度与左后进台

在 rc_mjlab 目录使用进程级 PYTHONPATH 指向 src、mjlab/src 和当前目录。执行 `.venv/Scripts/python.exe -B -m unittest -q pointleg.tests.test_stepping_low_clearance pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_stones.SteppingStoneLogicTests.test_partial_reset_only_clears_selected_exit_holds pointleg.tests.test_stepping_leg_follow pointleg.tests.test_stepping_startup_hold`。最终 218 项 CPU 测试通过，覆盖高度曲线、弱接触、侧碰、低位悬停、分桩限制、合法下台和部分环境重置。未启动训练或物理仿真。

## 2026-12-14 梅花桩首步放行与跨缝

在 rc_mjlab 目录将进程 PYTHONPATH 设为项目 src、mjlab/src 和项目根目录。执行 `.venv/Scripts/python.exe -B -m unittest -q pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_low_clearance pointleg.tests.test_stepping_stones.SteppingStoneLogicTests.test_partial_reset_only_clears_selected_exit_holds pointleg.tests.test_stepping_leg_follow` 通过 211 项。扩充后重跑最后两个目标通过 26 项，包含偏心落脚、重复落脚、错列、跳桩和部分重置。训练和两处回放入口 5 个 Python 文件通过 AST 解析。合成接触检查不代表物理策略表现。未启动训练或仿真。

## 2026-12-13 训练只取已解锁最高档

在项目目录执行 `.venv\Scripts\pointleg.exe train PointLeg-SteppingStones-v0 --help` 检查参数类型和默认值。仅复查训练入口、分类升级与续训可用 `.venv\Scripts\python.exe -X utf8 -B -m unittest -q pointleg.tests.test_train`。命令生成器检查用 `node --test tools/tests/command_generator.test.cjs`。以下是本轮 51 项检查的完整范围，训练启动函数和回放函数均使用测试替身。

```powershell
$env:PYTHONPATH=(Resolve-Path src/pointleg/tests).Path
.venv/Scripts/python.exe -X utf8 -B -m unittest -q -b `
    pointleg.tests.test_play `
    pointleg.tests.test_stepping_stones.SteppingStoneGeometryTests.test_final_play_keeps_all_resets_on_the_six_stone_scene `
    pointleg.tests.test_stepping_stones.SteppingStoneGeometryTests.test_competition_flags_are_retired `
    pointleg.tests.test_stepping_stones.SteppingStoneGeometryTests.test_play_defaults_to_the_regular_stone_curriculum `
    pointleg.tests.test_stepping_stones.SteppingStoneGeometryTests.test_training_follows_each_unlocked_stone_count_even_after_failures `
    pointleg.tests.test_stepping_stones.SteppingStoneGeometryTests.test_default_training_keeps_the_original_curriculum_and_fixed_spacing `
    pointleg.tests.test_stepping_free_gait.FreeGaitConfigurationTest.test_play_can_pin_final_competition_scene_for_exit_diagnostics `
    pointleg.tests.test_terrain_layout.TerrainLayoutTests.test_training_play_and_debug_configs_keep_task_geometry_layout `
    pointleg.tests.test_terrain_layout.TerrainLayoutTests.test_elevation_profiles_use_actual_mapped_geometry_level `
    pointleg.tests.test_jump.JumpCurriculumAndCheckpointTests.test_height_and_gap_unlock_only_from_their_own_frontier `
    pointleg.tests.test_rough_training.RoughTerrainConfigurationTests.test_play_resamples_tiles_before_reset_while_fixed_evaluation_keeps_cases `
    pointleg.tests.test_mixed_obstacles.MixedObstacleTests.test_standalone_tire_profiles_and_material_ranges `
    pointleg.tests.test_mixed_obstacles.MixedObstacleTests.test_fence_only_allocation_and_reset_without_tire_entities `
    test_elevation_fixed_stairs.FixedStairTests.test_training_and_play_use_only_competition_height_stairs `
    test_elevation_fixed_stairs.FixedStairTests.test_stair_resets_sample_variants_without_a_height_curriculum `
    test_elevation_paired.PairedTerrainTests `
    pointleg.tests.test_jump.JumpGeometryTests.test_task_uses_all_50_physical_cases_and_fixed_trigger_contract `
    pointleg.tests.test_stepping_stones.SteppingStoneGeometryTests.test_outcomes_use_completed_levels_before_promotion `
    pointleg.tests.test_stepping_stones.SteppingStoneGeometryTests.test_competition_six_gap_promotes_only_after_successes_at_current_cap `
    pointleg.tests.test_rough_training.RoughTerrainCurriculumTests `
    pointleg.tests.test_mixed_obstacles.MixedObstacleTests.test_tire_gate_counts_only_attempts_at_unlocked_cap `
    pointleg.tests.test_b_fixes.BusinessConfigurationTests.test_debug_cli_respects_explicit_native_overrides `
    pointleg.tests.test_pointleg.PointLegRegressionTests.test_task_registration_and_default_runner `
    pointleg.tests.test_train `
    pointleg.tests.test_stepping_stones_transfer.SteppingStonesTransferTests.test_full_resume_restores_curriculum_cap_and_success_window `
    pointleg.tests.test_stepping_stones_transfer.SteppingStonesTransferTests.test_actor_only_load_preserves_current_curriculum_and_counters `
    pointleg.tests.test_stepping_stones_transfer.SteppingStonesTransferTests.test_legacy_four_level_resume_maps_by_stone_count_and_clears_window `
    pointleg.tests.test_jump.JumpCurriculumAndCheckpointTests.test_resume_roundtrip_and_old_contract_rejection_and_fresh_transfer `
    pointleg.tests.test_elevation.ElevationTransferTests.test_reward_version_changes_allow_resume_and_preserve_training_state `
    pointleg.tests.test_elevation.ElevationTransferTests.test_actor_only_load_preserves_runtime_curriculum_and_counter
```

课程管理器输出 `Curriculum/stepping_stone_levels/level_cap` 和 `Curriculum/stepping_stone_levels/level_mean`。新课程先看上限是否依次到 1、2，再看实际平均档位是否随各环境重置趋近上限。可用 `Episode_Metrics/stepping_stone_count` 对照对应桩数。混合崎岖可对照 `Curriculum/terrain_levels/random_rough_cap` 和 `Curriculum/terrain_levels/fenced_random_rough_cap`，两者可以独立升级。前缀取自 MJLab 的 CurriculumManager 和 MetricsManager，RSL-RL 对带斜杠的键直接写入。未采集新事件文件。

## 2026-12-13 回放最高难度

在项目目录用 `.venv\Scripts\pointleg.exe play PointLeg-SteppingStones-v0 --help` 检查 `--hardness_final {True,False}` 及默认值。用 `.venv\Scripts\python.exe -X utf8 -B -m unittest -v pointleg.tests.test_play` 可单独复查所有启用任务的参数、默认值、地形选择和重置。测试替换实际 `run_play` 调用，只使用静态地形及 CPU 张量。梅花桩的全量和部分重置检查在 `test_stepping_stones.SteppingStoneGeometryTests.test_final_play_keeps_all_resets_on_the_six_stone_scene`。命令生成器用 `node --test tools/tests/command_generator.test.cjs`。

## 2026-12-13 轮胎阵拆分

`uv run --locked --no-sync pointleg list` 已确认 RoughMixed、TireArray 独立注册，当前 11 项启用，Bridge 占位。仅列出任务，未启动场景。

项目 Windows .venv 使用 python -B 运行 85 项非仿真检查通过。范围包括 test_mixed_obstacles 中不调用 mj_forward 或 mj_step 的用例、test_obstacle_recovery、test_swing_metrics、test_terrain_layout 的两个配置及地形编译用例、test_rough_training 中的 RoughTerrainCurriculumTests 和 RoughRewardAndReportTests。两个场景均做过静态编译，RoughMixed 的 nq/nv/nu 为 19/18/12，TireArray 为 123/114/12。旧混合 model_3500.pt 在临时目录验证迁移，权重逐张量相同，优化器状态为空，迭代与全局计数为零。未启动 Viser、动力学仿真或 PPO。测试结果不能说明真实轮胎变形、接触稳定性或策略通过率。

## 2026-12-13 起步和下台检查

项目 .venv CPU 用合成观测执行 PPO 更新检查，只有零速行进样本对饱和动作有额外梯度。207 项定向检查及离线恢复详见 08_change_log。实际验收需另测起步足位、首步顺序、后足下台率和六桩地面锁定后站稳率。

## 2026-12-11 六桩匀速过台与地面停稳

六桩用 `POINTLEG_PLAY_COMPETITION_SIX=1` 固定场景并设 `POINTLEG_TRACE_RESETS=1` 输出重置原因。`exit_floor_landed` 按左前、右前、左后、右后给出每足是否下台确认，`exit_floor_support` 为重置前有效承重，`exit_hold_locked` 现在代表地面锁定切零。最长连续站稳时间沿用 `exit_best_stable_s`。后续以固定六桩 20 回合验收。

## 2026-12-10 六桩终点锁定与站稳诊断

六桩诊断用 `POINTLEG_PLAY_COMPETITION_SIX=1` 固定比赛场地（6 桩、10 cm 间隙）。与 `POINTLEG_TRACE_RESETS=1` 同时启用，确认终端的 `covered` 分母为 `6` 后再判断终点锁定。

在启动六桩 Play 前设 `$env:POINTLEG_TRACE_RESETS = '1'`，重置前查看 `exit_peak_lock_ms`、`exit_pre_lock_ms` 和 `exit_post_lock_ms`。`exit_peak_lock_ms` 是全覆盖、机身位于台内、四足有效承重同时连续满足的最长时间。锁定前字段统计靠近终点的总时长，以及覆盖、机身范围、四足支撑各自不满足的累计时间。锁定后字段统计总时长及支撑、倾角、机身线速度、角速度和足速各自不达标的时长。同一子步可以有多个条件不满足。诊断复用锁定和成功实际判定，仅通过 Play 重置日志输出。

## 2026-12-04 起步右前角度惩罚

使用 Conda `mjlab` 的 Python，令 `PYTHONPATH` 指向本仓库的 `src`、`mjlab/src` 和项目根，执行 `python -B -m unittest pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_free_gait.FreeGaitConfigurationTest -q`，26 项通过。验证了双关节使用重置角度、其他腿角度无影响、按物理子步结算和恰好在 0.50 s 后归零。未启动训练或物理仿真。

## 2026-12-04 无控制器接管的完整起步

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_leg_follow -q`，176 项通过（81.940 s）。验证首个策略动作按 0–2 步执行器延迟抵达关节目标、部分环境重置后仍接收新策略动作、Actor 和 Critic 读取原动作、起步窗口结束后全程静止会触发 2.5 s 停滞终止。未运行物理仿真、PPO 或策略回放。

## 2026-12-04 单环境站姿载荷与首步交接

训练配置 `PointLeg-SteppingStones-v0`，`ManagerBasedRlEnv`，CUDA 单环境，种子 42，关闭自动重置。连续发送 25 次全 1 的 12 维动作，每步 20 ms。动作入口实际放行幅值全程为零，采集 100 个 5 ms 物理子步。入口顶面平均法向力按左前、右前、左后、右后为 38.62、34.48、50.08、52.79 N；末 100 ms 平均为 27.78、23.41、66.43、70.18 N。四足从 35 ms 起同时有效承重，到 500 ms 累计 470 ms。右前在最后一个子步为 21.82 N。该测量覆盖一个出生样本的固定站姿，各足满足 8 N 的时间与载荷由接触传感器逐步读取。

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_leg_follow -q`，175 项通过（88.699 s）。覆盖实际执行目标、跨环境独立重置、延迟队列、同一子步抢步、违规恢复、禁止提前落脚记分、静止及正常交接的一次性计分。未启动 PPO 训练或整程策略回放。

## 2026-12-04 起步回滚检查

7 个回滚文件的内容与启动相关原始文件变更的逆向重建一致，且通过 Python 语法检查。执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_exit_success -q`，148 项通过（44.103 s）。涵盖按时放行、逐腿起步罚分、右前等待左前和六桩机身中心触发。未运行物理仿真或训练。

## 2026-12-03 起步失败差额结算检查

在 rc_mjlab 执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_exit_success -q`，148 项 CPU 单测通过（64.861 s）。验证起步无有效支撑时提前摔倒与停滞终止的回合起步及失败两项共扣 300 分，覆盖过程封顶、累积抵扣、不足 8 N 的接触不抵扣以及放行后恢复原物理失败结算。未加载策略或运行仿真。

## 2026-12-03 连续起步及左前首桩

在 rc_mjlab 执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_exit_success -q`，144 项通过（107.735 s）。随后补齐出口到达记录门槛并重跑 `pointleg.tests.test_stepping_exit_success`，29 项通过（29.937 s）。覆盖前 0.50 s 内提前踩桩不放行、恢复后重新计时、要求四个站位同时稳定、逐腿抢步计罚、无力与侧接触、部分重置及短课程跳过首步的出口防护。未运行实际物理环境。

## 2026-12-03 机身中心触发六桩停稳检查

在 rc_mjlab 执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_startup_hold -q`，148 项 CPU 单测通过（43.186 s）。合成接触验证了中心线之前不收步、到线但缺足或覆盖不足仍收步、横向台宽和世界坐标原点、退过中心线仍零指令，以及 Sim2Sim 的对应触发。没有启动物理模型或训练。

## 2026-12-03 六桩终点前后移动扣分检查

在 rc_mjlab 目录执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_startup_hold -q`。147 项 CPU 单测通过（66.437 s）。覆盖终点零指令刚生效即扣分、同一控制步内前后移动均扣分、切入终点不结算前向路程和支撑相后移、纯横移豁免及回合缓冲清零。未加载检查点或启动物理环境。

## 2026-12-03 起步及六桩终点计费

在 rc_mjlab 目录执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_free_gait -q`，145 项 CPU 检查通过（63.475 s）。零指令实际生效后 40 个 5 ms 子步免罚，第 41 个子步每条出口失撑腿扣 0.10 分。起步右前与左前同时违规 20 ms 且各触发一次事件，共扣 46.4 分。测试使用合成接触数据，未加载检查点或启动物理环境。

## 两项起步改动回滚检查

运行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_free_gait pointleg.tests.test_stepping_exit_success -q`。144 项 CPU 单测通过（50.988 s）。核对了恢复的 −120 配置、首次承重宽限、起步参考点和终点规则。此次未启动训练或物理回放。

## 2026-12-02 起步交接验证

定向 CPU 检查运行 test_stepping_startup_hold 和 test_stepping_free_gait，118 项通过（23.186 s）。覆盖起步时长与积分、右前从未承重、左右同子步交接、既有违规延续和恢复、部分重置。用户未指定截图检查点，截图对应的逐帧接触力未验证。

## 2026-12-02 分阶段终点与 train_12

定向 CPU 单测 125 项通过（39.102 s），覆盖逐足 80 ms 到达、首次到齐立即成功、六桩停止指令、速度与接触中断清零、失败优先级及原生回放判定。

## 2026-12-02 髋展镜像与足端桩列 CPU 检查

先只读核对 train_11/model_15400.pt 的 params/env.yaml 及 XML 层级，纯 Python 计算四轴与足端静态几何，没有编译场景或积分物理时间。确认四髋展轴均 +X、左外展正/右外展负、该轮没有专门髋展项，报告 `artifacts/stepping_abduction_audit_20261202/checks.json`。源码“轴向镜像”注释已修正，实际模型和动作符号未改。截图的具体关节角和横滚没有实测，不把视觉同向偏转直接认定为执行器反向。

新增逻辑后执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_abduction_alignment pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_low_clearance pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_leg_follow pointleg.tests.test_stepping_free_gait -q`，最终 215 项在 37.848 s 内通过。新增 22 项覆盖非零镜像、左右差容差与封顶、后腿误差不被平均稀释、左右反射等价、无效样本及参数检查、单足内外偏移、摆动/闪断、对称大外张、世界原点平移、旋转 site 还原、控制步积分与缓存清零、回合重置、出口豁免和原生有符号诊断。第一次检查发现原生测试夹具缺平台尺寸及一个 float32 比较精度过严，修正夹具后全量通过，没有据此改动生产逻辑。

六文件 AST、实际收集器配置参数名与 28 项配置核对通过，105/381/12 保持，报告 `artifacts/stepping_abduction_alignment_20261202/checks.json`。基础解释器在沙箱外，使用已批准的现有 CPU 环境，没有安装依赖、启动仿真/Viser/PPO、训练或实际策略回放。检查只能验证逻辑与接口，实际髋展、外甩和成功率改善须续训验收。

## 2026-11-28 提前收步与出口补足 CPU 检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_low_clearance pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_leg_follow pointleg.tests.test_stepping_free_gait -q`，193 项在 46.453 s 内通过。包括安全三足 80 ms 前后命令切换、机身尚未进台/仅两足/缺覆盖不提前停、弱/侧/小腿接触与闪断、缺一足 −0.08/20 ms 及缺两足 −0.16、整理后不再计行进停滞和速度收益、+8 总额与重复半秒不重奖、悬足及超角不领奖、成功仍 +40、原物理失败和 5 s 整理上限优先级、重置清空。几何批次检查覆盖四侧边界、无效坐标和过小平台；原生不构造物理模型而验证相同入口、命令、时长与最长记录。

另用现有 Python 对五个生产/测试文件做 AST 检查，并绑定配置收集器参数名；26 项奖励，105/381/12，报告 `artifacts/stepping_exit_settle_20261128/checks.json`。虚拟环境基础解释器需要沙箱外读取，使用已批准的 CPU unittest 命令，无依赖安装、物理仿真、Viser、PPO 或正式训练。此为阶段/奖励逻辑修改的定向验证；未对用户 model_14600.pt 做新物理回放，不能以这些检查代替通过率和最终站稳验收。

## 2026-11-28 train_10_2 出口悬足与零成功审查

针对用户继续报告的出口悬足，按上一轮给出的 `2026-11-27_22-10-25_train_10_2/model_14600.pt` 核对保存配置、当前实现与 TensorBoard 原始 TFRecord；仅用现有 Python 的 zip/pickle 操作码及 protobuf wire 数据解析，没有执行检查点反序列化、物理回放或训练。审查报告 `artifacts/stepping_exit_audit_20261128/scalars.json`。

保存配置明确成功 +40、出口逐足 +2，已接入 0.50 s 起步和 −120/s 加事件 −20，以及低位移脚 −4/s。迭代 14600 记录的覆盖率 0.990196、出口已计奖足数均值 2.852941、最好四足站稳时长均值 0、成功 0。最近 100 条迭代记录的成功奖励和成功指标均为 0，出口落稳足数均值的算术平均约 2.638663，整理进入指标均值的算术平均约 0.018859。不能把这些不同结束批次均值的平均直接称作全体回合加权通过率。

最近 100 条记录的停滞、终点整理超时和普通超时终止项均为 0，终止计数以 bad_orientation 为主，配置为 1 rad 约 57.3°即时阈值；另有 stepping_failed，不能凭截图确定某一回合的具体触发项。Episode_Termination 来自每次 reset 批次计数，不能把 1.714884 等均值报成百分比。Episode_Reward 按最长 30 s 归一化，起步项日志均值 −7.710817 对应这些批次的每回合均值再平均约 −231.32，不是实际每秒成本；失败项 −1.666667 对应 −50，成功项仍为 0。

源码确认成功结算对成功终止豁免，不会因为自身 reset_terminated 吞掉 +40。可确认的设计缺口是：全覆盖后仍需当前四足出口有效承重，或四足历史各自出口落稳齐全，才能进入 stage 3；此前继续发送 0.35–0.45 m/s 前进指令。缺少更早的出口收步阶段和连续的末足落台/四足稳定进度反馈。建议在身体已安全进入出口且有充分出口支撑时开始收步，再引导末足和持续站稳；此建议尚未实施，不将其写成截图动作的已验证唯一原因。本轮未修改奖励、阶段条件、重置或检查点，未新增测试运行。

## 2026-11-27 低位移脚逻辑 CPU 检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_low_clearance pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_leg_follow pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_free_gait -q`，176 项在 33.078 s 内通过。新用例覆盖低位前/后/横移、纯竖直提落、速度豁免与封顶、净空渐变、各腿独立、世界高度平移、无效值、已承重/6 N/无接触/侧碰与接触闪断、机身前进而支撑足不动、旋转 site 球心修正、其他腿合法落脚不受阻、起步及出口整理豁免、时间积分、下一控制步清零与回合重置。原生只用数据和 `mj_objectVelocity` 桩验证共享函数，未构造物理模型或推进物理时间。

沙箱内首次启动虚拟环境因无法访问基础 Python 失败，批准执行同一 CPU 检查后通过，未安装依赖或修复环境。另用现有 Python 做五个文件 AST 检查及收集器配置参数名绑定核对。报告 `artifacts/stepping_low_clearance_20261127/checks.json`，24 项奖励、105/381/12。核对用户 train_10/model_13099.pt 的训练配置确认不含新项、起步仍 0.25 s/−60/s/事件 −10；未加载模型进行真实回放，不能将图片认定为已确认的受力机制，也未执行训练。

## 2026-11-27 起步窗口和失撑权重纯数值核对

起步窗口 0.25→0.50 s、持续罚分 −60→−120/s、事件罚分 −10→−20。只核对共享常量、配置显式引用及事件参数 20/120，更新已有测试的 100 个 5 ms 子步、窗口前后采样与 −20.6/−22.4/−2.4 数值预期，其他自由步态夹具同步为窗口结束。按用户要求没有执行测试、仿真、Viser 或训练；下方 158 项和 143 项通过均为此次调参之前的历史证据，不代表新权重已被训练或验收。

## 2026-11-27 出口简化成功条件检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_exit_success pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_leg_follow pointleg.tests.test_stepping_free_gait -q`，158 项在 47.544 s 内通过。新增检查覆盖当前四足到齐即时进入整理、199 个 5 ms 子步不成功/200 个成功、出生高度误差及线/角速度超过旧门槛仍可成功、15°边界、倾角/单足失撑中断清零、弱承重/侧碰/小腿借力不计时、全桩覆盖仍必须、历史到齐不能代替当前四足支撑。

使用真实 TerminationManager 和 RewardManager 的 CPU 夹具验证成功项会终止并结算 +40，不会被停滞或整理超时覆盖；5 s 整理超时仍 −100，同拍物理失败优先 −50。原生 `_record_exit_settle` 用无物理模型的数据验证同样的一秒门槛及覆盖/支撑/角度条件。配置奖励、终止函数签名绑定、CPU 收集器调用和生产文件 AST 通过，23 项及 105/381/12 不变。报告 `artifacts/stepping_exit_success_20261127/checks.json`。没有训练、物理仿真或真实策略回放，不能凭截图确定旧回合具体失败项。

## 2026-11-27 起步四足支撑 CPU 检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_startup_hold pointleg.tests.test_stepping_leg_follow pointleg.tests.test_stepping_free_gait -q`，143 项在 34.604 s 内通过。新增检查覆盖 0.25 s 恰好 50 子步、四腿独立失撑、50 ms 有界首接触豁免、主动上抬/水平移脚立即结束豁免、已承重足立即计失撑、台内滑动及站到桩上违规、40 ms 恢复去重、窗口后不再约束、部分重置、非活动环境；集成验证 −10.3/单个 5 ms 违规、0.10 s 时长积分、窗口内零指令及之后恢复、正向收益与停滞计时暂停、提前摆动不补领、首桩守卫暂停和出生全足参考。旧用例夹具设为站立窗口已结束，起步组则按真实子步检查。

无物理场景的原生指令接口检查确认自由模型受站立窗口约束、旧固定回放保持原指令。实际 RewardTermCfg 和收集器参数绑定、CPU 调用、四个生产文件 AST 检查通过。23 项、105/381/12；记录 `artifacts/stepping_startup_hold_20261127/checks.json`，其中 260 ms 时前进指令恢复约 0.40 m/s，已累计站立窗口约 0.25 s、机身停滞 0、自由足端进展计时约 0.01 s。未运行物理仿真、Viser、训练或修改检查点，不能用这些检查替代策略遵守起步规则的验收。

## 2026-11-27 提高低速门槛的参数核对

仅核对当前配置 `stepping_body_stall` 显式传入 `minimum_speed_fraction=0.75`，原函数用 `command×minimum_speed_fraction` 计算最低平滑净进展速度，实际任务不依赖函数签名中的 0.50 备用默认值。前向指令范围继续引用 0.35–0.45 m/s，未改变奖励权重和策略输入。已有合成慢速检查的预期同步为指令 0.40、净进展 0.08 时每个 20 ms 控制步 −0.293333。按用户纯数值调整约定未执行测试、物理仿真、Viser 或训练；前一条 124 项检查是本次调整前的证据。

## 2026-11-27 逐腿跟步奖励 CPU 与原生诊断接口检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_leg_follow pointleg.tests.test_stepping_free_gait -q`，124 项 CPU 检查在 40.571 s 内通过。新增用例覆盖每腿准备步仅一次、入口短步/原地踩脚/先拖后抬、真实离地不足 20 ms、只有卸载没有离地、后腿跟到前腿已覆盖桩、返回/重复支撑面、离开入口后关闭准备机会、出口不重复计分、等待身体及每腿独立的新 1 cm 条件、候选因下次摆动或换面作废、两足和小腿借力门槛、违规右前首步即使提前解除也不补领、非行进、多腿同拍、部分环境重置，以及分腿 trace 数据。真实收集器集成检查验证 40 ms 足端承重门槛、每事件正好 +1、控制步清零、弱接触/侧碰/同腿小腿借力无效。

RewardTermCfg 与子步收集器真实配置签名绑定、CPU 收集器调用、四个生产文件 AST 通过。检查奖励共 22 项，原机身 20/m、速度 8/s、低速比例 0.50 保持，接口用既有实际配置检查确认为 105/381/12。原生回放使用模拟的坐标和接触数据验证沿 Y 轴的右后准备步，paid=1、entry_count=1；没有编译或推进物理模型。报告 `artifacts/stepping_leg_follow_20261127/checks.json`。未进行 PPO、Viser、物理回放或新策略验收，既有检查点未修改。

## 2026-11-26 支撑相后移奖励定向 CPU 检查

实现新奖励后，执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，100 项 CPU 检查在 19.329 s 内通过。新增覆盖固定承重足下身体推进、两/三/四足平均一致、单足及悬空腿排除、历史位置往返无正分、正分封顶于真实机身进展、原地向后拖脚与向前/侧向滑移扣分、水平对齐、纯旋转无进展、小腿借力/整理/无效指令豁免；集成检查验证 40 ms 承重确认、满控制步 +0.08、子步积分清空、旋转 site 还原球心速度、软接触和侧碰不进入支撑相、回合重置。

确认身体前进权重恢复 20/m、速度 8/s、低速门槛比例 0.50；21 项奖励、105/381/12。全部奖励和子步收集器显式配置绑定通过，收集器在 CPU 夹具执行通过，三个生产文件 AST 通过。用 mock 的 MuJoCo 公开速度接口检查沿世界 Y 轴前进的原生回放投影，三足稳定时分数 0.999999985，与训练同口径。记录 `artifacts/stepping_stance_backstroke_20261126/checks.json`。没有物理仿真、Viser、训练或策略验收；本次测试针对新奖励逻辑，并非仅为数值恢复运行。

## 2026-11-26 7798 奖励审查与碰边、超时 CPU 检查

只读核对用户指定 `2026-11-26_17-25-42_train_6_2/model_7798.pt`，SHA256 `80C5D514B9DCE23A590FDB68DB5C53B49A3FDD30007BDC5FEEF1F288744E0ECF`。保存配置已包含净进展平滑 0.20 s、低速比例 0.50、首步抢拍 20 分、速度 +8/s、前进 +20/m、失败 −50。末 100 个截至 7798 的日志点，成功率为 0、整局超时项为 0、左前峰值未确认承重平均 1.6612 s、身体净进展速度平均 0.26954 m/s、身体前向速度平均 0.31886 m/s。并行聚合不能替代截图对应的逐帧轨迹，尚不确定该次回放具体结束项。

实现超时失败计费及小腿碰边事件后，执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，83 项 CPU 检查在 16.369 s 内通过。覆盖回合超时与停滞/整理超时各 −100、物理失败 −50、多结束条件不重复扣、同拍成功豁免、超时分类保持；碰边弱擦碰、持续 20 ms、单步 25 N、卸力确认、防重复计费、双环境分腿独立、侧向短撞 5.04 分及地形区域过滤；空中慢移不刷新有效落脚、更新后的推进和全局停滞计费、重置清空。本轮首轮该检查发现合成碰撞点误放入 0.90 m 的间隙，改为入口台前沿 0.80 m 后重跑通过，生产几何过滤未放宽。

生产文件 AST 检查和实际 RewardTermCfg 参数签名绑定、收集器及两个改动奖励函数的 CPU 夹具执行通过。审查结果保存至 `artifacts/stepping_7798_reward_audit_20261126/audit.json`。没有执行物理仿真、Viser、PPO 或检查点修改；此次逻辑变更有定向 CPU 检查，纯数值调整不跑测试的用户约定继续适用。实际策略改善待续训和回放。

## 2026-11-26 首步抢拍加重为单次 20 分的数值核对

仅核对配置及计分引用：权重 −60、`early_step_cost_s=20.0 / 60.0`，经原 RewardManager 时间积分后每次抢拍扣 20 分，持续失撑仍扣 60/s。现有检查中涉及旧 6 分事件的预期同步为 20 分，未增加检查用例。按用户纯数值调整约定，没有执行测试、物理仿真、Viser 或训练；上一轮 71 项检查结果属于本次数值修改前。

## 2026-11-26 身体跟进与低速反馈 CPU 检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，71 项 CPU 检查在 13.787 s 内通过。在原 64 项基础上增加身体净前进、旧位置返回、单足支撑与小腿借力过滤、持续 0.08 m/s 慢挪、正常 0.40 m/s、往返摆身以及启动渐入检查。指令 0.40 m/s 的合成接触中，足端超过 1 s 未刷新但身体以 0.20 m/s 刷新历史最远位置时，速度奖励为 +6/s；0.08 m/s 持续慢挪仍刷新原 2 cm 计时，但新低速代价约 −12/s。部分环境重置清空新平滑速度状态。

显式绑定 `stepping_contact_latch` 与 `stepping_body_stall` 的实际配置参数并调用 CPU 夹具执行通过，确认奖励 20 项、时间常数 0.20 s、最低速度比例 0.50、宽限和渐入均 0.30 s。三个生产 Python 文件 AST 语法检查通过。没有执行新物理仿真、Viser、PPO 或实际策略验收。

只读核对 `2026-11-26_13-04-31_train_5-1/model_4700.pt`，iter=4700，SHA256 为 `F0A9535A2CFA1910C3640CC9153F6627E060ECB8C11CA20F5A954C1735C30085`。该次保存配置已包含可达性 −3 和出口落脚 +2，来源为 `2026-11-26_11-40-53_train_5/model_4200.pt`。截至 4700 的末 100 个日志点平均成功率为 0，平均前向速度约 0.2942 m/s、机身有效新路程约 1.4793 m、左前最长未确认承重约 1.7004 s、出口已计奖足数约 2.6691、可达性峰值超距约 5.664 cm。这些是并行回合聚合值，不是用户截图对应轨迹，不能用于断言该帧的支撑或停滞状态。

## 2026-11-26 新落脚可达性与出口逐足结算检查

`.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q` 的 64 项 CPU 检查通过，耗时 61.528 s。新增检查使用诊断对应的几何范围，验证身体前移或脚回收降低投影超距，单纯改变足端 Z 不改变投影、正常可达的高抬脚零代价、已承重足豁免、代价上限、世界原点平移及物理子步积分。出口逐足检查覆盖 80 ms 门槛、每腿每回合只发一次共最多 +8、无效接触、全覆盖前等待及覆盖完成后结算、回合状态清空。配置断言 20 项、105/381/12 通过。

使用 `artifacts/stepping_4099_20261126/analysis.json` 离线调用新函数，原姿态 −4.0191/s，机身前移 10 cm 和收脚 10 cm 均降为 −1.5289/s，下探脚仍为 −4.0191/s。结果保存到 `reward_design_check.json`。显式 MetricsTermCfg 参数绑定及 CPU 执行通过，生产 Python 文件编译通过。仅验证实现与离线方向，尚未验证新策略训练或回放。

## 2026-11-26 经用户批准的 4099 单环境物理诊断

运行 `artifacts/stepping_4099_20261126/diagnose.py`，正常 play 配置、seed42、cuda:0、1 环境，加载 `2026-11-25_23-18-02_train_1/model_4099.pt`，实际选中二桩。为保留终止现场关闭自动重置，在 149 步、2.98 s 因 stepping_stalled 停止，总墙钟 59.31 s。仅此一次运行获得用户许可。CSV、JSON 与原始控制输入均已保存，不使用训练聚合值替代本次轨迹。

左前 0.22 s 已踩稳 1 号桩，约 0.40 s 再次抬脚，后段三足保持受力而左前 0 N 悬空。2.96 s 足底高于台面 17.24 cm。离线几何脚本核对根姿态和模型连杆，固定根姿态及足端 XY 时，落台所需髋球心距离 63.84 cm 大于两连杆长度和上界 55.12 cm。髋角约 −44°，髋限位代价为零。停滞两项和失败奖励均正常扣分，不能用漏罚解释本次保持动作。详见 `artifacts/stepping_4099_20261126/analysis.json` 和 `trace.csv`。

没有重训、额外场景对照或策略修改后的验收。脚本使用 auto_reset=False，终止前的动作流程与正常 play 相同，终止后即停止。随机 play 抽高难度的通用风险仍存在，但本次二桩已复现悬停，不能把它作为本次原因。

## 2026-11-26 三足与机身均静止的计费复核

用户确认直接用 pointleg play 加载 `2026-11-25_23-18-02_train_1/model_4099.pt`，其他三足和机身均基本静止。使用合成接触和真实 RewardManager 检查，三足有效支撑、零前速且零机身/足端进展时，正向收益为 0，机身停滞最高 −20/s，无足端进展最高 −6/s，2.5 s 时 `stepping_stalled=True`。说明原有停滞反馈会生效，前轮的其他腿前进刷新计时解释不适用于该观察。

撤回独立单足悬空罚分后执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，55 项 CPU 检查在 8.934 s 内通过。逐足时长仍作为诊断。未运行物理仿真或实际 play，尚不能确定策略为何停止前伸。只读核对发现 Sim2Sim 槽 6 的文件哈希不同，但用户已明确当前直接 play 4099，因此不将槽位文件作为该现象原因。

## 2026-11-26 持续悬空与全局足端进展分开计时

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，54 项 CPU 检查在 9.674 s 内通过。新增合成轨迹使左前始终悬空、左后按时完成实际前进并刷新全局计时，验证左前超过 1.2 s 时仍按 −6/s 计费。覆盖 0.6 s 正常短摆动豁免、四腿独立、弱承重和短触不能清零、同顶面连续承重 40 ms 恢复及整理豁免；现有重置测试覆盖新计时和峰值清零。三个相关生产 Python 文件通过 AST 语法检查。

只读用户指定 `2026-11-25_23-18-02_train_1/model_4099.pt` 及其同目录日志，SHA256 为 `AACCFAE66845841D5336E8C6CE2AA73E10EA41D8D41BD3FB60946D1D43FBBD5D`。检查点课程 cap=0，对应二桩、10 cm 间隙，最近 256 课程回合均失败。末 100 个训练日志点平均成功率 0、右前抢拍 1.00358 次、违规失撑 0.40733 s，原始首步罚分约 −30.46/回合，说明首步反馈已接入且仍有违规。平均最久机身停滞约 0.29883 s，平均左前首桩确认比例约 0.99538；这些并行聚合数据不提供截图那一段的分腿悬空时长，不能唯一确定倾倒原因。没有初始化物理回放、Viser、PPO 或改写真实检查点。

## 2026-11-25 起步右前从未接地即抢拍

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，最终 49 项 CPU 检查在 4.266 s 内通过。针对未首次接地即抬高 1.5 cm 的样本，首个 5 ms 子步通过实际 RewardManager 扣 6.3 分，后续单控制步只计 −60/s 的持续代价，每次摆动只记一次事件。覆盖水平前移 2.5 cm、出生自然下落豁免、左前首桩落稳后的持续失撑、右前提前在别的桩承重、40 ms 同顶面恢复及切换接触面重计时、部分重置及出生偏航参考。模型接口契约检查在同一文件通过。三个生产 Python 文件通过 AST 语法检查，未执行 Sim2Sim 物理回放、Viser、PPO 或真实策略验收。

## 2026-11-25 独立机身俯仰项检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，43 项 CPU 检查在 3.118 s 内通过。本轮俯仰检查覆盖 ±3°死区、±9°平方扣分、±15°满额及更大偏差封顶，横滚及航向独立性、整理与静止计费、终止豁免、异常数据和绝对角度指标。通过 RewardManager 检查实际权重和时间积分，配置奖励总数为 18 项。未推进物理仿真、运行 Viser、训练或检查点回放，不能据此判断策略表现。

## 2026-11-25 膝关节 20° 最小弯曲奖励

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait.KneeFlexionTest -q`，7 项 CPU 定向检查通过，覆盖 20°不罚、10°受罚、四腿、反曲子步和恢复。未运行物理仿真、Viser、训练或策略回放，不能据此判断训练效果。

## 2026-11-25 梅花桩中线对齐定向检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，37 项 CPU 检查通过。本次增加四项测试，覆盖航向正负及 360°环绕、5°和 2 cm 死区、左右横偏和非零场地原点及不对称列中心、终点整理/成功/失败豁免，以及静止对齐不产生正向奖励。没有初始化物理场景、推进物理时间、Viser、PPO 或策略回放，不代表实际姿态已改善。

## 2026-11-25 足端膝高与机身跟进定向检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，33 项在 2.365 s 内通过。本轮增加 9 项，检查四足独立出生膝高、当前膝位变化不移动上限、精确高度边界与单子步超高、机身不动时的首桩记录但零覆盖收益、机身跟进后无需再次落脚即可补领、往返不重复发分、两前足覆盖也不能在原地领取、缺少两足有效支撑时的机身移动不提供结算进展，以及带非零场地原点的重置高度引用和奖励预算清空。

修改前用同一合成传感器夹具测得机身新进展 0 m、左前首桩有效承重时覆盖分为 +6。当前同情景为 0；机身随后分两次跟进，首桩共补领 +6 且后续往返不重复领取。仅合成张量、静态模型及模拟管理器检查，未初始化物理环境、运行仿真、Viser、PPO 或真实策略回放。

## 2026-11-25 大腿正负 90 度模型与动作检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，24 项检查在 1.638 s 内通过。新增检查编译 Entity 的静态 MjModel，确认仅梅花桩四髋俯仰的 `jnt_range` 为正负 π/2 且 `jnt_limited` 开启，平地和匍匐仍为正负 2.58 rad，其余关节范围不变，初始姿态位于范围内。模拟数据检查真实动作处理器在两侧裁剪到正负 85.5°；以模拟数据与观察/动作管理器替身调用原生任务配置，验证梅花桩、匍匐和返回平地时范围设置及恢复。双向惩罚在行进/终点整理均计入。

首次组合运行发现现有起步支撑权重已为 −30/s，旧检查仍固定假定 −10/s，因此有八个断言失败；保留现有权重，只让相应计费预期按当前配置计算后重跑通过。本轮没有初始化 ManagerBasedRlEnv/Viser、推进物理时间、PPO 训练或加载真实策略，不能据此宣告实际通过率。

## 2026-11-24 膝关节严格正向弯曲检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，20 项 CPU 检查通过，耗时 4.792 s。本次增加 6 项定向检查，直接调用真实接触子步收集函数和 RewardManager：很小的正向弯曲不罚、精确 0°伸直受罚、四膝在支撑与悬空时都检查、反曲 5 ms 后恢复仍按实际时间计费且下一控制步不残留、终点整理受罚但不因膝反曲重置、反曲程度递增和最严重单腿封顶。未初始化物理场景、运行仿真、Viser、PPO 或真实策略回放；单测不能证明策略已避免反曲。

## 2026-11-24 起步右前支撑定向检查

执行 `.venv\Scripts\python.exe -B -m unittest pointleg.tests.test_stepping_free_gait -q`，14 项 CPU 检查通过。其中 7 项覆盖当前起步支撑规则，使用合成接触传感器张量直接调用真实物理子步收集函数及 RewardManager；验证左前和后腿自由抬起、右前弱承重受罚、首桩连续 40 ms 后释放、侧碰/弱接触/小腿借力/其他桩或其他腿不能释放、接触中断重新确认、初始豁免有界、部分环境重置、10 ms 失撑计 −0.1 且下一控制步清零。没有初始化物理环境、执行物理步进、Viser、PPO 或策略回放；结果不证明原基础模型已改变起步腿。

## 2026-11-24 梅花桩自由步态静态验证

执行 `src/pointleg/tests/test_stepping_free_gait.py`，6 项 CPU 测试通过。覆盖任意腿独立 40 ms 确认、弱承重或小腿借力中断、换面重新计时、静止与往返足端循环不计有效前进、12 项奖励和 2→4→6 地形配置、105/381/12 迁移接口。相关 Python 文件 `compileall` 通过。未运行 MuJoCo 物理步进、Viser、PPO 训练或 20 回合回放，因而不代表步态已通过验收。

## 2026-11-22 梅花桩步态统计按结束回合汇总

原来 MetricsManager 对每个控制步同批重置的环境取均值，RSL-RL 再对这些批均值等权汇总。控制步之间结束回合的数量不同时会产生权重偏差。梅花桩训练现在在重置前保存每个结束回合的拍号与步数，将每回合一个样本交给训练日志，同时记录 `Episode_Metrics/stepping_gait_reached_step_5` 和 `Episode_Metrics/stepping_gait_completed_step_5`。两者在每次训练更新内分母均为结束回合数。第 5 拍到达对应完成前 4 拍，第 5 拍完成对应至少完成 5 拍。历史日志仅有聚合值，无法据此重算原回合分布。

## 2026-11-21 梅花桩回放重置诊断

在启动单环境 Viser 或原生回放的 PowerShell 中先执行 `$env:POINTLEG_TRACE_RESETS = "1"`，再运行原回放命令。每次自动重置前终端打印 `[stepping reset]`、回合时长和这一帧的全部终止项。固定步态额外打印 `gait_step`（从 1 起）、`lr_early_ms`（左后连续违规时长）及 `rr_stable_ms`（右后当前承重计时）。若该帧同时存在接近限位的关节，同一行用度数列出实际角度、`penalty_at` 惩罚阈值和模型限位区间。关节超限改为奖励扣分，记录与扣分共用阈值。训练配置不启用记录。关闭时执行 `Remove-Item Env:POINTLEG_TRACE_RESETS`。

## 2026-11-18 计价/终止冲突复查与训练启动

构造8/9s失败，旧额外项均为0；构造成功标记与90°姿态失败同周期发生，旧函数仍返回成功并发40。修复为60s失败窗口，成功终止后置并读取已计算的物理失败。新增5项检查涵盖后半段计价、物理失败优先、直接调用时姿态复核、重复未完成摆动的预算、重复部分落脚覆盖/中心不重发。组合164项在36.001s通过，3文件AST/行尾空白通过。最初因−262.6的float32积分误差3.05e−5超出3e−5绝对容差，测试改用1e−4后通过，生产计算未为此调整。

随后按用户明确授权启动512环境2000次GPU训练，目录 `2026-11-18_14-25-04_train_3_audit_2000`，首个检查点为123/399、iter=0，课程状态可读。保存配置确认60s窗口和成功终止末项。训练尚在进行，静态通过与启动核验均不代表行为已验收。

## 2026-11-18 反向摆腿修复验证

读取 `2026-11-18_12-04-36_train_1` 至 step=999，末 100 条记录平均赛道速度 −0.230413 m/s、完整步数/覆盖 0、激活 1、双摆确认约 0.973、回合 31.7939 控制步。静态 MJCF FK 首步 LF/RR 目标分别向前约 0.277933/0.060 m。纯 Torch 双摆后退 5 cm、抬高 5 cm、保持 0.6 s，旧规则进度 +0.5、等待 0，修正后进度 0、后退代价约 −1.535999。

复用已有组合命令，159 项在 23.299 s 全部通过，较上轮新增八项，覆盖后摆无收益、原地抬高无收益、必要后向纠偏、支撑足豁免、机身倒退和出口整理、提前失败事件计费、成功豁免、控制周期积分一致性。五个修改 Python 文件 AST 与行尾空白检查通过。没有物理步进、Viser、PPO 或训练，未证明策略动作已恢复。

## 2026-11-18 固定步态二次审查回归

先用四项针对性测试复现旧逻辑错误，全部产生 phase=[1,1] 的错误换步。输入分别为合格摆动后落回原地再滑到目标、20 ms 高抬后着地再擦地 40 ms、双摆后再次单足起落、支撑足失撑期间的摆动接恢复后 20 ms。修复后四项拒绝错误换步，重新完成合法摆动可以恢复推进。

同一组合命令运行 151 项，21.490 s 全部通过。相较 142 项新增九项，覆盖四种资格复用、同桩目标分离、重叠脚拒绝、两后足距离惩罚、课程完整续训恢复、Actor-only 加载保留状态。完整 3/6 桩腿序、部分重置、奖励积分、失败优先、旧 105 模型和 ONNX 兼容检查通过。五个修改 Python 文件 AST 与行尾空白检查通过。未运行物理步进、Viser、PPO 或训练，未验证收敛和实际通过率。

## 2026-11-18 起步停滞复现与回归

TensorBoard 读取 `2026-11-18_01-26-20_fixed_gait_30000` 至 step=8924。首步完成全程 0，最近 200 条记录的平均步序计时 0.000143 s、覆盖 0、进度与等待奖励接近 0，平均回合长度约 581.283 控制步。纯 Torch 复现右后悬空 1 s 时，修复前 ready=False、age=0、delay=0、mask=[0,0,0,0]。修复后 ready=True、age≈1、delay≈0.2762497 s、mask=[1,0,0,1]、完成 0，验证激活和持续计罚，同时保留整步约束。

复用上一条组合命令，142 项检查通过，18.940 s。增加首次无四足承重启动、独立足反馈封顶、只迈右后的等待代价、非有限/失败启动拒绝、首次策略观测和诊断指标六项回归。原生静态用例核对首次与重置后观测。6 个修改 Python 文件 AST 和行尾空白检查通过。未运行物理步进、Viser、PPO 或新训练，未证明实际策略恢复。

## 2026-11-18 梅花桩固定腿序

136 项检查通过，耗时 15.571 s。组合包含 `pointleg.tests.test_fixed_stone_gait`、`test_stepping_stones`、`test_stepping_stones_transfer`、`test_pointleg`、`sim2sim.tests.test_pointleg_export` 和 10 项明确无物理步进的 `PointLegSim2SimTests` 方法。覆盖实际生成 3～6 桩及最终 XML 一致性、完整前六步/循环/出口、双摆重叠、擦地/弱承重/小腿借力拒绝、台沿余量、同面支撑、80 ms 落脚、奖励经理 dt 积分、失败优先、部分重置、123/399 追加列和 105→123 检查点扩展。旧 handoff 回归使用显式历史配置夹具。ONNX 105/123 及原平地规范化往返均通过。15 个相关 Python 文件 AST 解析通过，没有行尾空白。

命令前缀为 `.venv/Scripts/python.exe -c "import tempfile,unittest; tempfile.tempdir=r'E:\OneDrive\Desktop\RC_WheelLeg-main\05_software\train\rc_mjlab'; unittest.main(module=None)"`，后接上述测试选择和 `-q -b`。首次运行受沙箱系统 Temp 中 ONNX `os.replace` 权限影响，改用工作区临时目录后全部通过。未修改导出发布逻辑，未执行物理步进、Viser、PPO 或训练，未使用现有真实模型文件。详细方法选择与代码入口见调整记录。

2026-11-07 Stairs速度改为0.10～0.20米/秒后，`test_stairs`、`test_slope`、`test_elevation_paired`、`test_elevation_fixed_stairs`和`test_elevation.ElevationLogicTests`共74项通过。64个合成环境固定种子重置，采样约0.10050～0.19593米/秒。无物理场景的CPU runner严格加载`2026-11-07_01-06-13_train_12/model_11000.pt`，确认轮次11000、上下阶课程上限[4,4]及当前速度0.10～0.20米/秒，旧速度配置触发预期警告。未启动仿真或训练，实际行走速度和成功率待续训验证。

2026-11-04 Stairs旧完成标准checkpoint续训：额外合成旧契约检查点，验证保留解锁等级而清空上下课程成功率窗口，五组共64项通过（2.631秒）；未修改用户真实检查点或进行物理仿真。

2026-11-04 Stairs三级中间平台成功：`test_stairs`、`test_slope`、`test_elevation_paired`、`test_elevation_fixed_stairs`、`test_elevation.ElevationLogicTests`共63项通过（3.144秒），覆盖上下行前三阶覆盖、四足8N中间平台承重、缺阶/三足/弱承重/错高/第三阶非平台/越平台拒绝、成功+20和失败优先−50、坡面及旧任务逻辑；六文件py_compile通过。未运行仿真或训练。

2026-11-04 Stairs摆动屈膝奖励：`test_stairs`、`test_slope`、`test_elevation_paired`、`test_elevation_fixed_stairs`共45项通过（2.555秒），覆盖摆动屈膝、原默认角、原地、承重、饱和及同周期缓存；四文件py_compile通过。未运行仿真/训练。

2026-11-04 Stairs大腿坡度角目标：`test_stairs`、`test_slope`、`test_elevation_paired`、`test_elevation_fixed_stairs`共44项通过（2.515秒），覆盖五档实际目标、目标角零罚、水平/竖直超范围受罚、下阶/远离阶梯不罚和原课程回归；四文件py_compile通过。未运行物理仿真、回放或训练，不保证姿态或爬阶性能。

2026-11-04 Stairs抬升惩罚加倍：`test_stairs`、`test_slope`、`test_elevation_paired`、`test_elevation_fixed_stairs`共43项通过（2.439秒），包含权重−2配置及各高度目标回归；四文件py_compile通过。未进行仿真、回放或训练，不证明足端越障成功。

2026-11-04 Stairs左前右后姿态软跟踪：`test_stairs`、`test_slope`、`test_elevation_paired`、`test_elevation_fixed_stairs`共43项通过（2.835秒），覆盖单足髋角差受罚、足高差>3厘米惩罚降至25%、不同接触相位不罚、匹配姿态零惩罚及既有课程回归；四文件py_compile通过。未做物理仿真或训练。

2026-11-03 Stairs大腿对机身姿态：`test_stairs`、`test_slope`、`test_elevation_paired`、`test_elevation_fixed_stairs`共42项通过（2.391秒），合成测试覆盖上阶区域水平大腿不罚、一条垂直大腿受罚、下阶和远离台阶不罚，并覆盖既有课程/坡面/续训；四文件py_compile通过。未进行动力学仿真或训练，不能证明姿态和成功率改善。

2026-11-03 Stairs抬脚目标随地形变化：`test_stairs`、`test_slope`、`test_elevation_paired`、`test_elevation_fixed_stairs`共41项通过（2.494秒），验证五档、上/下共10个环境各自高度目标与80%抬升一致的比例惩罚，原低抬脚排序、非失败、缓存/部分reset和固定高度其他任务回归；四文件py_compile通过。未仿真/训练。

2026-11-03 补充Stairs旧固定高度检查点兼容测试后，同一四组测试共40项通过（2.538秒）：合成旧布局checkpoint直接resume被拒绝，纯actor/critic权重加载成功。仅在临时目录处理CPU合成checkpoint，未触碰用户模型。

2026-11-03 Stairs 6～12厘米课程：`test_stairs`、`test_slope`、`test_elevation_paired`、`test_elevation_fixed_stairs`共39项通过（2.568秒），覆盖五档上下阶profile、完整地图配置、上下方向独立晋升和混合Elevation固定12厘米回归、迁移/续训检查；相关Python文件语法检查通过。验证未执行物理仿真、Viser或训练，不能证明新策略已收敛。

2026-11-03 Stairs 13厘米抬升软惩罚：`test_stairs`、`test_slope`、`test_elevation_paired`共33项通过（3.227秒），覆盖4/10/14厘米摆动落地的惩罚排序、达标零惩罚、同周期缓存、单次落地及局部重置；四文件py_compile通过。未启动物理仿真、Viser或训练，不证明策略抬脚或越阶达标。

2026-11-02 Stairs逐足落点与四足静止：`test_stairs`、`test_slope`、`test_elevation_paired`共32项通过（2.382秒），覆盖两个足独立奖励、内侧优于边缘且每级不重复支付、四足持续静止受罚及一足抬起/机身前进时清零；修改Python文件语法检查通过，未仿真/训练，不说明步态改善。

2026-11-02 取消Stairs抬升不足终止：`test_stairs`、`test_slope`、`test_elevation_paired`和`test_elevation.ElevationLogicTests`共46项通过（2.467秒），四文件py_compile通过；合成上阶不足120毫米接触保留诊断但不触发失败，覆盖出口成功、出界和坡面回归。未执行仿真、回放或训练。

2026-11-02 Stairs局部奖励调整执行`test_stairs`、`test_slope`、`test_elevation_paired`共30项通过，包含原地零推进和支撑推进一次性奖励的合成测试；未运行物理仿真、训练或课程验证。

2026-11-02 Stairs任务升级验证：执行`.venv/Scripts/python.exe -c "import sys, unittest; sys.path.insert(0, 'src/pointleg/tests'); suite=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired']); result=unittest.TextTestRunner(verbosity=1, buffer=True).run(suite); sys.exit(not result.wasSuccessful())"`，29项通过（2.349秒）；相关Python文件`py_compile`和定向`git diff --check`通过。覆盖Stairs速度/时限/周期/髋零位迁移、全六级覆盖加四足出口承重、上阶低于120毫米硬失败，并回归Slope成功、周期和旧检查点加载行为。未初始化物理场景、未执行仿真、Viser或PPO训练，不能据此宣称真实爬阶能力已达标。

2026-11-01 Slope四足到达成功：`test_slope`、`test_elevation_paired`、`test_elevation.ElevationLogicTests`和`test_elevation.ElevationWalkingTests`共49项通过（2.590秒），六个Python文件py_compile通过。覆盖上坡顶部/下坡底部四足真实8N承重立即完成、TerminationManager终止与RewardManager单步+20结算、auto_reset配置与局部重置清状态、三足/坡上残足/错高度/弱承重/侧面/非有限拒绝、下坡出生上平台不成功、平移地块局部坐标、失败优先、256环境上下坡各128个及现有奖励/课程/旧checkpoint兼容。首次平移夹具因只移动足点未移动机身Y而触发wrong_route，补齐机身平移后通过，未放宽产品判定。只核对源码、保存的train_2环境参数和纯张量/CPU网络，未初始化物理场景、未仿真或训练，不声明已重现或定位用户所见机器人走上台阶的动态过程。

2026-11-01 Slope加速/周期/髋纠偏：执行`.venv/Scripts/python.exe -c "import sys, unittest; sys.path.insert(0, 'src/pointleg/tests'); suite=unittest.defaultTestLoader.loadTestsFromNames(['test_slope', 'test_elevation_paired']); result=unittest.TextTestRunner(verbosity=1, buffer=True).run(suite); sys.exit(not result.wasSuccessful())"`，21项通过（1.937秒）；五个本轮Python文件`py_compile`通过。覆盖0.30秒碎步比0.70秒周期受罚更多、10/20毫秒积分近似一致、长期承重/悬空不能绕过约束、单帧点地不确认落脚、同周期缓存/局部重置/失败/非有限隔离、单足内外偏同罚且髋俯仰不进入髋外展项、单足慢姿态异常及高差放宽、随机重置新速度范围、训练/回放120秒与Stairs隔离。临时合成旧revision9坡面checkpoint完整resume保留Actor、轮次123和课程上限，并在新revision10/.25～.50/120秒配置下提示奖励变化。未读取或修改生产模型文件，未启动仿真、Viser、PPO或训练；这些检查不证明碎步、偏髋或上坡能力已在策略中改善。

2026-11-01删除四个旧单方向入口后，执行 `python -m unittest test_elevation_specializations test_elevation_paired test_elevation.ElevationLogicTests test_elevation.ElevationWalkingTests test_elevation.ElevationTransferTests -q -b`，40项通过（1.639秒）。原四专项测试更新为三入口注册/旧ID拒绝检查，保留双向采样/课程/奖励/迁移及旧混合兼容回归；旧ID在配置加载、评估用例和transfer均不可用，四份配置模块不存在，当前三入口评估仍为10/10/21用例。未修改策略权重或启动仿真/训练。

## 2026-11-01 双向合并与基础奖励验证

实际执行 `.venv/Scripts/python.exe -m unittest test_elevation_paired test_elevation_specializations test_elevation.ElevationLogicTests test_elevation.ElevationWalkingTests test_elevation.ElevationTransferTests -q -b`，53项通过，5.049秒。新文件9项覆盖双向/局部重置/禁止跨组固定评估、顶部出生、双方向坡度课程独立及固定台阶、14项白名单/接口隔离、独立速度/失败和非有限正收益屏蔽、左右侧漂同罚与20度上/下坡姿态参考、实际出通道事件−50、8N真实承重及非有限接触排除、迁移/严格resume/跨任务拒绝及源hash保持。首次仅新9项时，play动作延迟与训练配置错误对比导致1项测试失败；改为同play模式比较后聚合53项全通过，产品动作定义无需改动。

另对真实HighStep14100→两个新任务执行CPU迁移、全部Actor/Critic逐张量比较、优化器/课程/轮次归零和严格resume，源哈希不变，证据 `artifacts/elevation_paired_transfer_validation.json`。两条200更新CLI已解析并通过项目路径解析器准确定位目标model_0，相关源码AST检查通过。未构建/积分物理环境、未跑Viser或训练，不将检查通过视作足高保持或实际通行率验收。

## 2026-11-01 tran_4_2 距离额度与超高惩罚

2026-11-01 tran_4_2 修正HighStep奖励冲突：active_lift_event +0.35及active_lift_progress +0.08的名义权重保留，二者和hip_swing_coordination +0.06改乘同一逐足承重路程额度。每控制周期沿本段前进起点固定航向刷新机身历史最远位置，新增距离封顶指令速度×dt；每足只在连续8N承重期间积累新距离，离地冻结min(该距离/7厘米,1)，新支撑清零。循环共享该额度，常见7厘米以内等高度的同总路程拆成更多小步不会多领这三项收益；静止、往返和已错过路程不补发，超速多余位移不延迟兑现。连续抬升的峰值及已支付高度封顶15厘米。增加active_lift_overshoot −0.5：摆动时相对起脚足底主动抬升超过15厘米，按5厘米尺度平方、单足封顶4，四足均值和最差足各半；不乘正奖励路程额度，原地超高摆动也扣分。short_stance_target为独立软目标0.24秒，原0.16秒有效起脚/稳定落地门槛保留。侧漂−2.5→−3.0，容许0.010米/秒/尺度0.10米/秒保持且左右等价。后扫+0.10/7厘米平方/0.30秒、姿态、PPO/PD、45/325/12和其他任务不改。当前25项奖励。新增Metrics/high_step_lift_distance_credit_{leg}、high_step_lift_overshoot_{leg}_m、high_step_new_forward_distance_m。代码入口config/high_step.py、mdp/high_step_basic.py及mdp/high_step_hip_swing.py。

42项定向配置/张量检查通过（test_high_step_basic、test_high_step_backstroke、test_high_step_lift_budget、test_high_step_coordination），覆盖8/12/15厘米评分、15厘米以上正收益封顶/负代价递增、常见等距离拆步不多领、髋摆共用额度、静止/往返/超速/腾空、重复读取/部分重置/失败/非有限、0.24秒浮点边界及控制周期积分；AST与diff --check通过。未额外启动物理验证。旧train_4已按命令行身份停止Python PID30180及对应uv启动器，最后保存model_17100.pt，模型日志保留；从用户认可原始train_3_2/model_10198.pt直接resume，源SHA256 6e38e914384558557b5585e0dfb6a1842af9880d39d52697423dcaaee785931e。启动状态另记，不把配置和张量通过等同于训练效果。

从10198追加10001次更新，每100保存，预期末次20198；先回放10300/10400观察足高、支撑和拖腿。正奖励已按路程缩放，不能直接用旧运行总分比较效果。

```powershell
uv run --locked --no-sync pointleg train PointLeg-HighStep-v0 --env.scene.num-envs 512 --agent.resume True --agent.load-run 2026-11-01_04-10-49_train_3_2 --agent.load-checkpoint model_10198.pt --agent.max-iterations 10001 --agent.save-interval 100 --agent.run-name tran_4_2 --agent.logger tensorboard --agent.upload-model False
```


2026-11-01 HighStep train_4 支撑行程修正：stance_backstroke 权重 +0.04→+0.10，7厘米目标由线性改为比例平方，乘 min(承重时长/0.30秒,1)；8N承重、0.16秒最低门槛、2.5厘米累计真实接触滑移质量保留。有效后扫仍取真实机身推进和相对支撑足后扫的较小值，取最后一个承重采样，避免离地后的足端移动计入。超过目标不再增加收益。command_orthogonal_drift −2→−2.5，0.010米/秒死区和0.10米/秒尺度保持，左右等价。仍24项，主动抬升目标/两项权重、姿态、45/325/12、PPO/PD及Elevation/Jump不改。新增逐足 Metrics/high_step_stance_sweep_{leg}_m、stance_body_progress_{leg}_m、stance_start_x_{leg}_m、stance_end_x_{leg}_m、stance_duty_factor_{leg}，分别表示支撑相对后扫、身体推进、落地/离地前相对机身前向位置和完整周期支撑占比，前向坐标轴在落地时固定，世界足端静止也会随身体推进产生后扫。保持旧 backstroke/stance_time/contact_slip 指标。25项配置和张量检查通过，覆盖相同总距离短步不优于长步、滑移降质、7厘米饱和、静止/拖脚/短触地/失败无收益、事件缓存/部分重置/非有限/控制周期及左右同罚；不代表训练验收。用户明确授权按固定命令实际后台续训10001次更新，不执行额外仿真测试。

2026-11-01最新HighStep共24项：新增lf_rr_pose_tracking +.25，在右后足真实有效摆动且主动抬升≥3厘米、机身前进>.05米/秒、至少两足承重时，左前跟踪右后当前髋摆/膝角及膝相对髋的机身竖直位置；左前自身不必已进入摆动，避免旧对角项的双足摆动门槛不给纠正信号。关节误差尺度20°/25°，膝高4厘米，两类误差各半取高斯正分；后腿仅作参考，策略仍共享。侧漂权重−1→−2，死区.015→.010米/秒，左右对称；按用户追加要求髋外展−.9→−3.6（4倍），零目标/零死区/.25弧度尺度保持。其余项、45/325/12、PPO/PD/地形及其他任务不改。静态模型审计未发现缺执行器、错绑或左前髋摆驱动失效：XML12→删除0→重建12，全部动作槽/关节对应，0.1弧度目标增量仅对应DOF产生5N·m；四髋相同静态角增量使膝上升约14.1～14.3毫米。报告artifacts/high_step_lf_actuator_audit_2026-11-01.json；未积分时间，不代表动态碰撞/带载饱和或策略已验收。一个合成张量检查通过：左前仍支撑时可获跟踪反馈、匹配高于异常姿态、失败/非有限/静止0及左右侧漂同罚。未仿真或训练；新进程同任务直接resume，当前截图未绑定到指定模型文件。

2026-11-01 HighStep承重后扫与侧漂调整：保留已有command_orthogonal_drift，权重−.5→−1.0、1.5厘米/秒死区与10厘米/秒尺度不变，对左右漂移等价，不加入只针对左侧的偏置；横向速度为机身坐标，不能替代绝对航向/全局路径控制。新增stance_backstroke +.04，每足连续8N承重≥.16秒后离地时按有效后扫/7厘米线性发放，单足每次最多+.04；有效后扫取落地到离地间机身实际前进距离与身体相对该支撑足前进距离中的较小者，负值置0。按真实接触点累计滑移乘max(1−滑移/2.5厘米,0)，无机身推进的脚底拖滑不得分；超过7厘米饱和，事件原始值除dt，由奖励管理器积分一次。现有高抬腿、对角/髋摆、姿态、滑移惩罚和支撑超时保持；总奖励23项，45/325/12、其他任务/PPO/PD不变。指标Episode_Reward/stance_backstroke、Metrics/high_step_backstroke_{fl,fr,rl,rr}_m、Metrics/high_step_stance_time_{leg}_s、Metrics/high_step_contact_slip_mean_m_s和Metrics/high_step_lateral_speed_abs_m_s，应同时观察四足抬升及回放，防止过长支撑、停步、足底滑移或高度退化。按用户要求只执行一个合成轨迹检查，23项配置、真实身体推进奖励、原地拖脚无收益、单事件、左右同等漂移通过；未仿真/Viser/训练，不能据此断言实机发力或爬阶通过。用户未指定当前较好模型路径，继续训练时固定选择其HighStep检查点直接resume，新进程才启用。

2026-11-01 HighStep加入diagonal_rear_tracking +.2，22项：左前跟右后、右前跟左后；起脚前真实承重且对角两足同时有效摆动、至少两足承重、前进指令及实际机身前向速度>.05米/秒时，以两足进入共同有效摆动时的各自髋俯仰/膝关节角为起点，比较角位移，不强制绝对关节角。后腿相对起点的髋或膝位移至少5°才发放，20°运动强度饱和；前后角位移误差按15°尺度高斯计分，两对得分相加除2，按控制周期正常积分。实际后腿位移同时参与得分，不能保证后腿策略参数被固定，也不能由后腿单独决定策略梯度；前后足不同步时该项无收益而非强制锁相。现有足高、髋外展、pitch、前足工作空间及髋摆项保持，45/325/12、PPO/其他任务不变。Metrics/high_step_diagonal_error_fl_rr_deg、_fr_rl_deg记录两关节角位移差的均方根；Metrics/high_step_diagonal_rear_motion_fl_rr_deg、_fr_rl_deg记录对应后腿相对起点最大关节位移，仅满足门槛的样本记录。只执行单个配置与张量轨迹检查，22项/权重.2，左前右后匹配高于相反、后腿未动或静止0；未仿真、Viser、训练或完整回归，右前左后由相同映射实现但未做独立轨迹测试。新进程从用户选定同任务检查点直接resume，实际效果需短训观察。

2026-11-01最新HighStep针对前足过度前伸、髋外展和前倾调整：新增front_foot_workspace −.7，分别取左右前足球心相对同侧髋俯仰连杆的机身坐标x，以.6秒EMA、1秒启动宽限追踪，平均前伸超过4厘米时按8厘米尺度平方计罚，每足封顶4后平均；仅前进时生效，不锁定瞬时摆动姿态。hip_abduction_excess −.3→−.9（默认0角、零死区/.25弧度尺度不变）；high_step_pitch −.5→−1、死区3°→2°/尺度8°不变，正负俯仰同等处理；hip_swing_coordination +.04→+.06，原有效步/稳定落地/两足支撑/身体前进资格、20°髋幅及3厘米相对髋膝上下位移饱和目标不变。主动抬升+.35/.08/15厘米和其余未提及的奖励保持，总数21，45/325/12、PPO/PD/其他任务不改。指标Metrics/high_step_front_foot_mean_x_fl_m和_fr_m，可与high_step_pitch_deg、hip_abduction_deviation_mean、分足髋摆及膝竖直幅度、分足主动抬升共同检查；EMA均值不是每步足端位置。单个配置/张量检查通过，验证前足平均前伸受罚、零前伸无罚、同周期缓存及部分重置；未仿真、回放或训练，实际改善和足高需短训验证。用户未指定截图对应检查点，续训应固定用户选定的HighStep检查点直接resume，新进程才应用奖励。

2026-10-31最新HighStep应用户要求在17项上增加3项，共20项：hip_abduction_excess −.3，以默认0弧度为中心、零死区、.25弧度尺度平方，四腿分别计分；high_step_pitch −.5，正负俯仰超过3°后按8°尺度平方惩罚；hip_swing_coordination +.04，对有效完成并稳定落地的摆动奖励髋俯仰角幅及膝相对髋在机身坐标竖直幅度，20°/3厘米各饱和，两者各占一半。只在8N支撑且摆动期间至少两足承重、原主动高度有效落地条件、实际身体前进≥1厘米时结算一次；不单独给原地抖关节奖励，正常动作仍允许偏离0，不是硬限位。原17项（足高+.35/.08、15厘米目标）保持，45/325/12及其他任务配置未改。单个无物理张量轨迹检查通过：20项配置、零死区和水平参数、髋20°/膝3厘米饱和并只结算一次；未仿真或训练。指标为Metrics/hip_abduction_deviation_mean、Metrics/high_step_pitch_deg、Metrics/high_step_swing_hip_range_{leg}_deg、Metrics/high_step_swing_knee_vertical_range_{leg}_m。

+2026-10-31最新HighStep在15项基础项上新增两项独立主动抬升奖励，当前17项：active_lift_event +.35，在足完成有效摆动并稳定承重.16秒后结算 `min(主动峰/.15,1)^2`；active_lift_progress +.08，摆动期间仅按主动峰新增加高度/.15连续支付。主动峰是足底相对起脚足底的上升，不是相对世界地面高度；无过高奖励。资格为起脚前承重≥.16秒、起脚后其余足≥2足承重、离地.10～.36秒、足前移≥2.5厘米、稳定落地≥.16秒。静止、原地点脚、短支撑、落地未稳、全足腾空、失败和非有限不领；高度不与周期/后扫/收腿/姿态质量相乘。仍用基础评估有效循环条件，高度暂报告而不作为通过硬阈值；新增主动抬升及分足指标。6200仍直接resume，建议新运行名active_lift_6200，100更新、看6250/6299；45/325/12和其他任务保持。

2026-10-31主动抬升接入后，未按用户要求重跑完整HighStep回归。只执行两项新张量检查：主动8/12/15厘米事件分严格为比例平方、连续反馈累计为高度比；原地点脚、落地不稳定和短承重均无事件收益。当前配置解析为17项，model_6200读取后仍为45/325/12、iter6200。此前15项基础版本的101项检查及完整CPU恢复记录仅适用于本次改动前；报告artifacts/high_step_basic_validation.json已标注该区分。未启动物理场景、Viser、PPO或训练。

2026-10-31HighStep滑移/距离抬升最终84项定向通过（6.464秒）：test_high_step*.py及test_walking_audit.py，新增test_high_step_slip.py的19项。覆盖接触点v+ω×r/真实滚动、拖滑/法向过滤、8N/触地宽限、排序、累计滑移回程不能消除、软短支撑与硬门槛分离、缓存/局部重置/非有限、8/12/15平方分/过高衰减、距离公式与控制周期/超速/往返/额外摆动/不攒信用、纯弹跳/全腾空/失败及任务接口隔离。原测试夹具补接触pos/normal及线/角速度，轨迹速度与位置同步；旧13厘米对height_std依赖的断言改为相等，因为新评分下std只控制过高衰减。源7199 CPU严格resume/临时保存校验Actor/Critic/优化器/迭代7199/公共计数172944全部保持，SHA256 3170689f7ea12bde64f8c24144edad3e7a99be92b4cb3b000316f3bd2486babb前后不变；300轮固定CLI及源路径解析通过。Elevation配置/核心/净空、Jump配置、共享PPO五文件前后hash一致。没有物理环境、Viser、PPO或训练，未证明实际步态改善。

2026-10-31梅花桩输入扩维迁移：6项新定向检查与11项原Elevation/专项/Jump迁移恢复检查共17项通过，均为CPU张量和网络，不构造物理场景。真实Flat8700→`flat_8700_pretrained/model_0.pt`已核对原参数、60/56新增零列、源哈希不变、优化器/迭代/计数归零及严格resume；512环境/10000轮命令已tyro解析并解析到实际model_0。报告`artifacts/stepping_stones_flat8700_transfer_validation.json`；Actor/Critic随机输入最大绝对误差分别1.90735e-6/5.24521e-6。未仿真、Viser或PPO，未重新运行历史全量检查。

2026-10-31版本7最终195项定向检查通过（19.570秒）：原Elevation106项、四专项15项、HighStep55项及新test_elevation_functional.py的19项；未执行ElevationGeometryTests或整个test_elevation.py。新检查覆盖下阶真实抬升/地形净空分离、上阶提前越棱不双计高度、正负坡面切线不算抬升、踏面中心收益/同高末平台不造假边缘、九点实际盒/坡面法向/平移/前角提前净空、首次触地使用前帧速度、短接触末帧前结束仍锁存、事件积分与控制周期无关、缓存/局部重置/失败/非有限、单腿碰撞聚合及Jump旧公式、五任务接口隔离、报告按事件加权和缺事件null。旧106先通过、新首批15通过后补4项，最终聚合195无失败。真实固定地图model_0 CPU完整resume/临时保存校验Actor/Critic/优化器及迭代0/地图契约保持，新元数据7，仅预期奖励变化提示；源hash仍be58e94aa5082877b4bb7ea0dde344fe8b949d15f19b611b69430b7acdc4e568。未执行物理仿真、Viser、PPO或新训练，不能视为通过率验收。

2026-10-30专项拆分验证：`.venv/Scripts/python.exe -m unittest discover -s src/pointleg/tests -p test_elevation_specializations.py -q -b`，15项通过（4.464秒）。覆盖四项train/play配置、独立日志/配置对象、45/325/12配置与共享奖励保持、全量/局部重置只采目标方向、固定评估拒绝跨专项、下降出生高度、固定台阶变体与坡度独立晋级、专项课程指标、原混合采样保持、evaluate分派、八组训练/续训CLI解析。CPU仅构造网络与临时检查点，验证同任务迭代/计数/坡度课程恢复、跨任务resume拒绝而权重迁移成功、四实验目录独立、不覆盖已有迁移结果、旧混合检查点兼容、专项迁回混合、源文件哈希保持；无正式模型或报告输出。另106项既有定向回归通过（18.423秒），组合为`test_elevation_alignment/clearance/gait/support/fixed_stairs/retention`、`test_walking_audit`及`test_elevation.ElevationLogicTests/ElevationWalkingTests/ElevationTransferTests`，未执行GeometryTests或物理仿真。`python -m pointleg.run list`实际列出12个启用任务及Bridge占位。共121项不同检查，不等于新任务动力学或策略通过率验收。

2026-10-30HighStep平地纠正65项定向单元通过（4.590秒）：`test_high_step*.py`加`test_walking_audit.py`，新增10项`test_high_step_correction.py`。覆盖实际循环长承重/后扫质量提升、短触地/小推进/纯竖直/滑动降质、后滑不得放大、接触顺序/航向等价、驻足衰减与循环恢复、前进静止/往返无速度收益、静止指令正常站立跟踪、缓存/局部重置/失败/无效/腾空、参数及任务隔离/配置兼容。原目标高度和工作区硬编码断言同步为当前15厘米/相对配置边界；慢姿态单元验证共同屈腿不罚、前后均值失配受罚。真实model_15498 CPU严格resume及临时保存校验Actor/Critic/优化器完全保持、迭代15498/公共计数372240，源SHA256 `9c9879852f87b017a6e7155301d5e11b03d991c94a4127e16690dad4e9bf34b8`不变。命令仅解析并精确解析源路径；没有物理环境、Viser、PPO或新训练，也没有实际纠正成功证据。

2026-10-30版本6实际105项聚合通过（16.843秒），再补1项落地奖金比较通过（.563秒）；共106项不同检查，含新文件test_elevation_support.py的13项。聚合原七文件定向与Walking/Transfer，并新增无仿真的ElevationLogicTests；没有执行原生GeometryTests或整个test_elevation.py。覆盖稳定世界足/身体推进的后扫、短触地/小后扫/滑移/纯垂直抖动区别、坡面切线、滑出再滑回、后滑不得扩大信用、驻足速度过期与换步恢复、缓存/局部重置/失败、工作区前收后放、慢前后偏差/共同屈腿/交替相位/异高支撑/非有限、近距离随机出生及任务隔离、长支撑实际循环收益高于短触地。首次扩展跑93项只有浮点积分约2e−6误差，断言精度按轨迹累计误差调整；新姿态检查发现部分reset时其他环境失败掩码遗漏，已修复后通过。

另用XML和默认关节角纯刚体变换（未编译模型/积分）核对前足球面最前缘距根点.43910095米，最靠近入口出生时距立面约.26089905米，仅证明默认姿态静态间距，不涵盖动态/噪声。真实固定地图model_0 CPU加载/临时保存核对Actor/Critic/优化器及布局保持、奖励revision6/接近距离1.0采用，源hash仍be58e94aa5082877b4bb7ea0dde344fe8b949d15f19b611b69430b7acdc4e568。没有物理仿真、Viser、PPO或已改善策略结论。

2026-10-30版本5最终77项通过、17.788秒：聚合test_elevation_clearance/gait/alignment/fixed_stairs/retention、test_walking_audit，以及单独选取test_elevation.ElevationWalkingTests和ElevationTransferTests；未运行含原生物理ray/compile检查的GeometryTests或整个test_elevation.py。新增14项验证前进信用/速度质量、往返不重复、两足支撑/腾空屏蔽、同一步缓存/局部重置、失败完成无效掩码、非有限数据、地块平移/控制周期、8/12/15厘米评分、距离拆分不增加同质量循环收益、80%物理高度门槛、拖行/原地点脚拒绝、合成行走主要分项回报高于静止/拖行、评估60秒/显式覆盖及短停滞仍生效。组合回报仅七项主要反馈，不是物理总回报或策略验收。初版组合测试把奖励类当函数调用报错，已修正为调用已实例化项；补支撑门槛后旧速度用例缺支撑样本亦已更新，最终77均通过。

另在CPU只读加载真实highstep_fixed120_pretrained/model_0，临时保存后核对Actor/Critic张量完全相同、优化器保持、迭代/公共计数0、布局契约相同、45/325/12、奖励版本5/目标.15、低速与3000步回合；仅奖励变化提示。源SHA256 be58e94aa5082877b4bb7ea0dde344fe8b949d15f19b611b69430b7acdc4e568 前后相同。没有物理编译/积分、Viser、PPO更新、正式训练或已改善步态的结论。

2026-10-29回滚版本4并固定120毫米台阶：聚合`test_elevation_clearance.py`、`test_elevation_gait.py`、`test_elevation_alignment.py`、`test_elevation_fixed_stairs.py`、`test_walking_audit.py`共50项通过，3.186秒；额外单独运行`test_elevation.ElevationTransferTests`6项通过，0.338秒。新增5项覆盖训练/回放配置全部等高、上下六阶/出生高度、平台变体保留、成功失败不触发台阶课程、坡面课程独立、保存状态旧台阶帽窗口清理、奖励/指标回滚、评估明确固定高度和非法高度拒绝。加载检查包含旧布局revision2高度课程拒绝完整resume但允许仅加载权重；同地图仅奖励版本不同仍直接resume。历史净空/步态夹具显式用旧合成几何检验既有逻辑，新固定高度测试明确指定.12并核对真实任务配置。只构造配置、张量/几何与临时网络检查点，没有编译/积分物理、Viser或PPO；未运行整个含仿真的test_elevation.py，未做正式策略验收。

2026-10-29 Elevation版本4聚合`test_elevation_clearance.py`、`test_elevation_gait.py`、`test_elevation_alignment.py`、`test_elevation_posture.py`、`test_walking_audit.py`，57项定向配置/张量单元检查通过，39.261秒。新增姿态文件12项覆盖四腿相同低膝代价、正常足支撑排除、腿杆靠近真实立面、地块平移、20°上下坡、平地慢参考与障碍放宽、启动宽限、缓存/局部重置/非有限/失败掩码，以及髋摆幅分级饱和、四腿等价、真实落地一次结算、拒绝地面抖动/无前进/低抬腿和任务隔离。先前35项原净空/步态/纠偏与11项新增检查亦分别通过；最终57包含补充启动检查，不是重复累加数量。夹具仅构造配置和张量/地形几何，不编译或积分MuJoCo模型。未运行含原生物理检查的整个`test_elevation.py`、Viser、PPO或正式训练；不能据此声称策略学会了新动作。

2026-10-29改0.60秒目标、周期预算、高度宽度3厘米和收腿−0.2后，聚合`test_high_step*.py`与`test_walking_audit.py`，55项通过，1.461秒。新增5项`test_high_step_period.py`覆盖其他质量相同时快周期无每秒主循环收益优势、长等待预算封顶、0.6秒17厘米优于快而低的步态、15与17厘米区分增强、相位/最高速度所需15厘米落点兼容，以及非法周期权重/步长上限拒绝。既有事件夹具改为0.36秒支撑+0.24秒摆动、0.12米同足落点；超长摆动无效样本0.30→0.40秒，与新0.36秒上限一致。未运行物理初始化、仿真、Viser、PPO或全量回归；不声称新模型已学会目标。

2026-10-29紧凑收腿修正后，聚合`test_high_step*.py`与`test_walking_audit.py`共50项通过，1.555秒；初次48项通过后补充航向不变性和未承重空摆不伪造事件两项。新增`test_high_step_coordination.py`9项覆盖运动站姿归零/静止保持、高位远伸而非抬高扣分、低位/支撑排除、反序通道、髋/膝幅度与膝部位移、整机平移不冒充抬膝、航向旋转不变、局部重置/非有限/失效地面和任务接口隔离。将旧测试写死的抬腿0.30断言改为正奖励契约，保留用户当前源码0.34。无物理初始化、Viser、PPO、长训练或全量回归，不代表已经学会目标髋膝配合。

2026-10-28温和偏航与接触力约束后，聚合`test_high_step*.py`及`test_walking_audit.py`，41项通过，1.469秒。新增6项`test_high_step_contact_force.py`覆盖正常承重/阈值不罚、四腿相同且反序通道正确、末帧已离地仍读历史峰、力范数旋转不变/非有限安全、静止/转向/启动排除和任务/接口隔离；既有偏航比较按尺度9/瞬时权重−1更新。静态XML显式质量求和16.1557kg；没有模型物理加载、仿真、Viser、PPO或训练，不证明实际后足峰值已降低。

2026-10-28瞬时偏航−2.0、持续偏航尺度7度/秒后，执行`.venv/Scripts/python.exe -m unittest discover -s src/pointleg/tests -p 'test_high_step*.py' -q`，25项通过，1.383秒。增加偏航专项数值比较：相同持续误差时新/旧代价比约(10/7)^2，纯侧漂代价不变、正负偏航相同；瞬时偏航带权惩罚更强。将测试中旧抬腿0.24断言更新为用户实际0.30，未改回配置。不跑物理仿真、Viser、PPO或全量回归，实际偏航改善待用户续训。

2026-10-28持续漂移权重−1.0→−1.5后，执行现有`test_high_step_alignment.py`定向9项，全部通过，0.377秒；配置工厂同时确认新漂移权重−1.5、抬腿权重0.24及目标0.17米。仅为单参数配置与奖励单元验证，未重跑55项或全量、未创建物理环境/Viser、未训练新模型。此前55项结果对应前一权重版本。

2026-10-28二次HighStep纠偏后，通过`unittest.defaultTestLoader.discover`聚合`test_high_step*.py`、`test_walking_audit.py`、`test_translation_rewards.py`、`test_elevation_alignment.py`共55项，1.611秒。增加3项持续漂移回归：不同环境正负偏移均值为0仍逐个扣分、正常2.5Hz交替摇摆与死区允许、重复调用/局部重置/静止及无效值清空。其余52项再次通过；无物理积分、Viser、PPO或长训练，不声称右偏在实际策略中已消除。

2026-10-28 HighStep直行纠偏：`python -m unittest discover -s src/pointleg/tests -p 'test_high_step*.py' -q`通过21项（既有15项和新增6项）；另通过`unittest.defaultTestLoader.discover`聚合`test_walking_audit.py`、`test_translation_rewards.py`、`test_elevation_alignment.py`共31项。合计52项定向检查，覆盖侧漂左右等价及死区、偏航命令误差、单后腿外张与前足共同偏移、高抬腿不增加横向工作区代价、前后落点中心不互相抵消、四髋持续偏置/交替运动/重置和Flat配置隔离。只运行CPU张量与配置单元，没有创建物理环境、Viser、PPO或正式训练；没有重新运行旧324项全量。

2026-10-27 Viser零范围修复新增`test_velocity_gui.py`，通过`UV_CACHE_DIR=.uv-cache`下的`uv run --locked --no-sync python -m unittest discover -s src/pointleg/tests -p test_velocity_gui.py -q`执行4项，全部通过。使用实际HighStep play配置和模拟GUI句柄，验证零轴只读、单向符号、低于0.1的小范围、双向轴回调独立和三轴归零。没有启动Viser服务、初始化物理环境或执行仿真；不声称真实浏览器端已验收，也没有重新运行先前324项全量。默认uv缓存写入失败后改用项目内缓存，未安装依赖。

2026-10-27奖励审查修复后实际执行`.venv/Scripts/python.exe -m unittest discover -s src/pointleg/tests -q`，324项通过，21.644秒。包含10项`test_walking_audit.py`回归：真实配置的力坐标契约、小幅抬腿非零反馈、悬停不重复得分、对角接触优于同侧步态、障碍区放宽、失败周期计入验收分母、分足验收不能隐藏坏腿、评估速度、动作代价不饱和及接口隔离。另已执行HighStep15项、Elevation71项定向检查。只做单元/配置/数值检查，没有物理积分、Viser、PPO、长训练或已验收策略；旧测试中的人为世界Z力不能再冒充默认接触坐标输出。专项文档记录当前版本。

2026-10-27 HighStep目标由140改为170毫米后，重新执行同一`test_high_step.py`定向检查，15项通过；测试确认170毫米比分别140毫米、低抬腿和超高抬腿评分高，最大落脚位移仍140毫米。未运行任何仿真、PPO或完整回归。

最新验证约束：2026-10-27用户要求不再自动跑仿真；今后默认只做源码、配置和定向单元检查，除非用户另行明确要求。HighStep随后新增俯仰和四腿平均构型约束，实测`test_high_step.py`15项通过；没有重跑全量、仿真或PPO，下面的310项和96步报告均为姿态修改前的历史结果。

2026-10-27 HighStep：新增11项专项测试，点足全量310项通过；覆盖高度/周期评分、时步补偿、真实支撑、点地/驻足/长跨步/弹跳门控、接触排序、局部重置和4096环境真实命令采样。`tools/check_high_step.py --steps 96 --checkpoint-file pretrained/flat_9000_transfer/model_0.pt`完成4环境真实GPU诊断，45/325/12、数值有限和物理支撑通过；旧Actor此短样本没有记录到合格起脚后的完整循环，不能据此声称新步态已学会。报告`artifacts/high_step_check.json`，`policy_validation=false`。

从相同基础执行4环境、每轮8步、两次PPO更新并保存的调试运行位于`logs/rsl_rl/pointleg_high_step/2026-10-27_19-35-00_high_step_smoke`。这是训练/保存链路验证，不是正式训练或爬梯能力验证。后续对HighStep以0.15、0.20、0.25米/秒分别重复测试，检查四足周期、峰值、落点、支撑、滑移及实际前进。

2026-10-27梅花桩奖励调整：`.venv/Scripts/python.exe -m unittest discover -s src/pointleg/tests -p 'test_*.py' -q`实测282项通过，其中梅花桩23项；`tools/check_stepping_stones.py --steps 64`实测7环境覆盖2～8桩、105/381/12、真实支撑与有限观测/奖励通过，报告`artifacts/stepping_stones_reward_check.json`。首次GPU运行暴露旧`progress_ready`被替换为Python布尔值，修复并加入跨步/局部重置回归后重跑通过。未训练策略或进行正式成功率评估。

2026-10-27平台Jump入口：`pointleg evaluate PointLeg-Jump-v0 --checkpoint-file PATH --profile nominal --episodes-per-case 100 --output artifacts/jump_platform_nominal.json` 走 `evaluate_jump.py`，默认50种真实几何组合，`--final-only`只测两种满难度；robust保留物理扰动但出生姿态固定。历史 `--wall-index` 和330mm目标墙不再适用。已执行264项点足、16项Sim2Sim/导出测试、Jump 160步GPU、两次PPO更新、50用例各一次诊断和ONNX导出；调试成功率为0，不能作正式验收。具体证据见 `docs/JUMP_TRAINING.md` 和调整记录。

核对日期：2026-10-26。本页给出后续开发的验证入口。初始记忆整理只读资料；后续代码调整已实际执行回归与短仿真，结果见文末和调整记录。本轮记忆补录没有重新训练或重跑这些检查。

## 验证层次

| 检查 | 能证明什么 | 不能证明什么 |
|---|---|---|
| 配置读取、任务 list | 注册和配置构造成功 | 场景能仿真、策略有效 |
| 单元测试 | 对应几何或逻辑在测试条件下正确 | 长时间稳定、实机有效 |
| CPU `--check-model` | 模型和零动作控制链可运行 | 学会行走或越障 |
| 短步 GPU 仿真 | 指定场景短时数值、接触与接口正常 | PPO 更新有效或正式通过率 |
| `--debug` 训练 | 采样、PPO 更新与保存链路 | 策略学会任务 |
| 固定评估报告 | 指定模型、配置、用例下的结果 | 未覆盖方向、真实比赛或实机结果 |

## 回归入口

在工程根目录执行：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

根 `tests/test_suites.py` 只汇总 `src/pointleg/tests/` 与 `sim2sim/tests/`，不自动执行整个 `mjlab/tests/`。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\src\pointleg\tests -p test_stepping_stones.py -v
.\.venv\Scripts\python.exe -m unittest discover -s .\sim2sim\tests -v
```

框架目录使用 pytest；若修改了紧凑布局，额外运行其对应测试，并先确认项目环境具备 pytest：

```powershell
.\.venv\Scripts\python.exe -m pytest .\mjlab\tests\test_compact_terrain_layout.py -q
```

| 变更范围 | 优先查看的测试 |
|---|---|
| 机器人、动作顺序、电机 | `test_pointleg_model.py`、`test_pointleg.py`、`test_motor_spec.py` |
| Rough 课程与配置 | `test_rough_training.py`、`test_translation_rewards.py`、`test_turn_rewards.py` |
| 混合障碍与受阻抬脚 | `test_mixed_obstacles.py`、`test_obstacle_recovery.py` |
| 摆腿峰值统计与状态重置 | `test_swing_metrics.py` |
| 楼梯、坡面、跳跃、迁移 | `test_elevation.py` |
| Elevation侧漂、通道纠偏与四髋持续偏置 | `test_elevation_alignment.py` |
| 梅花桩 | `test_stepping_stones.py` |
| 紧凑地图 | `test_terrain_layout.py`、框架 `test_compact_terrain_layout.py` |
| PT/ONNX 与 CPU 控制链 | `sim2sim/tests/test_pointleg_sim2sim.py`、`test_pointleg_export.py` |

## 场景诊断

梅花桩七档真实仿真入口为 `.venv/Scripts/python.exe tools/check_stepping_stones.py --steps 64`，报告中的`policy_validation=false`表示它只检查接口、接触和短时数值，不是策略验收。默认报告保存在`artifacts/stepping_stones_reward_check.json`。

高程诊断入口见 `tools/check_elevation.py`，会实际创建仿真，不是只解析配置：

```powershell
.\.venv\Scripts\python.exe tools/check_elevation.py --steps 64
.\.venv\Scripts\python.exe tools/check_elevation.py --steps 16 --viser-gui
```

查看地形而不加载策略：

```powershell
.\.venv\Scripts\python.exe -m pointleg.run play PointLeg-Elevation-v0 --agent zero --num-envs 1 --viewer viser
```

`sim2sim/check_training.py` 还提供训练、恢复、导出和回放闭环检查；`--pose-only` 只是 CPU 姿态检查。执行前查看其 CLI 与 [B 类修复记录](../docs/B_FIXES.md)。

## 固定评估

```powershell
.\.venv\Scripts\python.exe -m pointleg.run evaluate PointLeg-Rough-v0 --checkpoint-file "模型路径\model_xxx.pt" --profile nominal --episodes-per-case 100 --output artifacts/rough_nominal.json
.\.venv\Scripts\python.exe -m pointleg.run evaluate PointLeg-Rough-v0 --checkpoint-file "模型路径\model_xxx.pt" --profile robust --episodes-per-case 100 --output artifacts/rough_robust.json

.\.venv\Scripts\python.exe -m pointleg.run evaluate PointLeg-Elevation-v0 --checkpoint-file "模型路径\model_xxx.pt" --profile nominal --episodes-per-case 100 --output artifacts/elevation_nominal.json
.\.venv\Scripts\python.exe -m pointleg.run evaluate PointLeg-Jump-v0 --checkpoint-file "模型路径\model_xxx.pt" --profile nominal --episodes-per-case 100 --wall-index 0 --output artifacts/jump_nominal.json
```

普通任务走 `evaluate.py`，Elevation/Jump 走 `evaluate_elevation.py`。nominal 关闭物理、重置和观测扰动；robust 保留随机化，二者都冻结课程。当前目标为每用例 nominal ≥90%、robust ≥80%。

通用评估种子为 `104729,130363,155921,181081,205759`；普通固定指令为 `(0.4,0,0)`，RoughMixed 为 `(0.25,0,0)`。报告包含 checkpoint 哈希、种子、地形、误差、进度、足滑、接触过载与能耗等。

通用固定评估主要检查正向通行，不覆盖完整全向步态验收；混合任务还需单独检查反向跨栏。Elevation 检查四类行走地形的五档；Jump 可用墙索引 0、1、2 分别检查单墙，并额外包含目标墙。正式验收前确认评估覆盖的实际几何等级，不能只读取逻辑等级。

梅花桩虽然会被 CLI 分发到通用 evaluate，但其 60 s 时限、七档课程、reset 事件与任务成功规则尚未被该评估器专门处理，不应套用上述通用结果宣称验收。

## 故障定位

| 现象 | 优先核对 |
|---|---|
| `No module named pointleg` | 当前 Python 是否为项目 `.venv`、包是否已安装；不要临时改搜索路径掩盖安装问题 |
| 任一命令在导入时失败 | 所有已启用任务的配置构造；注册发生于 `pointleg` 导入时 |
| 关节顺序异常 | XML 自然顺序、十二个关节名、动作目标顺序 |
| checkpoint shape 不匹配 | 点足与轮腿来源、梅花桩扩展观测、当前网络结构 |
| 高程续训缺课程或几何报错 | 是否应使用 `transfer`，是否跨任务、跨 warmup 或楼梯布局版本 |
| GPU 内存不足 | 显式降低环境数，核对 rollout、接触容量与附加射线开销 |
| contact / constraint 溢出 | 场景真实接触数及缓冲；特别检查满排圆环，不能直接忽略警告 |
| 修改参数后无变化 | 是否仍为旧训练进程、是否选错共享日志目录、是否已重新评估 checkpoint |
| 高度奖励与终止不一致 | `mdp/height.py` 的局部地面、扫描有效性、出生区域与模型姿态 |
| 梅花桩或跳跃漏掉短时触地 | 物理子步接触采集、接触数据字段、锁存与重置逻辑 |
| 转向或横移指标看似为零 | 对应指令是否实际被采样；条件指标无样本时也可能记零 |

## 记录实验的最小信息

记录日期、任务 ID、代码提交及未提交差异、完整命令、checkpoint 路径与 SHA256、地形和观测约定、随机种子、报告路径及失败原因。写明是配置检查、短步诊断、训练闭环还是正式评估；不能把历史文档里的测试通过数量当作当前代码结果。

## 本对话后续代码调整的实际验证

2026-10-27恢复兼容性修正：299项点足测试通过。只读加载真实Elevation `2026-10-27_08-36-41/model_2499.pt` 验证直接resume，Actor/Critic逐张量一致，迭代2499、累计步数60000、17项优化器状态及课程窗口/上限完整恢复，当前新奖励配置保留；仅奖励版本不同发提示，不拒绝恢复。未运行新的PPO更新、未覆盖检查点、未停止用户进程。任务/几何/课程实际不兼容检查仍有效。

2026-10-27最新Elevation“小步高净空”版本2：点足全量298项通过，含新增16项步态检查；Elevation 96控制步真实GPU检查通过，布局4×4、接口45/325/12保持。使用既有 `walking_pretrained_v1/model_0.pt` 严格迁移网络权重，输出 `gait_v2_check_20261027/model_0.pt`，再完成5环境两次PPO更新、有限损失和检查点保存。未启动正式长训练，不代表已经学会第三张参考图风格或通过最高台阶。新旧奖励及模型哈希见调整记录。

2026-10-27，Elevation二次纠偏和低摆腿净空代价：专项54项、全量246项点足测试通过；命令为 `.\.venv\Scripts\python.exe -m unittest discover -s src/pointleg/tests -p 'test_*.py' -q`，临时文件目录放在项目 `artifacts/test_tmp`。`tools/check_elevation.py --task PointLeg-Elevation-v0 --steps 64` 真实GPU检查通过，使用 `.venv/warp-diagnostics-cache`；验证4×4布局、45/325/12接口、观测奖励有限及物理支撑。测试覆盖局部地形参考、正常起落脚不连续误罚、上阶净空、支撑及立面区分、事件只结算一次、控制周期补偿、左右对称、状态重置和非有限输入。未启动正式长训练，不代表已改善新模型通过率。

同日用最新1000轮目录中的 `model_999.pt` 另跑5环境、160控制步旧Actor短回放：新代价有限，160次有效完成摆腿及峰值样本，平均峰值0.014182米，低于6厘米目标的事件160次，近立面足采样14个。使用临时 `python -c` 诊断，未改写检查点；模型路径和SHA256见调整记录。该统计是混合地形短采样，不是新模型正式成功率。

2026-10-26，Elevation纠偏调整后执行：

```powershell
uv --cache-dir ./.venv/uv-diagnostics-cache run --locked --no-sync python -m unittest discover -s src/pointleg/tests -p "test_*.py"
```

当时233项通过；只覆盖 `src/pointleg/tests`，不包含Sim2Sim和框架pytest全集。专项摆腿统计8项、Elevation纠偏6项分别通过。实际用 `tools/check_elevation.py --task PointLeg-Elevation-v0 --steps 64` 完成GPU检查，布局4×4、45/325/12接口、观测与奖励有限并检测到物理支撑；未做正式策略成功率验收。

摆腿统计另用旧 `model_3500.pt` 进行了5环境160控制步诊断，获得131个完成摆腿样本，临时TensorBoard事件文件写入并读回主曲线、四足及相对机身共6个即时标签。模型路径、哈希及各阶段验证结果见 [调整记录](08_change_log.md)。这些只是记录和运行链路验证，不证明足端已经稳定抬过完整高度轮胎。

### TensorBoard统计口径

- `Episode_Reward/*` 已含权重，回合累计值除最大回合时长；不能把权重当曲线数值，早结束也会改变幅度。
- `Episode_Metrics/*` 通常是时间均值；只有配置为 `reduce="last"` 的项取末值。`failure_*` 很小不等于回合失败率很低。
- `Episode_Termination/*` 是本次重置环境的原因计数，记录器还会平均这些值，不是百分比。
- `Episode_Metrics/effective_progress` 单位是米/秒；`Curriculum/terrain_levels/effective_progress` 是积分距离，单位米。
- 条件分段误差无样本时可能为0，要结合指令采样比例；Mixed的整体障碍成功均值也不是分地形、分等级正式通过率。
- `Metrics/swing_peak_height` 以米记录完成事件，0.18代表18厘米；无落足事件不填0。它与回合口径的同名统计不同，也不是相对障碍的最小净空。
- 角度沟通用度，已有带 `_deg` 或 `_deg_s` 的标签直接按度读取；未转换的原始角度或角速度需乘约57.3后再向用户解释。`Policy/mean_std` 是策略动作分布标准差，不是关节角度。


2026-11-01 08:12实际后台启动用户指定train_4命令：运行目录 `logs/rsl_rl/pointleg_high_step/2026-11-01_08-12-22_train_4`，从固定`2026-11-01_04-10-49_train_3_2/model_10198.pt`直接resume；控制台确认加载路径，已观察迭代10215且已保存model_10200.pt，新增20条逐足支撑轨迹指标已进入TensorBoard。10001次追加更新、间隔100、512环境，预期末次20198。启动器PID 4100，TensorBoard事件记录训练PID30180；进程在后台保留，由用户后续验收，不声称训练完成或轨迹已改善。首次受限后台启动未保留进程、无训练输出；随后在沙箱外隐藏启动成功，无重复训练实例证据。源SHA256 6e38e914384558557b5585e0dfb6a1842af9880d39d52697423dcaaee785931e；checkpoint接口45/325/12和优化器字段已核对、实际resume已执行。25项张量/配置、AST及diff --check通过；启动前未做独立物理测试。MuJoCo现有MULTICCD圆柱/盒接触警告未阻止训练。启动和运行证据见artifacts/train_4_launch.json、train_4_runtime.json、high_step_train_4_preflight.json，stdout/stderr路径见launch元数据。


2026-11-01 12:41实际启动tran_4_2，运行目录`logs/rsl_rl/pointleg_high_step/2026-11-01_12-41-56_tran_4_2`，uv启动器PID48076、事件训练PID28384。控制台确认加载原train_3_2/model_10198.pt，已观察迭代10210并写出model_10200.pt；超15厘米惩罚和逐足路程额度/超高量指标已进入TensorBoard，实际采用新版配置。512环境、10001次追加更新、每100次保存，预期末次20198。后台保留供用户验收；42项张量检查、接口/优化器字段/原模型哈希、CLI、AST与diff检查通过，未做独立回放或物理测试，不声明步态已改善。旧train_4已停并保留最后model_17100.pt。启动/运行/预检证据为artifacts/tran_4_2_launch.json、tran_4_2_runtime.json、tran_4_2_preflight.json。
# 2026-11-04 Stairs 足端卡滞恢复奖励

执行 `.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`：65项通过，含停滞触发、承重足/远离立面/下行排除、抬升越边有效落脚、重复计分与重置的张量检查。未运行物理仿真、Viser或训练，未验证恢复成功率。

2026-11-05 Stairs摆动关节速度惩罚：运行`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，66项通过；覆盖超阈值、边界、承重、不活跃和非有限值。五个相关Python文件py_compile通过；无仿真、训练或实机验证。

2026-11-05 Stairs下阶小腿接触惩罚：运行`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，67项通过；覆盖有效力、阈值、上行排除、失败状态及非有限值。未仿真或训练，未验证实际碰撞改善。

2026-11-05 Stairs前足支撑与前伸：`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，69项通过，覆盖前足双腾空宽限、单足恢复、正反方向前伸和下行排除；未仿真或训练。

2026-11-05 Stairs后腿相对机身越位：`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，70项通过，含有符号高低、机身俯仰旋转和失败状态；未物理仿真或训练。

2026-11-05 Stairs双前足失去支撑立即惩罚：`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，70项通过，覆盖首周期计罚、同周期重复读取、0.12秒饱和和单前足恢复；未仿真/训练。

2026-11-05 Stairs前足换步及下行小腿：`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，71项通过，覆盖提前起脚、稳定支撑后起脚、计时与部分重置、首次基础惩罚和0.80秒配置；无仿真或训练。

2026-11-06 Stairs前足0.20秒承重和后腿越线惩罚：`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，72项通过，覆盖0.10秒不足、0.20秒达到、后腿5度惩罚及原有复位；未仿真或训练。

2026-11-06 Stairs上行前足前伸：`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，72项通过，覆盖入口前1米的前伸、反向和下行排除；未仿真或训练。

2026-11-06 Stairs前足前伸阈值18厘米：`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，72项通过，覆盖18厘米阈值、24厘米超出评分及下行排除；未仿真或训练。

2026-11-06 Stairs前足过度前伸权重−1.5：`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，72项通过，含权重及阈值配置、方向和下行排除；未仿真/训练。

2026-11-07 Stairs右前腿髋摆20°/膝屈曲30°强惩罚：`.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'src/pointleg/tests'); s=unittest.defaultTestLoader.loadTestsFromNames(['test_stairs','test_slope','test_elevation_paired','test_elevation_fixed_stairs','test_elevation.ElevationLogicTests']); r=unittest.TextTestRunner(verbosity=1,buffer=True).run(s); sys.exit(not r.wasSuccessful())"`，74项通过，覆盖髋前摆20/30/40°与后摆、机身旋转、膝60/30/20/0°与反向弯折、失败及非有限输入。未运行物理仿真或训练。

2026-11-12梅花桩自由迈步基线执行 `.venv/Scripts/python.exe -B -m unittest pointleg.tests.test_stepping_stones pointleg.tests.test_stepping_stones_transfer pointleg.tests.test_pointleg -q -b`，54项CPU测试通过。覆盖10项权重、自由过桩、20 ms接触窗、同控制步触地失败、腾空时间积分、终点连续支撑、观测和临时检查点转移。未执行物理步进、Viser、训练或实际检查点回放。

