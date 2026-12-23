# 12 自由度纯点足强化学习训练与开发

当前开发对象是每条腿三个关节、无驱动轮的四足机器人。业务代码位于 `rc_mjlab/src/27_pointleg/`，使用本地 MJLab 和 RSL-RL PPO 进行端到端训练。

截至 2026-10-19，Python 侧与球形点足 XML 已完成接口对接，19 项业务和模型回归测试通过，并通过 GPU 单环境步进检查：Actor 45 维、Critic 325 维、动作 12 维。每个足端球半径为 25 mm、质量为 80 g，小腿采用直接嵌入球足的长方体结构，原轮端外壳和短接杆不再加载；包含底部三轴测力 site 和球面接触力传感器。尚未验证训练收敛和点足 Sim2Sim，初始姿态、PD 增益和高度阈值仍需结合实物重新标定。

## 开发范围与目录

点足业务代码以 `27_pointleg` 外层文件为准。原 `src/robot/` 轮足工程及其归档独立保留，不向其中同步点足改动；`27_pointleg/robot/` 内层副本不参与当前独立入口的加载，也不作为后续开发的同步目标。`mjlab/` 是底层框架，点足适配放在业务层完成。

```text
train/
├── README.md
└── rc_mjlab/
    ├── src/
    │   ├── 27_pointleg/
    │   │   ├── run.py                 独立启动入口
    │   │   ├── __init__.py            点足任务注册
    │   │   ├── robot_cfg.py           XML 路径、关节名称、PD、初始姿态、碰撞
    │   │   ├── config/
    │   │   │   ├── env_cfgs.py        观测、动作、奖励、重置、终止、随机化
    │   │   │   └── rl_cfg.py          PPO 网络、超参数、实验名称
    │   │   ├── mdp/                  自定义动作、奖励、终止、指令、课程
    │   │   ├── terrains/             自定义障碍地形
    │   │   ├── rsl_rl/               备用 HIM 算法与包装器
    │   │   ├── tests/test_pointleg.py 无 XML 回归测试
    │   │   ├── tests/test_pointleg_model.py 模型与传感器回归测试
    │   │   └── robot/                历史内层副本，当前入口不使用
    │   └── robot.zip                 原轮足归档
    ├── mjcf/                         现有模型与网格；点足默认路径为 pointleg.xml
    ├── mjlab/                        本地训练框架
    ├── logs/rsl_rl/                  默认训练日志与 checkpoint 输出位置
    ├── sim2sim/                      原轮足策略回放与部署工具
    ├── mujoco_sim/                   原有独立仿真分析工具
    ├── tools/nav_tools/              原有地图、航点和导航工具
    ├── pyproject.toml
    └── uv.lock
```

`sim2sim/`、`mujoco_sim/`、导航工具和根目录已有 `.pt/.onnx` 模型仍按原轮足工程理解，不能据此认定它们已经适配点足。模型 checkpoint 的变化也不等同于软件架构变化。

## 启动位置与任务

以下命令均在 PowerShell 中执行，工作目录统一为 `rc_mjlab`，使用已配置好的 `.venv`，无需先激活虚拟环境：

```powershell
Set-Location "E:\OneDrive\Desktop\RC_WheelLeg-main\05_software\train\rc_mjlab"
```

| 任务 | 用途 | 实验名称与日志子目录 |
| --- | --- | --- |
| `PointLeg-Flat-v0` | 平地站立、速度跟踪与基础行走 | `pointleg_flat` |
| `PointLeg-Rough-v0` | 楼梯、随机地形与障碍训练 | `pointleg_rough` |
| `PointLeg-Crawl-v0` | 低机身匍匐与低杆地形 | `pointleg_crawl` |

点足任务统一通过 `src/27_pointleg/run.py` 启动。它将外层业务代码加载为 `pointleg` 包，同时避免该目录的私有 `rsl_rl/` 遮蔽虚拟环境中安装的 RSL-RL。不要把 `src/27_pointleg` 直接加入 `PYTHONPATH`，也不要用旧的 `train Robot-*-v0` 命令代替点足入口。

## 不启动训练的检查

先列出任务并运行回归测试；模型测试会编译现有 XML 并做短时 CPU 仿真，不会启动训练：

```powershell
.\.venv\Scripts\python.exe -B .\src\27_pointleg\run.py list
.\.venv\Scripts\python.exe -B -m unittest discover -s .\src\27_pointleg\tests -v
```

任务列表应包含上述三个 `PointLeg-*` 任务。业务测试覆盖配置参数、实际观测函数维度、重置高度、高台高度不变性、关节映射、IIR 滤波、独立动作延迟、部分环境重置和软限位裁剪。模型测试覆盖关节数量、球体尺寸和质量、训练初始姿态、三轴测力以及接地和离地触觉响应；这些检查不代表策略已经收敛。后续单独开发业务代码且未提供模型时，可使用 `-p test_pointleg.py` 只运行原 13 项业务测试。

查询训练和回放参数也不需要 XML：

```powershell
.\.venv\Scripts\python.exe -B .\src\27_pointleg\run.py train PointLeg-Flat-v0 --help
.\.venv\Scripts\python.exe -B .\src\27_pointleg\run.py play PointLeg-Flat-v0 --help
```

当前安装配置仍含旧的 `robot` 任务入口。如果原 `src/robot/` 未展开，启动时可能打印 `Failed to load task package 'robot'` / `No module named 'robot'`。该警告与点足任务的独立注册分开判断：以三个点足任务是否列出、测试是否通过以及进程退出状态为准，不为消除警告而覆盖原工程。

## XML 路径与模型对接

默认点足模型路径为 `rc_mjlab/mjcf/pointleg.xml`，它包含完整模型，`scene.xml` 直接引用该文件。原始轮足 XML 保存在 `wheelleg.xml.bak`，当前点足入口不依赖 `wheelleg.xml`。小腿不再引用带轮端外壳的 `*_knee_Link.STL`，其可视与碰撞几何均由直杆构成，杆端直接到达球心，足端位置保持不变。小腿质量沿用 `0.6965 kg`，质心和惯量按均匀杆体近似重新计算；该近似仍需按实物标定。

每足的 `*_foot_site` 位于球体局部坐标的底部，`*_foot_force` 输出该 site 坐标系下的三轴连接力；`*_foot_contact_site` 覆盖球面接触区域，`*_foot_touch` 输出非负的接触法向力。连接力会受到足端惯性和重力影响，不能直接等同于地面法向力。MJLab 会自动包装 XML 传感器，例如 `env.scene['robot/fl_foot_force'].data` 为 `(num_envs, 3)`，`env.scene['robot/fl_foot_touch'].data` 为 `(num_envs, 1)`；它们没有自动加入策略观测。

XML 的 `stand` 关键帧用于独立查看模型。训练加载时会清除 XML 执行器和关键帧，再由 Python 的执行器配置及各任务 `init_state` 重建，避免站立姿态覆盖匍匐姿态。碰撞配置仅选择 `*_collision` 几何体，视觉网格和可视球体不参与接触。

模型放在其他位置时，在启动进程之前设置绝对路径，将下面示例替换为已经完成的模型：

```powershell
$env:POINTLEG_XML = "D:\models\pointleg.xml"
Test-Path -LiteralPath $env:POINTLEG_XML
```

`Test-Path` 应返回 `True`。路径在 `robot_cfg.py` 导入时读取；进程启动后再修改环境变量不会更新已经加载的配置。恢复默认路径时执行：

```powershell
Remove-Item Env:POINTLEG_XML -ErrorAction SilentlyContinue
```

后续迁移点足业务目录时，连同外层 `run.py`、配置、MDP、地形和测试一起迁移；保持包内相对导入关系，通过新的 `run.py` 路径启动，并重新设置 `POINTLEG_XML`。入口测试完成不表示依赖环境也已随目录迁移。

### XML 完成后必须核对的接口

关节自然顺序必须与 `robot_cfg.py` 的 `LEG_JOINT_NAMES` 一致，且模型中恰好有这 12 个腿关节：

| 腿顺序 | 髋外展 | 髋俯仰 | 膝关节 |
| --- | --- | --- | --- |
| `fl` | `fl_hip_abduction_joint` | `fl_hip_pitch_joint` | `fl_knee_joint` |
| `fr` | `fr_hip_abduction_joint` | `fr_hip_pitch_joint` | `fr_knee_joint` |
| `rl` | `rl_hip_abduction_joint` | `rl_hip_pitch_joint` | `rl_knee_joint` |
| `rr` | `rr_hip_abduction_joint` | `rr_hip_pitch_joint` | `rr_knee_joint` |

- [ ] 核对关节名称、自然排列顺序、旋转轴和正方向；实际位置动作类会拒绝数量或顺序不匹配的模型。
- [ ] 核对机身 body：`base_link`，对应 `BASE_BODY_NAME`。
- [ ] 核对足端 body：`fl_foot_Link`、`fr_foot_Link`、`rl_foot_Link`、`rr_foot_Link`，对应 `FOOT_BODY_NAMES`。
- [ ] 核对腿杆 body：接触传感器仍匹配 `.*_hip_abduction_Link`、`.*_hip_pitch_Link`、`.*_knee_Link`，命名不同时同步调整业务配置。
- [ ] 核对球底测力 site：`fl_foot_site`、`fr_foot_site`、`rl_foot_site`、`rr_foot_site`。主训练接触检测仍使用 body，XML 测力与触觉传感器独立读取；如需加入观测或奖励，应显式配置并重新检查维度。
- [ ] 单独核对足端 geom 名称是否匹配 `.*_foot_Link.*`；body、site、geom 名称是不同接口，body 匹配不代表 geom 已匹配。
- [ ] 核对地形使用 geom group `0`，机器人几何体使用其他 group。高度扫描仅检测 group `0`，不能让射线把腿或足端当成地面。
- [ ] 核对 XML 关节限位与默认角度，以及软限位因子 `0.95`、硬限位内侧安全裕量 `0.02 rad` 是否合适。
- [ ] 核对质量、惯量、碰撞形状、摩擦、足端 `condim=3`、接触优先级和碰撞掩码。
- [ ] 核对电机 PD 与扭矩上限；当前 `Kp=50`、`Kd=1.5`、`17 N·m` 均为待标定参数。`MAX_JOINT_VEL=13` 目前只是常量定义，不等于已实施速度硬限幅。
- [ ] 核对站立高度 `0.42 m` 和站立关节角 `0 / 0.550 / -1.125 rad`；匍匐姿态单独标定，不能仅根据代码中的角度认定不会穿模。
- [ ] 验证 `base_height_sensor` 正下方射线能命中当地地面，机器人正常站在高台上不会因世界坐标变高而终止。

## XML 就绪后的运行流程

先检查零动作下的姿态与接触。零动作表示保持配置中的默认关节角，不是给电机零扭矩：

```powershell
.\.venv\Scripts\python.exe .\src\27_pointleg\run.py play PointLeg-Flat-v0 --agent zero --num-envs 1 --viewer native
```

确认关节方向、支撑姿态、足端接触和高度终止没有异常后，再做少量环境的一轮训练检查：

```powershell
.\.venv\Scripts\python.exe .\src\27_pointleg\run.py train PointLeg-Flat-v0 --env.scene.num-envs 16 --agent.max-iterations 1 --agent.logger tensorboard --agent.upload-model False
```

上述命令只用于发现建模或训练接口错误，不用于判断步态是否收敛。正式平地训练可以恢复配置中的迭代次数，并按显存情况设置环境数量：

```powershell
.\.venv\Scripts\python.exe .\src\27_pointleg\run.py train PointLeg-Flat-v0 --agent.logger tensorboard --agent.upload-model False
```

复杂地形和匍匐任务使用各自入口；初次运行默认从头训练：

```powershell
.\.venv\Scripts\python.exe .\src\27_pointleg\run.py train PointLeg-Rough-v0 --agent.logger tensorboard --agent.upload-model False
.\.venv\Scripts\python.exe .\src\27_pointleg\run.py train PointLeg-Crawl-v0 --agent.logger tensorboard --agent.upload-model False
```

默认训练配置为 2048 个环境，平地上限 10000 次迭代，复杂地形和匍匐上限 20000 次迭代；这不是对当前显存可用量或收敛速度的保证。上面的入口验证使用本地单 GPU 路径，多进程或多 GPU 运行仍需单独验证包加载。

日志默认位于 `rc_mjlab/logs/rsl_rl/<experiment_name>/<运行时间>/`，checkpoint 文件名为 `model_<迭代数>.pt`。TensorBoard 查看命令：

```powershell
.\.venv\Scripts\python.exe -m tensorboard.main --logdir .\logs\rsl_rl
```

回放点足 checkpoint 时，将路径替换为实际文件；当前参数名称是 `--checkpoint-file`：

```powershell
.\.venv\Scripts\python.exe .\src\27_pointleg\run.py play PointLeg-Flat-v0 --checkpoint-file "E:\你的日志目录\model_100.pt" --num-envs 1 --viewer native
```

旧轮足策略的动作和观测接口与点足不同，不能直接作为点足 checkpoint 使用。点足任务之间续训或迁移时，也应先确认模型、关节顺序、观测布局和网络配置兼容，并通过 `train <任务> --help` 核对 resume 参数。

## 当前训练接口与开发约定

当前默认路径为 MJLab 自带的环境、包装器和 RSL-RL PPO runner。`rsl_rl/` 下的 HIM 实现及 `him_mjlab_vec_env_wrapper.py` 是备用链路，修改它们不会自动影响默认训练。

策略根据观测直接输出 12 个关节位置增量动作，由延迟、低通、位置缩放和 PD 控制链路执行。`mdp/gait_generator.py` 当前没有接入观测、奖励或动作，端到端训练无需调用它。

| 接口 | 当前配置 |
| --- | --- |
| Actor 单帧观测 | 45 维：角速度 3、重力投影 3、速度指令 3、关节位置 12、关节速度 12、上一动作 12 |
| Critic 单帧观测 | 325 维：Actor 45、机身线速度 3、四足接触 4、高度扫描 273 |
| 动作 | 12 维位置增量；髋外展缩放 `0.125 rad`，其余关节缩放 `0.25 rad` |
| 动作范围 | 高斯策略没有固定的正负一边界，最终位置目标裁剪到模型关节软限位 |
| 控制周期 | 仿真步长 `0.005 s`，`decimation=4`，控制频率 `50 Hz` |
| 动作滤波 | 一阶 IIR，截止频率 `5 Hz`，按环境采样 `0～2` 个控制步的延迟 |
| 高度终止 | 站立任务离地高度 `0.18～0.65 m`，匍匐任务 `0.10～0.38 m`；无有效地面命中也终止 |

上述维度以当前 12 关节模型接口和 `21 × 13` 高度扫描网格为前提。改变观测项或扫描分辨率后，需要重新检查维度与 checkpoint 兼容性；默认训练不使用 HIM 的历史观测拼接。

| 要调整的内容 | 主要修改位置 |
| --- | --- |
| 模型路径、关节/body/site 名称、PD、默认角度、碰撞参数 | `src/27_pointleg/robot_cfg.py` |
| 观测、动作缩放、传感器、reset、奖励权重、done、域随机化 | `src/27_pointleg/config/env_cfgs.py` |
| 网络、学习率、PPO 参数、迭代次数、实验名称 | `src/27_pointleg/config/rl_cfg.py` |
| 位置动作滤波、延迟、关节校验和裁剪 | `src/27_pointleg/mdp/lowpass_actions.py` |
| 自定义奖励和诊断指标 | `src/27_pointleg/mdp/rewards.py` |
| 关节或高度终止函数 | `src/27_pointleg/mdp/terminations.py` |
| 速度命令与课程学习 | `src/27_pointleg/mdp/commands.py`、`curriculums.py` |
| 障碍地形 | `src/27_pointleg/terrains/competition_terrains.py` |
| 任务名称与注册 | `src/27_pointleg/__init__.py` |
| 无 XML 回归检查 | `src/27_pointleg/tests/test_pointleg.py` |
| 球足模型与传感器回归检查 | `src/27_pointleg/tests/test_pointleg_model.py` |

调整环境时注意 `_make_base_env_cfg()` 与各任务函数的覆盖顺序，后面的赋值或 `pop()` 会改变先前配置。例如 Rough 的 `base_height_l2` 权重当前为 `0.0`，只修改其目标高度不会产生训练奖励；应核对最终生效的配置。`pose_range['z']` 是相对默认根位置的偏移，不应把期望绝对高度重复填写进去。

每次修改动作、观测、reset 或 done 后，先运行回归测试；XML 就绪后再做单环境姿态检查与少量环境训练。新增实验使用独立实验名和日志目录，并记录模型、代码、奖励与课程参数，避免混淆旧轮足权重和点足权重。

## 依赖环境与历史资料

当前本机回归检查使用 Python `3.12.2`、PyTorch `2.11.0+cu128`、MuJoCo `3.12.1.dev975126947`、MJLab `1.4.0`、RSL-RL `5.4.0`。这些是本次检查环境的记录，不是要求自动升级到的版本；迁移机器后以实际依赖和运行验证为准。

依赖来源与锁定配置见 [`rc_mjlab/DEPENDENCIES.md`](rc_mjlab/DEPENDENCIES.md)、[`rc_mjlab/pyproject.toml`](rc_mjlab/pyproject.toml) 和 [`rc_mjlab/uv.lock`](rc_mjlab/uv.lock)。已有 [`rc_mjlab/README.md`](rc_mjlab/README.md) 与依赖说明仍含轮足历史入口，点足启动命令以本文件为准。本次文档更新不改动依赖锁文件和原轮足工程。

### 原轮足归档沿革

原工程为 16 自由度轮足训练与 Sim2Sim 项目，归档记录到 `v0.8.1`，比赛训练架构沿用 `v0.6.0`。原根目录 `model_rough.pt` 与 `model_6800.onnx` 属于轮足策略，后者为比赛最终使用的 Rough 策略。历史快照沿用 Git Tag 管理，不继续复制 `old`、`new`、`final` 目录。

- 相对 `v0.3.0`，原归档更新 MJCF 质量与惯性参数，mjlab 上游基准由 `00409797` 调整至 `40f8d93e`，机械 CAD 未变。
- 相对 `v0.4.0`，原训练环境曾扩大重力噪声、动作延迟和域随机化，并增加腿部质量随机化与连续扰动；这些历史数值不直接作为当前点足默认值。
- `v0.6.0` 转向比赛优化，加入分轴速度跟踪、自适应指令课程、障碍课程、楼梯约束和诊断；详见 [`training_evolution.md`](../../01_doc/training_evolution.md)。
- `v0.7.0` 增加独立 MuJoCo 工具，见 [`mujoco_sim/README.md`](rc_mjlab/mujoco_sim/README.md)。
- `v0.8.0` 归档后期 Sim2Sim 增量与比赛 Rough ONNX，见 [`sim2sim/README.md`](rc_mjlab/sim2sim/README.md)。
- `v0.8.1` 补充导航打点工具和抽样 PCD，见 [`nav_tools/README.md`](rc_mjlab/tools/nav_tools/README.md)。
