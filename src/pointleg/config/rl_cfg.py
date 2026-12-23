"""
rl_cfg.py — PPO 训练算法与运行器配置

【模块定位】
本文件存放各个任务对应的 PPO 训练超参、网络结构、训练流程配置。
只定义“怎么训练”，环境状态、地形、奖励函数在 env_cfgs 中定义。
各个任务启动时，选择对应的 *ppo_runner_cfg 传给训练入口。

【继承关系】
rough_ppo_runner_cfg 是基础模板，定义 Actor / Critic 网络、PPO 基础超参。
其余任务配置默认继承它，按需覆盖实验名、gamma、学习率、特殊 runner 等字段：
    rough_ppo_runner_cfg（基础模板）
    ├── flat_ppo_runner_cfg        平地行走
    ├── high_step_ppo_runner_cfg   高台/高台阶
    ├── tire_ppo_runner_cfg        轮胎阵列地形
    ├── crawl_ppo_runner_cfg       匍匐姿态
    ├── elevation_ppo_runner_cfg   高程越障（楼梯、起伏地形等）
    ├── bridge_ppo_runner_cfg      独木桥
    └── stepping_stones_ppo_runner_cfg 梅花桩（自定义 PPO runner）

【核心超参要点】
hidden_dims=(512,256,128)：三层 MLP，Actor、Critic 结构一致，ELU 激活。
obs_normalization=False：观测已经在环境侧做缩放，不再叠加在线归一化，便于调试。
distribution_cfg：高斯连续动作，log_std 形式保证标准差为正、梯度稳定。
entropy_coef：探索强度。常规流程：首轮 0.003，后续微调降到 0.001 / 0.0008，抑制动作抖动。
schedule="adaptive"：基于 KL 散度自适应调整学习率，防止策略更新崩坏。
gamma：回报折扣。长时序任务（梅花桩、高程越障）适当加大，让策略更看重远期收益。
num_mini_batches、num_learning_epochs：配合 rollout 缓冲区大小一起调整，控制梯度噪声。
save_interval：每隔若干迭代保存 checkpoint，方便中断续训、评估和部署。
"""

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def flat_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """
    平地环境 PPO 训练配置
    继承 rough_ppo_runner_cfg，仅修改实验名称与最大迭代次数。
    平地任务收敛快，设置较小 max_iterations，避免后期策略抖动。
    返回：PPO 运行器配置实例，用于平地步态训练。
    """
    cfg = rough_ppo_runner_cfg()
    cfg.experiment_name = "pointleg_flat"  # 日志、模型保存目录名称
    cfg.max_iterations = 10_000            # 平地任务最大迭代轮次
    return cfg


def high_step_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """
    高台/高台阶训练配置
    继承平地配置，保留网络与训练基础参数，独立日志区分实验。
    返回：PPO 运行器配置实例。
    """
    cfg = flat_ppo_runner_cfg()
    cfg.experiment_name = "pointleg_high_step"
    cfg.logger = "tensorboard"
    cfg.upload_model = False
    return cfg


def rough_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """
    PPO 基础模板（公共配置）
    定义 Actor、Critic 网络结构、PPO 基础超参、rollout 与保存策略。
    所有常规任务默认继承此配置，按需覆盖字段。
    返回：完整 PPO on-policy 运行器配置。
    """
    return RslRlOnPolicyRunnerCfg(
        # Actor 策略网络
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "log",
            },
        ),
        # Critic 价值网络，与 Actor 结构对齐
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
        ),
        # PPO 算法核心参数
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.003,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=8.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="pointleg_rough",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=20_000,
    )


def tire_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """
    轮胎阵列地形训练配置
    继承基础模板，仅修改实验名，独立保存日志与模型。
    返回：PPO 运行器配置实例。
    """
    cfg = rough_ppo_runner_cfg()
    cfg.experiment_name = "pointleg_tire_array"
    return cfg


def crawl_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """
    匍匐姿态训练配置
    继承基础模板，仅修改实验名称。
    返回：PPO 运行器配置实例。
    """
    cfg = rough_ppo_runner_cfg()
    cfg.experiment_name = "pointleg_crawl"
    return cfg


def elevation_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """
    高程类越障基础配置（楼梯、起伏地形）
    调大 gamma 以重视长时序推进收益，降低学习率让训练更稳。
    返回：PPO 运行器配置实例。
    """
    cfg = rough_ppo_runner_cfg()
    cfg.experiment_name = "pointleg_elevation"
    cfg.algorithm.gamma = 0.995
    cfg.algorithm.learning_rate = 3.0e-4
    return cfg

def bridge_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """
    独木桥训练配置
    继承基础模板，独立实验名称区分日志。
    返回：PPO 运行器配置实例。
    """
    cfg = rough_ppo_runner_cfg()
    cfg.experiment_name = "pointleg_bridge"
    return cfg


def stepping_stones_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """
    梅花桩训练配置
    使用自定义 SteppingStonesPPO runner，大幅提高 gamma 强化远期落脚收益，降低学习率。
    clip_actions 限制动作输出范围。
    返回：PPO 运行器配置实例。
    """
    cfg = rough_ppo_runner_cfg()
    cfg.experiment_name = "pointleg_stepping_stones"
    cfg.algorithm.class_name = "pointleg.rsl_rl.runners.stepping_stones_runner:SteppingStonesPPO"
    cfg.clip_actions = 10.0
    cfg.algorithm.gamma = 0.9995
    cfg.algorithm.learning_rate = 3.0e-4
    return cfg
