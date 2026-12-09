# Level 3 · RL + MPC

几何规划生成目标速度，Q-learning 选择巡航倍率，速度 MPC 计算加速度请求，神经网络跟踪器输出姿态和推力指令。此版本按完赛率优先、再看圈速选取。

## 运行

在仓库根目录执行：

```bash
pixi run python scripts/sim.py --config level3_attitude.toml --render=True
```

[controller.py](../lsy_drone_racing/control/level3_hybrid/controller.py) 保存验证时的控制器参数。[level3_attitude.toml](../config/level3_attitude.toml) 保存随机 Level 3 仿真配置。MPC 使用六个 0.1 秒预测步，控制代价权重为 0.016。以种子 114301–114324 验证，24 场全部完赛，完赛平均 11.87 秒，最快 9.10 秒。

## 权重和训练参数

| 文件 | 用途 | 训练参数 |
|---|---|---|
| `pace_q_responsive.npy` | 8×4 Q 表，选择四种巡航倍率 | 随机 Level 3 仿真 64 场，种子 86401–86464，训练时 MPC 控制代价权重 0.02。每 0.3 秒决策一次，倍率为 1.00、0.88、1.10、1.20。折扣因子 0.98，探索率为 max(0.10, 0.55 × (1 − 回合索引/64))，学习率为 0.5 / 访问次数^0.35。每过一道门奖励 3，扣除耗时秒数，完赛奖励 8，未完赛扣 12。 |
| `tracker_combined.npz` | 神经网络速度跟踪器 | 从 `tracker_cruise.npz` 初始化。监督模仿训练，仿真种子 77101–77116，13,563 个样本。Adam 学习率 0.0002，批大小 256，更新 4,000 次，损失为均方误差。 |

实机部署入口使用 `--config level3_attitude.toml`。启动前按实验室流程确认配置中的无人机 ID、无线频道和赛道设置。
