# SuperMimic 单卡复现实验

在一张 RTX A6000 上从头联合训练 Unitree G1 的世界模型与动作跟踪策略。第 9,350 次迭代保存的同一组权重在 MuJoCo 中从首帧连续完成两条 50 Hz LAFAN1 动作。训练使用 512 个并行环境，随机种子为 42，约用 52 分钟。

[20 秒走跑演示](media/supermimic-g1-demo.mp4) · [两段完整评测录像](https://github.com/keyao0121/supermimic-repro/releases/tag/g1-walk-run-9350) · [策略与世界模型权重](gait-tracking/checkpoint-9350)

| 训练动作 | 连续控制步数 | 完成时长 | 关节角 RMSE | 骨盆水平终点偏差 |
|---|---:|---:|---:|---:|
| 走路 · walk1_subject5 | 13,065 | 261.30 秒 | 0.1381 rad | 1.32 米 |
| 跑步 · run1_subject5 | 11,890 | 237.80 秒 | 0.1684 rad | 2.67 米 |

两个回合都关闭自动重置，唯一终止项为动作最后一帧的 `motion_end`。视频按各自的轨迹跟拍，表中终点偏差在仿真世界坐标下计算。结果覆盖这两条训练动作、一个固定种子。[各检查点评测](gait-tracking/evaluations.json)

## 重新评测

初始化两个固定版本的官方子模块，按[环境配置记录](实验记录.md)安装依赖并取得两条动作文件。然后在仓库根目录运行，输出目录请使用一个新路径。

```bash
git submodule update --init
(cd gait-tracking/checkpoint-9350 && shasum -a 256 -c SHA256SUMS)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 runtime/venv/bin/python gait-tracking/evaluate.py gait-tracking/checkpoint-9350 --motion-dir motions --output evaluation-9350
```

第 9,350 次迭代使用 `SuperMimic-GenCoord-G1`，两个网络的隐藏层分别为 actor `512/512/256` 和 dynamics `768/768/512`，策略展开长度为 24，世界模型预测长度为 8。完整录像来自服务器 CPU 重新加载该权重后的评测。发布附件含逐帧仿真轨迹及 SHA-256 清单。

## 早期短训记录

首次短训进行了 201 次训练迭代、32 个并行环境，共采集 6,432 个环境步。

| 动作 | 参考时长 | 首次提前终止 | 关节 RMSE |
|---|---:|---:|---:|
| 走路 | 261.30 秒 | 0.90 秒 | 0.4824 rad |
| 跑步 | 237.80 秒 | 0.90 秒 | 0.4886 rad |

两条动作都在起始站姿阶段触发骨盆高度误差阈值，完整完成 **0/2**。服务器和另一台机器独立评测的终止步数一致。此次短训验证了训练、权重保存和评测流程，论文级跟踪表现仍待复现。

[对照回放](media/a6000-evaluation.mp4) · [详细实验记录](实验记录.md) · [服务器评测](server-eval/evaluation.json) · [短训权重](run/logs/SuperMimic-GenCoord-G1/2026-11-30_18-38-10)

[短训启动脚本](gpu_smoke.sh) · [CPU 短训实验包](cpu-baseline/experiment.zip) · [SuperMimic 官方项目](https://supermimic.github.io/) · [G1 动作数据来源](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main/g1)
