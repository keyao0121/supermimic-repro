# SuperMimic 单卡复现实验

在一张 RTX A6000 上，从头联合训练 Unitree G1 的世界模型和动作跟踪策略，并在两条 LAFAN1 动作上重新加载权重评测。201 次训练迭代、32 个并行环境，共采集 6,432 个环境步。

| 动作 | 参考时长 | 首次提前终止 | 关节 RMSE |
|---|---:|---:|---:|
| 走路 | 261.30 秒 | 0.90 秒 | 0.4824 rad |
| 跑步 | 237.80 秒 | 0.90 秒 | 0.4886 rad |

两条动作都在起始站姿阶段触发骨盆高度误差阈值，完整完成 **0/2**。服务器和另一台机器独立评测的终止步数一致。此次短训验证了训练、权重保存和评测流程，论文级跟踪表现仍待复现。

[对照回放](media/a6000-evaluation.mp4) · [详细实验记录](实验记录.md) · [服务器评测](server-eval/evaluation.json) · [最终权重](run/logs/SuperMimic-GenCoord-G1/2026-11-30_18-38-10)

## 获取代码与核验权重

两个子模块固定在实验使用的官方提交。克隆后可在仓库根目录运行：

```bash
git submodule update --init
(cd run && shasum -a 256 -c checkpoints-verified.sha256)
```

按详细实验记录配置环境后，可用以下命令重新评测。评测脚本将结果写入新的 `run/eval-contact256` 目录。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 runtime/venv/bin/python eval_smoke.py run --motion-dir motions
```

训练时实际执行的命令保存在 [run/command.sh](run/command.sh)。[gpu_smoke.sh](gpu_smoke.sh) 是供原服务器复用的启动脚本，包含机器专用路径和离线日志设置。CPU 短训有独立的[实验包](cpu-baseline/experiment.zip)。

[SuperMimic 官方项目](https://supermimic.github.io/) · [G1 动作数据来源](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main/g1)
