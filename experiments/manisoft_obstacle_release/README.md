# ManiSoft 避障移物：Cal-RLPD-KMPC

本目录整理 20260907 formal20k 的冻结核心代码。七方法为 AWAC、IQL、Cal-QL、RLPD、Cal-RLPD-KMPC、Cal-RLPD-lift、Cal-RLPD-raw；另有 BC-MLP 离线对照。训练 seed 为 20260851–20260855。

## 文件

- `project/scripts/formal_5seed7_20260907/`：冻结的算法、离线训练和基线参数；保持原字节以兼容 checkpoint 的源码校验。
- `project/scripts/formal20k_20260907/`：20k 在线、周期评估、完整恢复，以及离线入口。
- `project/antmaze_ac/`：任务环境、Koopman、可微 KMPC、actor/critic 的运行时依赖闭包。
- `project/configs/`：物理场景。实际 reward 由 `formal_reward_v9.py` 和环境包装器覆盖。
- `OFFICIAL_CONFIGS.md`、`official_manifest.json`：官方配置出处、固定 commit 与任务适配。基线为本项目 PyTorch 移植，并非直接执行官方仓库。
- `run.py`：只重定位项目、场景和模型路径的入口，不修改冻结学习逻辑。

数据集、u_ff、Koopman 模型、模板和训练结果不存入 Git。运行需要配套完整结果包的 `data/`、`assets/`、`unit_checks.json`、`formal20k_v1/evaluation_scenes.json`，以及 ManiSoft 后端。完整包提供实际使用的后端快照，包含本地修改；仅安装上游同名包不能保证等价。

## 正式协议

160 回合（25 成功、135 失败），128631 transitions，无额外纠正标签、无在线专家查询。所有方法共享固定 u_ff；训练物体/目标 XY 独立 ±5 mm。每次评估固定 10 个 ID 场景和 10 个每坐标绝对偏移 5–20 mm 的外分布场景。

离线 10000 更新，在线 20000 环境步；RLPD 仅在线但允许混合离线 buffer。三个主方法仅改变 actor 结构：离线前 3000 步 actor BC，后 7000 步 RL+BC；在线 BC 3000→300，前 10000 次 actor 更新衰减完毕。10 Q、critic UTD5、50/50 buffer。actor 学习率离线 1e-4 / 在线 1e-6，critic/V 1e-4，温度 1e-5。基线其余设置见官方配置文档。

5k/10k/15k 在达到阈值后的回合结束评估，20k 精确终点评估；保存精确 5k 和评估时刻恢复点。恢复包含优化器、target Q、replay、RNG 与未结束回合的动作重放。

## 运行示例（Linux / CUDA）

以解压后的完整归档根目录为 `$A`，当前目录为本目录，环境依赖以包内 `pip_freeze.txt` 为准（Python 3.12.3、PyTorch 2.5.1+cu124、NumPy 1.26.4）。

```bash
python run.py offline --assets "$A/assets" --backend "$A/backend/ManiSoft" \
  --method Cal-RLPD-KMPC --seed 20260851 \
  --dataset "$A/data/mixed_success025_failure135.npz" --prior "$A/data/uff_prior.json" \
  --scenes "$A/formal20k_v1/evaluation_scenes.json" --output ./new_offline
python run.py online --assets "$A/assets" --backend "$A/backend/ManiSoft" \
  --root "$A" --method Cal-RLPD-KMPC --seed 20260851 \
  --offline-parent ./new_offline/offline_010000.pt \
  --scenes "$A/formal20k_v1/evaluation_scenes.json" --output ./new_online
```

RLPD 跳过离线且不传 `--offline-parent`；BC-MLP 只运行离线。其他 seed/method 替换对应参数。续训在线命令增加 `--resume <online_checkpoint.pt>`，使用新输出目录，仍传相同离线父模型（RLPD 除外）。源文件校验失败应追查版本，勿关闭校验。

## 解释边界

正式场景碰撞平面 z=0，与可视化桌面不等高；成功率是该任务定义下的结果。固定评估场景曾参与调试，不能声称全新盲测。5 个训练 seed 共享相同 10 场景，不是 50 个独立场景。此发布不重新训练，不承诺跨硬件逐位一致。
