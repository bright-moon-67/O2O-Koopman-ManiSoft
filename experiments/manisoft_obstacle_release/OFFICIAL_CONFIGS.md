# 正式实验：官方基线来源与任务适配

日期：2026-09-07。实现入口 `official_agents.py`、`train_formal.py`。这是依据作者代码移植的 PyTorch 任务适配实现，并非直接运行原 JAX/rlkit 工程，也不宣称与原框架随机数逐位一致。原配置文件与 SHA256 已记录在 `official_manifest.json`。

## 固定官方来源

| 方法 | 官方仓库与固定版本 | 采用文件 |
|---|---|---|
| AWAC | [rail-berkeley/rlkit](https://github.com/rail-berkeley/rlkit/tree/ac45a9db24b89d97369bef302487273bcc3e3d84) | `examples/awac/mujoco/awac1.py`；`rlkit/torch/sac/awac_trainer.py`；GaussianPolicy、MLP 初始化 |
| IQL | [ikostrikov/implicit_q_learning](https://github.com/ikostrikov/implicit_q_learning/tree/09d700248117881a75cb21f0adb95c6c8a694cb2) | `configs/mujoco_config.py`；`learner.py`；`actor.py`；`critic.py`；`policy.py`；`train_finetune.py` |
| Cal-QL | [nakamotoo/Cal-QL](https://github.com/nakamotoo/Cal-QL/tree/ac6eafec22e8d60836573e1f488c7f626ce8a77e) | `scripts/run_adroit.sh`；`JaxCQL/conservative_sac.py`；`model.py`；训练主程序 |
| RLPD | [ikostrikov/rlpd](https://github.com/ikostrikov/rlpd/tree/c90fd4baf28c9c9ef40a81460a2e395092844f88) | README Adroit 命令；`configs/rlpd_config.py`；`sac_learner.py`；`train_finetuning.py` |

## 实际采用参数

所有隐藏层均 ReLU。四个基线 actor 输入为原始 62 维本体/任务状态，critic 输入为 62 状态＋18 归一化动作；不加载 Koopman，不做成功样本专用 BC 热身或额外 BC 正则。

| 参数 | AWAC | IQL | Cal-QL | RLPD |
|---|---|---|---|---|
| Actor 隐藏层 | 256×4 | 256×2 | 512×2 | 256×3 |
| 单个 Q 隐藏层 | 256×2 | 256×2 | 512×3 | 256×3 |
| Q 数 / LayerNorm | 2 / 无 | 2 / 无 | 2 / 无 | 10 / eps=1e-6 |
| γ / τ | .99 / .005 | .99 / .005 | .99 / .005 | .99 / .005 |
| Offline batch | 128 | 256 | 256 | 无 |
| Online batch / critic UTD | 1024 / 1 | 256 / 1 | 256 / 1 | 256 / 20 |
| Online replay | offline∪online 均匀抽样 | offline∪online 均匀抽样 | offline:online=1:1 | offline:online=1:1 |
| Actor 目标 | 加权 NLL，β=2 | 加权 NLL，温度3，权重上限100 | α logπ−min Q | α logπ−mean Q |
| Value / advantage | min Q(s,a)−min Q(s,aπ)，softmax归一化权重 | expectile=.7；V隐藏层256×2 | 无独立 V | 无独立 V |
| 初始 α / target entropy | 0 / 不学习 | 0 / 不学习 | 1 / −18 | 1 / −9 |
| Target Q | 双Q最小 | 新V(next state) | 10个候选的双Q最小值再取最大 | 随机2/10 Q最小 |
| Entropy backup | 否 | 否 | 否 | 否（Adroit） |
| Q 保守正则 | 无 | 无 | 两阶段权重1，10候选，importance sampling，MC校准 | 无 |
| Actor weight decay | 1e-4 | 0 | 0 | 0 |
| Online 开始学习 | 先收集1000，再每收集1000更新1000次 | 第1步 | 完整回合后更新回合长度次 | 先5000步均匀随机动作，第5001步开始学习 |

AWAC β=2 来自 `awac1.py` 的 search_space 覆盖值，不能只读 variant 内的 β=1。Offline batch=128 来自 trainer 的 `bc_batch_size` 默认值，Q/actor 离线更新也通过此 batch；不是在线 batch=1024。

AWAC GaussianPolicy 为 tanh 均值的未 squashed Normal，状态无关 logσ=−6+6 sigmoid(parameter)，初始−3；IQL 为 tanh 均值的 Normal，状态无关 logσ 初始0、裁剪[−5,2]。二者执行时按动作边界裁剪，NLL 按原 Normal 计算。Cal-QL/RLPD 为 tanh-squashed Normal，状态相关 logσ 裁剪[−20,2]；Cal-QL 另有可训练 multiplier=1、offset=−1。初始化依照官方 fan-in/orthogonal/Xavier 规则，移植不承诺不同框架相同随机权重。

IQL 保留 V→actor→Q→target 更新次序；AWAC/Cal-QL 的 actor 梯度使用更新前 Q；RLPD 每20次 Q 更新后更新1次 actor/temperature。Cal-QL 的重要性采样候选不含 dataset Q，并对当前/下一状态策略候选 Q 用完整回合 MC return 做下界校准。

## 已确认的必要适配与实现边界

1. 所有方法 actor LR 为 offline=1e-4、online=1e-6；Q/V=1e-4；temperature=1e-5。IQL 不使用原离线脚本的 cosine 学习率衰减，使用用户指定的统一分阶段常数学习率。
2. 统一任务与预算：160完整回合（25成功135失败）；offline10k更新，online12k实际环境交互；RLPD无离线预训练，BC-MLP无在线阶段。统一40个固定评估场景、2000步回合上限。AWAC不另外划走10%数据作训练外验证，全部方法共享完整160回合。
3. 所有方法使用同一 route reward，进入 critic 前乘.01；不用 Adroit 专属的 reward×10+5，也不用 AWAC Adroit 的 Q≤0 或忽略终止设置。本任务成功、碰撞失败、回合超时均按记录的真实终止停止 bootstrap；这包含对原部分基线 TimeLimit 处理的显式任务适配。
4. 所有 actor 共享固定 `u_ff`。四个基线及直接动作网络通过 pre-tanh 均值增加 atanh(u_ff/.6) 引入；这些网络学习的动作均值输出为零时，确定性物理动作为 u_ff。KMPC 保留原有 ff_centered 控制实现。基线优化空间为归一化动作[−1,1]，执行乘.6。随机 warmup 依官方均匀动作，不经过 actor。u_ff 为固定18维控制先验，不是完整预训练 actor。
5. RLPD 原 `range(0,max_steps+1)` 存在包含端点的计数；这里严格计数12000次交互，保留前5000次随机动作，因此正式 online actor=7000、critic=140000。AWAC先1000收集＋11个1000更新块，online actor/Q各11000。
6. 动作执行、任务状态和 CPU 模拟器复用 ManiSoft 工程；JAX 基线移植至 PyTorch。保存完整优化器、target、随机状态与来源哈希，并验证恢复后下一次更新一致。小样本测试不等于跨框架数值等价证明，报告应称“官方配置的任务适配实现”。

主方法三组采用自己的 v20 协议（γ=.999、BC与10Q/UTD5等），不要把上表的基线参数套到主方法。`args.json` 中基线继承但未使用的 v20 字段不代表有效参数；以 `provenance.json.effective_baseline_config` 与本表为准。
