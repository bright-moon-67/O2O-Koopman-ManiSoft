# 基于可复用 Koopman 动力学的离线到在线强化学习用于软体机器人技能学习

> 原文标题　Offline-to-Online Reinforcement Learning with Reusable Koopman Dynamics for Soft Robot Skill Learning

## 摘要

在实体软体机器人上学习多种技能仍然具有挑战性。其复杂的非线性动力学难以准确仿真，而大规模在线强化学习（RL）的成本较高。离线到在线 RL 虽然能够减少与实体系统的交互，但传统的直接动作策略通常需要针对不同任务重复学习相近的本体动力学。本文提出一种**采用可复用 Koopman 动力学的离线到在线 RL 框架，以提高软体机器人技能学习的样本效率**。该框架**利用与奖励无关的运动数据对机器人动力学进行一次学习**，并将所得 **Koopman 先验复用于各项下游技能**。Actor学习以**观测为条件的模型预测控制（MPC）目标**，由此在适配**特定任务**的策略时利用共享的预测动力学，执行器指令则由 MPC 求解得到。Koopman 先验保持固定，Actor和Critic先进行**离线初始化**，再通过有限的**在线交互加以改进**。仿真和实体软体机器人实验表明，相较于有代表性的离线到在线 RL 基线和结构消融变体，所提框架的学习性能持续占优，在实体机器人的物体移置任务中达到 90% 的成功率。Walker 和 Hopper 基准上的补充评估进一步验证了该方法在软体机器人之外的适用性。

## I. 引言

软体机器人的柔顺本体使其能够在非结构化环境中灵活操作并安全接触，但也为控制与规划带来了材料滞后、分布式变形和非线性动力学等问题 [1]–[3]。对于轨迹生成和物体操作等技能，执行器指令在任务空间中引起的响应可能随负载、接触和材料条件而变化，导致准确建模和轨迹规划变得困难。

RL 为技能获取提供了一种无模型途径，无需精确的解析模型 [4]。然而，直接开展在线 RL 通常需要与实体系统进行大量交互，成本较高，也可能损伤软体机器人 [5]。在仿真中训练并将所得策略迁移到硬件可以减轻这一负担，但为实体软体机器人构建高保真仿真器并不容易 [6]。离线到在线 RL 提供了另一种途径，即利用预先采集的任务数据初始化策略，再通过额外交互改进策略。代表性方法沿用这一范式，通常采用从状态直接映射到动作的策略 [7]–[10]。对软体机器人而言，在复杂动力学作用下，这类策略将任务目标与依赖机器人本体的动作生成过程耦合在一起。在同一机器人上针对不同技能重复这一过程，势必会将**相似的动力学知识**分别纳入不同的策略。

任务目标因任务而异，但底层本体动力学有很大一部分可以共享。由此可将动力学学习与依赖任务的策略学习解耦，让不同技能使用同一个机器人本体的动力学先验。具体而言，本文用 Koopman 算子构建该先验，通过高维提升空间中的线性演化近似非线性动力学 [11], [12]。所得线性模型支持**可微预测控制**，提升表示则为Actor–Critic学习提供包含动力学信息的特征。这样，策略学习可以集中适配随任务变化的目标，减少重新学习本体动力学所需的交互。与传统的规划–跟踪流程 [13] 不同，**可复用 Koopman 动力学直接嵌入技能层的 RL，无需外部提供参考轨迹或控制序列**。

近期研究将可微 MPC 嵌入 RL，为高层任务生成**考虑动力学**的动作。Actor–Critic MPC 学习以观测为条件的 MPC 目标，并在敏捷飞行中验证了这一结构，但要求已有可微的动力学模型 [14]。Koopman 算子可提供数据驱动的线性预测模型，适合用于这一结构 [12]。Actor–Critic Koopman MPC（ACKMPC）沿此方向发展，通过近端策略优化（PPO）联合学习 Koopman 双线性模型和相应的 MPC 代价映射 [15]。然而，两种方法均采用同策略 RL，且需要与仿真器进行大量交互，因此难以直接用于实体机器人的技能获取，尤其是缺少高保真仿真器的软体机器人。

为此，本文提出 O2O-KMPC。这是一种采用可复用 Koopman 动力学的离线到在线 RL 框架，旨在提高软体机器人技能学习的样本效率。首先利用与奖励无关的运动数据学习 Koopman 先验，为各项下游技能提供可复用的提升状态表示和预测动力学。Actor采用基于 Koopman 的模型预测控制（KMPC），并预测以观测为条件的 MPC 目标，执行器指令由 KMPC 求解。技能学习期间，Actor和Critic先离线初始化，再通过有限的在线交互加以改进，Koopman 动力学在此过程中保持固定。图 1 展示了该方法在有限数据预算下的表现。

![图 1　O2O-KMPC 的物体移置成功率](RAL_paper_assets/fig1.png)

**图 1**　O2O-KMPC 在物体移置任务中的离线到在线表现，分别在仿真平台和实体平台上独立评估。标注依次给出总回合数和成功回合数（eps.），展示了有限数据预算下的技能学习样本效率。

本文的主要贡献如下。

- 将软体机器人技能获取表述为在共享本体动力学先验下学习特定任务的策略，从而将与奖励无关的动力学学习同依赖任务的策略学习解耦。
- 将固定的 Koopman 表示和预测模型与基于 MPC 的策略相结合。RL 学习以观测为条件的 MPC 目标，状态到动作的映射由嵌入的 MPC 求解过程给出。
- 在仿真和实体软体机器人的圆形轨迹生成、物体移置任务中验证 O2O-KMPC 的性能优势，并通过 Walker 和 Hopper 基准进一步验证其在软体机器人之外的适用性。

## II. 相关工作

### A. 用于软体机器人控制的 Koopman 算子

Koopman 算子理论用观测函数在无限维提升空间中的线性演化描述非线性动力学。带控制的动态模态分解（DMDc）由数据构造 Koopman 算子的有限维近似 [12]，深度 Koopman 方法则使用神经网络参数化观测函数 [16]。由此得到的模型使 MPC 和线性二次调节器（LQR）等线性控制工具得以应用于非线性系统 [12], [17]。在软体机器人领域，Koopman 模型已用于变化负载条件下的数据驱动反馈控制和预测控制 [18]。后续研究还针对腱驱动和气动连续体机器人学习面向控制的 Koopman 算子 [19], [20]。近期基于 Koopman 的 RL 方法利用 Koopman 表示，以无模型方式对策略学习或值函数学习进行正则化 [13], [21]。不过，这些方法主要处理具有预设目标或参考轨迹的执行层运动控制问题。本文提出的 O2O-KMPC 将基于 Koopman 的预测控制与特定任务的Actor–Critic相结合，因而可以直接处理技能学习问题，无需将其预设为轨迹跟踪问题。

### B. 基于学习的软体机器人技能获取

在仿真中训练策略并迁移到实体机器人，是软体机械臂获取技能的常用方法。已有研究采用这一范式，将动态推移策略 [22] 和视觉伺服策略 [23] 迁移到硬件。通过学习构建的仿真器也用于训练兼顾避障的高精度到达策略，并在硬件上继续适配 [24]。这些方法减少了实体软体机器人上的在线交互，但其效果仍取决于仿真器或学习模型的保真度 [3]。

不借助仿真器、直接从任务数据中学习技能具有吸引力，但仍较困难。离线到在线 RL 的研究主要集中在标准连续控制和机器人操作基准上。优势加权Actor–Critic（AWAC）[7]、隐式 Q 学习（IQL）[8]、校准 Q 学习（Cal-QL）[9] 和热启动 RL（WSRL）[10] 等代表性方法，通常先用各任务的数据分别学习策略，再进行在线交互。这类方法用于软体机器人技能获取的研究仍然较少。近期一项研究将固定的示范缓冲区与在线交互相结合，使关节式软体机械臂学会开门 [25]。然而，对软体机器人而言，大量在线交互仍然代价较高，其非线性和柔顺动力学也使这一过程更加复杂 [3]。因此，本文在不同技能之间复用共享的动力学知识，以提高 RL 的样本效率。

## III. 方法

图 2 给出了 O2O-KMPC 的框架。第 III-A 节根据机器人的转移样本构建可复用的 Koopman 动力学先验。第 III-B 节基于所学表示和预测动力学，介绍以任务为条件的Critic及基于 KMPC 的Actor。第 III-C 节给出离线到在线训练过程。

![图 2　O2O-KMPC 架构](RAL_paper_assets/fig2.png)

**图 2**　O2O-KMPC 的架构。Koopman 先验由与奖励无关的运动数据学习得到，并在各下游任务中保持固定，为 RL 提供提升状态特征，为 KMPC 提供线性预测动力学。针对每项任务，离线到在线 RL 训练一个Critic集成和一个用于参数化 MPC 目标的神经网络代价映射。嵌入式 KMPC 求解器生成动作。

### A. 共享 Koopman 动力学

考虑如下未知的离散时间机器人动力学。

$$
x_{t+1}=f(x_t,u_t),
\tag{1}
$$

其中，$x_t\in\mathbb{R}^{n_x}$ 为机器人状态，$u_t\in\mathcal{U}\subset\mathbb{R}^{n_u}$ 为有界的执行器指令，$f$ 为非线性状态转移函数。将同一机器人本体上各任务的可用离线缓冲区中的转移样本汇总，构成动力学数据集 $\mathcal{D}_{\mathrm{dyn}}=\{(x_t,u_t,x_{t+1})\}_{t=0}^{N_{\mathrm{dyn}}-1}$，此过程不使用任务奖励。利用 DMDc [12] 可在有限维观测函数空间中对式 (1) 所述受控动力学的 Koopman 算子作如下近似。

$$
\hat z_{t+1}=Az_t+Bu_t,\qquad \hat x_{t+1}=C\hat z_{t+1}.
\tag{2}
$$

其中，$z_t=\psi(x_t)\in\mathbb{R}^{n_z}$ 为提升状态，$A\in\mathbb{R}^{n_z\times n_z}$ 为状态转移矩阵，$B\in\mathbb{R}^{n_z\times n_u}$ 为输入映射矩阵，$C=[I\ \ 0]\in\mathbb{R}^{n_x\times n_z}$ 用于恢复物理状态，$I$ 为单位矩阵。参照 [16], [21] 的深度 Koopman 建模方法，将提升函数参数化为 $\psi(x_t)=[x_t^\top,\phi(x_t)^\top]^\top$，其中 $\phi$ 是多层感知机（MLP）编码器。

为辨识 Koopman 算子，将连续转移样本组织为 $K$ 步序列。以 $\hat z_0=\psi(x_0)$ 初始化提升空间中的预测，并按 $\hat z_{k+1}=A\hat z_k+Bu_k$ 递推，其中 $k=0,\ldots,K-1$。提升函数和系统矩阵按下式联合优化。

$$
\min_{\phi,A,B}\ \lambda_l\mathcal{L}_{\mathrm{linear}}+\lambda_p\mathcal{L}_{\mathrm{pred}}+\lambda_r\mathcal{R}(A,B).
\tag{3}
$$

其中，$\mathcal{L}_{\mathrm{linear}}$ 为提升空间中的线性演化损失，$\mathcal{L}_{\mathrm{pred}}$ 为状态空间中的多步预测损失，二者的权重分别为 $\lambda_l$ 和 $\lambda_p$。正则项 $\mathcal{R}(A,B)$ 的权重为 $\lambda_r$，它按照 [20] 的形式对所辨识的矩阵 $A$ 和 $B$ 进行正则化。两项预测损失具体定义如下。

$$
\begin{aligned}
\mathcal{L}_{\mathrm{linear}} &= \frac{1}{K}\sum_{k=1}^{K}\lVert\psi(x_k)-\hat z_k\rVert_2^2,\\
\mathcal{L}_{\mathrm{pred}} &= \frac{1}{K}\sum_{k=1}^{K}\lVert x_k-C\hat z_k\rVert_2^2.
\end{aligned}
$$

辨识完成后，提升函数 $\psi$ 和矩阵 $(A,B,C)$ 在整个Actor–Critic学习过程中保持固定。ACKMPC [15] 在 RL 过程中联合更新 Koopman 模型和Actor–Critic。本文将 Koopman 动力学视为可跨任务共享的本体先验，因而将其固定。

### B. 以任务为条件的Critic和基于 KMPC 的Actor

设 $g_t\in\mathbb{R}^{n_g}$ 为任务 $\mathcal{T}$ 的任务状态，用于编码物体位置、目标位置或任务相位等与任务相关的信息。学习目标是最大化期望折扣回报，任务奖励为 $r_t=r_{\mathcal{T}}(x_t,g_t,u_t)$。Actor和Critic均以增广状态 $s_t=[z_t^\top,g_t^\top]^\top$ 为条件。以 $z_t$ 代替单独使用的 $x_t$，为任务学习提供了包含动力学信息的表示。式 (2) 所用的 $\psi(x_t)$ 参数化保留了测量状态，并加入学习得到的观测函数值，形成在 $(A,B)$ 下近似线性演化的提升状态。由 $\omega$ 参数化的Critic $Q_\omega(s_t,u_t)$ 由此估计增广状态–动作对的期望折扣任务回报。

Actor由神经网络代价映射和随后的 KMPC 构成。按照 [14] 的Actor–Critic MPC 形式，基于 MLP 的代价映射 $f_\theta$ 以 $s_t$ 为输入，输出覆盖预测时域的二次项和线性项系数，即 $f_\theta(s_t)=(Q_t,p_t)$，其中 $\theta$ 为代价映射的参数，且 $Q_t\succeq 0$。对于 $H$ 步预测时域，将动作序列和提升状态序列分别堆叠为 $\mathbf{U}_t=[u_{0|t}^\top,\ldots,u_{H-1|t}^\top]^\top$ 和 $\mathbf{Z}_t=[z_{1|t}^\top,\ldots,z_{H|t}^\top]^\top$。递推应用式 (2) 的线性预测模型，得到

$$
\begin{aligned}
\mathbf{Z}_t &= \mathcal{A}_H z_t+\mathcal{B}_H \mathbf{U}_t,\\
\mathcal{A}_H &= \bigl[A^\top\ \ (A^2)^\top\ \ \cdots\ \ (A^H)^\top\bigr]^\top,\\
\mathcal{B}_H &=
\begin{bmatrix}
B & 0 & \cdots & 0\\
AB & B & \cdots & 0\\
\vdots & \vdots & \ddots & \vdots\\
A^{H-1}B & A^{H-2}B & \cdots & B
\end{bmatrix}.
\end{aligned}
\tag{4}
$$

给定 $f_\theta(s_t)=(Q_t,p_t)$，并令 $\chi_t=[\mathbf{Z}_t^\top,\mathbf{U}_t^\top]^\top$，Actor内嵌的 KMPC 按下式确定最优动作序列。

$$
\begin{aligned}
\mathbf{U}_t^\star(s_t)
&=\arg\min_{\mathbf{U}_t\in\mathcal{U}^{H}}\ \frac12\chi_t^\top Q_t\chi_t+p_t^\top\chi_t\\
&\text{s.t.}\quad \mathbf{Z}_t=\mathcal{A}_H z_t+\mathcal{B}_H \mathbf{U}_t.
\end{aligned}
\tag{5}
$$

实际实现中，将二次项与线性项系数分别参数化为 $Q_t=\operatorname{blkdiag}(Q_t^z,Q_t^u)$ 和 $p_t=[(p_t^z)^\top,(p_t^u)^\top]^\top$，其中 $\operatorname{blkdiag}(\cdot)$ 构造块对角矩阵。对角块 $Q_t^z\succeq 0$ 和 $Q_t^u\succ 0$ 分别为提升状态序列和动作序列赋权，$p_t^z$ 和 $p_t^u$ 定义相应线性项。该参数化降低了代价映射的输出维数，并保留了 KMPC 目标函数的凸性。利用式 (4) 消去式 (5) 中的 $\mathbf{Z}_t$，得到关于 $\mathbf{U}_t$ 的凝缩型盒约束二次规划，并用快速迭代收缩阈值算法（FISTA）[26] 求解。每次调用 KMPC 时，算法迭代 $K_{\mathrm{FISTA}}$ 次得到近似解 $\hat{\mathbf{U}}_t(s_t)$，其中 $K_{\mathrm{FISTA}}$ 用于平衡求解精度与计算成本。策略梯度通过这些迭代反向传播，以更新代价映射 $f_\theta$。

学习得到的代价映射为 KMPC 提供一个以观测为条件的代理目标。求得的序列 $\hat{\mathbf{U}}_t(s_t)$ 的第一个动作即为Actor输出，记为 $\mu_\theta(s_t)=[\hat{\mathbf{U}}_t(s_t)]_0$。训练时，用该输出参数化有界随机策略 $\pi_\theta(u_t\mid s_t)$。部署时直接施加 $\mu_\theta(s_t)$。

### C. 离线到在线强化学习

对每项任务 $\mathcal{T}$，设 $\mathcal{D}_{\mathrm{off}}^{\mathcal{T}}=\{\xi_t\}$ 为固定的离线缓冲区，其中 $\xi_t=(s_t,u_t,r_t,s_{t+1})$ 为一条转移样本。在线交互采集的转移样本存入 $\mathcal{D}_{\mathrm{on}}^{\mathcal{T}}$。本文使用带有Critic集成的最大熵Actor–Critic学习算法 [27]。按照利用先验数据的强化学习（RLPD）[28]，优化Actor时采用Critic集成的均值，构造Critic目标时采用随机选取的目标Critic子集中的最小估计。

离线和在线阶段采用相同的Actor–Critic形式，差异在于经验回放的采样和Critic的正则化方式。每个Critic的优化问题如下。

$$
\min_{\omega}\ 
\mathbb{E}_{\xi_t\sim\mathcal{D}}\!\left[\left(Q_\omega(s_t,u_t)-y_t\right)^2\right]+\lambda_Q\mathcal{R}_Q(\omega).
\tag{6}
$$

其中，$\mathcal{D}$ 为当前阶段使用的经验回放缓冲区，$\mathcal{R}_Q$ 为 Cal-QL [9] 中经校准的保守 Q 正则项，权重为 $\lambda_Q$。软时序差分目标为

$$
y_t=r_t+\gamma\,\mathbb{E}_{u_{t+1}\sim\pi_\theta(\cdot\mid s_{t+1})}
\left[Q_{\bar\omega}^{\min}(s_{t+1},u_{t+1})-\alpha\log\pi_\theta(u_{t+1}\mid s_{t+1})\right],
$$

其中，$\gamma\in[0,1)$ 为折扣因子，$\alpha>0$ 为熵温度系数，$Q_{\bar\omega}^{\min}$ 为所选目标Critic子集中的最小估计。

Actor采用最大熵目标进行优化，并在专家示范数据上施加行为克隆（BC）正则化。

$$
\min_{\theta}\ 
\mathbb{E}_{\substack{s_t\sim\mathcal{D}\\u_t\sim\pi_\theta(\cdot\mid s_t)}}
\left[\alpha\log\pi_\theta(u_t\mid s_t)-Q_{\omega}^{\mathrm{ens}}(s_t,u_t)\right]+\lambda_{\mathrm{BC}}\mathcal{L}_{\mathrm{BC}}.
\tag{7}
$$

其中，$Q_{\omega}^{\mathrm{ens}}$ 为Critic集成的均值，$\lambda_{\mathrm{BC}}$ 为 BC 权重，且

$$
\mathcal{L}_{\mathrm{BC}}=
\mathbb{E}_{(s_t,u_t)\sim\mathcal{D}_{\mathrm{exp}}^{\mathcal{T}}}
\left[\lVert\mu_\theta(s_t)-u_t\rVert_2^2\right].
$$

这里，$\mathcal{D}_{\mathrm{exp}}^{\mathcal{T}}$ 为离线数据集中的专家示范子集。在线适配期间逐渐减小 $\lambda_{\mathrm{BC}}$，使策略改进更多地由Critic引导。

离线初始化使用 $\mathcal{D}=\mathcal{D}_{\mathrm{off}}^{\mathcal{T}}$。在线适配时，沿用 RLPD [28] 的做法，每个小批量包含数量相等的离线和在线转移样本，并将 $\lambda_Q$ 设为零。完整过程见算法 1。

**算法 1　O2O-KMPC 伪代码**

输入为固定的 $\psi,A,B,C$ 和任务数据集 $\mathcal{D}_{\mathrm{off}}^{\mathcal{T}}$。

~~~text
 1. 初始化 fθ 和Critic集成，将任务的在线缓冲区 D_on^T 置为空集
 2. 对每一次离线梯度更新
 3.     从 D_off^T 中采样一个小批量
 4.     按式 (6) 更新各Critic
 5.     按式 (7) 更新Actor
 6. 结束循环
 7. 对每个在线回合
 8.     对每个交互步
 9.         构造 s_t = [ψ(x_t)^⊤, g_t^⊤]^⊤
10.         从 πθ(· | s_t) 中采样 u_t 并执行
11.         观测 r_t 和 s_{t+1}，将 ξ_t 存入 D_on^T
12.     结束循环
13.     对每一次梯度更新
14.         从 D_off^T 和 D_on^T 中等量采样
15.         令 λ_Q = 0，按式 (6) 更新各Critic
16.         按式 (7) 更新Actor
17.     结束循环
18. 结束循环
~~~

## IV. 实验

本节通过仿真和实体实验评估 O2O-KMPC 在软体机器人技能获取中的学习效率。通过与有代表性的基线方法及结构消融变体比较，考察可复用 Koopman 动力学如何在离线数据和在线交互均有限的情况下支持技能学习（见表 I）。另用运动控制基准评估该框架在更广泛的机器人控制场景中的表现（见表 II）。

**表 I　仿真与实体任务的离线到在线评估结果**

| 方法 | ManiSoft 圆形轨迹·离线 | ManiSoft 圆形轨迹·在线 | 实体圆形轨迹·离线 | 实体圆形轨迹·在线 | ManiSoft 物体移置·离线 | ManiSoft 物体移置·在线 | 实体物体移置·离线 | 实体物体移置·在线 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AWAC | 294.67 ± 150.43 | 298.34 ± 168.73 | 157.35 ± 34.36 | 230.18 ± 104.26 | 0% | 0% | — | — |
| IQL | 480.18 ± 107.51 | 519.27 ± 147.91 | 287.33 ± 77.97 | 194.70 ± 50.95 | 0% | 0% | — | — |
| Cal-QL | 0.49 ± 0.19 | 11.68 ± 9.93 | 463.84 ± 68.31 | 424.88 ± 26.68 | 0% | 0% | — | — |
| WSRL | 0.49 ± 0.19 | 15.71 ± 8.16 | 463.84 ± 68.31 | 417.62 ± 51.96 | 0% | 0% | — | — |
| RLPD | — | 236.64 ± 31.21 | — | 338.92 ± 67.43 | — | 0% | — | — |
| O2O-base | 268.92 ± 136.23 | 176.15 ± 82.22 | 452.10 ± 53.46 | 523.53 ± 88.68 | 0% | 0% | — | — |
| O2O-lifted | 316.76 ± 210.46 | 228.85 ± 143.38 | 487.54 ± 41.28 | 529.57 ± 45.00 | 14% | 62% | — | — |
| O2O-KMPC | **569.90 ± 10.27** | **607.18 ± 18.67** | **567.44 ± 37.93** | **647.92 ± 18.35** | **20%** | **98%** | **60%** | **90%** |

### A. 实验设置

**仿真与实体平台。** 实验在修改后的 ManiSoft 仿真器 [29] 和实体软体机器人上开展。仿真器支持基于状态的控制，以 50 Hz 频率接收 18 路有界力矩指令。实体平台独立开展实验，仿真数据、动力学模型和策略均未迁移至实体平台。实体软体机器人平台（见图 3）通过 12 路压力控制通道驱动，频率为 50 Hz。运动捕捉系统测量中间节点和末端节点的位姿及速度，并在任务需要时跟踪被操作的物体。这些测量提供机器人状态 $x_t$ 和任务相关的物体信息，用于策略学习和评估。

![图 3　实体软体机器人平台](RAL_paper_assets/fig3.png)

**图 3**　实体软体机器人平台。运动捕捉系统提供中间节点和末端节点的观测，并跟踪被操作的物体。策略融合机器人观测与任务信息，通过控制接口向调压器发送指令。

**任务定义。** 本文考虑两项运动和交互要求不同的任务，即圆形轨迹生成和避障物体移置。在圆形轨迹生成任务中，软体机器人根据观测到的机器人状态和归一化时钟相位 $g_t=\tau_t$ 生成固定的圆周运动。各方法共用粗略的前馈指令来提供标称周期驱动，由策略生成残差指令。奖励同时考虑由节点位置误差连续计分的奖励和接近目标位置时的额外奖励。

$$
\begin{aligned}
r_t^{\mathrm{circle}} &= \omega_d\exp\!\left(-\frac{e_t}{\sigma}\right)+\omega_p\mathbb{I}[e_t\le\epsilon],\\
e_t &= \left(\sum_{i\in\mathcal{N}}\omega_i\lVert \mathbf{p}_{i,t}-\mathbf{p}_i^\star(\tau_t)\rVert_2^2\right)^{1/2}.
\end{aligned}
\tag{8}
$$

其中，$\mathcal{N}$ 为参与评估的机器人节点集合。$\mathbf{p}_{i,t}$ 和 $\mathbf{p}_i^\star(\tau_t)$ 分别为节点 $i$ 的测量位置和期望位置，$\omega_i$ 为该节点的权重。两个平台均取 $\omega_d=\omega_p=0.5$。在仿真平台上，近端节点、中间节点和末端节点的权重依次为 $(0.2,0.2,0.6)$，且 $\sigma=0.010\,\mathrm{m}$、$\epsilon=0.0025\,\mathrm{m}$。在实体平台上，中间节点和末端节点的权重依次为 $(0,1)$，且 $\sigma=\epsilon=0.015\,\mathrm{m}$。

在物体移置任务中，软体机器人接近物体、绕过墙体，并调整接触姿态，将物体推入目标区域。任务状态包含物体、目标和墙体的位置。奖励由接近物体的进展、物体向目标移动的进展和终止时的成功奖励组成。

$$
r_t^{\mathrm{reloc}}=
\omega_a(d_t^a-d_{t+1}^a)+\omega_g(d_t^g-d_{t+1}^g)+\omega_s S_t.
\tag{9}
$$

其中，$d_t^a$ 为末端与物体之间的距离，$d_t^g$ 为物体与目标之间的平面距离，$S_t$ 指示任务是否成功终止，成功条件为 $d_t^g<0.020\,\mathrm{m}$。两个平台均取 $\omega_a=50$、$\omega_g=100$ 和 $\omega_s=10$，距离以米计。

**基线与消融。** 本文将 O2O-KMPC 与五种有代表性的 RL 基线比较，包括 AWAC [7]、IQL [8]、Cal-QL [9]、WSRL [10] 和 RLPD [28]。RLPD 无离线预训练阶段，WSRL 则沿用 Cal-QL 的离线初始化，因此 WSRL 与 Cal-QL 的离线结果相同。两个消融变体依次移除所提方法的组成部分。O2O-lifted 保留 Koopman 表示，并用直接输出动作的Actor取代基于 KMPC 的Actor。O2O-base 进一步移除 Koopman 表示，直接使用原始机器人状态。

O2O-KMPC 和 O2O-lifted 共用的 Koopman 模型由同一机器人本体上汇总的跨任务转移样本辨识得到，并保持固定。仿真对比采用五个共用的训练随机种子，实体实验流程详见第 IV-C 节。在每项对比中，所有方法共用奖励函数、离线缓冲区、在线交互预算和评估配置，优化设置则沿用各自官方实现中的设置。

### B. 仿真软体机器人评估

**圆形轨迹生成。** 各方法先在含有 200 个质量不一的回合、共 200,000 条转移样本的离线缓冲区上预训练，再进行 15,000 个环境步的在线适配。每个训练检查点均以一个确定性回合评估。如图 4a 的学习曲线所示，在这一固定数据预算下，O2O-KMPC 的离线回报最高，并在在线适配期间保持优势。相较于基线方法，O2O-KMPC 在不同训练随机种子之间的结果波动较小。图 4b 展示了 O2O-KMPC 生成的代表性节点轨迹，图 4c 给出了任务场景。这些结果表明，可复用 Koopman 动力学先验有助于取得较高且稳定的离线性能，减少在线改进技能所需的额外交互。

**物体移置。** 离线缓冲区含有 160 个质量不一的回合、共 128,631 条转移样本，其中只有 25 个成功回合。每个训练检查点均在十组固定的物体–目标配置上评估，这些配置通过在 ±5 mm 范围内扰动物体与目标的标称位置生成。如图 4a 所示，O2O-KMPC 的成功率从离线训练后的 20% 提升至 98%，仅需 20,000 次在线交互。相同数据预算下，各基线均无成功试验。图 4b 展示了 O2O-KMPC 的一次代表性执行过程，包括绕开障碍物接近物体，以及随后将物体推向目标。任务场景见图 4d。结果表明，所提方法能够从质量不一的数据集中利用少量成功经验，并通过有限的在线交互有效改进操作技能。

![图 4　ManiSoft 中的仿真评估](RAL_paper_assets/fig4.png)

**图 4**　ManiSoft 中的仿真软体机器人评估。a，离线训练与在线适配期间圆形轨迹生成回报和物体移置成功率的学习曲线。实线和阴影区域分别表示五个训练随机种子的均值和标准差。b，O2O-KMPC 的代表性执行过程，展示了机器人各节点的协调运动，以及绕过墙体将物体移向目标的过程。c 和 d，分别为圆形轨迹生成和避障物体移置的任务场景。

### C. 实体软体机器人评估

**圆形轨迹生成。** 离线缓冲区含有 100 个质量不一的回合、共 200,000 条转移样本。以五个随机种子重复离线训练，每次得到的策略用一个 2,000 步回合评估一次。选取回报最高的随机种子进行在线适配，随后开展五次试验。在线交互预算上限为 10,000 个环境步。如表 I 所示，O2O-KMPC 在所有方法中取得最高的离线和在线回报。Cal-QL 的离线回报具有竞争力，但其性能在在线适配过程中下降，而 O2O-KMPC 持续改进。这一结果体现了 O2O-KMPC 在复杂软体机器人动力学下的样本效率和训练稳定性。图 5a、b 给出了代表性轨迹。图 5c 还显示，O2O-KMPC 的策略输出更平滑。作为补充，图 5d 显示 O2O-KMPC 的末端轨迹均方根误差（RMSE）最低，与回报结果一致。

![图 5　实体软体机器人的圆形轨迹生成评估](RAL_paper_assets/fig5.png)

**图 5**　实体软体机器人的圆形轨迹生成评估。a 和 b，O2O-KMPC 及各阶段回报最高的两种基线方法的代表性离线和在线轨迹。c，12 维策略指令在各通道之间计算的均方根（RMS）随时间的变化。d，在线学习完成后，在五次评估试验中测得的末端轨迹相对于用于计算奖励的参考轨迹的 RMSE。

**物体移置。** 离线缓冲区含有 60 个质量不一的回合、共 91,054 条转移样本，其中包括 34 个成功回合。评估采用十种物体摆放方式，其中五种配置的物体至目标方向近似平行于 $x$ 轴，其余五种为斜向配置，需要进一步调整接触姿态。实体物体移置对实际应用中的样本效率提出了更高要求，因此在该任务中仅评估 O2O-KMPC。仅增加 16 个在线回合，整体成功率便从 60% 提升至 90%，见表 I。五种沿轴配置在两个阶段均成功，难度较高的斜向配置的成功数则由 1/5 增至 4/5。图 6a 通过同一斜向配置下的离线失败和在线成功实例展示了这一改进。经过 16 个在线回合，策略针对这一难度较高的配置作出更大幅度的接触姿态调整，从而避免将物体推离目标区域。图 6b 中的滚转角、俯仰角和偏航角描述了相应的姿态变化。图 6c 展示了软体机械臂绕过墙体、调整接触姿态并将物体推向目标的过程。

![图 6　实体软体机器人的物体移置评估](RAL_paper_assets/fig6.png)

**图 6**　实体软体机器人的物体移置任务评估。a，以中间节点、末端节点和物体的轨迹展示代表性的离线失败（插图）和在线成功实例。半透明带表示软体机器人扫过的区域。b，中间节点和末端节点的滚转角、俯仰角及偏航角。c，操作的关键阶段，包括抬起夹爪、绕过墙体、调整接触姿态及将物体推入目标区域。

### D. 消融与分析

由表 I 可见，O2O-lifted 的表现总体优于 O2O-base，说明引入 Koopman 表示有助于提高性能。在仿真物体移置任务中，O2O-base 的成功率为 0%，而 O2O-lifted 的离线和在线成功率分别为 14% 和 62%。但仅使用 Koopman 表示难以保证性能稳定提升。O2O-lifted 在仿真圆形轨迹生成任务中的表现随在线适配而下降。将 Koopman 预测动力学进一步纳入动作生成后，O2O-KMPC 同时提高了学习稳定性和效率。实体圆形轨迹生成实验进一步支持这一发现，O2O-KMPC 取得了最高的离线和在线回报。图 5c 进一步比较了指令的平滑性。在 RMS 水平相近时，Cal-QL 和 O2O-base 出现明显的高频振荡，O2O-lifted 和 O2O-KMPC 的振荡均有所减弱。这一现象补充了回报的对比结果，表明动力学先验也有助于提高所生成动作在时间上的平滑性。

上述结果表明，复用 Koopman 动力学先验能够提高技能学习的样本效率。Koopman 表示支持Actor–Critic学习，共享的预测动力学通过 MPC 引导动作生成，使 RL 能集中学习以任务为条件的目标。

### E. 在软体机器人之外的适用性

本文进一步在 DeepMind Control Suite（DMC）[30] 的 Walker Stand、Walk 和 Run 任务，以及 ManiSkill [31] 的 Hopper Stand 和 Hop 任务上评估 O2O-KMPC。所有方法共用含 200,000 条转移样本的离线缓冲区及 50,000 个环境步的在线预算，并采用各自官方实现的优化设置。表 II 给出了五个训练随机种子下的平均回报和标准差，每个种子评估 100 个回合。

**表 II　Walker 和 Hopper 基准的离线到在线评估结果**

| 方法 | Walker Stand·离线 | Walker Stand·在线 | Walker Walk·离线 | Walker Walk·在线 | Walker Run·离线 | Walker Run·在线 | Hopper Stand·离线 | Hopper Stand·在线 | Hopper Hop·离线 | Hopper Hop·在线 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AWAC | 340.6 ± 8.1 | 344.3 ± 4.9 | 141.1 ± 4.9 | 145.8 ± 6.8 | 64.0 ± 1.3 | 66.4 ± 1.7 | 51.3 ± 46.3 | 130.1 ± 58.7 | 97.3 ± 25.6 | 160.3 ± 52.9 |
| IQL | 490.0 ± 12.0 | 586.1 ± 19.0 | 208.5 ± 10.0 | 275.3 ± 10.2 | 75.6 ± 1.3 | 82.9 ± 1.0 | **146.3 ± 48.4** | 389.1 ± 77.1 | **140.2 ± 45.4** | 197.8 ± 19.8 |
| Cal-QL | 290.8 ± 136.4 | 590.7 ± 246.5 | 60.6 ± 12.0 | 135.1 ± 85.4 | 45.4 ± 8.3 | 288.2 ± 114.4 | 61.7 ± 55.8 | 564.4 ± 7.2 | 51.1 ± 76.2 | 310.2 ± 34.9 |
| WSRL | 290.8 ± 136.4 | 407.3 ± 301.1 | 60.6 ± 12.0 | 66.0 ± 32.3 | 45.4 ± 8.3 | 165.3 ± 120.9 | 61.7 ± 55.8 | 418.0 ± 137.2 | 51.1 ± 76.2 | 319.8 ± 184.4 |
| RLPD | — | 965.6 ± 7.0 | — | 838.1 ± 84.1 | — | 71.1 ± 6.6 | — | 473.3 ± 93.6 | — | 167.2 ± 85.4 |
| O2O-base | 723.6 ± 99.1 | **982.1 ± 5.6** | 248.9 ± 104.3 | 949.1 ± 7.7 | 166.6 ± 43.9 | 587.0 ± 51.0 | 3.1 ± 0.7 | 558.6 ± 13.4 | 10.2 ± 7.1 | 380.7 ± 73.8 |
| O2O-lifted | 795.8 ± 131.1 | 979.9 ± 9.2 | 177.9 ± 20.1 | **954.0 ± 11.7** | 219.0 ± 23.6 | 606.0 ± 26.6 | 31.2 ± 11.5 | 575.4 ± 3.1 | 3.9 ± 1.2 | 446.8 ± 55.4 |
| O2O-KMPC | **865.0 ± 82.4** | 979.5 ± 9.9 | **306.8 ± 115.5** | 949.8 ± 14.7 | **229.9 ± 47.5** | **620.4 ± 33.7** | 102.2 ± 69.1 | **576.2 ± 5.4** | 30.4 ± 17.7 | **467.3 ± 38.9** |

在三个 Walker 任务中，O2O-KMPC 均取得最高的离线回报。在线适配后，其在 Stand 和 Walk 任务上的表现与消融变体相当，并在 Run 任务上获得最高回报。虽然 IQL 在两个 Hopper 任务上均获得更高的离线回报，但在相同交互预算下，O2O-KMPC 在 Stand 和 Hop 任务上均取得最高的在线回报。这些结果表明，所提框架能够推广至不同的机器人本体，但其离线优势因任务而异。这种差异可能部分源于 Koopman 模型难以描述 Walker 和 Hopper 中的接触切换与冲击。尽管如此，O2O-KMPC 仍在五个任务中的三个取得最高在线回报，说明即便 Koopman 动力学模型存在误差，也可以为跨任务的样本高效学习提供可复用的知识。

## V. 结论

本文提出 O2O-KMPC，将可复用的动力学学习与依赖任务的技能学习分离。Koopman 动力学先验利用与奖励无关的运动数据一次学习得到，并在不同技能之间共享。每项技能先进行离线初始化，再通过有限的在线交互习得。仿真和实体软体机器人实验表明，该方法能以较高的样本效率学习圆形轨迹生成和避障物体移置技能，其中实体机器人上的物体移置成功率从 60% 提高至 90%。Walker 和 Hopper 上的评估进一步表明，所提框架适用于不同的机器人本体。后续工作将研究如何将该框架扩展至接触动力学更复杂、观测空间更丰富的技能学习问题。

## 参考文献

[1] D. Rus and M. T. Tolley, “Design, fabrication and control of soft robots,” Nature, vol. 521, no. 7553, pp. 467–475, 2015.

[2] C. Armanini, F. Boyer, A. T. Mathew, C. Duriez, and F. Renda, “Soft robots modeling: A structured overview,” IEEE Transactions on Robotics, vol. 39, no. 3, pp. 1728–1748, 2023.

[3] E. Falotico, E. Donato, C. Alessi, E. Setti, M. S. Nazeer, C. Agabiti, D. Caradonna, D. Bianchi, F. Piqué, Y. T. Ansari, and M. Killpack, “Learning controllers for continuum soft manipulators: Impact of modeling and looming challenges,” Advanced Intelligent Systems, vol. 7, no. 2, p. 2400344, 2025.

[4] J. Kober, J. A. Bagnell, and J. Peters, “Reinforcement learning in robotics: A survey,” The International Journal of Robotics Research, vol. 32, no. 11, pp. 1238–1274, 2013.

[5] X. Wang, Y. Li, and K.-W. Kwok, “A survey for machine learning-based control of continuum robots,” Frontiers in Robotics and AI, vol. 8, p. 730330, 2021.

[6] T. Hong, J. Lee, B.-H. Song, and Y.-L. Park, “Bridging high-fidelity simulations and physics-based learning using a surrogate model for soft robot control,” Advanced Intelligent Systems, vol. 8, no. 2, p. e202500696, 2026.

[7] A. Nair, M. Dalal, A. Gupta, and S. Levine, “AWAC: Accelerating online reinforcement learning with offline datasets,” arXiv preprint arXiv:2006.09359, 2020.

[8] I. Kostrikov, A. Nair, and S. Levine, “Offline reinforcement learning with implicit Q-learning,” in International Conference on Learning Representations, 2022.

[9] M. Nakamoto, S. Zhai, A. Singh, M. S. Mark, Y. Ma, C. Finn, A. Kumar, and S. Levine, “Cal-QL: Calibrated offline RL pre-training for efficient online fine-tuning,” in Advances in Neural Information Processing Systems, 2023, pp. 62 244–62 269.

[10] Z. Zhou, A. Peng, Q. Li, S. Levine, and A. Kumar, “Efficient online reinforcement learning fine-tuning need not retain offline data,” in The Thirteenth International Conference on Learning Representations, 2025.

[11] M. O. Williams, I. G. Kevrekidis, and C. W. Rowley, “A data-driven approximation of the koopman operator: Extending dynamic mode decomposition,” Journal of Nonlinear Science, vol. 25, no. 6, pp. 1307–1346, 2015.

[12] M. Korda and I. Mezić, “Linear predictors for nonlinear dynamical systems: Koopman operator meets model predictive control,” Automatica, vol. 93, pp. 149–160, 2018.

[13] X. Zhang, C. Li, H. Mo, Y. Jiang, W. Cao, X. Xu, W. Jiang, Z. Bing, Y. Yang, X. Li, Y. Yang, H. Lu, L. li Zeng, A. Knoll, D. Hu, L. Wen, and W. Pan, “Reinforcement learning in linear embedding space unlocks generalizable control across soft robot configurations,” Nature Communications, vol. 17, no. 1, p. 7327, 2026.

[14] A. Romero, E. Aljalbout, Y. Song, and D. Scaramuzza, “Actor–critic model predictive control: Differentiable optimization meets reinforcement learning for agile flight,” IEEE Transactions on Robotics, vol. 42, pp. 673–692, 2026.

[15] K. Zheng, P. Huang, J. Casas, and G. Fettweis, “On-policy deep reinforcement learning assisted koopman bilinear model predictive control for unknown dynamical systems,” in 2025 25th International Conference on Control, Automation and Systems (ICCAS), 2025, pp. 432–437.

[16] B. Lusch, J. N. Kutz, and S. L. Brunton, “Deep learning for universal linear embeddings of nonlinear dynamics,” Nature Communications, vol. 9, no. 1, p. 4950, 2018.

[17] D. A. Haggerty, M. J. Banks, E. Kamenar, A. B. Cao, P. C. Curtis, I. Mezić, and E. W. Hawkes, “Control of soft robots with inertial dynamics,” Science Robotics, vol. 8, no. 81, p. eadd6864, 2023.

[18] D. Bruder, X. Fu, R. B. Gillespie, C. D. Remy, and R. Vasudevan, “Koopman-based control of a soft continuum manipulator under variable loading conditions,” IEEE Robotics and Automation Letters, vol. 6, no. 4, pp. 6852–6859, 2021.

[19] N. Feizi, F. C. Pedrosa, J. Jayender, and R. V. Patel, “Deep koopman approach for nonlinear dynamics and control of tendon-driven continuum robots,” IEEE Robotics and Automation Letters, vol. 10, no. 3, pp. 2926–2933, 2025.

[20] Y. Yang, Y. Jiang, W. Cao, C. Li, W. Jiang, H. Mo, X. Li, X. Xu, and X. Zhang, “Adaptive deep koopman operators for soft robot control: Application to luban lock disassembly,” IEEE Transactions on Industrial Electronics, vol. 73, no. 5, pp. 7249–7260, 2026.

[21] Y. Jiang, C. Li, Y. Yang, W. Cao, X. Xu, J. Liu, W. Jiang, and X. Zhang, “Offline reinforcement learning with koopman operators for control of soft robots,” in 2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2025, pp. 5482–5489.

[22] C. Alessi, D. Bianchi, G. Stano, M. Cianchetti, and E. Falotico, “Pushing with soft robotic arms via deep reinforcement learning,” Advanced Intelligent Systems, vol. 6, no. 8, p. 2300899, 2024.

[23] H.-J. Yang, M. Khosravi, B. Walt, G. Krishnan, and S. Sarkar, “Zero-shot sim-to-real transfer for reinforcement learning-based visual servoing of soft continuum arms,” in Proceedings of the 7th Annual Learning for Dynamics and Control Conference, 2025, pp. 1300–1312.

[24] M. S. Nazeer, C. Laschi, and E. Falotico, “RL-based adaptive controller for high precision reaching in a soft robot arm,” IEEE Transactions on Robotics, vol. 40, pp. 2498–2512, 2024.

[25] L. Elstner, E. Kyrkjebø, and M. F. Stoelen, “Combining exploration and imitation in contact-rich task learning on an articulated soft robot arm,” Frontiers in Robotics and AI, vol. 13, p. 1885625, 2026.

[26] A. Beck and M. Teboulle, “A fast iterative shrinkage-thresholding algorithm for linear inverse problems,” SIAM Journal on Imaging Sciences, vol. 2, no. 1, pp. 183–202, 2009.

[27] T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, “Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor,” in Proceedings of the 35th International Conference on Machine Learning, 2018, pp. 1861–1870.

[28] P. J. Ball, L. Smith, I. Kostrikov, and S. Levine, “Efficient online reinforcement learning with offline data,” in Proceedings of the 40th International Conference on Machine Learning, 2023, pp. 1577–1594.

[29] Z. Wei, L. Wang, C. Gao, L. Wen, and S. Liu, “ManiSoft: Towards vision–language manipulation for soft continuum robotics,” arXiv preprint arXiv:2605.18617, 2026.

[30] S. Tunyasuvunakool, A. Muldal, Y. Doron, S. Liu, S. Bohez, J. Merel, T. Erez, T. Lillicrap, N. Heess, and Y. Tassa, “dm control: Software and tasks for continuous control,” Software Impacts, vol. 6, p. 100022, 2020.

[31] J. Gu, F. Xiang, X. Li, Z. Ling, X. Liu, T. Mu, Y. Tang, S. Tao, X. Wei, Y. Yao, X. Yuan, P. Xie, Z. Huang, R. Chen, and H. Su, “ManiSkill2: A unified benchmark for generalizable manipulation skills,” in International Conference on Learning Representations, 2023.
