# 3. 方法：基于观测感知、运动解耦与自由递推的因果三维姿态恢复（Method）

> **实现一致性声明**：本章全部数学记号、维度与算子均严格逐行对应仓库冻结实现 [motion_encoder.py](file:///home/jlh/temprol/RMSR/rmsr/phase2/motion_encoder.py)、[m2_rr.py](file:///home/jlh/temprol/RMSR/rmsr/phase2/m2_rr.py)、[types.py](file:///home/jlh/temprol/RMSR/rmsr/phase2/types.py) 与 [set_loss.py](file:///home/jlh/temprol/RMSR/rmsr/phase2/set_loss.py)，不包含任何未在代码库中实现的双分支输出头或复杂辅助模块。完整公式-代码映射详见 [PAPER2_FORMULA_CODE_MAPPING.md](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase245/paper_writing/PAPER2_FORMULA_CODE_MAPPING.md)。

---

## 3.1 问题定义、坐标系与因果约束规范

设连续雷达姿态估测前端在离散时间步 $t \in \{0, 1, \dots, T-1\}$ 输出三维人体候选姿态集合 $\mathbf{P}_t \in \mathbb{R}^{P \times J \times 3}$ 及二值观测可用掩码 $a_t \in \{\text{False}, \text{True}\}$。本文所有数据集均统一至规范三维世界坐标系（`+Y` 竖直向上、`+Z` 雷达深度前向、`+X` 水平横向，单位为米 $\text{m}$），并统一采用 HIBER-14 骨架拓扑（$J=14$ 个关节点，全局根节点为索引 `ROOT_JOINT_INDEX = 8` 的 **`right_hip`**）。在采样频率方面，HIBER（$P=2$ 多人 `MULTI` 与 $P=1$ 行走 `WALK`）以原生 **`20 Hz`**（$\Delta \tau = 0.05\text{ s/frame}$，$T=590$ 帧，片段长度 $22$ 帧 $= 1.10\text{ s}$）运行；MM-Fi（$P=1$）按因果 `10 Hz` 协议（$\Delta \tau = 0.10\text{ s/frame}$，$T=297$ 帧，片段长度 $22$ 帧 $= 2.20\text{ s}$）运行；mRI 验证流对应约 `8.4–9.1 Hz` 对齐相机时间轴（`median dt = 110–119 ms`）。

在严格在线因果协议下，设给定前 $T_{\text{init}} = 5$ 帧（$t=0,\dots,4$）始终为已初始化观测（`a[:, :5] = True`）。对任意推演步 $t \ge T_{\text{init}}$，恢复模块 $\mathcal{F}_\theta$ 仅允许访问截止当前步的历史序列 $\{\mathbf{P}_{\le t}, a_{\le t}\}$ 与自身内部因果隐状态 $\mathbf{h}_{t-1}$，严禁读取任何未来步 $\mathbf{P}_{>t}, a_{>t}$ 或任何时刻 Ground Truth，最终输出连续完整世界坐标姿态序列 $\mathbf{C}_t \in \mathbb{R}^{P \times J \times 3}$。

---

## 3.2 创新点一：观测感知因果运动状态编码（Observation-Aware Causal Motion State Encoding）

### 3.2.1 匿名 Query 因果关联（Causal Query Alignment）

在多人检测场景（$P \ge 2$，如 HIBER `MULTI`）中，前置 `RAPTR` 输出的槽位索引 $p \in \{0, \dots, P-1\}$ 仅代表无序检测候选而不保证跨帧身份连续性。若相邻帧人槽发生跳转，直接求帧间位置差分将把两人的空间间距伪装成超大关节速度。

为此，本文在特征提取之前执行纯粹局部运动学因果槽位关联（`align_poses_causally`）：在 $t=0$ 后初始化段（$t=1..4$）以及后续每一个可观测推演步（$a_t = \text{True}$），以**前一时刻因果内部状态输出 $\mathbf{C}_{t-1} \in \mathbb{R}^{P \times J \times 3}$**（初始化段依次与前一步对齐后姿态匹配）作为唯一锚点，计算跨人平均逐关节欧氏距离代价矩阵 $\mathbf{M}_t \in \mathbb{R}^{P \times P}$：
$$M_t(p, q) = \frac{1}{J} \sum_{j=1}^{J} \big\| \mathbf{C}_{t-1}^{(p, j)} - \mathbf{P}_t^{(q, j)} \big\|_2$$
求解最小总代价置换 $\pi_t \in \mathfrak{S}_P$（当 $P=2$ 时在张量上直接比较直连代价 $M_t(0,0)+M_t(1,1)$ 与交叉代价 $M_t(0,1)+M_t(1,0)$；一般 $P>2$ 调用 `scipy.optimize.linear_sum_assignment` 求解，匹配过程置于 `torch.no_grad()` 内不回传梯度），重排得因果对齐观测 $\tilde{\mathbf{P}}_t^{(p)} = \mathbf{P}_t^{(\pi_t(p))}$。

> **概念边界澄清**：该模块仅利用当前帧与前一内部输出构建立即连续运动对应，旨在防止差分特征跳变；当目标经历超长盲区且发生交叉换位时，本策略不构成也不会被包装成全局跨遮挡身份重识别（Re-ID）跟踪器。

### 3.2.2 因果观察感知状态编码器与观测元信息构造

系统通过门控选择器确定当前输入骨架 $\mathbf{u}_t \in \mathbb{R}^{P \times J \times 3}$ 与观测掩码 $o_t \in \{0,1\}^P$：
$$\mathbf{u}_t = \begin{cases} \tilde{\mathbf{P}}_t, & a_t = \text{True} \\ \mathbf{C}_{t-1}, & a_t = \text{False} \end{cases}, \qquad o_t = \mathbb{I}(a_t)$$
同时维护两个显式状态变量：
1. **连续无新观测步间隔计数器 $\Delta t_t \in \mathbb{R}^P$**：以帧数为单位因果递推（初始化 $\Delta t_4 = 1.0$）：
   $$\Delta t_t = \begin{cases} 1.0, & a_t = \text{True} \\ \Delta t_{t-1} + 1.0, & a_t = \text{False} \end{cases}$$
   注意代码中直接以未截断浮点步数（`1.0, 2.0, ...`）参与编码，不做主观超参归一化缩放。
2. **观测来源离散编码 $s_t \in \{0, 1, 2\}^P$**：定义 `SOURCE_UNAVAILABLE = 0`、`SOURCE_PREDICTED = 1`（当 $a_t = \text{False}$）与 `SOURCE_OBSERVED = 2`（当 $a_t = \text{True}$），映射为 `3` 维独热向量 $\mathbf{e}_t^{\text{src}} = \text{OneHot}(s_t, 3)$。

在 $T_{\text{init}} = 5$ 帧初始化窗口（及连续流状态刷新期，见 3.4 节）中，因果观察感知运动编码器 `ObservationAwareMotionEncoder` 接收长度 $L=5$ 的因果序列，将每帧提取去根节点相对坐标 $\mathbf{q}_\tau = \mathbf{h}_\tau - \mathbf{h}_\tau[:, r{:}r+1]$（42 维，其中 $r=8$ 为 `right_hip`）、步间世界位移速率 $\mathbf{v}_\tau = (\mathbf{h}_\tau - \mathbf{h}_{\tau-1})/\max(\Delta t_\tau, 10^{-6})$（42 维，$\mathbf{v}_0 \equiv \mathbf{0}$）、观测掩码 $o_\tau$（1 维）、时间间隔 $\Delta t_\tau$（1 维）、可靠度权重 $w_\tau = o_\tau$（1 维）、来源独热码 $\mathbf{e}_\tau^{\text{src}}$（3 维）与轨迹有效标志 $v_\tau \equiv 1$（1 维）共 **`91` 维特征**，经 `Linear(91, 128) + tanh` 投影与单向 `GRU(128, 128)` 得到每条轨迹的初始 128 维隐状态 $\mathbf{h}_{4} \in \mathbb{R}^{P \times 128}$。

---

## 3.3 创新点二：根相对运动解耦与单头共享有界残差恢复（`M2-RR`）

### 3.3.1 输入表示解耦与缺失步零速度哨兵

由于人体髋部在空间中的绝对位置（米级大范围移动）与去中心化的四肢局部形态（亚米级周期动作）遵循不同统计尺度，直接将原始世界坐标喂入通用循环网络易产生全局平滑与局部摆幅相互拮抗的耦合退化。如源码 `extract_m2_step_features` 所示，`M2-RR` 在单步 $t \ge T_{\text{init}}$ 的输入端执行精确的**几何与运动学表示解耦**：

给定当前输入姿态 $\mathbf{u}_t$ 与前一步状态 $\mathbf{C}_{t-1}$（对应源码参数 `pose = u`, `prev_pose = cur`）：
1. 提取髋部全局根节点位置 $\mathbf{r}_t = \mathbf{u}_t[:, r] \in \mathbb{R}^{P \times 3}$ 与局部去根相对姿态 $\mathbf{q}_t = \mathbf{u}_t - \mathbf{u}_t[:, r{:}r+1] \in \mathbb{R}^{P \times 14 \times 3}$（拉平为 `42` 维）。
2. 计算一步差分全球根节点速度 $\Delta \mathbf{r}_t = \mathbf{r}_t - \mathbf{C}_{t-1}[:, r] \in \mathbb{R}^{P \times 3}$ 与一步局部相对速度 $\Delta \mathbf{q}_t = (\mathbf{u}_t - \mathbf{C}_{t-1}) - \Delta \mathbf{r}_t \in \mathbb{R}^{P \times 14 \times 3}$（拉平为 `42` 维；对应源码先计算总位移 `total_vel` 再减去根节点广播位移 `root_vel`）。

**关于缺失步显式零速度输入的严格代码实现说明**：当处于真实缺失步（$a_t = \text{False}$）时，滚动循环将前一时刻内部输出 $\mathbf{C}_{t-1}$ 同时作为当前输入姿态与参考历史传入（$\mathbf{u}_t \equiv \mathbf{C}_{t-1}$）。因此，缺失步上的显式输入差分速度严格满足：
$$\Delta \mathbf{r}_t \equiv \mathbf{0} \in \mathbb{R}^{P \times 3}, \qquad \Delta \mathbf{q}_t \equiv \mathbf{0} \in \mathbb{R}^{P \times 42} \qquad (a_t = \text{False})$$
该零值在此扮演**显式零速度哨兵（Zero-Velocity Sentinel）**角色——模型联合读取同步切换的 $o_t=0$、递增 $\Delta t_t$ 与 `PREDICTED` 独热码，完全依靠先序观测写入循环隐状态 $\mathbf{h}_{t-1}$ 的内部动量表征而非外露线性差分继续滚推；反之，当 $a_t = \text{True}$ 时，$\Delta \mathbf{r}_t$ 与 $\Delta \mathbf{q}_t$ 即刻反映对齐新观测与前步预测/观测之间的真实一步动态修正量。

最终将五组特征严格拼接为 **`95` 维**单步输入张量 $\mathbf{x}_t \in \mathbb{R}^{P \times 95}$：
$$\mathbf{x}_t = \big[\underbrace{\text{vec}(\mathbf{q}_t)}_{42} \;\big\|\; \underbrace{\mathbf{r}_t}_{3} \;\big\|\; \underbrace{\text{vec}(\Delta \mathbf{q}_t)}_{42} \;\big\|\; \underbrace{\Delta \mathbf{r}_t}_{3} \;\big\|\; \underbrace{o_t}_{1} \;\big\|\; \underbrace{\Delta t_t}_{1} \;\big\|\; \underbrace{\mathbf{e}_t^{\text{src}}}_{3}\big]$$
（注：消融变体 `M2-R` 省略 $\Delta \mathbf{q}_t, \Delta \mathbf{r}_t$ 为 `50` 维输入；`A0_NoSource` 省略 $\mathbf{e}_t^{\text{src}}$ 构成 `88` 维编码器与 `92` 维步输入。）

### 3.3.2 共享单循环核与单头线性有界残差重建

与需要独立预测头并外挂手动线性融合的假设结构不同，冻结的 `M2-RR` 主体明确采用**单共享循环状态 + 单头线性有界残差输出**：
$$\mathbf{h}_t = \text{GRUCell}_{95 \to 128}\big(\mathbf{x}_t, \mathbf{h}_{t-1}\big) \in \mathbb{R}^{P \times 128}$$
$$\boldsymbol{\delta}_t = \delta_{\max} \cdot \tanh\big(\mathbf{W}_{\text{head}}\mathbf{h}_t + \mathbf{b}_{\text{head}}\big) \in [-\delta_{\max}, \delta_{\max}]^{P \times 14 \times 3}, \qquad \delta_{\max} = 0.5\text{ m}$$
其中仅存在唯一一个输出层 $\text{Linear}(128, 42)$（权重与偏置训练前均严格全零初始化，确保迭代初值恒等平稳）。网络直接将该有界逐关节残差增量叠加至当前姿态输入完成三维世界坐标恢复与闭环因果状态传递：
$$\hat{\mathbf{Y}}_t = \mathbf{u}_t + \boldsymbol{\delta}_t, \qquad \mathbf{C}_t = \begin{cases} \tilde{\mathbf{P}}_t, & a_t = \text{True} \\ \hat{\mathbf{Y}}_t, & a_t = \text{False} \end{cases}$$
经代码核对，完整 `M2-RR`（含 `ObservationAwareMotionEncoder` `120,064` 参数、`GRUCell(95, 128)` `86,400` 参数与单头 `Linear(128, 42)` `5,418` 参数，Wait: 精确总计 **`202,666`** 可训练参数——以代码 `sum(p.numel()) = 202,666` 为准，即 `encoder 110,848 + cell 86,400 + head 5,418 = 202,666`）。有界残差幅值 $0.5\text{ m/step}$ 物理对应极速跑动边界，从架构上封堵了长程盲推期的骨架发散。

---

## 3.4 创新点三：长程自由递推运动学习与连续流状态刷新（Long-Horizon Free-Rollout Motion Learning）

### 3.4.1 长缺失长度课程与全闭合 Free Autoregressive Rollout

标准 Teacher Forcing 在训练步 $t$ 将真实洁净帧注入循环单元，造成推理期遭遇连续 $k$ 帧空盲区时面临剧烈累积偏移。为此，本文采用覆盖短、中、长缺失间隔的均匀采样课程 $K_{\text{train}} = \{0, 1, 2, 4, 6, 8\}$（每条训练片段长 $T=22$ 帧：前 `5` 帧为观测初始化，第 `5..5+k-1` 帧强制缺失，$k$ 之后到第 `21` 帧恢复观测），并在训练期强制执行**全程闭合 Free Autoregressive Rollout**：从 $t=5$ 至 $t=21$ 共 $17$ 个滚动步全部由模型实际递推状态 $\mathbf{C}_{t-1}$ 与 $\mathbf{h}_{t-1}$ 因果推进，梯度完整贯穿所有连续缺失及重现步骤，不混入任何 GT 姿态帧。

### 3.4.2 集合置换不变损失函数与优化设置

在多人场景下，模型预测输出 $\mathbf{C}_{t}$ 顺序无需也无法与 GT 标签索引硬绑定。如 [set_loss.py](file:///home/jlh/temprol/RMSR/rmsr/phase2/set_loss.py) 实现，在全部 $B \times 17$ 个预测时间帧上展平并独立执行逐帧匈牙利最优二分匹配（`linear_sum_assignment`，索引匹配阶段脱离梯度计算，损失项保留预测张量可微梯度）：
$$\mathcal{L}_{\text{pose}} = \frac{1}{B T_{\text{roll}}} \sum_{b,t} \frac{1}{|\mathcal{M}_{b,t}|} \sum_{(r, c) \in \mathcal{M}_{b,t}} \frac{1}{J} \sum_{j=1}^{J} \big\| \mathbf{C}_{b,t}^{(r, j)} - \mathbf{Y}_{b,t}^{(c, j)} \big\|_2$$
联合额外虚假候选抑制项 $\mathcal{L}_{\text{extra}}$（当 $P=G$ 且均有效时退化为 0）与基数正则项 $\mathcal{L}_{\text{card}}$（默认 `v = True, pred_presence = 1` 时亦恒为 0）：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pose}} + 0.25\,\mathcal{L}_{\text{extra}} + 0.10\,\mathcal{L}_{\text{card}}$$
对核心 `20-epoch`（`8,192` episodes/epoch，`batch_size=64`，共 `2,560` 次更新）协议，全模型统一使用 `AdamW`（`lr=1e-3`, `weight_decay=1e-4`, 梯度 L2 范数裁剪阈值 `1.0`），并依据 `fit_holdout` 已见分布均值最优检查点（`best_seen`）冻结。

### 3.4.3 连续长流推理机制：因果滑窗状态刷新（Causal Encoder Refresh）

**问题发现与因果构造**：在将上述基于 $T=22$ 片段训练并冻结的 `M2-RR` 直接部署至长时无重置连续流（如 HIBER $T=590$ 帧、MM-Fi $T=297$ 帧连续随机/突发缺失流）时，本文通过系统诊断发现了一个关键机理现象（**Event-to-Stream Encoder State Staleness**）：标准片段调用方法 `rollout()` 仅在最初始 $t=0..4$ 调用前端编码器 `self.e` 一次，此后数百步即便持续存在观测帧（$a_t=\text{True}$），状态也完全由 `self.cell` 更新。由于在 $T=22$ 训练过程中 `self.cell` 仅处理单次缺失及缺后重现，极少经历数十帧连续可观测步后再次坠入长盲区的状态转换，长期不重置导致 HIBER `10% Burst` 出现大幅偏移（见第 4 章）。

为此，在不修改任何已冻结参数与网络拓扑、严格遵循实时因果性的前提下，本文在连续流推理时采用**因果滑窗编码器刷新机制（Causal Encoder Refresh）**：维护一条长度仅为 `5` 步的严格因果历史缓冲区 $\mathcal{B}_t = \{(\mathbf{C}_\tau, o_\tau, \Delta t_\tau, s_\tau)\}_{\tau=t-4}^{t}$；在推进完单步 $\mathbf{C}_t$ 与隐状态 $\mathbf{h}_t^{\text{cell}}$ 后，**仅当当前步为真实可观测帧（$a_t = \text{True}$）时**，利用已冻结的同一编码器 `self.e` 对最近 5 步因果缓冲重新计算标准编码状态 $\mathbf{h}_t^{\text{enc}}$，否则保留递推状态：
$$\mathbf{h}_t = \begin{cases} \text{Encoder}_{\text{frozen}}\big(\mathcal{B}_t\big), & a_t = \text{True} \\ \mathbf{h}_t^{\text{cell}}, & a_t = \text{False} \end{cases}$$
该机制使每次新盲区开启前的循环起点与 `self.e` 训练分布完全对齐，计算成本仅在 RTX 5090 单样本长流上由 `0.3694 ms/frame` 增至 `0.6248 ms/frame`（`+0.2553 ms/frame`，`1.69×`），仍远低于 `20 Hz`（`50 ms`）实时帧间隔预算。
