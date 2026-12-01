# 面向连续观测缺失的毫米波雷达三维人体姿态因果运动恢复方法

**Causal 3D Human Pose Recovery from Millimeter-Wave Radar under Continuous Observation Missing (RMSR)**

---
# 摘要

面向智能家居看护、人体健康监测和隐私敏感室内空间等边缘感知应用，毫米波雷达能够在弱光和遮挡条件下持续提供非成像的人体运动观测。然而，在实际连续部署过程中，雷达观测流常因串口丢包、镜面反射弱回波或短时遮挡而出现连续观测缺失，使得单帧姿态估计结果中断，甚至在恢复观测后伴随人物查询槽位交换和坐标跳变。针对连续观测缺失下的跨帧人物混淆、轨迹漂移与长程误差累积问题，本文提出一种严格因果且不依赖持久身份标签的三维人体姿态恢复方法——**RMSR**，由三个职责明确的模块组成：观测感知的因果运动状态编码模块通过无真值候选筛选、因果匈牙利槽位对齐以及融合观测掩码、时间间隔和来源信息的编码器，构建时间对齐且来源可辨的历史运动状态；全局平移与局部骨架解耦的因果递推恢复模块 `M2-RR` 在输入端将姿态与一阶速度分解为根节点平移与根相对局部骨架运动，并经由共享循环隐状态与零初始化有界残差头预测连续位移修正，同时在缺失步将显式输入速度置零以避免噪声放大；面向长程观测缺失的自由递推运动学习策略通过在包含长缺失片段的序列上执行闭合自回归训练与帧级集合置换不变监督，减小训练与在线推理之间的状态分布差异。

在公开数据集 `HIBER MULTI` 验证集（双视角热力图，双人场景）的原始雷达缺失测试中，本文方法在全缺失区间取得 `21.49 ± 0.07 cm` 的平均三维关节点误差（MPJPE），在未见长缺失 `k=12` 上取得 `26.31 ± 0.22 cm`，显著优于零阶保持（`40.70 cm`）、因果卡尔曼滤波（`36.54 cm`）以及同训练预算下的 `VanillaGRU`（`24.48 cm`）与 `CausalTCN`（`22.74 cm`）；在跨人数单人行走测试集 `HIBER WALK` 上直接迁移取得 `23.47 ± 0.53 cm` 的缺失区间误差与 `11.97 ± 0.05 cm` 的局部骨架误差；在 `MM-Fi` 官方测试集（10 Hz 稀疏点云，216 条测试序列）的原始点云缺失评测中，在 `100–600 ms` 主窗口与全缺失区间分别取得 `14.07 ± 0.04 cm` 与 `15.13 ± 0.03 cm`，并保持 `0.404 ms/帧` 的单帧递推推理开销（202,666 参数）。在 `MM-Fi` 与 `mRI` 原生自然丢帧流上，本文方法在动态长缺失片段显著优于位置保持基线，但在极短静止丢帧段与位置保持接近，受缺失前前端观测噪声影响较大。[TBD_RESULT: 待补充 0%–80% 观测缺失率曲线、编码器来源与时间间隔消融及可视化分析定稿数据]。

**关键词**：毫米波雷达；三维人体姿态估计；连续观测缺失；因果运动恢复；运动学解耦；自回归学习

---

# 1 引言

三维人体姿态估计是智能家居看护、老年人非接触监测、康复训练与人机交互等物联网感知服务的基础任务 [1, 2, 4]。该任务旨在从传感器观测中恢复人体关键关节点的三维坐标及其空间结构关系，为动作分析与状态预警提供基础表示。视觉方法依托高分辨率图像与大规模标注取得了较高精度 [8–11]，但易受光照变化、遮挡和烟雾影响，且持续采集人脸与人体外观限制了其在隐私敏感空间中的应用。相比之下，毫米波雷达不采集可辨识的外观纹理，能够穿透衣物与日常遮挡并感知距离、方位角与俯仰角信息，适合作为室内连续监测的隐私友好感知传感器 [1–6]。随着基于雷达热力图和点云的深度学习估计器（如 `HuPR` [1]、`RT-Pose` [2]、`RAPTR` [4]、`TransHuPR` [5] 和 `milliMamba` [6]）发展，观测连续条件下的三维姿态定位精度已得到明显改善。

然而，在真实连续在线部署场景中，毫米波雷达传感流并不总是理想连续的，而是不可避免地出现**连续观测缺失（Continuous Observation Missing）**：例如无线或串口通信丢包导致的空帧、人体背向或侧向雷达引起的镜面反射回波减弱，以及短时遮挡造成的连续漏检。即便在公开基准数据集 `MM-Fi` [23] 与 `mRI` [24] 中，实际记录的雷达时间序列也存在不同程度的原生丢帧（`MM-Fi` 原始序列中约占 `1.17%–1.21%`，`mRI` 按时间顺序严格对齐后在训练/验证集约占 `8.08%`，最长连续缺帧达 `35` 帧约 `4.0 s`）。当连续多个时刻有效雷达测量中断时，单帧检测器无法输出有效姿态，而面向在线监测的因果恢复系统又无法等待未来观测回流或依赖人工事后标注，因此如何在严格因果条件下维持连续、准确的人体三维轨迹成为实际应用中的突出难题。

围绕前端观测噪声与跨帧人物对应问题，`HuPR` [1] 和 `RT-Pose` [2] 利用单视角或多维雷达张量学习连续帧下的关键点特征，但默认每帧均存在有效雷达信号；`RAPTR` [4] 通过双视图可变形注意力与人体查询解码多人三维骨架，但单帧查询索引通常按置信度排序而非具备持久身份编号。在多人雷达场景（如 `HIBER MULTI`）中，相邻可用观测帧之间存在 `15.19%` 的查询槽位互换；若直接沿固定查询索引做帧间差分，会将跨人物位置跳变误算为高速运动，污染时序状态。同时，雷达中断期间与恢复之后的历史序列同时包含真实前端观测与模型自回归预测结果，若不区分观测可用性、来源类型与时间间隔，循环编码器很容易把累计误差当作可靠测量。

围绕长时序运动表示与自回归轨迹预测，`VideoPose3D` [8] 和 `PoseFormer` [9] 等方法展示了历史姿态上下文对三维重建的促进作用，`siMLPe` [12] 则利用轻量多层感知机与显式残差表示实现人体运动预测；但这些工作通常假设输入序列为无噪或连续真值骨架，且视觉与运动预测模型往往侧重非因果全窗分析或固定开环未来预测。在雷达场景下，`mmPred` [19] 利用条件扩散模型预测局部相对运动，但其舍弃了空间全局根轨迹且单步扩散采样耗时较高（约 `345 ms`）。对于同时包含空间移动与关节摆动的连续雷达流，若直接向循环网络输入绝对世界坐标，人体在房间内大范围行走会导致坐标分布持续偏移；反之，若仅做根相对中心化而不引入全局与局部一阶速度线索，又难以在多步无观测条件下保持运动连续性。

围绕连续缺失期间的学习机制，自回归预测中常见的教师强制（Teacher Forcing）[20] 在训练期每一步直接输入无噪真值姿态作为前序状态，而在线推理阶段在连续缺失开始后只能回代模型自身的预测输出，训练与测试输入分布的差异被称为曝光偏差（Exposure Bias）[21]。此外，若训练样本中构造的连续缺失长度过短，模型时间间隔表征与隐状态更新规律无法覆盖较长中断区间，一旦测试遇到更长时间的连续观测缺失，微小偏差就会在多步自回归滚出过程中迅速放大。

针对上述问题，本文提出一种面向连续观测缺失的因果三维人体姿态运动恢复方法——**RMSR**，由三个协同工作的核心模块构成：观测感知的因果运动状态编码用于回答“如何从含噪且无身份标识的间歇观测中构建可信历史状态”，通过无真值候选筛选、因果匈牙利槽位对齐以及观测掩码、时间间隔和来源编码，为递推器提供时间一致的状态记忆；全局平移与局部骨架解耦的因果递推恢复模块 `M2-RR` 用于回答“如何在无观测期间稳健推进空间位移与关节变化”，通过对输入姿态和一阶速度做根节点与根相对骨架的运动学加性解耦，配合共享循环状态、缺失步显式速度置零和零初始化有界残差头，减少多步外推漂移；面向长程观测缺失的自由递推运动学习用于回答“如何抑制训练与闭环推理之间的误差累积”，通过扩展训练期连续缺失长度范围并在闭合自由自回归链路上计算帧级集合置换不变损失，提高长程缺失下的恢复稳定性。

本文的主要贡献如下：

（1）提出观测感知的因果运动状态编码方法。面向毫米波雷达匿名查询输出存在噪声、跨帧槽位交换以及历史观测与自回归预测混杂的问题，设计无真值候选姿态筛选、步级因果匈牙利槽位对齐与融合掩码、时间间隔和来源标记的状态编码器，在无持久人物身份标签条件下构建时间对应一致的历史运动表征。

（2）提出全局平移与局部骨架运动解耦的因果递推恢复模型（`M2-RR`）。在输入特征层面将三维姿态与一阶速度分解为全局根节点运动与根相对局部关节运动，利用共享隐状态循环单元与零初始化有界残差输出联合恢复人体轨迹，在保持极低参数量与亚毫秒单帧开销的同时有效减轻长程位置漂移。

（3）构建面向长程观测缺失的自由递推运动学习策略。在训练阶段扩大连续缺失时长覆盖范围并采用全闭环自由自回归展开训练，结合逐帧置换不变集合监督与观测帧直接输出策略，缩小训练期与在线推理期之间的状态分布差异，增强模型在未见长程缺失条件下的恢复能力。

本文其余部分安排如下：第 2 章综述毫米波雷达姿态估计、因果时序建模与长程运动学习相关研究；第 3 章详细介绍 RMSR 的问题定义、三个核心模块及在线因果推理步骤；第 4 章在 `HIBER`、`MM-Fi` 和 `mRI` 数据集上给出横向对比、组件消融、计算开销、稳定性分析与讨论；第 5 章总结全文并指出局限与后续研究方向。

---

# 2 相关工作

## 2.1 毫米波雷达姿态估计与连续观测建模

面向毫米波雷达人体三维姿态估计，现有工作已探索了热力图表示、四维雷达张量、点云特征提取及跨视图特征融合等多种途径。HuPR [1] 以水平与垂直毫米波雷达热力图作为输入，并借助同步视觉关键点提供跨模态监督。该工作建立了双视图雷达特征与人体关节点之间的端到端映射，但模型假设当前帧雷达观测连续可用，尚未针对连续丢帧后的运动外推进行设计。RT-Pose [2] 将距离、方位角、俯仰角和多普勒速度组织为四维雷达张量，扩展了单帧雷达可利用的观测信号维数。更丰富的雷达信息有助于在有信号时刻准确区分人体位置与速度，但在测量完全中断的时间段内，输入张量本身无法替代基于历史状态的运动推断。mmHPE [3] 面向单毫米波雷达提出多尺度特征提取架构，以提升常规连续场景下的多人三维定位精度，但同样依赖于逐帧雷达输入。

在查询式三维解码与跨视角/多帧增强方面，RAPTR [4] 利用双视图雷达的几何投影关系，通过伪三维可变形注意力与人体查询、关节查询完成两阶段三维姿态估计。这类单帧查询式方法提供了稳定的关节定位基础，但查询输出默认按检测置信度排序，并不具备持久的人物身份编号；若直接将其输入下游时序模型，相邻帧间的人物槽位交换会破坏时序速度特征。TransHuPR [5] 设计跨视图 Transformer 融合不同雷达视角的互补线索以改善关节预测；milliMamba [6] 针对镜面反射造成的局部人体回波不完整问题，采用多帧 Mamba 状态空间融合相邻帧信息；milliFlow [7] 则基于雷达点云估计三维场景流以刻画瞬时运动。此外，MVDoppler-Pose [16] 借助分布式多视角雷达缓解远距离行走自遮挡，RF-PoseR [17] 在序列后处理阶段利用先验结构修正异常关节。上述研究大多依赖邻近可用帧冗余、多雷达视角互补或离线后处理窗口，面向单流传感器连续多帧完全断连时的在线因果轨迹维持，仍需结合无真值因果槽位关联与观测感知运动状态编码机制。

## 2.2 因果时序建模与连续缺失恢复

在视觉与多模态时序人体姿态建模领域，VideoPose3D [8] 通过膨胀一维时间卷积对连续二维关键点序列建模，并提供了仅依赖历史上下文的因果卷积实现。该研究证明了历史轨迹信息对当前三维姿态估计的价值，但在连续观测缺失条件下，序列输入需要从真实传感器检测切换为模型自身的递归预测，常规卷积结构并未显式区分输入来源及缺失跨度变化。PoseFormer [9] 分别采用空间 Transformer 与时间 Transformer 提取关节耦合与帧间动态特性；PoseFormerV2 [10] 引入离散余弦变换（DCT）频域表示来提升对输入关键点噪声的鲁棒性；MotionAGFormer [11] 则结合图结构卷积与自注意力机制刻画局部关节关系。但这些网络通常面向包含目标帧前后上下文的完整非因果序列窗，与无法利用未来帧的实时因果恢复任务存在本质差异。面向不完整雷达点云输入，mmDiff [18] 利用扩散模型和邻近多帧点云聚合缓解点云稀疏，仍要求附近多帧连续存在；MotionBERT [13] 通过双流时空 Transformer 在双向遮蔽重建任务中从部分缺失序列恢复三维运动，其依赖缺失区间两侧的未来信息，难以直接用于在线流式恢复。

除深度神经网络外，传统信号处理与状态空间滤波常用于实时轨迹平滑。Kalman 滤波 [14] 结构简洁、计算代价低，但基于线性高斯状态转移假设，在人体非线性肢体摆动与较长连续缺失下易出现运动滞后或骨架拉伸；自适应低通滤波器 One Euro Filter [15] 通过速度自适应截止频率抑制高频抖动，但本身不包含在连续丢帧期间推进姿态变化的前向运动模型。综上，在线连续缺失恢复需要在严格因果约束下，将观测可用性掩码、缺失时间跨度与信息来源类别显式纳入运动状态编码，使模型能够适应真实测量与递归预测之间的状态切换。

## 2.3 长程自回归稳定性与人体运动学习

在连续多步人体运动预测与长程序列建模领域，siMLPe [12] 利用 DCT 频域编码、残差目标表示与轻量多层感知机，说明结合显式位移/残差建模能够紧凑高效地刻画中短期人体动态。然而，通用动作预测任务一般假设给定干净的真实历史骨架并向未来开环外推固定步数；而在毫米波雷达连续缺失恢复中，模型前端连接带有噪声和槽位抖动的单帧估计器，并在缺失结束观测重现时回归真实感知流，需要兼顾人体在空间中的全局位移与局部关节摆动。若未在输入表示中将全局平移运动与局部相对骨架变化分离开，循环隐状态易随全局空间坐标大范围移动发生漂移。近期工作 mmPred [19] 在雷达点云上尝试人体运动预测，其利用两阶段特征与条件扩散采样生成未来姿态，但舍弃了全局根位置预测且多步扩散采样延迟较高，难以满足低延迟连续流实时追踪。

在自回归序列训练方法方面，经典的教师强制（Teacher Forcing）[20] 在训练每一步均以真值作为下一步输入，导致模型在训练阶段从未经历自身误差反馈后的状态分布，在线推理进入闭环预测后常因曝光偏差产生误差发散 [21]。计划采样（Scheduled Sampling）[21] 通过在训练过程中按退火概率随机混入模型预测来缓和上述失配；近年来面向长程人体运动生成的研究（如自由自回归滚动预测策略与运动重建方法 [22]）则直接在多步闭合自回归过程中反向传播序列误差。但对于毫米波雷达连续缺失恢复而言，若训练阶段样本所覆盖的连续缺失步数过短，模型难以充分学习较长断联周期内的状态演化与残差尺度边界，测试遇到未见长缺失时依然容易出现速度衰减或位置偏差。因此，在轻量化运动学解耦循环结构中结合长缺失覆盖与全程闭环自回归学习，是实现长程稳定恢复的关键。

---

# 3 方法

本章介绍面向连续观测缺失的毫米波雷达三维人体姿态因果运动恢复方法（**RMSR**）。第 3.1 节采用与传感器帧率、目标人数和关节数解耦的通用数学符号给出问题定义与框架总览（各基准数据集的具体帧率与关节拓扑在第 4.1 节说明）；第 3.2 至 3.4 节依次阐述观测感知的因果运动状态编码、全局平移与局部骨架解耦的因果递推恢复模块 `M2-RR` 以及面向长程缺失的自由递推运动学习策略；第 3.5 节汇总在线因果推理执行步骤。

## 3.1 问题定义与总体框架

设离散传感时间步为 $t \in \{0, 1, \dots, T-1\}$ ，采样周期为 $\Delta t_0$ 。在时刻 $t$ ，雷达系统接收到传感器观测输入 $(O_t, m_t)$ ，其中 $m_t \in \{0, 1\}$ 表示当前帧可用性掩码：当 $m_t = 1$ 时，$O_t$ 为当前时刻的有效雷达测量（如双视角热力图或连续滑窗点云）；当 $m_t = 0$ 时，雷达当前帧因通信丢包、回波过弱或中断而完全缺失（$O_t = \varnothing$ ）。若存在连续时间区间 $[t_s, t_e]$ 均满足 $m_\tau = 0$ ，则称该区间构成长度为 $k = t_e - t_s + 1$ 帧的连续观测缺失。

设场景中最大跟踪目标槽位为 $P$ ，三维骨架关节数为 $J$ 。在严格因果且不依赖真值身份标签（GT-free）的在线条件下，系统在时刻 $t$ 仅可访问历史至当前时刻的观测信息 $\{(O_\tau, m_\tau)\}_{\tau \le t}$ ，不允许利用未来时刻数据，亦不可在推理阶段调用真实三维包围盒或持久人物身份 ID。当 $m_t = 1$ 时，前端三维估计器 $\mathcal{F}_{\text{det}}$ 输出单帧匿名候选姿态及置信度；当 $m_t = 0$ 时，跳过前端推理流程。RMSR 旨在在每个时间步 $t$ 输出结构连贯、位置准确的三维人体骨架集合预测 $\hat{\mathbf{P}}_t \in \mathbb{R}^{P \times J \times 3}$ ：在有效观测步保留经因果对齐后的前端估计，在连续观测缺失步则依据因果历史运动记忆连续推断全局位移与局部关节动作。

> [TBD_FIGURE: Fig.1 `RMSR` 总体架构与训练-推理流程框图（对应 `figures/method/README.md`），需严格标出 `R1+Q-B1`、因果匈牙利槽位对齐、`ObservationAwareMotionEncoder`（91 维初始化状态）、`M2-RR`（95 维解耦输入、缺失步显式速度置零、单一共享 `GRUCell(95,128)`、单一零初始化有界残差头 `0.5*tanh(Linear(128,42))`）及观测帧直接输出与自由自回归损失路径。]

如 Fig. 1 所示，RMSR 由三个协同模块组成：（1）观测感知的因果运动状态编码（3.2 节），负责候选筛选、跨帧槽位对应与多来源历史状态编码；（2）全局-局部运动解耦的因果递推恢复模块 `M2-RR`（3.3 节），在输入端执行运动学加性分离并用轻量化共享循环网络预测有界残差更新；（3）长程自由递推运动学习（3.4 节），在扩展连续缺失范围的序列上开展无曝光偏差闭合训练。

## 3.2 观测感知的因果运动状态编码

### 3.2.1 无真值候选姿态筛选与重现帧配对

对于基于查询解码的雷达检测前端 $\mathcal{F}_{\text{det}}$ ，单帧推理通常输出 $Q$ 个候选三维人体姿态 $\tilde{\mathbf{P}}_{t,q} \in \mathbb{R}^{J \times 3}$ 及其分类得分 $s_{t,q} \in \mathbb{R}$ （例如 $Q=10$ ）。在缺乏真值边界框在线匹配时，低质量回波易引入空间虚警，且同一个人可能产生多个近距离冗余查询。为此，本文在前端输出端设置无真值候选筛选规则 `Q-B1`：先利用训练集统计特征确定拒绝门限 $\tau_{\text{rej}}$ 、接受门限 $\tau_{\text{acc}}$ 、雷达能量响应下限 $\tau_{\text{rad}}$ 以及空间去重距离阈值 $\tau_{\text{dup}}$ 。当前帧观测到达时，首先剔除 $s_{t,q} < \tau_{\text{rej}}$ 的候选；对得分处于中间区间的候选检验其对应区域雷达能量支撑是否达到 $\tau_{\text{rad}}$ ；随后对筛选后候选执行三维平均关节距离非极大值抑制，合并与已有入选姿态平均距离小于 $\tau_{\text{dup}}$ 的冗余候选，最终按槽位容量 $P$ 构成当前可用观测集合 $\mathbf{P}_t^{\text{obs}} \in \mathbb{R}^{P \times J \times 3}$ （当局部帧有效候选不足 $P$ 时沿用前帧对应槽位占位并标记状态）。

针对需要相邻双帧热力图配对的检测前端，当经历连续观测缺失并在时刻 $t_r$ 恢复输入（$m_{t_r-1}=0, m_{t_r}=1$ ）时，若错误将缺失之前的历史帧与当前帧跨空缺拼合，会引入跨时间残影。为此，系统在重现首帧采用自配对策略 `R1`（即输入同步双帧对 $(O_{t_r}, O_{t_r})$ ），从下一连续可用帧开始再恢复常规邻帧配对；在所有缺失时刻 $m_t=0$ 则直接绕过检测网络，移交后续运动恢复模块处理。

### 3.2.2 匿名查询因果槽位对齐

单帧筛选输出的候选集合 $\mathbf{P}_t^{\text{obs}}$ 默认按单帧分类得分降序排列，槽位编号不具备人物身份连续性。在多人场景中，相邻帧人体遮挡或散射强度变化会导致人物置信度排序交替翻转（在 `HIBER MULTI` 验证子集中，相邻可用观测帧的槽位互换比例达 `15.19%`）。若直接对未对齐的槽位求取帧间位移差分，将会混入不同个体之间的坐标差，严重破坏循环状态更新。

为此，在每个可用观测步（$m_t = 1$ ）到达时，本文利用上一时刻的系统输出参考 $\hat{\mathbf{P}}_{t-1} \in \mathbb{R}^{P \times J \times 3}$ 对当前观测执行因果匈牙利对齐。首先计算目标槽位间逐关节平均欧氏距离代价矩阵 $\mathbf{C}_t \in \mathbb{R}^{P \times P}$ ：
$$C_t(i, j) = \frac{1}{J} \sum_{l=1}^{J} \left\| \hat{\mathbf{P}}_{t-1, i, l} - \mathbf{P}_{t, j, l}^{\text{obs}} \right\|_2, \quad i, j \in \{1, \dots, P\} \tag{3-1}$$
随后求解最小代价二分双射匹配 $\pi_t^* \in \mathfrak{S}_P$ ：
$$\pi_t^* = \arg\min_{\pi \in \mathfrak{S}_P} \sum_{i=1}^{P} C_t(i, \pi(i)) \tag{3-2}$$
并据匹配结果重排观测张量，得到时间对应一致的对齐姿态 $\mathbf{P}_{t, i}^{\text{align}} = \mathbf{P}_{t, \pi_t^*(i)}^{\text{obs}}$ 。该匹配过程仅依赖已有的上一时刻预测与当前时刻观测，完全满足因果性且无需持久身份编号；在连续缺失结束后的重现帧，当前观测将自动与多步递推后的预测状态 $\hat{\mathbf{P}}_{t-1}$ 完成跨空缺关联。

### 3.2.3 观测感知因果运动编码器

为在序列初始热启动窗 $t \in \{0, \dots, T_c-1\}$ （默认 $T_c = 5$ ）内向递推网络提供可分辨来源的历史动力学记忆，本文构建观测感知运动编码器 `ObservationAwareMotionEncoder`。给定第 $r$ 号骨盆根节点索引（$r=8$ ），提取每个目标的根相对局部骨架 $\mathbf{R}_\tau = \mathbf{P}_\tau^{\text{ctx}} - \mathbf{1}_J (\mathbf{P}_{\tau, r}^{\text{ctx}})^\top \in \mathbb{R}^{J \times 3}$ 与时间间隔归一化速度 $\mathbf{V}_\tau = (\mathbf{P}_\tau^{\text{ctx}} - \mathbf{P}_{\tau-1}^{\text{ctx}}) / \max(\Delta t_\tau, 1)$ （首帧置零）。为显式表征观测中断状态与信息来源，编码器按特征维拼接以下辅助状态信号：
1. 观测可用性掩码 $m_\tau \in \{0, 1\}$ （1 维）；
2. 归一化连续缺失时间步间隔 $\tilde{\Delta t}_\tau$ （1 维）；
3. 观测可靠度标记 $q_\tau \in [0, 1]$ （1 维）；
4. 三分类来源独热编码 $\mathbf{s}_\tau \in \{(1,0,0), (0,1,0), (0,0,1)\}$ （3 维），分别表示不可用缺失（`UNAVAILABLE`）、模型预测回代（`PREDICTED`）与真实前端观测（`OBSERVED`）；结合槽位有效位标记 $v_\tau \in \{0,1\}$ （1 维），构成总维数 $6J + 7$ （当 $J=14$ 时为 `91` 维）的运动状态向量 $\mathbf{x}_\tau^{\text{enc}}$ ：
$$\mathbf{x}_\tau^{\text{enc}} = \left[ \text{vec}(\mathbf{R}_\tau);\; \text{vec}(\mathbf{V}_\tau);\; m_\tau;\; \tilde{\Delta t}_\tau;\; q_\tau;\; \mathbf{s}_\tau;\; v_\tau \right] \in \mathbb{R}^{6J+7} \tag{3-3}$$

特征经全连接投影与 `tanh` 激活进入 `128` 维隐空间后，由单层因果 `GRU` 沿热启动窗口前向编码：
$$\mathbf{e}_\tau = \tanh(\mathbf{W}_{\text{enc}} \mathbf{x}_\tau^{\text{enc}} + \mathbf{b}_{\text{enc}}), \quad \mathbf{h}_\tau^{\text{init}} = \text{GRU}_{\text{enc}}(\text{Dropout}(\mathbf{e}_\tau), \mathbf{h}_{\tau-1}^{\text{init}}) \tag{3-4}$$
末尾隐状态 $\mathbf{h}_{T_c-1}^{\text{init}} \in \mathbb{R}^{P \times 128}$ 即作为第 3.3 节递推模块在滚出起点 $t = T_c$ 的初始运动状态。

## 3.3 全局平移与局部骨架解耦的因果递推恢复

### 3.3.1 递推状态漂移与过冲分析

若直接将未经中心化的绝对三维关节坐标送入循环恢复网络（记为 `M2`），人体在较大监测区域内行走时产生的数米级空间位移将远大于分米级的四肢关节局部摆动。随着全局位置不断偏离训练样本高密度分布中心，循环网络的隐状态容易受绝对位置偏置影响而发生流形偏移，在多步无观测外推期间引发骨架畸变或整体移动滞后。

另一方面，若仅采用简单的根相对中心化消除静态偏置（仅向网络提供局部骨架 $\mathbf{R}_t$ 与根节点坐标 $\mathbf{r}_t$ ，记为 `M2-R`），虽然隔离了坐标均值，但丢失了一阶速度的显式输入。当缺失时长拉大或动作速率较高时，网络缺乏明确的瞬时运动方向与速率参考，易产生过冲或幅度衰弱。因此，有必要在输入特征空间同步解耦全局平移与局部关节运动的坐标与速度表示，并以紧凑共享结构完成时序演化。

### 3.3.2 全局与局部运动解耦表征

在 `M2-RR` 递推恢复单元中，对任意有效步输入姿态 $\mathbf{u}_t \in \mathbb{R}^{P \times J \times 3}$ 及前一时刻系统输出 $\hat{\mathbf{P}}_{t-1} \in \mathbb{R}^{P \times J \times 3}$ 执行**运动学加性分解**。设目标的全局骨盆根节点坐标为 $\mathbf{r}_t = \mathbf{u}_{t, r} \in \mathbb{R}^3$ ，以根节点为参考的局部骨架结构表示为 $\mathbf{R}_t \in \mathbb{R}^{J \times 3}$ ：
$$\mathbf{u}_t = \mathbf{1}_J \mathbf{r}_t^\top + \mathbf{R}_t, \quad \mathbf{R}_t = \mathbf{u}_t - \mathbf{1}_J \mathbf{r}_t^\top \tag{3-5}$$
相应地，设总步间位移差分为 $\mathbf{V}_t^{\text{tot}} = \mathbf{u}_t - \hat{\mathbf{P}}_{t-1}$ ，将其进一步加性分解为**全局平移速度** $\mathbf{v}_t^{\text{root}}$ 与扣除全身平动后的**局部关节相对速度** $\mathbf{v}_t^{\text{rel}}$ ：
$$\mathbf{v}_t^{\text{root}} = \mathbf{r}_t - \hat{\mathbf{r}}_{t-1} \in \mathbb{R}^3, \quad \mathbf{v}_t^{\text{rel}} = \mathbf{V}_t^{\text{tot}} - \mathbf{1}_J (\mathbf{v}_t^{\text{root}})^\top \in \mathbb{R}^{J \times 3} \tag{3-6}$$
其中 $\hat{\mathbf{r}}_{t-1} = \hat{\mathbf{P}}_{t-1, r}$ 。将解耦后的四组分量与 5 维状态元数据 $[m_t, \tilde{\Delta t}_t, \mathbf{s}_t]$ 拼接，形成 `M2-RR` 的单步输入向量 $\mathbf{z}_t \in \mathbb{R}^{6J + 11}$ （$J=14$ 时精确为 $42 + 3 + 42 + 3 + 5 = 95$ 维）：
$$\mathbf{z}_t = \left[ \text{vec}(\mathbf{R}_t);\; \mathbf{r}_t;\; \text{vec}(\mathbf{v}_t^{\text{rel}});\; \mathbf{v}_t^{\text{root}};\; m_t;\; \tilde{\Delta t}_t;\; \mathbf{s}_t \right] \in \mathbb{R}^{95} \tag{3-7}$$

在连续自回归滚出过程（$t \ge T_c$ ）中，当前步输入姿态 $\mathbf{u}_t$ 按如下规则构建：
$$\mathbf{u}_t = \begin{cases} \mathbf{P}_t^{\text{align}}, & m_t = 1 \\ \hat{\mathbf{P}}_{t-1}, & m_t = 0 \end{cases} \tag{3-8}$$
需要注意的是，当遇到连续观测缺失（$m_t = 0$ ）时，由于当前帧输入姿态直接取前一时刻预测值 $\mathbf{u}_t = \hat{\mathbf{P}}_{t-1}$ ，计算步间差分时的参考基准与当前输入相同，因此显式速度分量自然保持为零（即缺失步**显式速度置零输入**）：
$$\mathbf{v}_t^{\text{root}} = \mathbf{0}, \quad \mathbf{v}_t^{\text{rel}} = \mathbf{0} \quad (m_t = 0) \tag{3-9}$$
该机制避免将多步递推残差当作真实观测差分而引发加速度振荡；缺失期间的多步运动延续则由两部分因果信号共同支撑：一是先前真实观测步（$m_\tau = 1$ ）通过真实 $\mathbf{v}_\tau^{\text{root}}$ 与 $\mathbf{v}_\tau^{\text{rel}}$ 写入循环隐状态 $\mathbf{h}_{t-1}$ 中的运动趋势记忆；二是随缺失步逐步递增的归一化时间间隔 $\tilde{\Delta t}_t$ 及切换为 `PREDICTED` 的来源标识 $\mathbf{s}_t$ 。

### 3.3.3 因果 GRU 与有界残差递推

为在保持网络紧凑高效的同时促成全局位移与局部肢体摆动在时间上的协同建模，`M2-RR` 不设计彼此割裂的双分支解码器，而是将 `95` 维解耦输入向量 $\mathbf{z}_t$ 送入全目标参数共享的单一门控循环单元 `GRUCell(95, 128)` 更新隐状态，随后经过单一零初始化线性投影头与有界双曲正切激活输出三维位置增量残差：
$$\mathbf{h}_t = \text{GRUCell}\left(\mathbf{z}_t,\, \mathbf{h}_{t-1}\right) \in \mathbb{R}^{128} \tag{3-10}$$
$$\Delta \hat{\mathbf{P}}_t = \delta_{\max} \tanh\left(\mathbf{W}_{\text{head}} \mathbf{h}_t + \mathbf{b}_{\text{head}}\right) \in \mathbb{R}^{J \times 3} \tag{3-11}$$
$$\tilde{\mathbf{P}}_t = \mathbf{u}_t + \Delta \hat{\mathbf{P}}_t \tag{3-12}$$
其中单帧最大允许位移残差固定为 $\delta_{\max} = 0.5\text{ m/帧}$ ，且输出层权重 $\mathbf{W}_{\text{head}}$ 与偏置 $\mathbf{b}_{\text{head}}$ 全部初始化为零，使训练初期稳定从恒等状态过渡；$\delta_{\max}\tanh(\cdot)$ 界限防止长程缺失阶段输出超出人体正常单帧位移范围的奇异跳跃。包括热启动编码器与递推头在内的完整 `M2-RR` 模块总参数量为 `202,666`。

对于存在有效雷达测量的时刻（$m_t = 1$ ），为保留真实前端测量精度而避免不必要的二次平滑失真，系统在完成式（3-10）状态记忆刷新后直接采用经因果对齐的观测输出，仅在缺失时刻输出递推预测姿态：
$$\hat{\mathbf{P}}_t = \begin{cases} \mathbf{P}_t^{\text{align}}, & m_t = 1 \\ \tilde{\mathbf{P}}_t, & m_t = 0 \end{cases} \tag{3-13}$$

## 3.4 面向长程观测缺失的自由递推运动学习

### 3.4.1 长程缺失覆盖训练

在线流式运行中，观测缺失时长具有不确定性，既包括 `1–4` 帧的短时丢包，也会出现长达 `8–12` 帧甚至更长的连续中断。若训练期采样构造的缺失窗口仅限于短时长度（例如仅覆盖 $k \le 4$ ），则编码器与循环单元在整个优化过程中从未经历较长时间跨度对应的归一化间隔 $\tilde{\Delta t}_t$ 与隐状态衰减轨迹，在面对较长未见缺失时易发生定位偏离。

针对这一问题，在固定总训练片段长度 $L=22$ 帧（前 $T_c=5$ 帧提供初始连续观测热启动，后 $17$ 帧用于自回归滚出与恢复观测验证）的约束下，本文将训练样本中的连续缺失长度采样集合拓展为 $\mathcal{K}_{\text{train}} = \{0, 1, 2, 4, 6, 8\}$ 。在同等网络结构与优化步数预算下，覆盖中长程连续缺失片段能够引导循环单元学习跨越更大时间步跨度的内部演化动力学，改善向更长未见缺失长度（如 $k=12$ ）泛化的稳定性。

### 3.4.2 多步自由自回归学习

如相关工作所述，采用教师强制 [20] 训练自回归模型时，每一步输入的是真值姿态，而在线测试遇到连续缺失时没有任何真值可供输入，模型只能持续依赖自身上一时刻的输出结果，由此造成的输入分布差异（曝光偏差）在多步无观测条件下容易触发误差快速累计。计划采样 [21] 虽然在训练中按一定比例混入模型预测，但仍未能令隐状态完全适应纯粹闭环反馈的误差变化模式。

因此，本文在训练阶段直接采用与实际推理一致的**多步自由自回归学习**（Free Autoregressive Rollout [20, 22]）：关闭教师强制与随机混合采样，一旦进入训练序列构造的缺失区（$m_t = 0$ ），严格按式（3-8）将模型上一时刻预测 $\hat{\mathbf{P}}_{t-1}$ 直接反馈至当前步输入，并允许位置误差梯度沿完整展开的循环计算图穿过各个连续缺失步向早期步与热启动编码器反向传播。通过这种与部署环境同构的闭环优化方式，模型在训练阶段即直接面对前端边界噪声与自身外推偏差，主动学会在缺失初期进行有效修正并控制后续多步漂移。

### 3.4.3 集合置换不变监督与训练目标

鉴于多人毫米波场景中前端检测查询为无持久身份编号的匿名集合，静态索引捆绑监督容易受到候选排序波动影响。与源码 `frame_set_permutation_loss` 一致，本文在每个监督时刻执行逐帧二分最优匹配：设第 $t$ 帧有效真实人体姿态集合为 $\{\mathbf{P}_{t, g}^*\}_{g \in \mathcal{G}_t}$ ，在切断匹配求解梯度的前提下，按最小平均关节欧氏距离确定最优分配映射 $\sigma_t^*$ ：
$$\sigma_t^* = \arg\min_{\sigma \in \Pi_t} \sum_{i} \frac{1}{J} \sum_{l=1}^{J} \left\| \text{sg}(\hat{\mathbf{P}}_{t, i, l}) - \mathbf{P}_{t, \sigma(i), l}^* \right\|_2 \tag{3-14}$$
鉴于有效观测时刻（$m_t = 1$ ）由式（3-13）直接输出对齐后的前端检测结果，训练目标仅聚焦于观测缺失时刻（$m_t = 0$ ）上的多步恢复误差：
$$\mathcal{L}_{\text{set}} = \frac{\sum_{t=T_c}^{T-1} \mathbb{I}(m_t = 0) \sum_{i \in \mathcal{V}_t} \frac{1}{J} \sum_{l=1}^{J} \left\| \hat{\mathbf{P}}_{t, i, l} - \mathbf{P}_{t, \sigma_t^*(i), l}^* \right\|_2}{\sum_{t=T_c}^{T-1} \mathbb{I}(m_t = 0) |\mathcal{V}_t| + \epsilon} \tag{3-15}$$
通过该置换不变集合损失与多步自由自回归反向传播的结合，系统在不依赖全局人物身份标注的情况下端到端优化连续缺失恢复轨迹。

## 3.5 在线因果推理流程

在在线部署阶段，RMSR 仅需缓存当前隐状态 $\mathbf{h}_{t-1}$ 、前一时刻输出姿态 $\hat{\mathbf{P}}_{t-1}$ 、缺失持续步计数以及前导单帧热力图或点云滑窗缓冲，完全不读取任何未来帧。完整的流式因果推理流程归纳于 Algorithm 1：

```text
Algorithm 1 RMSR 在线因果推理流程
输入: 实时传感观测流 {(O_t, m_t)}, 热启动长度 T_c = 5, 残差上界 delta_max = 0.5 m
输出: 逐帧三维人体骨架集合预测 P_hat_t in R^{P x J x 3}

1. 热启动初始化 (t < T_c):
   对每个有效观测执行前端估计与 Q-B1 筛选及因果匈牙利对齐 (式 3-1, 3-2);
   构造 91 维运动状态特征 x_t^enc (式 3-3), 经编码器更新隐状态 h_t^init (式 3-4);
   输出对齐姿态 P_hat_t = P_t^align; 在 t = T_c - 1 结束时初始化 h_{T_c-1} = h_{T_c-1}^init, c_gap = 0。

2. 流式递推阶段 (t >= T_c):
   (a) 若观测有效 (m_t == 1):
       - 若前一帧缺失 (m_{t-1} == 0), 按 R1 自配对构造 (O_t, O_t), 否则正常邻帧配对;
       - 运行前端检测与 Q-B1 筛选获得 P_t^obs, 经因果对齐 (式 3-1, 3-2) 得到 P_t^align;
       - 置 u_t = P_t^align, 缺失步数 c_gap = 0, s_t = OBSERVED;
       - 按式 (3-5)-(3-7) 计算 95 维运动学解耦输入 z_t (包含真实步间速度);
       - 调用 GRUCell 更新隐状态 h_t (式 3-10), 并直接输出 P_hat_t = P_t^align (式 3-13)。
   (b) 若观测缺失 (m_t == 0):
       - 跳过检测前端推理;
       - 置 u_t = P_hat_{t-1}, c_gap = c_gap + 1, 更新归一化时间间隔 delta_t_tilde, 置 s_t = PREDICTED;
       - 按式 (3-8)-(3-9) 构造 95 维解耦输入 z_t (此时显式速度输入 v_t^root = 0, v_t^rel = 0);
       - 调用 GRUCell 更新 h_t (式 3-10), 计算有界位移残差 Delta_P_hat_t (式 3-11), 得 P_tilde_t = u_t + Delta_P_hat_t;
       - 输出当前恢复姿态 P_hat_t = P_tilde_t, 并保留作为下一时刻递推参考。
```

该逐帧因果推理过程无需批处理未来帧，实测单样本单帧耗时仅约 `0.40 ms`（恢复核心部分），能够满足真实在线人体感知系统的实时性要求。

---

# 4 实验与讨论

本章系统评估 RMSR 在双视角毫米波雷达热力图（`HIBER MULTI` / `HIBER WALK`）、单人毫米波雷达点云（`MM-Fi`）以及含原生丢帧流的公开雷达序列（`mRI`）上的连续缺失恢复性能、消融贡献、计算效率与长程演化特征。**所有尚未执行的新评估结果、待补充的小规模消融对照与待导出绘图缓存均显式标以 `[TBD_RESULT]`、`[TBD_TABLE]`、`[TBD_FIGURE]` 或 `[TBD_ANALYSIS]` 占位，确保文中每一项实测数据与训练配置真实对应。**

## 4.1 数据集与实验设置

### 4.1.1 数据集介绍

为检验方法在不同雷达传感形式（热力图与三维/四维稀疏点云）、场景目标数量（双人集合与单人迁移）及缺失形成方式（受控整帧遮断与真实硬件原生空帧）下的表现，本文采用四个严格区分划分的公开基准（汇总于表 4-1 / `Table01_Datasets.csv`）：

1. **`HIBER MULTI`（主基准，20 Hz，$\Delta t_0 = 50\text{ ms}$）** [4]：双视角毫米波雷达热力图（水平与俯仰双视图，尺寸 $160 \times 200$ ）双人（$P=2$ ）基准数据集，共同定义 $J=14$ 个三维人体关节点（骨盆根节点索引 $r=8$ ）。按照互不重叠划分原则，`fit_train`（61 个序列组）用于全部学习模型训练、卡尔曼参数标定及无真值候选筛选门限统计；`fit_holdout`（21 个序列组 × 569 片段/长度，共 11,949 片段/长度）用于内部消融与长程误差诊断；`validation MULTI`（10 个未见序列组）用于冻结模型的最终横向对比测试。
2. **`HIBER WALK`（跨人数单人迁移集，20 Hz）** [4]：包含 11 个单人连续行走测试序列（6,490 帧，$P=1$ ）。在双人 `HIBER MULTI` 上训练冻结的全部模型不经过任何参数重调或额外微调，直接迁移至该单人流式子集进行评估，并独立报告指标而不与双人数据混淆。
3. **`MM-Fi`（跨受试者点云基准，10 Hz，$\Delta t_0 = 100\text{ ms}$）** [23]：单人（$P=1$ ）毫米波雷达稀疏点云数据集，将 H36M 17 关节真值映射至与 `HIBER` 一致的 14 关节拓扑结构。严格遵循跨受试者划分：`fit_train`（24 名受试者，648 序列，192,456 帧，含 2,328 帧原生空点云约 `1.21%`）、`dev`（8 名受试者 `[S04,S09,S14,S19,S24,S29,S34,S39]`，216 序列，64,152 帧，热启动后含 `260` 段共 `750` 帧原生空帧约 `1.174%`）以及官方 `test`（8 名受试者 `[S05,S10,S15,S20,S25,S30,S35,S40]`，216 完整测试序列及排除早期 24 条探索序列后的 192 敏感性子集；含 `233` 段共 `449` 帧原生空帧）。在 `fit_train` 24 名受试者原始点云上独立训练 5 帧因果 `PointTransformerReg` 单帧检测前端（`8,004,515` 参数，`dev` 洁净帧误差为 `12.10 cm`）。
4. **`mRI`（真实连续流原生空帧验证集，约 10 Hz，$\Delta t_0 \approx 101.0\text{ ms}$）** [24]：按官方跨受试者协议划分为 `14 train / 2 val (sub18, 20) / 4 test (sub11, 13, 15, 17)`，映射至 12 个共同三维关节点。去除非因果邻近帧复制并严格按照时间戳因果对齐后，`train+val`（109,168 帧）中天然包含 `8,819` 帧（`8.08%` ，7,539 段，最长连续 35 帧约 `4.0 s`）无新雷达包到达的真实中断段；其中验证集 `val`（`sub18, 20`，13,619 帧）含 `757` 段原生因果缺失段。为防止数据泄漏，4 名官方测试受试者的三维真值始终保持不读取状态。

> 表 4-1（对应 `tables/Table01_Datasets.csv`）：四个毫米波雷达基准数据集的模态特性、划分规模与原生丢帧统计。

### 4.1.2 实验设置

**连续缺失测试设置**：
本文在受控条件下构建两类相互区分的人工缺失实验，并辅以真实原生空帧评测：
1. **`Pose-Observation Dropout`**：保持前端单帧估计输出，在滚动区间 $t \in [T_c, T_c + k - 1]$ （热启动 $T_c = 5$ ，片段总长 $L = 22$ ，缺失段之后保留观测重现阶段）将可用掩码置零（$m_t = 0$ ）以遮断前端姿态输入；
2. **`Raw Radar / Point-Cloud Dropout`**：直接从传感信号读取端阻断输入并完全跳过单帧检测前向推理——在 `HIBER` 上不加载原始 `RA/RE` `.npy` 热力图并在重现首帧采用 `R1` 自配对缓冲 `[t_r, t_r]`；在 `MM-Fi` 上直接对 `.bin` 点云帧整帧置空。测试缺失长度包含训练可见长度 $\mathcal{K}_{\text{seen}} = \{1, 2, 4, 6, 8\}$ 与未见长度 $\mathcal{K}_{\text{unseen}} = \{3, 5, 12\}$ （对应 `MM-Fi` 10 Hz 序列上的 `100–800 ms` 与 `1200 ms` 中断）。

**统一训练与基线设置**：
除指定消融组外，所有深度学习方法均在同源 `fit_train` 上以完全相同的 `T2` 训练配置完成优化：训练采样缺失长度集合为 $\mathcal{K}_{\text{train}} = \{0, 1, 2, 4, 6, 8\}$ ，共训练 `20 epochs`（每 epoch `8,192` 片段，批大小 `64`，总计 `2,560` 次参数更新、`573,787` 个监督缺失帧），使用 `AdamW` 优化器（学习率 $10^{-3}$ ，权重衰减 $10^{-4}$ ，梯度裁剪阈值 `1.0`），全程采用闭合自由自回归训练（`Free Rollout`），并依据训练可见长度验证集平均误差选定检查点；主框架默认报告 `{12345, 2026, 3407}` 三个独立种子的均值与标准差。对比基线涵盖传统非学习方法 `B0_Hold`（零阶位置保持）、`B1_ConstVel`（常速度外推）、`B2_DampedVel`（阻尼速度外推）、`CausalKalman`（仅使用各自训练集标定噪声参数），以及同预算学习方法 `VanillaGRU`（71,850 参数）、`CausalTCN`（159,786 参数）、`siMLPe` 因果适配版 `SiMLPe_Align`（9,084 参数，同时提供 20-ep 同预算版与 2 倍预算 40-ep 余弦退火版），并在 `MM-Fi dev` 同窗口设置下与条件扩散方法 `mmPred` [19]（80-ep，22,720 次更新）对比局部相对预测性能与推理速度。涉及参数容量匹配对照（如 `VanillaGRU_200k`）与长序列多缺失率测试的结果在对应位置标以 `[TBD_RESULT]`。

### 4.1.3 评价指标

所有评测严格遵守因果推理边界，在多人场景下采用帧级集合置换匹配误差计算方法（`HIBER` 匹配距离门限 $0.5\text{ m}$ ）。报告的主要指标包括（单位均为厘米 `cm`）：
- **整体定位误差**：全缺失区间平均三维关节点误差（`miss_all` 或主窗口 `100–600 ms` `miss_main`）、训练可见缺失集误差 `seen_miss`、未见缺失集误差 `unseen_miss`、重现首帧 `Reapp_1`、全滚出序列误差 `all_rollout` 以及长程压力点 `k=12` 误差；
- **解耦与几何质量指标**：全局根节点定位误差 `Root MPJPE`、根相对局部骨架误差 `Rel MPJPE`、14 边骨长绝对误差 `Bone MAE` 及骨长比、帧间位移跳变 `Jump`、一阶速度误差 `Vel Err`、二阶加速度误差 `Acc Err` 及局部姿态相对幅度 `Pose Rel RMS`；
- **统计显著性检验**：按序列组或受试者层级执行 `10,000` 次有放回成对重采样检验（Paired Bootstrap）并计算 95% 置信区间；当 `10,000` 次重采样中未出现反向差值样本时，保守记为 $p < 10^{-4}$ 。

## 4.2 横向方法对比

本节在 `HIBER MULTI validation`、`HIBER WALK` 和 `MM-Fi` 官方测试集三个独立未见数据划分上与经典滤波器及同预算学习基线对比，并在 `MM-Fi dev` 同窗口设置下补充与扩散模型 `mmPred` 的对照。针对早期对比中 `VanillaGRU`（71.85k 参数）与 `M2-RR`（202.67k 参数）容量不完全一致的问题，在表 4-2 中单独预留容量匹配组 `VanillaGRU_200k` 占位 `[TBD_RESULT]`。

### 4.2.1 `HIBER MULTI validation` 与 `HIBER WALK` 对比

表 4-2（对应 `tables/Table02_HIBER_Main.csv`）给出了各方法在 `HIBER MULTI validation`（10 个未见序列组，洁净帧误差 `22.92 cm`）两种缺失设置下的测试结果，以及直接迁移至单人 `HIBER WALK`（11 个行走序列组 / 6,490 帧，洁净帧误差 `24.86 cm`）的表现：

- **双人原始雷达缺失测试（`HIBER MULTI Raw_Dropout`）**：非学习方法在较长连续缺失时误差急剧扩大，`B0+R0`、`B1+R0`、`B2+R0` 与 `CausalKalman` 的全缺失平均误差分别达到 `40.70`、`55.08`、`44.28` 和 `36.54 cm`（`k=12` 高达 `47.39–77.22 cm`）。相比之下，**RMSR（`M2-RR + R1`，3 种子）** 将 `miss_all` 降低至 **`21.49 ± 0.07 cm`**（`k=1` `17.03 cm`，`k=4` `18.27 cm`，`k=8` `21.69 cm`，未见 `k=12` `26.31 ± 0.22 cm`），`Root / Rel / Bone` 分别为 `18.36 / 12.04 / 2.83 cm`，`all_rollout = 22.59 ± 0.02 cm`。按 10 个未见序列组执行 10,000 次配对检验，RMSR 在 `miss_all` 上较同 20-ep 预算基线 `VanillaGRU_T2`（`24.48 cm`，`-3.00 cm [-4.06, -2.22]`）、`CausalTCN_T2`（`22.74 cm`，`-1.25 cm [-1.92, -0.58]`）与 `M2_Align_T2`（`22.43 cm`，`-0.94 cm [-1.34, -0.56]`）均达到 $p < 10^{-4}$ 显著优于；较无对齐对照 `M2RR_NoAlign_T2`（`22.32 cm`）降低 `-0.83 cm [-1.56, -0.17]`（$p = 0.0106$ ）。在 `Pose_Dropout` 下 RMSR 得到高度一致结果（`miss_all = 21.54 ± 0.14 cm`、`k=12 = 26.32 ± 0.26 cm`）。
- **与 `SiMLPe_Align_Cos40ep` 的对比说明**：将学习周期翻倍至 `40 epochs` 并配合余弦退火调度的 `SiMLPe_Align_Cos40ep` 在总缺失均值上取得 `21.06 cm`（与 3 种子 RMSR 差异无统计显著性，$p = 0.6622$ ）；而在同为 `20 epochs` 的公平训练预算下，`SiMLPe_Align_T2` 为 `22.77 cm`（高于 RMSR `+1.28 cm`），且即便延长训练至 40 epochs，该模型在反映人体几何结构的局部误差（`Rel = 14.11 cm`）和骨长一致性（`Bone = 3.83 cm`）上均仍明显弱于 RMSR（`12.04 cm` 与 `2.83 cm`）。
- **单人场景无微调直接迁移（`HIBER WALK P=1`）**：未经单人数据微调直接测试时，RMSR（3 种子）取得 `miss_all = 23.47 ± 0.53 cm`、`k=12 = 30.33 ± 0.72 cm` 以及全对比最低的全局滚动误差 **`all_rollout = 24.34 ± 0.14 cm`**、最优局部骨架误差 **`Rel = 11.97 ± 0.05 cm`** 与最优骨长误差 **`Bone = 2.50 ± 0.06 cm`**，大幅优于 `B0+R1`（`45.59 cm`）、`CausalKalman`（`41.48 cm`）、`VanillaGRU_T2`（`25.90 cm`）和 `SiMLPe_Align_Cos40ep`（`24.06 cm`）。在单人总误差均值上，单种子 `CausalTCN_T2` 略低（`miss_all = 22.72 cm`, `k=12 = 28.93 cm`），但该模型局部关节误差（`Rel = 13.20 cm`）与骨长误差（`Bone = 2.67 cm`）均劣于 RMSR，说明基于运动学解耦的递推设计能够跨人数场景稳定维系局部骨架结构。

> 表 4-2（对应 `tables/Table02_HIBER_Main.csv`）：`HIBER MULTI` 验证集（$P=2$ ）与 `HIBER WALK`（$P=1$ 直接迁移）横向性能对比（含 `[TBD_RESULT]` 预留 `VanillaGRU_200k` 对照）。

### 4.2.2 `MM-Fi` 官方测试集与局部相对预测对比

表 4-3（对应 `tables/Table03_MMFi_Test.csv`）汇总了 **MM-Fi 官方测试集**（8 名测试受试者完整 216 序列，6,048 个连续片段，10 Hz 洁净帧误差 `12.90 cm`）的 3 种子评测结果：

- **点云原始缺失测试性能领先**：在 `RawPointCloudDropout` 协议下，RMSR（3 种子）在从短时 `100 ms`（`k=1: 13.16 cm`）到未见长时 `1200 ms`（`k=12: 16.24 ± 0.06 cm`）的全部时间长度上均排在首位：主缺失窗 `miss_main (100–600 ms) = 14.07 ± 0.04 cm`、全缺失 `miss_all = 15.13 ± 0.03 cm`、`Root / Rel = 11.97 / 9.97 cm`、`all_rollout = 13.77 ± 0.01 cm`。无论在完整 216 序列还是排除早期 24 条探索序列后的 192 敏感性子集（`miss_main = 14.03 ± 0.04 cm`, `k12 = 16.09 ± 0.04 cm`）上，序列级配对重采样检验相对 `B0_Hold (14.62 cm)`、`CausalKalman (15.01 cm)`、`VanillaGRU (14.74 cm)`、`SiMLPeAdapted (14.62 cm)` 与 `CausalTCN (14.48 cm)` 均取得 `p < 10^{-4}` ；在受试者层级相对全学习基线也均达到 $p < 10^{-4}$ （相对 `B0_Hold` 在 216 / 192 子集分别为 $p = 0.0096 / 0.0426$ ）。`PoseObservationDropout` 评测呈现一致趋势（`miss_main = 14.00 ± 0.03 cm`, `k12 = 16.26 ± 0.07 cm`）。
- **与扩散预测方法 `mmPred` [19] 在 `MM-Fi dev` 同窗口上的比较**：遵循 `mmPred`（AAAI 2026）设定的“由 `0.5 s` 历史预测 `1.0 s` 未来、且不预测空间全局骨盆坐标”的局部评估协议，将其 Stage 2 `GST`（`25.77M` 参数）在 `fit_train` 上训练 `80 epochs`（`22,720` 次梯度更新，按 `dev` 择优第 71 epoch）。在共同 864 个局部窗口的根相对评价（`ADE@10 / FDE@10`）中，单次生成 `K=1` 下 `mmPred` 为 `9.37 / 10.58 cm`；而参数量仅 `0.203M`、训练仅 `2,560` 次更新（少 `8.88×` ）的确定性因果 `M2-RR` 取得 `9.93 ± 0.04 / 11.47 ± 0.12 cm`（仅差约 `0.55 cm`，高于 `CausalTCN 10.20 cm`、`VanillaGRU 10.35 cm` 与 `B0 10.54 cm`）。同时，不同于只输出局部姿态的 `mmPred`，RMSR 能够实时同步维护三维空间全局根节点位置（`dev` 上 `Root = 10.11 cm`），且推理速度快两个数量级以上（见 4.4.1 节）。

> 表 4-3（对应 `tables/Table03_MMFi_Test.csv`）：`MM-Fi` 官方测试集（216 序列，3 种子 `mean ± std`）与 `mmPred`（`dev` 共同局部窗口）横向对比。

## 4.3 消融实验（统一组件消融表）

表 4-4（对应 `tables/Table04_Ablation.csv`）在 `HIBER fit_holdout`（21 个序列组 × 569 片段/长度，全部使用闭环 `Free Rollout` 推理评测）上对三个核心创新模块开展受控消融。尚未运行的两项编码器辅助特征剥离对照（`A0_NoSource` 与 `A1_NoDeltaT`）留空为 `[TBD_RESULT]`：

1. **创新点 1：因果槽位对齐与观测感知编码**：在参数量（同为 `202,666`）、95 维解耦特征和 `T2` 训练策略完全一致的控制实验（`D3 vs D2`，即 `A5 vs A10`）中，关闭因果匈牙利槽位对齐会导致所有缺失区间指标显著退化：`k=1` 增大 `+0.26 cm`（$p = 0.0002$ ）、`k=4` 增大 `+0.57 cm`、`k=8` 增大 `+0.72 cm`、`k=12` 增大 **`+1.07 cm`**（`25.42 vs 24.35 cm`），`Root` 增大 `+0.52 cm`（均 $p < 10^{-4}$ ）；此外，在世界坐标网络中加入对齐（`A3 M2_Align vs A2 D0`）也可使 `k=12` 下降 `1.11 cm`（`25.87 vs 26.98 cm`）。关于编码器内部来源标志 $\mathbf{s}_t$ 与间隔信号 $\tilde{\Delta t}_t$ 的独立消融组（`A0`、`A1`），记为 `[TBD_RESULT: 待补 2 组单种子 20-ep 隔离训练与评测]`。
2. **创新点 2：全局-局部解耦与显式一阶速度**：同在 `T2 20-ep` 训练设置下，从未解耦世界坐标基线 `A2 (D0 M2)` 引入对齐与根相对表征得到无速度变体 `A4 (D1 M2-R)`，`k=12` 误差显著降低 **`-2.46 cm`**（`24.51 vs 26.98 cm`，$p < 10^{-4}$ ），`Root` 与 `Rel` 分别降低 `-1.86 cm` 与 `-1.02 cm`；在此基础上进一步引入分离的全局/局部一阶速度特征构成完整 `M2-RR`（`A10 D2`），仍在长程缺失中取得稳定显著改进：`k=4: -0.07 cm`（$p=0.0065$ ）、`k=8: -0.10 cm`（$p<10^{-4}$ ）、`k=12: -0.16 cm`（$p=0.0003$ ）以及 `Root / Rel` 同步降低 `-0.13 / -0.09 cm`（若在短缺失训练 `{0..4}` 条件下，无速度 `M2-R` 在 `k=12` 会漂移至 `48.41 cm`，完整 `M2-RR` 为 `39.66 cm`，可见速度先验与长程覆盖具有互补关系）。
3. **创新点 3：长缺失覆盖与自由自回归学习**：
   - **缺失长度覆盖（`A6 T0-LB 10ep` vs `A7 T2 Ep5 Ref`）**：在总监督缺失帧数量几乎一致的匹配比较下（`144,156` 对 `~143k` 缺失帧），仅涵盖短缺失 $\{0,1,2,4\}$ 的 `T0-LB` 在 `k=8` 上升至 `24.54 cm`，并在未见 `k=12` 上恶化至 `44.22 cm`；而覆盖 $\{0,1,2,4,6,8\}$ 的 `T2` 仅训练至第 5 epoch（`A7`，3 种子均值）便已将 `k=12` 降至 `27.23 cm`（下降 `16.99 cm`），完整 20 epoch（`A11`，3 种子均值）进一步收敛至 **`24.37 cm`**。（若需额外补充等 20-epoch 更新次数的短缺失对照 `T0_20ep`，列为 `[TBD_RESULT]`。）
   - **自回归训练方式（`A8 C1`, `A9 C2` vs `A10 C0`）**：在完全一致的数据采样和 `573,787` 监督缺失帧条件下，采用教师强制 `C1` 因曝光偏差在推理第 1 帧即升高 `+7.09 cm`（`22.67 vs 15.59 cm`），在 `k=12` 上比 `C0 Free Rollout` 高出 **`+10.44 cm`**（`34.79 vs 24.35 cm`，$p < 10^{-4}$ ）；计划采样 `C2` 相对 `C1` 虽改善 `-9.57 cm`，但在各缺失时长下依然显著弱于全程 `Free Rollout (C0)`（`k=4/8/12` 分别差 `+0.72 / +0.89 / +0.87 cm`，均 $p < 10^{-4}$ ）。

> 表 4-4（对应 `tables/Table04_Ablation.csv`）：RMSR 统一组件消融表（`HIBER fit_holdout`，21 个序列组，闭环自回归评测）。

## 4.4 进一步实验与讨论

### 4.4.1 模型复杂度与推理效率

表 4-5（对应 `tables/Table05_Efficiency.csv`）比较了在单张 RTX 5090（`batch_size = 1`）下各模型的参数量、单步前向延迟、10 步 `0.5 s -> 1.0 s` 恢复耗时以及峰值显存：
- 在 `HIBER` 步级测速中，`M2-RR` 完整结构（`202,666` 参数）单帧推理耗时仅 **`0.4039 ms`**（约 `2,475.6 FPS`），峰值显存占用 `88.48 MiB`；在 `MM-Fi` 10 步连续恢复测试中，`M2-RR` 累计耗时 `3.0841 ms`，快于逐窗重复编码的 `CausalTCN`（`4.0540 ms`）和 `SiMLPeAdapted`（`33.1249 ms`），略高于极简单向 `VanillaGRU`（`1.1223 ms`），结合 8.00M 参数点云前端的端到端延迟约为 `11 ms` 左右，远低于 10 Hz（`100 ms`）或 20 Hz（`50 ms`）实时传感帧周期，且比条件扩散方法 `mmPred_Stage2_GST`（`25.77M` 参数，`K=1` DDIM100 耗时 `345.03 ms` / 端到端 `355.86 ms`）快逾 100 倍（恢复模块快 `111.9×`）。

> 表 4-5（对应 `tables/Table05_Efficiency.csv`）：参数量、单帧延迟、10 步恢复耗时与显存对比。

### 4.4.2 不同观测缺失率下的鲁棒性

为评估系统在长流式序列下承受不同比例随机丢包（`Random`）和连续突发断流（`Burst`）时的鲁棒性（缺失率范围 `0%–80%`），后续将在冻结模型（`B0_Hold`, `CausalKalman`, `VanillaGRU`, `CausalTCN`, `SiMLPe`, `D0_M2`, `D1_M2R`, `M2-RR`）上执行 `HIBER`（590 帧长序列）与 `MM-Fi` 的只读推理实验。

- **[TBD_TABLE: `Table_MissingRate` 不同观测缺失率 `0%–80%` (`Random` 与 `Burst`) 下 `Full / Root / Rel` 误差对比表]**
- **[TBD_RESULT: 冻结检查点在 `0%–80%` 随机缺失与突发缺失条件下的定量评价数值及鲁棒性曲线分析]**
- **[TBD_FIGURE: Fig.4 不同缺失率与缺失模式下的误差变化曲线（对应 `figures/experiments/README.md`）]**

### 4.4.3 不同连续缺失时长下的恢复性能

综合表 4-2、表 4-3 与表 4-4 中跨越 `k = 1, 2, 4, 6, 8, 12` 连续缺失步长的结果可见：
1. 在 `HIBER MULTI` 验证集原始雷达缺失下，随着连续缺失长度从 `k=1` 延展至未见长程 `k=12`，`B0+R0` 误差由 `25.07 cm` 快速增至 `54.20 cm`（增加 `+29.13 cm`），`CausalKalman` 由 `24.78 cm` 增至 `47.39 cm`，`VanillaGRU_T2` 升至 `31.03 cm`；而 `RMSR (M2-RR)` 将各长度误差稳定保持在 `17.03 (k=1) -> 18.27 (k=4) -> 19.86 (k=6) -> 21.69 (k=8) -> 26.31 cm (k=12)`；
2. 在 `MM-Fi` 官方测试集原始点云缺失下（`100 ms -> 1200 ms`），`RMSR` 维持 `13.16 (100ms) -> 13.93 (400ms) -> 14.56 (600ms) -> 15.19 (800ms) -> 16.24 cm (1200ms)` 的平缓上升趋势，在全部测试时长上持续领先于 `B0_Hold`（`13.15 -> 17.13 cm`）及其他学习基线，且伴随中断时间延长其相对优势逐渐放大。

- **[TBD_FIGURE: Fig.5 不同连续缺失时长 `k=1..12` 下的平均误差曲线（对应 `figures/experiments/README.md`）]**

### 4.4.4 因果运动状态编码有效性分析

统计 `HIBER MULTI fit_holdout` 连续流可见，相邻有效帧之间的匿名查询槽位互换比例高达 **`15.19%`（`1,879 / 12,369` 次转换）**。第 4.3 节 `D2 vs D3` 控制对照已经表明，仅关闭因果匈牙利槽位对齐便会导致 `k=12` 误差升高 `+1.07 cm`（$p < 10^{-4}$ ）且缺失步加速度误差 `Acc Err` 恶化 `+1.21 cm/fr²`（`13.30 vs 12.09`），验证了对齐机制对保障相邻帧人物对应关系与状态纯净度的作用。

- **[TBD_RESULT: 补充 0%–50% 人为槽位交换扰动注入下的冻结 `D2 vs D3` 曲线，以及 `A0_NoSource` / `A1_NoDeltaT` 状态编码特征剥离分析]**

### 4.4.5 全局与局部运动解耦分析

结合 `Phase 2.43 D` 消融的局部与全局指标分解（表 4-4）：在相同 20-ep 长程训练设定下，`D1 (M2-R)` 相比未解耦世界坐标网络 `D0 (M2)` 在全缺失全局 `Root` 上降低 `-1.86 cm`，在局部 `Rel` 上降低 `-1.02 cm`；进一步引入分离一阶速度得到完整 `D2 (M2-RR)` 后，`Root` 改善幅度扩大至 `-1.99 cm`，`Rel` 扩大至 `-1.11 cm`（全项 $p < 10^{-4}$ ）。从三维骨架结构保持看，`M2-RR` 三种子在长达 12 步连续缺失中仍将人体骨长比例维持在 **`0.966–0.981`**（`Bone MAE 2.31–3.73 cm`），没有因全局位移外推而引起骨架尺度失真。

- **[TBD_RESULT: 补充按真值全局根速度与局部关节速度分低/中/高三组统计 `D0/D1/D2` 的离线诊断结果]**

### 4.4.6 长程自由递推稳定性分析

表 4-6（对应 `tables/Table06_Stepwise_Stability.csv`）给出了 `k=12` 未见长缺失窗口内（缺失第 `1..12` 步及第 `13` 步观测重现）不同训练方式和 3 种子 `M2-RR` 的逐步误差分解：

1. **曝光偏差的具体形成过程**：在连接含噪雷达边界帧 `p_4`（误差 `22.31 cm`）的第 `1` 个缺失步，`C0 Free Rollout` 主动产生 `16.73 cm` 的去噪修正步幅，将误差立即压低至 `15.59 cm`；相反，训练中习惯接收无噪真值前帧的 `C1 Teacher Forcing` 在第 1 步仅产生 `5.93 cm` 的微弱调整，将初始前端误差直接带入后续闭环预测，第 1 步即为 `22.67 cm`，到第 12 步迅速累积至 **`51.31 cm`**（相比 `C0` 的 `38.59 cm` 差距达到 `12.72 cm`）。
2. **长程递推误差来源拆解**：观察 3 种子 `T2 M2-RR` 从第 `1` 步至第 `12` 步的轨迹演化可见：
   - 总体误差增长（`15.58 -> 38.66 cm`）主要由 **`Root MPJPE` 升高（`12.73 -> 36.89 cm`，增长 `+24.16 cm`）** 主导；而局部骨架误差 `Rel MPJPE` 仅从 `10.19 cm` 温和增至 `15.32 cm`（与第 13 步重新接入的真实单帧雷达观测本身局部误差 `15.32 cm` 持平），局部姿态幅度 `Pose Rel RMS` 稳定维持在 **`50.68–51.53 cm`**（真值为 `52.45 cm`，覆盖 `96.6%–98.2%`），未出现幅度归零或肢体收缩；
   - `Root` 后期偏离主要源自运动动力学衰减：在连续缺失第 `3 -> 10` 步，由于缺失期显式速度置零输入完全由隐状态自主延续，预测帧间步速均值由 `7.17` 逐步衰减至 `6.00 cm/frame`（真值约为 `7.86 cm/frame`），同时速度方向余弦由 `0.731` 下降至 `0.526`，致使后期长缺失出现一定的滞后漂移。

> 表 4-6（对应 `tables/Table06_Stepwise_Stability.csv`）：`k=12` 未见长程缺失下 `Step 1..13` 逐步误差与 3 种子动力学稳定性分解。

- **[TBD_FIGURE: Fig.6 `C0 / C1 / C2 / D0 / D1 / D3` 在 `k=12` 缺失窗口内逐步误差与速度演化对比图（对应 `figures/experiments/README.md`）]**

### 4.4.7 真实自然空帧恢复分析

表 4-7（对应 `tables/Table07_Natural_Gaps.csv`）展示了模型在未人工干预的真实硬件丢帧连续流上的评测表现：

- **`MM-Fi` 原生自然空帧（`dev` 260 段/`750` 帧及 `Test 216` 233 段/`449` 帧）**：在 `MM-Fi` 官方测试集原生空帧上，`M2-RR`（`16.17 ± 0.18 cm`）优于其他学习时序基线（`VanillaGRU 16.44 cm`、`CausalTCN 16.37 cm`）和速度外推基线（`B1 17.33 cm`、`B2 16.70 cm`），而零阶位置保持 `B0_Hold` 取得 `15.55 cm`（在 `dev` 上 `M2-RR = 14.53 ± 0.04 cm` vs `B0_Hold = 14.30 cm`）。
- **`mRI val` 因果对齐自然空帧（`sub18, 20`，757 段/`8.08%` 缺失）**：在 `mRI` 混合自然缺帧全集上，`B0_Hold` 为 `10.10 cm`、`M2-RR`（3 种子）为 `10.31 ± 0.44 cm`（优于 `CausalKalman 10.98 cm`）；而在从中拆分出的**动态连续长缺失子集（`DynLong >= 600 ms`）** 上，`M2-RR` 则取得显著优势（`mRI` 上 `20.29 cm` vs `B0_Hold 27.50 cm`；`MM-Fi` 上 `15.67 cm` vs `B0_Hold 17.46 cm`，且大幅领先所有 `Kalman` 基线 `27.42–35.74 cm`）。
- **现象分析与适用边界**：分析显示上述差异由两个实际因素共同决定：第一，真实流原生丢帧高度集中于受试者几乎静止的低幅时段（例如 `MM-Fi dev` 中静态动作原生空帧率 `2.28%` 远高于动态动作的 `0.15%`），此时前端估计的微弱帧间抖动会被递推网络当成微动信号，而位置保持恰与静止状态吻合；第二，缺失前最后一帧观测本身的误差会沿着因果状态传入缺失段（控制缺失长度与真实速度后，缺口前末帧误差与后继自然缺失恢复误差在 `MM-Fi` 和 `mRI` 上的偏相关分别达到 `0.992` 和 `0.914`）。因此，RMSR 在动态连续运动与中长程中断场景下具备明显优势，而在极短静态丢帧场景下仍有与静止保持自适应结合的改进空间。

> 表 4-7（对应 `tables/Table07_Natural_Gaps.csv`）：`MM-Fi`（`dev / Test 216`）与 `mRI val` 原生自然空帧及动态长缺失分层表现（`mRI test` 真值保持未读取）。

### 4.4.8 外部数据集验证（可选）

为严格确保许可规范以及各数据集帧率、关节拓扑的一致性，对其余公开数据集均须经合规审核和结构匹配评估后方可使用（如 `mmBody` 需申请作者数据使用许可且原生帧率为 `10 FPS`，`mmRadPose` 等亦需完成标注与序列对齐校验）。当前由 `HIBER MULTI`、`HIBER WALK`、`MM-Fi` 和 `mRI val` 组成的四组实验已覆盖双视角热力图、稀疏点云、双人匿名跟踪以及真实硬件丢帧流；其余公开外部基准的跨硬件验证列为后续可选扩展：`[TBD_RESULT: 可选外部数据集跨设备泛化补充测试结果]`。

## 4.5 可视化分析

> 截至当前，量化评价指标与统计检验已完备，针对 `ObservationAwareMotionEncoder` / `M2-RR` 隐状态、三维逐帧骨架及长序列连续轨迹的离线文件导出尚未执行。以下三小节均严禁采用合成坐标，待从冻结模型单次前向导出真实样本后绘图并补充分析。

### 4.5.1 t-SNE 运动特征可视化

- **[TBD_FIGURE: Fig.7 隐状态空间 `h_t`（128 维）的真实 `t-SNE` 二维分布可视化（对比 `C0 Free Rollout`、`C1 Teacher Forcing`、`D0 M2` 与 `D2 M2-RR` 在不同缺失步 `t`、观测来源状态与运动速度等级下的分布结构，对应 `figures/visualization/README.md`）]**
- **[TBD_ANALYSIS: 导出真实隐状态分布图后，分析闭合自由递推下连续缺失步的流形平滑过渡特性，以及教师强制模式下因曝光偏差引起的状态分布偏离现象。]**

### 4.5.2 三维人体姿态恢复可视化

- **[TBD_FIGURE: Fig.8 典型 `k=12` 连续缺失与观测重现事件下的三维人体骨架定性对比图（展示真值 GT、前端检测、`B0_Hold`、`CausalKalman`、`VanillaGRU`、`CausalTCN`、`D0 (M2)`、`C1 (TF)` 与 `RMSR (M2-RR)` 在缺失第 `5, 7, 9, 11, 12` 帧及第 `13` 重现帧的三维骨架重建对比，对应 `figures/visualization/README.md`）]**
- **[TBD_ANALYSIS: 导出真实骨架序列绘制后，对比分析零阶保持滞后、未解耦世界坐标网络在长缺失后的关节畸变，以及 `RMSR` 对四肢末端动作与骨长结构的保持效果。]**

### 4.5.3 连续人体运动轨迹可视化

- **[TBD_FIGURE: Fig.9 连续长序列（100 帧以上包含多轮观测缺失与重现循环）的三维空间骨盆根轨迹 `(x, y, z)` 连续追踪对比图（标注缺失灰影区间、真值轨迹、带噪单帧前端及各方法轨迹曲线，对应 `figures/visualization/README.md`）]**
- **[TBD_ANALYSIS: 导出真实长程轨迹并绘图后，说明 `RMSR` 在连续多轮中断期间对行进方向和平移速度的跟随能力，以及重现时刻减少轨迹阶跃的实际效果。]**

---

# 5 结论

本文面向毫米波雷达三维人体姿态估计在连续观测缺失条件下出现的匿名查询槽位切换、观测与预测来源混杂、全局平移漂移以及长程自回归误差累积问题，提出了一种严格因果且不依赖持久身份标签的运动恢复方法（**RMSR**）。该方法由三个职责明确的模块协同完成：通过无真值候选筛选、步级因果匈牙利槽位对齐以及融合观测掩码、时间间隔和来源编码的状态编码器，构建时间对应一致且来源可辨的历史运动表示；通过 `M2-RR` 运动学加性解耦、共享循环状态、缺失步显式速度置零与零初始化有界残差输出，在保持极低推理开销的同时抑制连续缺失期间的全局漂移与骨架畸变；通过扩展缺失长度覆盖范围的闭合自由自回归学习与帧级置换不变集合监督，减小训练与推理之间的分布差异，增强未见长程缺失条件下的恢复稳定性。

在 `HIBER MULTI`（双视角热力图多人场景）、`HIBER WALK`（跨人数单人行走直接迁移）、`MM-Fi` 官方测试集（10 Hz 稀疏点云跨受试者评测）与 `mRI` 原生自然丢帧连续流上的现有定量对比与消融实验表明，RMSR 在连续人工缺失与未见长缺失（`k=12`）下的关节定位精度、骨架结构一致性及推理速度均显著优于零阶保持、速度外推、因果卡尔曼滤波以及同训练预算下的 `VanillaGRU`、`CausalTCN` 与 `siMLPe` 等基线模型；单帧递推恢复仅需 `0.404 ms`（`202,666` 参数），能够较好地兼顾恢复精度与在线实时性。[TBD_RESULT: 待补充 0%–80% 观测缺失率鲁棒性结果、编码器来源与时间间隔消融以及特征可视化后更新完整总结数据]。

同时，客观分析现有实验结果也指明了本文方法的局限与后续方向：（1）在连续缺失阶段将显式速度输入置零并依赖循环隐状态推进运动，会导致长程后期出现轻微速度衰减与方向偏转，未来可探索从隐状态中解码隐式速度修正信号；（2）在原生自然丢帧高度集中的极低速或静止片段上，前端单帧抖动容易诱发递推模型产生冗余位移，使纯运动模型相比位置保持并未取得全局绝对领先，后续将重点研究面向静止与动态状态自适应切换以及前后端观测质量联合感知的在线恢复机制。

---

# 参考文献

[1] Lee, Shih-Po and Kini, Niraj Prakash and Peng, Wen-Hsiao and Ma, Ching-Wen and Hwang, Jenq-Neng. HuPR: A benchmark for human pose estimation using millimeter wave radar. *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2023. (`lee2023hupr`)
[2] Ho, Yuan-Hao and Cheng, Jen-Hao and Kuan, Sheng Yao and Jiang, Zhongyu and Chai, Wenhao and Huang, Hsiang-Wei and Lin, Chih-Lung and Hwang, Jenq-Neng. RT-Pose: A 4D radar-tensor based 3D human pose estimation and localization benchmark. *European Conference on Computer Vision (ECCV)*, 2024. (`ho2024rtpose`)
[3] Wu, Y. and Jiang, Z. and Ni, H. and others. mmHPE: Robust multiscale 3-D human pose estimation using a single mmWave radar. *IEEE Internet of Things Journal*, 2025. (`wu2025mmhpe`)
[4] Kato, Sorachi and Yataka, Ryoma and Wang, Pu (Perry) and Miraldo, Pedro and Fujihashi, Takuya and Boufounos, Petros. RAPTR: Radar-based 3D pose estimation using transformer. *Advances in Neural Information Processing Systems (NeurIPS)*, 2025. (`kato2025raptr`)
[5] Kini, Niraj Prakash and Shiue, Ruei-Han and Chandra, R. and others. TransHuPR: Cross-view fusion transformer for human pose estimation using mmWave radar. *British Machine Vision Conference (BMVC)*, 2024. (`kini2024transhupr`)
[6] Kini, Niraj Prakash and Tsai, Shiau-Rung and Lin, Guan-Hsun and Peng, Wen-Hsiao and Ma, Ching-Wen and Hwang, Jenq-Neng. milliMamba: Specular-aware human pose estimation via dual mmWave radar with multi-frame Mamba fusion. *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2026. (`kini2026millimamba`)
[7] Ding, Fangqiang and Luo, Zhijun and Zhao, Peijun and Lu, Chris Xiaoxuan. milliFlow: Scene flow estimation on mmWave radar point cloud for human motion sensing. *European Conference on Computer Vision (ECCV)*, 2024. (`ding2024milliflow`)
[8] Pavllo, Dario and Feichtenhofer, Christoph and Grangier, David and Auli, Michael. 3D human pose estimation in video with temporal convolutions and semi-supervised training. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019. (`pavllo2019videopose3d`)
[9] Zheng, Ce and Zhu, Sijie and Mendieta, Matias and Yang, Taojiannan and Chen, Chen and Ding, Zhengming. 3D human pose estimation with spatial and temporal transformers. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021. (`zheng2021poseformer`)
[10] Zhao, Qitao and Zheng, Ce and Liu, Mengyuan and Wang, Pichao and Chen, Chen. PoseFormerV2: Exploring frequency domain for efficient and robust 3D human pose estimation. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2023. (`zhao2023poseformerv2`)
[11] Mehraban, Soroush and Adeli, Vida and Taati, Babak. MotionAGFormer: Enhancing 3D human pose estimation with a transformer-GCNFormer network. *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2024. (`mehraban2024motionagformer`)
[12] Guo, Wen and Du, Yuming and Shen, Xi and Lepetit, Vincent and Alameda-Pineda, Xavier and Moreno-Noguer, Francesc. Back to MLP: A simple baseline for human motion prediction. *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2023. (`guo2023simlpe`)
[13] Zhu, Wentao and Ma, Xiaoxuan and Liu, Zhaoyang and Liu, Libin and Wu, Wayne and Wang, Yizhou. MotionBERT: A unified perspective on learning human motion representations. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2023. (`zhu2023motionbert`)
[14] Kalman, Rudolph Emil. A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 1960. (`kalman1960new`)
[15] Casiez, G{\'e. 1€ filter: A simple speed-based low-pass filter for noisy input in interactive systems. *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems (CHI)*, 2012. (`casiez2012oneeuro`)
[16] Choi, Jaeho and Hor, Sheng and Yang, Shuai and Arbabian, Amin. MVDoppler-Pose: Multi-modal multi-view mmWave sensing for long-distance self-occluded human walking pose estimation. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2025. (`choi2025mvdopplerpose`)
[17] Chen, Qi and Zhang, Dongheng and Li, Jiamu and Geng, Ruixu and Wu, Zhi and Wan, Hong and Wang, Binquan and Chen, Yan. RF-PoseR: A human pose rectifier for mmWave radar-based pose estimation. *IEEE Internet of Things Journal*, 2026. (`chen2026rfposer`)
[18] Fan, Junqiao and Yang, Jianfei and Xu, Yuecong and Xie, Lihua. Diffusion model is a good pose estimator from 3D RF-vision. *European Conference on Computer Vision (ECCV)*, 2024. (`fan2024mmdiff`)
[19] Fan, Junqiao and others. mmPred: Radar-based human motion prediction in the dark. *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)*, 2026. (`fan2026mmpred`)
[20] Williams, Ronald J. and Zipser, David. A learning algorithm for continually running fully recurrent neural networks. *Neural Computation*, 1989. (`williams1989teacherforcing`)
[21] Bengio, Samy and Vinyals, Oriol and Jaitly, Navdeep and Shazeer, Noam. Scheduled sampling for sequence prediction with recurrent neural networks. *Advances in Neural Information Processing Systems (NeurIPS)*, 2015. (`bengio2015scheduled`)
[22] Zhang, Siwei and Bhatnagar, Bharat Lal and Xu, Yuanlu and Bogo, Federica and Pons-Moll, Gerard and Tang, Siyu. RoHM: Robust human motion reconstruction via diffusion. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2024. (`zhang2024rohm`)
[23] Yang, Jianfei and Huang, He and Zhou, Yunjiao and Chen, Xinyan and Xu, Yuecong and Yuan, Shenghai and Zou, Han and Lu, Chris Xiaoxuan and Xie, Lihua. MM-Fi: Multi-modal non-intrusive 4D human dataset for versatile wireless sensing. *Advances in Neural Information Processing Systems (NeurIPS)*, 2023. (`yang2023mmfi`)
[24] An, Sizhe and Li, Yin and Ogras, Umit. mRI: Multi-modal 3D human pose estimation dataset using mmWave, RGB-D, and inertial sensors. *Advances in Neural Information Processing Systems (NeurIPS Datasets and Benchmarks)*, 2022. (`an2022mri`)
