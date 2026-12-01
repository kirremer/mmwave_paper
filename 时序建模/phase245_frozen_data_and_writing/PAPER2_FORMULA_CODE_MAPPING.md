# Paper 2 公式与真实源码精确映射核查表 (`PAPER2_FORMULA_CODE_MAPPING.md`)

本文档用于向论文写作与审稿核对提供**逐公式、逐张量、逐行代码**的零歧义溯源凭证。

---

## 1. 核心数据契约与骨架坐标系

| 论文符号 / 概念 | 精确物理/数值规格 | 源码文件与行号 |
| :--- | :--- | :--- |
| 世界坐标系 | `+Y` 竖直向上、`+Z` 雷达前向、`+X` 水平横向，单位 `m` | `rmsr/phase2/motion_dataset.py:5,39`, `mmfi_adapter.py` |
| 关节数量 $J$ 与根节点索引 $r$ | $J=14$（MPII/HIBER-14 顺序）；`ROOT_JOINT_INDEX = 8`（**`right_hip`**），非 `11` | `rmsr/phase2/m2_rr.py:17`, `motion_encoder.py:29`, `motion_dataset.py:29,37` |
| 采样频率与时间步长 | HIBER: `20 Hz` (`dt=0.05 s`, `T=590`, `EP_LEN=22`=`1.1 s`); MM-Fi: `10 Hz` (`dt=0.10 s`, `T=297`, `EP_LEN=22`=`2.2 s`); mRI: `~8.4-9.1 Hz` (`median dt=110-119 ms`) | `motion_dataset.py:1,38`, `tools/phase231_stage_cdef_dev_pilot.py:40-44`, `PHASE236_MRI_PROTOCOL_AUDIT.md` |
| 初始化帧数 $T_{\text{init}}$ 与滚推步数 | $T_{\text{init}} = 5$ ($t=0..4$)；片段滚推 `17` 步 ($t=5..21$) | `tools/phase243_train_and_eval.py:57-58` |
| 观测来源编码 $s_t$ | `SOURCE_UNAVAILABLE=0`, `SOURCE_PREDICTED=1`, `SOURCE_OBSERVED=2` | `rmsr/phase2/types.py:6-8` |

---

## 2. 创新点一：观测感知编码与因果 Query 对齐

| 公式步骤 | 代码实现对应 | 张量维度 |
| :--- | :--- | :--- |
| 跨人距离矩阵 $M_t(p,q)$ | `cost = (prev_pose[:, :, None] - curr_pose[:, None]).norm(dim=-1).mean(-1)` | `[B, P, P]` (`m2_rr.py:33`) |
| 因果最小匹配与重排 $\tilde{\mathbf{P}}_t$ | $P=2$ 直接比较 `cost[:,0,0]+cost[:,1,1]` vs 交叉和；$P>2$ 调 `linear_sum_assignment`；外包 `torch.no_grad()` | `[B, P, 14, 3]` (`m2_rr.py:34-54`) |
| 门控输入选择 $\mathbf{u}_t$ 与掩码 $o_t$ | `ob = a[:, i, None].expand(b, q)`, `u = torch.where(ob[:,:,None,None], aligned_obs, cur)` | `u: [B, P, 14, 3]`, `ob: [B, P]` (`m2_rr.py:207-209`) |
| 时间间隔计数器 $\Delta t_t$ | `ng = torch.where(ob, torch.ones_like(gap), gap + 1.0)`（**未做 `/12` 归一化，直接原值浮点输入**） | `[B, P]` (`m2_rr.py:210`) |
| `ObservationAwareMotionEncoder` 输入特征 | `rel(42) + vel(42) + obs(1) + delta_t(1) + reliability(1) + src_onehot(3) + track_valid(1) = 91` 维；其中 `vel[:, 1:] = (pose[:, 1:] - pose[:, :-1]) / dt` | `[B, T, P, 91]` (`motion_encoder.py:18-40`) |
| 编码器隐状态投影 | `z = dropout(tanh(Linear(91, 128)(x)))`, `GRU(128, 128)` 取末态 `hidden[-1]` | `state: [B, P, 128]` (`motion_encoder.py:51-54`) |
| 连续流 `CausalRefresh` | 维护 5 帧历史缓冲 `(hu, hob, hdt, hsrc)`；仅在 `ob=True` 时重调 `model.e(...)["state"]` 替换状态，`ob=False` 保持 `res["state"]` | `[B, P, 128]` (`tools/phase245_frozen_eval_and_export.py:94-135`) |

---

## 3. 创新点二：输入运动表示解耦与单头共享有界残差（`M2-RR`）

| 公式步骤 | 代码实现对应 | 张量维度 |
| :--- | :--- | :--- |
| 局部去根相对坐标 $\mathbf{q}_t$ 与全局根节点 $\mathbf{r}_t$ | `root = pose[:, :, 8:9, :]`; `rel_pose = pose - root` | `rel_pose: [B, P, 42]`, `root: [B, P, 3]` (`m2_rr.py:96-99`, `motion_encoder.py:29-30`) |
| 步间速度解耦 $\Delta \mathbf{r}_t, \Delta \mathbf{q}_t$ | `seq_pose = [prev_pose, pose]` (`dt_step=1.0`); `root_vel = root - prev_root`; `rel_vel = (total_vel - root_vel[:,:,None,:]).reshape(...)` | `rel_vel: [B, P, 42]`, `root_vel: [B, P, 3]` (`m2_rr.py:85-104`) |
| 缺失步显式零速度哨兵 | `rollout()` 传入 `res = self.step(u, cur, st, ob, ng, ss)`；当 `ob=False` 时 `u == cur`，故 `pose == prev_pose` 恒致 `total_vel=0, root_vel=0, rel_vel=0` | `m2_rr.py:209,216` |
| `95` 维步特征拼接 $\mathbf{x}_t$ | `cat([rel_pose(42), root(3), rel_vel(42), root_vel(3), ob(1), delta_t(1), src_onehot(3)], dim=-1)` | `[B, P, 95]` (`m2_rr.py:116-120`) |
| 共享循环核与单头线性残差 | `next_state = GRUCell(95, 128)(step_input, state)`; `delta = 0.5 * tanh(Linear(128, 42)(next_state))`（**唯一输出头，全零初始化**） | `next_state: [B, P, 128]`, `delta: [B, P, 14, 3]` (`m2_rr.py:152-155, 176-177`) |
| 姿态重现重构与闭环门控输出 | `res["pose"] = pose + delta`; `next_cur = torch.where(ob[:,:,None,None], u, res["pose"])`（无显式手写外推融合分支） | `[B, P, 14, 3]` (`m2_rr.py:179, 217`) |
| 实际可训练参数总量 | `ObservationAwareMotionEncoder` (`110,848`) + `GRUCell(95, 128)` (`86,400`) + `Linear(128, 42)` (`5,418`) = **`202,666`** | 代码实测 `sum(p.numel())`（`PHASE245_PRETRAIN_CHECK.json`） |

---

## 4. 创新点三：自由递推、集合置换损失与消融变体

| 组件 / 变体 | 精确实现差异 | 源码定位 |
| :--- | :--- | :--- |
| 逐帧集合置换损失 $\mathcal{L}_{\text{total}}$ | `frame_set_permutation_loss` 对展平帧 `[B*17, P, 14, 3]` 与 `[B*17, G, 14, 3]` 逐帧做 `linear_sum_assignment`；`total = pose_loss + 0.25*extra + 0.1*card` | `rmsr/phase2/set_loss.py:26-86`, `tools/phase22_pilot.py:59-61` |
| `C1_TeacherForcing` (`tf=1.0`) / `C2` (`1->0`) | `rollout_c_ablation_train`: 仅在缺失步替换传给下一状态的 `prev_in`（按概率 `tf_prob` 用真实匹配 GT `y_aligned[:, i]` 替换 `next_cur`） | `rmsr/phase2/phase243_ablations.py` |
| `A0_NoSource` (`201,130` 参数) | 移除 `3` 维 `source_onehot`：编码器为 `88` 维输入，`GRUCell` 为 `92` 维输入 | `rmsr/phase2/phase245_ablations.py:25-145` |
| `A1_NoDeltaT` (`202,666` 参数) | 保持完整 `M2RR` 权重形状，仅在 `rollout` 循环中将传入 `self.step` 的 `delta_t` 固定为 `const_dt = ones` | `rmsr/phase2/phase245_ablations.py:148-203` |
| `Cap_VanillaGRU_200k` (`172,398` 参数) | `VanillaGRU(joint_count=14, hidden_dim=212)`: `GRUCell(43, 212) + Linear(212, 42)`，无解耦无对齐 | `rmsr/phase2/fair_baselines.py:51-84` |
