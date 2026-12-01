# RMSR Phase 2.43 M2-RR 实际架构代码级审计 (`PHASE243_ARCHITECTURE_AUDIT.md`)

**代码基线**：`680f59e657d2847c7ebf5d84c48d9e9deaf79586`（历史文件零修改）  
**核查源码文件**：`rmsr/phase2/motion_encoder.py`、`rmsr/phase2/m2_rr.py`、`rmsr/phase2/causal_recovery.py`、`rmsr/phase2/set_loss.py`、`tools/phase225_train.py`、`tools/phase22_pilot.py`

---

## 一、核心逐项核查结论（严格忠实于真实源码）

1. **Root 与 Relative 的实际输入输出**：
   - **输入特征空间存在解耦**：在 `extract_m2_step_features`（`rmsr/phase2/m2_rr.py:64-127`）中，步进输入明确拆分为 **`rel_pose (42-d)`**、**`root (3-d)`**、**`rel_vel (42-d)`**、**`root_vel (3-d)`** 以及 **`meta (5-d)`**，按通道拼接为 **`95` 维输入向量**送入 `GRUCell(95, 128)`（`M2-R` 不含速度为 `50` 维）。
   - **输出空间为单头结构（非双分支输出）**：在 `CausalRecoveryBaseRR.__init__`（`rmsr/phase2/m2_rr.py:153-155`）中，输出层为**单个统一线性层**：
     ```python
     self.head = nn.Linear(self.hidden_dim, self.pose_dim)  # Linear(128, 42)
     nn.init.zeros_(self.head.weight)
     nn.init.zeros_(self.head.bias)
     ```
     也就是说，**不存在**独立的 `root_head(128 -> 3)` 与 `rel_head(128 -> 42)` 双分支输出，也不存在分别还原再相加的解码结构；`M2-RR` 是在单头 `Linear(128, 42)` 上直接预测 14 个世界坐标关节的联合残差 `delta`（`pose + delta`）。

2. **GRU 是否共享隐藏状态？**
   - **是，Root 与 Relative 完全共享同一个隐藏状态张量**。
   - 对每个匿名人轨迹槽 `P`（`P=2` 对 HIBER、`P=1` 对 MM-Fi），全局根运动特征与局部骨架运动特征共同进入单个 `self.cell = nn.GRUCell(95, 128)`（`rmsr/phase2/m2_rr.py:152, 176`），经 `reshape(b * p, -1)` 在人槽内部共享一个 `128` 维隐状态 `state [B, P, 128]`（跨人槽 `P` 参数共享、隐藏状态彼此独立，不跨人交互）。
   - 初始化窗口（前 `5` 帧 `t=0..4`）同样由单个 `self.e = ObservationAwareMotionEncoder(14, 128)`（`Linear(91, 128) + tanh + GRU(128, 128)`，`rmsr/phase2/motion_encoder.py:18-54`）编码产生初始共享隐状态 `st = z["state"] [B, P, 128]`。

3. **全局与局部运动在哪里解耦？**
   - 解耦发生在**两处输入构造阶段**，均以 **`ROOT_JOINT_INDEX = 8`（MPII `right hip`）** 为原点：
     1. `ObservationAwareMotionEncoder._features`（`rmsr/phase2/motion_encoder.py:29-34`）：用于初始化 `t=0..4` 窗口编码，提取 `relative = pose - pose[..., 8:9, :]` 与总差分速度 `vel = (pose[:, 1:] - pose[:, :-1]) / dt`。
     2. `extract_m2_step_features`（`rmsr/phase2/m2_rr.py:85-103`）：复用 `encoder._features([prev_pose, pose], ...)`，拆解并显式分离：
        - `rel_pose = enc_feats[:, 1, :, :42]`（等价 `pose - root`）
        - `root = pose[:, :, 8, :]`（`[B, P, 3]`）
        - `root_vel = root - prev_root`（`[B, P, 3]`）
        - `rel_vel = (total_vel - root_vel[:, :, None, :]).reshape(b, p, 42)`（等价 `(pose - root) - (prev_pose - prev_root)`，满足 `rel_vel + root_vel == total_vel`）。
   - 同时在时间递推入口（`rmsr/phase2/m2_rr.py:192, 208`）通过 `align_sequence_causally` / `align_poses_causally` 做严格因果的前后帧人槽匈牙利对齐，防止双人场景中槽位翻转污染速度差分。

4. **显式速度如何计算？（包含一项重要源码级细节核实）**
   - `extract_m2_step_features` 将 `seq_dt_step` 硬编码为 `torch.ones((b, 2, p))`（`1`-帧步距），同时通过 `meta` 传入累计缺失间隔 `delta_t`（`ng = gap + 1` 或 `1`）。
   - **关键源码行为核实**（`rmsr/phase2/m2_rr.py:199-225`）：
     - `rollout` 中第 `209` 行：`u = torch.where(ob[:, :, None, None], aligned_obs, cur)`；
     - 第 `216` 行调用 `res = self.step(u, cur, st, ob, ng, ss)`（第 `200/221` 行的局部 `prev` 变量实际上并未传入 `step`）。
     - 因此：
       - **当当前帧可观测 (`ob == True`)**：`u = aligned_obs`、`prev_pose = cur`，故 `root_vel = aligned_obs_root - cur_root`、`rel_vel = aligned_obs_rel - cur_rel` 为真实 1-帧观测/滤波跳变速度，写入共享隐状态 `st`。
       - **当当前帧缺失 (`ob == False`)**：`u == cur` 且 `prev_pose == cur`，因此 **`root_vel == 0` 且 `rel_vel == 0`**。这意味着在缺失递推步中，显式速度输入退化为零哨兵信号，多步运动延续完全依赖之前观测步编码进共享隐状态 `st` 的动量以及 `delta_t = gap + 1`、`source = SOURCE_PREDICTED` 元信息。

5. **残差有界约束实际作用位置**
   - 作用在 **`CausalRecoveryBaseRR.step` 最终世界坐标位移输出端**（`rmsr/phase2/m2_rr.py:177-179`）：
     ```python
     delta = self.max_delta_m * torch.tanh(self.head(next_state)).reshape(b, p, j, c)
     return {"pose": pose + delta, "state": next_state, "delta": delta, "features": feats}
     ```
   - `max_delta_m = 0.5`（单位：米/帧），通过 `tanh` 将**每个关节的 `x, y, z` 分量**硬限幅在 `[-0.5, +0.5] m/frame` 内，之后直接与输入 `pose` 相加（`pose + delta`）。该约束对 Root 关节与其余 13 个局部关节同等生效（无独立分块限幅）。

6. **各项 Loss 与对应张量的精确关系**
   - 在 `tools/phase225_train.py:187-188` 与 `tools/phase22_pilot.py:59-61` 中，`lf(q, y)` 接收：
     - `pred = q.reshape(B*17, 2, 14, 3)`（来自 `model.rollout(p, a)` 在步 `t=5..21` 的输出 `next_cur` 堆叠）；
     - `target = y[:, 5:].reshape(B*17, 2, 14, 3)`（真实 GT 序列）；
     - `pred_valid = target_valid = torch.ones(B*17, 2, dtype=bool)`；`pred_presence = torch.ones(B*17, 2)`。
   - 调用 `frame_set_permutation_loss`（`rmsr/phase2/set_loss.py:27-76`）：
     - 每帧用 `linear_sum_assignment` 基于 `detached` 的 `(pred[:, None] - target[None]).norm(dim=-1).mean(-1)` 确定最优 `2×2` 人槽匹配；
     - `pose_loss` = 匹配后 14 关节均值 L2 欧氏距离（`[B*17]` 平均，所有 17 个 rollout 帧**完全等权**）；
     - `extra_prediction_loss`（权重 `0.25`）与 `cardinality_loss`（权重 `0.1`）在当前 `pred_valid=target_valid=True`、`pred_presence=1` 的 `2×2` 设定下恒为 `0`（仅对一般不等基数集合保留通用监督接口）。
   - **梯度流向关系**：由于第 `217` 行 `next_cur = torch.where(ob[:, :, None, None], u, res["pose"])` 在可观测帧直接用输入 `u` 替换 `res["pose"]`，因此**可观测帧 (`ob=True`) 的输出位姿不向 `self.cell`/`self.head` 反传位置误差梯度**；只有 **缺失帧 (`ob=False`) 的 `res["pose"]`** 承受 `pose_loss` 梯度，并经闭合循环沿时间反向穿过 `u = pred_{t-1}` 与 `st = res["state"]` 传回前序观测编码器 `self.e` 与递推单元 `self.cell`。

---

## 二、结构数据流真实示意图（单头共享状态版）

```text
Init frames t=0..4 (aligned)
  └─> ObservationAwareMotionEncoder (91 -> Linear -> tanh -> GRU -> 128) ─> st_0 [B,P,128], cur = h[-1]

Rollout step t=5..21
  ├─ ob=True : u = align(p[t], cur), prev = cur          (root_vel, rel_vel != 0)
  └─ ob=False: u = cur,              prev = cur          (root_vel, rel_vel == 0)
        │
        ▼
  extract_m2_step_features ──> [rel_pose(42), root(3), rel_vel(42), root_vel(3), meta(5)] (95-d)
        │
        ▼
  Shared GRUCell(95 -> 128): next_state = cell(step_input, st)   [Root & Rel 共享隐状态]
        │
        ▼
  Single Head Linear(128 -> 42) -> 0.5 * tanh(.) -> delta [B,P,14,3] -> res["pose"] = u + delta
        │
        ▼
  next_cur = where(ob, u, res["pose"]), st = next_state  ──> frame_set_permutation_loss(q, y[:,5:])
```
