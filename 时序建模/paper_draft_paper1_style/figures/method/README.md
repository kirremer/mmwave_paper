# `figures/method/` 方法配图规划

本目录用于存放论文第 3 章方法架构图（当前均为待绘制 `[TBD_FIGURE]` 占位说明）。

## Fig.1：RMSR 总体因果架构与训练-推理闭环流程示意图
- **对应章节**：3.1 问题定义与总体框架
- **必须精确体现的源码拓扑**：
  1. 输入端因果流 `(O_t, m_t)`：`m_t=1` 时经前端检测（`R1` 重现帧自配对 + `Q-B1` GT-free 候选筛选）与因果匈牙利槽位对齐 `align_poses_causally`；`m_t=0` 时旁路前端，回代 `u_t = P_hat_{t-1}`；
  2. 热启动编码器 `ObservationAwareMotionEncoder`（`91-d`：`rel_pose(42) + vel(42) + [obs, dt, rel, src(3), valid]` -> `GRU(128,128)`）；
  3. 因果递推恢复模块 `M2-RR`：输入解耦 `extract_m2_step_features`（`95-d`: `rel_pose(42) + root(3) + rel_vel(42) + root_vel(3) + meta(5)`），严格标出 `m_t=0` 时 `root_vel = 0, rel_vel = 0` 零速度哨兵，进入**单一共享 `GRUCell(95, 128)`** 及**单一零初始化有界残差头 `0.5 * tanh(Linear(128, 42))`**；
  4. 观测硬直通开关 `P_hat_t = where(m_t==1, P_t^align, u_t + delta)` 与训练闭环 `frame_set_permutation_loss`（`TRAIN_K={0,1,2,4,6,8}`, `Free Rollout`）。
- **明确禁止出现的元素**：禁止绘制双解码头（Root Head / Rel Head）、禁止出现不确定性分支（`U3` / `sigma`）、禁止出现 `M3` 重现门控/EMA Teacher/GhostMix 模块。

## Fig.2：在线因果推理状态转移与数据流图（可选辅助框图）
- **对应章节**：3.5 在线因果推理流程
- **内容**：对比热启动窗（$t < T_c$）、连续观测到达（$m_t=1$）与连续缺失滚出（$m_t=0$）三条分支的严格因果张量生命周期与单帧 `0.40 ms` 延迟标注。
