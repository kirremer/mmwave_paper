# RMSR 论文公式—源码精确映射表 (`evidence/FORMULA_CODE_MAPPING.md`)

**核查基线**：主基线 commit `680f59e657d2847c7ebf5d84c48d9e9deaf79586` + Phase 2.43 消融审查 `727cd8c`（依据 `output/rmsr_phase243/evidence/PHASE243_ARCHITECTURE_AUDIT.md`）。  
**目的**：保证论文第 3 章（`03_Method_CN.md`）中的每个数学公式、张量维度及超参数与真实实现代码逐行对齐，**明确剔除任何实际不存在的双解码头或不确定性/重现分支虚构表述**。

| 论文公式 / 符号 | 数学定义与物理含义 | 真实源码文件与函数/类 | 关键行号 / 实际张量与参数事实 |
| :--- | :--- | :--- | :--- |
| `(O_t, m_t)`, 缺失切片与 `R1` 重现帧自配对 | `m_t=0` 时旁路前端推理；缺失后首观测 `t_r` 构造成对帧 `[t_r, t_r]` | `rmsr/phase2/raw_pipeline.py` (`Phase226RadarWindow.normalize`, `.step`) | `L26-150`: `[2, 160, 200]` RA/RE -> `[1, 4, 160, 200]`；log + z-norm；`had_gap=True` 时重现配 `[t_r, t_r]` |
| 无真值候选姿态筛选 `Q-B1` | 仅依赖训练集先验阈值滤除虚警并合并近距重复候选 | `rmsr/phase2/raw_pipeline.py` (`select_qb1_top2_with_uncertainty`) | `L153-191`: `Q=10 -> P=2`, `fit_train` 阈值 `score_reject=-16.5571`, `score_accept=-4.4480`, `radar_support_floor=0.5233`, `duplicate_distance_m=0.0969` |
| 点云前端适配 (`MM-Fi`) | 5 帧因果 `PointTransformerReg` 与 H36M-17->HIBER-14 映射 | `rmsr/phase2/mmfi_adapter.py` | `PointTransformerReg(n_p=17, nblocks=5)` (`8,004,515` 参数), `ROOT_JOINT_INDEX = 8` |
| 式 `(3-1), (3-2)` 因果匈牙利槽位对齐 | `C_t(i,j) = mean_l ||prev[i,l] - obs[j,l]||_2` + 二分最优匹配 | `rmsr/phase2/m2_rr.py` (`align_poses_causally`, `align_sequence_causally`) | `L20-65`: 调用 `scipy.optimize.linear_sum_assignment`；消除 `15.19%` (`1,879/12,369`) 相邻槽位翻转 |
| 式 `(3-3), (3-4)` 观测感知编码器 (`91-d`) | `x_enc = [R(42); V(42); m(1); dt(1); q(1); s(3); v(1)]` -> `Linear(91,128)` -> `tanh` -> `GRU(128,128)` | `rmsr/phase2/motion_encoder.py` (`ObservationAwareMotionEncoder._features`, `.forward`) | `L8-54`: 热启动前 `T_c=5` 帧 (`t=0..4`) 输出初始状态 `st [B, P, 128]`；root 索引 `8` |
| 式 `(3-5), (3-6), (3-7)` 运动学加性解耦 (`95-d`) | `R_t = u_t - r_t`, `v_root = r_t - r_{t-1}`, `v_rel = (u_t - P_{t-1}) - v_root`, `meta=[m, dt, s]` | `rmsr/phase2/m2_rr.py` (`extract_m2_step_features`) | `L64-127`: `rel_pose(42)+root(3)+rel_vel(42)+root_vel(3)+meta(5) = 95-d`（复用 `encoder._features([prev, cur], seq_dt_step=1)`） |
| 式 `(3-8), (3-9)` 缺失步反馈与**零速度哨兵** | `m_t=0` 时 `u_t = P_hat_{t-1}` 且 `prev_pose = P_hat_{t-1}` -> `v_root=0, v_rel=0` | `rmsr/phase2/m2_rr.py` (`CausalRecoveryBaseRR.rollout`) | `L209`: `u = where(ob, aligned_obs, cur)`; `L216`: `res = step(u, cur, ...)` 传入相同 `u` 与 `cur` 精确置零速度 |
| 式 `(3-10), (3-11), (3-12)` 共享 GRU 与单头有界残差 | **单一共享 `GRUCell(95, 128)` + 单一零初始化 `Linear(128, 42)` + `0.5 * tanh`** | `rmsr/phase2/m2_rr.py` (`CausalRecoveryBaseRR.__init__`, `.step`) | `L130-198`: `self.cell=nn.GRUCell(95,128)`, `self.head=nn.Linear(128,42)` (`202,666` 总参数), `max_delta_m=0.5`, **无双预测头** |
| 式 `(3-13)` 观测帧硬直通 | `m_t=1` 直接输出对齐观测，仅用递推步骤刷新 `h_t` | `rmsr/phase2/m2_rr.py` (`CausalRecoveryBaseRR.rollout`) | `L217`: `next_cur = torch.where(ob[:, :, None, None], u, res["pose"])` |
| 长程缺失覆盖 `TRAIN_K={0,1,2,4,6,8}` 与 Free Rollout | 20 ep × 8192 eps/ep (`bs=64`, 2560 updates, `teacher_forcing=False, scheduled_sampling=False`) | `tools/phase225_train.py` | `L187-188` 等：共 `573,787` 监督缺失帧，AdamW `lr=1e-3, wd=1e-4, grad_clip=1.0` |
| 式 `(3-14), (3-15)` 帧级集合置换不变损失 | 对缺失帧 (`~a[:, 5:]`) 执行 `stopgrad` 匈牙利匹配后的逐关节 L2 误差 | `rmsr/phase2/set_loss.py` (`frame_set_permutation_loss`) | `L24-76`: 无 GT ID 绑定，仅反传缺失区间定位损失 |
| 对照消融架构 (`D0 M2`, `D1 M2-R`, `D3 NoAlign`) | 世界直推 `47-d` (`184,234`), 无速度解耦 `50-d` (`185,386`), 无对齐 `95-d` (`202,666`) | `rmsr/phase2/m2_rr.py` & `output/rmsr_phase243/evidence/PHASE243_ARCHITECTURE_AUDIT.md` | 参数与变体特征精确一一对应 |
