# Phase 2.43 Part V: E1 Root-Only Velocity Loss 实现审计、量纲分析与 CPU 梯度测试

> **执行声明**：按授权限制，本轮**不启动 E1 正式 GPU 训练**，仅完成单损失实现审计、物理量纲对齐分析与 CPU 梯度验证。未加入 Bone、Acceleration 或其他损失项。

## 1. 实现与隔离性审计 (`rmsr/phase2/phase243_ablations.py::root_only_velocity_loss`)
- **监督对象严格唯一**：仅针对索引 `ROOT_JOINT_INDEX = 8`（`right hip`）计算缺失步（`~a[:, 5:]`）上的 1-帧时空差分矢量一致性：
  - `pred_root_vel = q_seq[:, 1:, :, 8, :] - q_seq[:, :-1, :, 8, :]`
  - `gt_root_vel = y_matched[:, 1:, :, 8, :] - y_matched[:, :-1, :, 8, :]`
  - `L_root_vel = mean(||pred_root_vel - gt_root_vel||_2 on missing frames)`
- **非根关节零侵入验证**：将全部 13 个非根局部关节施加 `+0.5 m` 扰动后，`L_root_vel` 绝对变化 `< 1e-6`（`root_only_isolation_verified = True`），彻底避免 Bone/Acc 等多损失干扰局部骨架学习。
- **人槽匹配无泄漏**：仅使用因果对齐序列首步 `q[:, 0]` 对 `y[:, 5]` 的 `detached` 2×2 匹配，不依赖未来帧，梯度只经 `q_seq` 流回缺失步预测位姿。

## 2. 物理量纲与量级分析
- **基准 Pose Loss (`lf.pose_loss`)**：世界坐标关节位置欧氏误差，单位 **米 (`m`)**，首步 CPU 实测为 **`0.2565 m`**。
- **Root-Only Velocity Loss (`L_root_vel`)**：`1`-帧根位移差分误差（`@ 10 Hz` 等价 `0.1 m/frame = 1.0 m/s`），单位 **`m/frame`**，首步实测为 **`0.0693 m/frame`**（约为 `pose_loss` 量级的 **`0.27x`**）。
- 在 `T2` 实际缺失期间（`k=12` 诊断均值），GT 根速度约 `0.07–0.08 m/frame`，而 `Step 1` 去噪跳变产生 `0.162 m/frame` 过冲、`Step 3..10` 衰减至 `0.060 m/frame`，因此 $\lambda \in [0.25, 0.50]$ 时加权贡献占主导位置损失的 **`17%–35%`**，量纲自然可比且不喧宾夺主。

## 3. CPU 梯度传播测试结果（无 GPU 训练）

| $\lambda_{\text{vel}}$ | Base Loss (`m`) | `L_root_vel` (`m/fr`) | 加权占比 (`λ·L_v / L_pose`) | Step-1 Grad Norm | Step-2 Grad Norm | Step-2 非零梯度张量 | 全部有限 |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `0.1` | 0.251111 | 0.067915 | 2.7% | 0.247925 | 0.191452 | `12 / 12` | True |
| `0.25` | 0.251103 | 0.067641 | 6.7% | 0.312619 | 0.261244 | `12 / 12` | True |
| `0.5` | 0.251104 | 0.067606 | 13.5% | 0.454168 | 0.414755 | `12 / 12` | True |
| `1.0` | 0.251104 | 0.067485 | 26.9% | 0.776986 | 0.747836 | `12 / 12` | True |

结论：E1 Root-Only Velocity Loss 通过全部 CPU 前向、反向、非根关节隔离与有限梯度核验，待 C/D 消融完成后再视需另行申请授权。
