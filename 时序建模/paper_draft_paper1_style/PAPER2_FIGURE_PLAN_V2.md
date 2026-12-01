# Paper 2 配图总规划（最终三创新点定型版 `PAPER2_FIGURE_PLAN_V2.md`）

> 本文件针对最终定型的 RMSR 三大核心创新点编制（保留历史 `PAPER2_FIGURE_PLAN.md` 不改动）。全部图片目前作为 `[TBD_FIGURE]` 占位，严格遵守“先出真实导出数据/CSV，再绘图；绝不出现代码不存在的双头、`M3`/`U3` 分支或合成点云”原则。

| 图号 | 所属章节 | 目录与规格文件 | 绘图主题与核心信息 | 真实数据依赖 | 当前制作状态 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Fig.1** | `3.1` | `figures/method/README.md` | **RMSR 总体因果架构与训练-推理闭环图**：`R1+Q-B1` -> 因果匈牙利对齐 -> `ObservationAwareMotionEncoder (91-d)` -> `M2-RR`（`95-d` 解耦、缺失步零速度哨兵、共享 `GRUCell(95,128)`、单头 `0.5*tanh(Linear(128,42))`）-> 硬直通与 `Free Rollout` 集合损失 | `evidence/FORMULA_CODE_MAPPING.md`, `PHASE243_ARCHITECTURE_AUDIT.md` | 待绘制矢量结构图（`[TBD_FIGURE]`） |
| **Fig.2** | `3.5` | `figures/method/README.md` | **在线因果推理状态转移与数据流图**：`t < T_c` 热启动 vs `m_t=1` 硬直通记忆更新 vs `m_t=0` 零速度闭环滚出 | 算法 1 与 `m2_rr.py` | 可选辅助框图（`[TBD_FIGURE]`） |
| **Fig.3** | `4.2 / 4.4.1` | `figures/experiments/README.md` | **推理效率-恢复精度帕累托对比图**：参数量/延迟（log axis）vs `k=12` / `miss_all` MPJPE（对比 `VanillaGRU`, `CausalTCN`, `SiMLPe`, `RMSR`, `mmPred`） | `Table02`, `Table03`, `Table05` | 数据完备，待出图 |
| **Fig.4** | `4.4.2` | `figures/experiments/README.md` | **不同观测缺失率 `0%–80%`（Random & Burst）鲁棒性曲线** | 冻结模型对 `HIBER` (`T=590`) & `MM-Fi` 只读推理新 CSV | **待评测导出后绘制 (`[TBD_FIGURE]`)** |
| **Fig.5** | `4.4.3` | `figures/experiments/README.md` | **跨连续缺失时长 `k=1..12` 误差退化曲线**（`HIBER MULTI` & `MM-Fi Test 216`） | `PHASE234_HIBER_MULTI_FINAL.csv`, `PHASE234_MMFI_TEST_FINAL.csv` | 数据完备，待出图（`[TBD_FIGURE]`） |
| **Fig.6** | `4.4.6` | `figures/experiments/README.md` | **长程 `k=12` 逐步误差与机制归因曲线**：`C0 (Free)` vs `C1 (TF)` vs `C2 (SS)` vs `D0 (M2)` vs `D1 (M2-R)` vs `D3 (NoAlign)` 的 `Step 1..13` Full/Root/Rel/Vel/RMS | `PHASE243_STEPWISE_ERRORS.csv`, `PHASE243_E_DIAGNOSIS.json` | 数据完备，待出图（`[TBD_FIGURE]`） |
| **Fig.7** | `4.5.1` | `figures/visualization/README.md` | **隐状态 `t-SNE` 二维流形分布图**（对比 `C0 / C1 / D0 / D2` 不同缺失步与来源标识） | **待导出真实 `res["state"]` (`128-d`)** | **待缓存导出后绘制 (`[TBD_FIGURE]`)** |
| **Fig.8** | `4.5.2` | `figures/visualization/README.md` | **典型 `k=12` + 重现事件三维人体骨架对比图**（GT vs 前端 vs 基线 vs `RMSR`） | **待导出真实 `[T, P, 14, 3]` 预测序列** | **待缓存导出后绘制 (`[TBD_FIGURE]`)** |
| **Fig.9** | `4.5.3` | `figures/visualization/README.md` | **百帧以上多轮连续缺失与重现的全局骨盆根轨迹 `(x,y,z)` 连续追踪图** | **待导出真实长序列 Root 坐标** | **待缓存导出后绘制 (`[TBD_FIGURE]`)** |
