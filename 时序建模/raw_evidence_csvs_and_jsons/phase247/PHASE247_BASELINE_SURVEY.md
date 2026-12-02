# Phase 2.47 强基线调研与可行性审计总览 (`PHASE247_BASELINE_SURVEY.md`)

> **审计基准**：5090 工程 `/home/jlh/temprol/RMSR` (`HEAD = 727cd8c`)，历史冻结基准 `680f59e657d2847c7ebf5d84c48d9e9deaf79586`，Python `/home/jlh/anaconda3/envs/raptr/bin/python` (`Python 3.11.14`, `PyTorch 2.12.0.dev20260408+cu128`, `CUDA 12.8`, `NVIDIA GeForce RTX 5090 D v2`)。
> **完整性核查结果**：`Phase 2.34` 全部 `50/50` 封存资产校验通过 (`bad=0`)；`Phase 2.45` 全部 `6` 个基线/消融 checkpoint 及 `46` 份产出文件校验通过 (`bad=0`)。本轮**零 GPU 训练、零改动历史模型与权重、零读取密封测试集**。

---

## 一、为何需要补充 2023–2026 强基线（审稿动机）

既有 Paper 2 主表（Table 2 & Table 3）中：
1. **传统启发式行冗余**：`B1_ConstVel`（HIBER `55.08 cm` / MM-Fi `24.10 cm`）与 `B2_DampedVel`（`44.28 cm` / `18.94 cm`）明显劣于 `B0_Hold`，留在主表占据版面，应移入补充材料，主表仅保留 `B0_Hold` 与 `CausalKalman`。
2. **现代顶会方法覆盖不足**：现有主表深度学习基线仅 `VanillaGRU` (2014)、`CausalTCN` (2018) 与 9k 参数 `SiMLPe` (WACV 2023)；`mmPred` (AAAI 2026) 仅置于 `dev` 864 窗对比中。补充 2023–2026 四大主流范式（动态图卷积、多智能体 E(3) 等变、选择性状态空间 Mamba、缺失感知衰减 GRU-D）可消除审稿人对“骨干过时 / 缺失域近期 SOTA 缺席”的质疑。

---

## 二、5090 服务器环境与离线约束实测

- **网络状态**：5090 服务器无法直连 `github.com`（`Temporary failure in name resolution`），所有官方开源仓库已在有网端浅克隆至工作区审计并通过隔离单文件移植，**不存在未经审计的隐式下载**。
- **已装核心库**：`torch 2.12.0.dev20260408+cu128`、`numpy 2.2.6`、`scipy 1.16.3`、`pyyaml 6.0.3`、`tqdm 4.65.2`。
- **缺失三方库**：`einops: None`、`timm: None`、`mamba_ssm: None`、`causal_conv1d: None`、`torch_geometric: None`、`pypots: None`。
- **对各基线的直接工程影响**：
  - `GCNext` 原仓依赖 `einops.layers.torch.Rearrange` 与硬编码 `.cuda()`：已在独立适配器 [phase247_baselines.py](file:///home/jlh/temprol/RMSR/rmsr/phase2/phase247_baselines.py) 中用纯 PyTorch `.transpose(1, 2)` 与 `register_buffer` 等价替换。
  - `EqMotion` 原仓无三方重依赖，但 `add_agent_token=True` 硬编码 `.cuda()` 且 `acos` 在 `cos=±1` 处梯度奇异、`h36m` 仅支持单人关节图：已在适配器中改为多人物全关节 E(3) 等变图、共享关节类型嵌入（保证人物排列等变）并加数值安全裁剪。
  - **`Causal Mamba` 关键边界**：5090 上既无 `mamba_ssm` / `causal_conv1d` CUDA 编译扩展，亦无 `einops`，且 Blackwell (`sm_120`, CUDA 12.8, PyTorch 2.12 dev) 离线环境下如需编译官方 CUDA 内核需先配置兼容 wheel。因此 `CausalMambaAdapted` 采用与官方 `state-spaces/mamba`（`Mamba.step` 源码第 208–253 行）数学完全一致的**纯 PyTorch 离散选择性扫描递推**，并在所有表格与正文严格标注为 **`CausalMambaAdapted (Pure-PyTorch Exact Mamba.step Recurrence)`**，**绝不冒充已编译官方 `mamba_ssm` CUDA 扩展**。
  - `GRU-D` 原仓硬编码 `.cuda()` 与 `X_mean` 固定时间维切片：已改写为设备无关 `register_buffer` 与严格因果在线经验均值更新。

---

## 三、候选基线分层定级与结论

| 优先级 | 基线名称 | 发表信息与官方仓库 | 参数量 (实测) | 协议适配结论 | 是否需要训练 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **P1** | **`GCNextAdapted`** | AAAI 2024, `BradleyWang0416/GCNext` (`d19d12b`) | `76,210` | **立即可训/可比**：DCT + 动态 UniGC 图块，因果滑窗 `seq_len=5` + 槽位对齐 | HIBER + MM-Fi 需训 |
| **P2** | **`EqMotionAdapted`** | CVPR 2023, `MediaBrain-SJTU/EqMotion` (`5aec2e0`, MIT) | `136,132` | **立即可训/可比**：原生保留全局 Root 与多人全关节 E(3) 等变交互 | HIBER (`P=2`) 需训 |
| **P3** | **`CausalMambaAdapted`** | COLM 2024, `state-spaces/mamba` (`e9594ce`, Apache-2.0) | `149,130` | **纯 PyTorch Exact `Mamba.step` 可训**：单向因果选择性 SSM（明确标注未用 CUDA 内核） | HIBER + MM-Fi 需训 |
| **P4** | **`GRUDAdapted`** | *Sci. Rep.* 2018, `zhiyongc/GRU-D` (`d070b52`) | `94,520` | **立即可训/可比**：`obs_mask` + 指数 $\Delta t$ 衰减经典缺失对照 | HIBER + MM-Fi 需训 |
| **P5** | **`VanillaGRU_203k` (`h=232`)** | `Cho et al., EMNLP 2014` (`fair_baselines.py`) | **`202,578`** | **严格容量匹配对照**：较 `M2-RR` (`202,666`) 仅差 **`-0.043%` (`<2%`)** | HIBER 需训 |
| **P6** | **`mmPred`** | AAAI 2026, `FanJunqiao/mmPred` (`0cce8b4`) | `33,779,844` | **仅限 MM-Fi 去根局部预测独立对照**：已有 `dev` `80ep` 权重；`TEST` 可仅做冻结局部 `Rel` 推理 | **优先仅冻结推理**（重训需另报预算） |
| *暂不执行* | `HumanMAC`, `DePOSit`, `iTransformer`, `TimesNet`, `Causal-SAITS` | ICCV'23 / ICRA'23 / ICLR'24 / ICLR'23 / ESWA'23 | — | 仅完成官方仓调研；按收敛范围决定**暂不执行**，不无限扩张基线范围 | **暂不执行** |
| *保留* | `B0_Hold`, `CausalKalman`, `VanillaGRU (72k)`, `CausalTCN`, `SiMLPe` | Phase 2.28–2.34 已封存 | `0`–`159,786` | **全部复用历史冻结成绩** | 无需重训 |
| *下移* | `B1_ConstVel`, `B2_DampedVel` | Phase 2.28/2.34 已封存 | `0` | 保留历史 CSV 存档，论文正文主表移除，移入补充材料 | 无需重训 |

> **下一步正式计划规模**：新增训练共计 **8 组**（HIBER `5` 组：`GRUD`, `GCNext`, `EqMotion`, `CausalMamba`, `VanillaGRU_203k`；MM-Fi `3` 组：`GRUD`, `GCNext`, `CausalMamba`），本轮已止步于 CPU 预检与方案提交，待授权后先跑短程 Pilot 再启动训练。
