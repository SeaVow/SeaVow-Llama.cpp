# KV 上下文缓存量化研发指导手册

> 面向 llama.cpp 生态的 KV Cache（键值缓存）低比特量化研发方法论与工程实施指南
> 版本 v1.0 ｜ 基准日期 2026-12-05 ｜ 面向读者：推理引擎/量化内核研发工程师、技术负责人

---

## 文档信息

| 项目 | 值 |
|---|---|
| 文档版本 | v1.0 |
| 调研基准日期 | 2026-12-05（UTC） |
| 上游基线 | `ggml-org/llama.cpp@a105b192467c`（master） |
| 引用方式 | 仓库 `owner/repo@short-sha`；论文 `arXiv:XXXX.XXXXX`；抓取日期统一为 2026-12-05 |
| 证据分级 | **A** = 同行评审论文或可复现实验记录 ｜ **B** = 有实测数据与代码的 fork 自报 ｜ **C** = 仅描述/占位/自述，无可核验数据 |
| 许可证提示 | 本手册仅引用算法与公开描述；**不复制任何 AGPL 源码**。搬运代码前先看附录 D 的许可证矩阵 |
| 目标 | 中立、通用、与具体实现解耦；可直接套用于任意新量化格式的立项→实现→验收 |

### 核心原则（贯穿全文）

1. **先定义误差目标，再选格式**。KV 量化不是“把权重量化方法搬到 KV 上”，注意力内积对误差的容忍度与权重完全不同。
2. **收益必须以“同 bit 下更低的输出端误差”来衡量**，而不是以“压缩率”衡量。
3. **速度是质量的一部分**。编码器开销、FA 路径退化、shared memory 压力，都必须与精度一起报告。
4. **结论必须带边界条件**。任何“2bit 无损”“快 2 倍”的说法，必须同时写清模型、head size、上下文长度、硬件与后端。
5. **可复现优先于 impressive**。优先采用上游已有的 `llama-perplexity --kl-divergence` / `llama-bench` 口径，保留对照组与随机种子。

---

## 目录

- [0. 如何使用本手册](#0-如何使用本手册)
- [1. 问题定义：KV Cache 量化到底在优化什么](#1-问题定义kv-cache-量化到底在优化什么)
- [2. 上游基线：llama.cpp 当前已具备的能力与硬约束](#2-上游基线llamacpp-当前已具备的能力与硬约束)
- [3. 生态版图：市面主流 fork 方案全景](#3-生态版图市面主流-fork-方案全景)
- [4. 为什么 fork 往往优于原版：机理、代价与失效条件](#4-为什么-fork-往往优于原版机理代价与失效条件)
- [5. 通用研发流程 Stage 0–8](#5-通用研发流程-stage-08)
- [6. 评测与验收规范](#6-评测与验收规范)
- [7. 陷阱清单：踩过的坑与规避方式](#7-陷阱清单踩过的坑与规避方式)
- [8. 工程实施指南：CPU 参考实现与 CUDA 优先路径](#8-工程实施指南cpu-参考实现与-cuda-优先路径)
- [9. 2025–2026 前沿技术地图与接入点](#9-20252026-前沿技术地图与接入点)
- [10. 研发路线图、角色分工与风险登记](#10-研发路线图角色分工与风险登记)
- [11. 附录](#11-附录)（A 格式速查 ｜ B 术语对照 ｜ C 参考清单 ｜ D 许可证矩阵 ｜ E 复现命令 ｜ F 方案自查清单 ｜ G URL 索引 ｜ H 复核记录）
- [12. 扩展：SeaVow Hyperion-preview](#12-扩展seavow-hyperion-preview保留高质量降低占用的系统化方向)（B_eff 指标 ｜ 高质量低占用组合菜单 ｜ 三技术扩展导览）

---

## 0. 如何使用本手册

### 0.1 三条阅读路径

| 读者 | 建议路径 | 目标产出 |
|---|---|---|
| 决策者/架构师 | 第 2 → 3 → 4 → 10 章 | 选型结论、投入产出、风险清单 |
| 内核/引擎工程师 | 第 1 → 4 → 5 → 7 → 8 章 | 可落地的格式设计与实现路径 |
| 评测/质量工程师 | 第 1 → 5 → 6 → 7 章 | 评测流水线与发布门限 |

### 0.2 前置知识

- Transformer 自注意力与 RoPE 基本机制；KV cache 的写入/读取生命周期。
- llama.cpp 基础：`llama_context` / `llama_memory`（`src/llama-memory*.cpp`、`src/llama-kv-cache*.cpp`）/ ggml 张量与 `ggml_backend` 调度 / `-ctk`、`-ctv`、`-fa` 参数语义。
- 量化基础：块结构、scale、零点、bpw 与实际带宽、rate-distortion。

### 0.3 本手册刻意不做的三件事

1. **不推荐某一个“最佳方案”**。不同模型（GQA 比例、head size、attention sink、RoPE 形态）与不同后端的最优解不同，结论必须条件化。
2. **不复述论文全文**。只提炼“对 llama.cpp 可落地的组件 + 接入点 + 预期收益 + 风险”。
3. **不提供可直接编译的补丁**。伪码给出接口契约与算法骨架；实现细节需按第 8 章的检查项自行完成并自行验证。

### 0.4 术语约定

- **bpv** = bits per value（含 scale/索引/符号位等结构开销，与“标称码率”区分）。
- **K cache / V cache**：键缓存 / 值缓存，二者敏感度通常不同。
- **FA** = Flash Attention；**FA on/off 噪声底** = 同一模型开关 FA 造成的数值差异，是所有 KV 量化误差的下界参照。
- **GQA** = Grouped-Query Attention；**GQA ratio** = query head 数 / KV head 数。
- **head size** = 单头维度 `n_embd_head_k/v`。
- **sink** = attention sink token（长上下文中吸走大量注意力质量的少数 token）。
- **MLA** = Multi-Head Latent Attention（DeepSeek 系，V 是 K 的视图）。
- **SWA / 混合架构**：滑动窗口注意力 / 注意力与线性递归层混排（Qwen3.5/3.6/3.8、Gemma 4 等）。
- **deferred staging**：prefill 阶段先用 f16 暂存，prefill→decode 边界再统一量化。

---

## 1. 问题定义：KV Cache 量化到底在优化什么

### 1.1 记忆体构成与成本模型

对标准多头注意力，KV cache 大小为：

```
bytes(KV) = 2 × n_layer_attn × n_ctx × n_kv_head × head_dim × bytes_per_value
          ≈ 2 × n_layer_attn × n_ctx × n_kv_head × head_dim × (bpv / 8)
```

关键推论：

- **KV 大小与 `n_ctx` 线性相关**，与 `n_kv_head`（不是 `n_head`）线性相关。GQA ratio 越大，KV 越小 → **大 GQA ratio 模型更“吃” KV 压缩收益**。
- **层数中只有注意力层贡献 KV**。混合架构（线性递归层）不产生 KV，实际层数远小于 `n_layer_all`。
- **RoPE 旋转不改变维度**，但会改变分布形态：旋转后同一通道的能量被分散到相邻通道，这是所有“旋转类”方法起效的物理基础。

一个可直接用于容量规划的近似式（fp16 基线）：

```
bytes_per_token_per_layer ≈ 2 × n_kv_head × head_dim × 2
```

例：Qwen3-4B 级模型（`n_kv_head=8`, `head_dim=128`）→ 每 token 每层 ≈ 4 KB；32K 上下文、32 个注意力层 → ≈ 4 GB。把 bpv 从 16 降到 4 → ≈ 1 GB。

### 1.2 三个必须分开的优化目标

| 目标 | 指标 | 典型误区 |
|---|---|---|
| **容量** | bytes/token、bytes/KV、并发会话数、最大上下文 | 只报压缩比，不报实际占用（含 scale/padding/未用 head） |
| **带宽** | decode 时 KV 读取带宽、attention kernel 时间 | 只报压缩比，忽略反量化中间量与 shared memory 压力 |
| **质量** | 输出分布偏移（KLD）、困惑度、检索能力、任务正确率 | 只报困惑度，忽略长上下文“检索悬崖”与格式类任务退化 |

**质量目标必须落到 attention 输出，而不是重建误差**。这是 KV 量化区别于权重量化的核心：

- 注意力输出 `O = softmax(QKᵀ/√d + mask) · V`。
- K 的误差改变 **logits**（相对分布），V 的误差改变 **加权求和**。
- 一个 K 的误差可以“被 softmax 归一化吃掉”一部分（公共偏移会抵消），但**逐 token 的相对误差会改变排序** → 检索行为改变。
- 因此：K 的度量要用 **logits 分布/检索命中率**，V 的度量要用 **输出向量误差**。这也是 `KIVI` 采用“K 按 per-channel、V 按 per-token”分组的物理依据【A: arXiv:2402.02750】。

### 1.3 误差在网络中的传播

```
层内：Δlogits ≈ (ΔQ·K + Q·ΔK)/√d        →  softmax 前后放大/压缩
层间：每层独立引入一次误差，误差沿层数累积
跨 token：同一 token 的 K/V 误差在后续所有 token 的 attention 中持续生效
```

实践含义（对应第 4 章机制）：

- **首层与末层最敏感**：首层误差会被后续所有层继承；末层误差直接进入输出。`llama-tq` 的 `--tq-protect-layers N`（首尾 N 层用 q8_0）在 gpt-oss 上把 KLD 从 0.235（4/24 层保护）降到 0.087（8/24 层保护），且“前 8 层比后 8 层更关键”【B: `LL4nc33/llama-tq@75395340608e`】。
- **异常值通道会撑大同块 scale**：K 中少数通道占据绝大部分能量（`llama-tq` 报告 Qwen3-0.6B 上单通道占 `‖k‖²` 的 27–87%，且 99% 的 token 是同一通道）【B】。
- **误差不会自己消失**：attention 是加权平均，大量 token 上的系统性收缩会被保留 —— 这就是 `llama-tq` 用“无偏 scale”而非最小二乘 scale 的原因（最小二乘会整体缩小，attention 平均把这个缩小保留下来）【B】。

### 1.4 KV 分布的四个“难缠”特性

1. **非零中心、非对称**：直接套对称均匀网格（如 2bit 的 4 档对称网格）浪费一半动态范围。上游 PR #33243 的实测：对称 2bit 用于 KV 表现很差，改为仿射 min/max 缩放（`Q2_0M`，2.5 bpv）后 PPL 从基线 10.84 升到 11.12（+2.6%），K=Q4_0 + V=Q2_0M 时仅 +1.3%【B: `ggml-org/llama.cpp` PR #33243 / #33261】。
2. **重尾与离群通道**：标量分块的 step size 被离群值决定。
3. **通道间相关性**：注意力用内积，误差不是独立叠加。
4. **逐层、逐头差异巨大**：同一模型不同层、不同 head 的敏感度可差一个数量级。

应对这四点的通用手段分别对应：**仿射/非对称缩放**、**旋转去相关**、**向量量化 + 离群值分离**、**分层/分层分头混合精度**。这四条是第 4 章的主线。

### 1.5 量化格式的四个设计自由度

| 自由度 | 取值空间 | 主要影响 |
|---|---|---|
| **码率分配** | 标量均匀 / 标量非均匀 / 向量量化 / 熵编码 | 率失真曲线形状 |
| **分组粒度** | per-tensor / per-channel / per-token / per-group / per-head / per-layer | 离群值容忍度 vs scale 开销 |
| **变换域** | 原始域 / RoPE 前 / RoPE 后 / 旋转域（Hadamard、Polar） | 分布高斯化程度 vs 实现成本 |
| **误差目标** | MSE / logits 失真 / 端到端任务损失 | 优化对象与评测口径 |

> `KVQuant`【A: arXiv:2401.18079】指出 **RoPE 前量化 K** 可利用 RoPE 的通道级冗余；`PolarQuant`【A: arXiv:2502.02617】用极坐标变换做旋转；`TurboQuant`【A: arXiv:2504.19874】用随机旋转 + Lloyd-Max 码本做在线向量量化；`QJL`【A: arXiv:2406.03482】用 1bit 残差符号做零开销纠偏。这四篇构成“旋转类”方法的技术底座。

---

## 2. 上游基线：llama.cpp 当前已具备的能力与硬约束

> 本章所有行号对应 `ggml-org/llama.cpp@a105b192467c`（抓取于 2026-12-05）。上游演进极快，行号会漂移，引用时请以符号名为准。

### 2.1 已具备的能力

| 能力 | 位置 | 说明 |
|---|---|---|
| `-ctk/--cache-type-k`、`-ctv/--cache-type-v` | `common/arg.cpp:2433-2457` | 允许值由 `get_all_kv_cache_types()`（`common/arg.cpp:311`）统一枚举，K/V 可分别指定 |
| draft 模型独立 cache 类型 | `common/arg.cpp:4173-4197` | `--spec-draft-type-k/-v`，投机解码草稿模型可单独降精度 |
| `-fa/--flash-attn on\|off\|auto` | `common/arg.cpp:1746` | 量化 V 的前置条件 |
| 量化状态标记 | `src/llama-context.cpp:348` | `cparams.kv_quantized = ggml_is_quantized(type_k) \|\| ggml_is_quantized(type_v)` |
| fp8 缓存 | `src/llama-context.cpp:4543-4546` | `F8_E4M3` 走独立缩放路径 |
| 注意力旋转基础设施 | `src/llama-graph.cpp:3477-3478,3524-3531,3573-3575,3806-3815,3864-3866` | K 路径对 Q/K 同时做 Hadamard 旋转，V 路径对 V 与 attention 输出做正/逆旋转 |
| 旋转显存开销估算 | `src/llama-context.cpp:2949-2954` | 量化 KV 时每层额外计 16 B（3 个旋转节点 + 旋转矩阵） |

### 2.2 硬约束（踩到就是启动失败或静默错误）

1. **量化 V 必须开 FA**：`src/llama-context.cpp:602-606` 直接抛错 “quantized V cache was requested, but this requires Flash Attention”；`:4582-4591` 在 `auto` 模式下自动开启，显式 `off` 则报错退出。
2. **块大小整除约束**：`src/llama-context.cpp:4593-4611` 要求 `n_embd_head_k % ggml_blck_size(type_k) == 0`（V 同理）。`q4_0/q4_1/q5_0/q5_1/q8_0` 的块大小为 32 → **head size 必须是 32 的倍数**。
3. **FA 内核的 head size 集合**：上游 PR #33534（2026-12-03 合并）删除了量化 FA 中 dk/dv = 40/48/72/80/112 的实例化，并加 `static_assert` 拒绝量化 K/V 的 head size 非 32 倍数；理由是这些实例化从不可能被请求，且 40/72 组合在量化分支下会静默漏算最后 8 个 head 维度【B: 上游 PR #33534】。
4. **MLA 模型 K/V 必须同型**：`src/llama-context.cpp:4538-4541`（DeepSeek 系）。
5. **量化 V 的 FA 反量化路径**是“先反量化成 FP16 再算点积”（PR #33534 描述：非 vec 内核在 kernel 内按整块相对 head 首元素寻址反量化）→ **中间量与 shared memory 是真实瓶颈**，这正是 fork 改造的主要着力点（第 4 章 M5）。

### 2.3 上游的在途方向（可作为“官方口味”的参照）

| 方案 | 状态 | 核心内容 | 数据（自报） |
|---|---|---|---|
| `Q2_0M` / RFC 名 `Q2_1` | PR #33243（draft，CPU+Vulkan）/ Issue #33261 | 仿射 min/max 缩放，块 64，20 B/块 = **2.5 bpv** | Qwen3.5-27B 上：全 Q2_0M PPL 11.12（base 10.84，+2.6%），KLD 0.0708，same-top-p 88.4%；K=Q4_0+V=Q2_0M → PPL 10.98（+1.3%）、KLD 0.0322；Vulkan `llama-bench` pp512 1121 vs q4_0 的 1119 t/s，tg128 50.54 vs 50.51；68.5k 上下文 `llama-server` 跑通，投机接受率 0.843 vs 0.846 |
| 注意力旋转 | 已合入但默认关闭 | 上游自带 Hadamard 旋转路径；`LLAMA_ATTN_ROT_K_OVERRIDE` / `_V_OVERRIDE` 开启，`LLAMA_ATTN_ROT_K_NROT`（默认 64）设置旋转块大小，`LLAMA_ATTN_ROT_DISABLE` 硬关闭；要求量化类型且 head dim 为 64 的倍数【B: `TheTom/llama-cpp-turboquant@f7c3638e83ff` 文档转述，PR #21038 未独立核验】 | — |

> 上游的价值是“稳”：格式通用、后端齐全、CI 覆盖广；代价是**没有 KV 专用格式、没有 KV 专用解码内核、没有面向 KV 的选型工具**。这就是 fork 生态存在的原因（第 4 章）。

### 2.4 上游已有的“半成品工具链”（可直接复用，勿重复造轮）

| 工具 | 用途 | 在 KV 量化中的角色 |
|---|---|---|
| `llama-perplexity --kl-divergence` | 以指定基线文件为参照，输出逐 chunk KL 散度 | **核心误差指标**；必须显式关闭 deferred staging（`llama-tq` 的做法：`--no-tq-deferred-k --no-tq-deferred-v`） |
| `llama-bench -ctk/--ctv` | 扫描 cache 类型组合的 pp/tg 吞吐 | 吞吐对比；注意 `-b/-ub` 与上下文长度一致性 |
| `llama-server` + 长上下文检索脚本 | 端到端行为（复制任务、needle） | 长上下文能力验证（K 量化崩坏的最灵敏探针） |
| `test-backend-ops` | FA op 级正确性与 `perf` 微基准 | 新内核正确性门限；`0/0 tests passed` 属于未覆盖而非通过 |
| `ggml_backend_sched` / CUDA graph | 图捕获与内存池 | 量化 cache 与 graph 捕获的兼容性风险点（上游 issue #27330 记录了 q8_0 KV + CUDA graph 在 sm_120 上的挂死，规避开关 `GGML_CUDA_DISABLE_GRAPHS=1`）【B: 上游 issue #27330】 |

---

## 3. 生态版图：市面主流 fork 方案全景

> 调研方法：GitHub 仓库/代码搜索（关键词 `llama.cpp kv cache quantization` 等，共 54 个候选，去重后逐一核验）+ 论文检索（arXiv 全库 "KV cache quantization" 共 110 条）+ 上游 issue/PR 检索。下表为**核验过的 19 个仓库**，均以 `owner/repo@short-sha` 固定版本。

### 3.0 分类总览

| 类别 | 代表 | 核心思想 | 典型 bpv | 证据 |
|---|---|---|---|---|
| **A. 旋转型向量量化** | `TheTom/llama-cpp-turboquant`、`unixsysdev/llama-turboquant`、`tsuyu122/TurboQuant-Vulkan` | 旋转 + Lloyd-Max 码本 | 2.5–6.125 | B |
| **B. 码本 + trellis（Viterbi）+ 离群值** | `LL4nc33/llama-tq` | RHT/FWHT + 码本 + 12/16bit trellis + 离群值通道 | 2.0–5.5 | B |
| **C. 半量化融合内核** | `tsuyu122/TurboQuant-Vulkan`（A 的变体）、`sophatvathana/turboquant.cpp` | 不生成 FP16 中间量，直接对 packed 位算 QK/PV | 2.5–3.5 | B/C |
| **D. 产品量化（PQ）** | `PrismML-Eng/llama.cpp` | PQ2_0M（group-128） | ~2 | B |
| **E. 混合精度 / 剪枝 / 分层存储** | `Aristo94/GSQHalo.cpp`、`atomicmilkshake/llama-cpp-turboquant`（TriAttention）、`zellige-ai/basinkv` | 混合精度、剪枝、SSD 分层、稀疏服务 | 混合 | B |
| **F. 评测/实验工具（非 fork）** | `memory-cliff`、`kv-cache-quality-benchmark`、`kvcache-bench` 等 | 量化质量与“检索悬崖”测量 | — | C |

### 3.1 `TheTom/llama-cpp-turboquant`（MIT，`f7c3638e83ff`）— TurboQuant 原始 fork

**定位**：TurboQuant 方法在 llama.cpp 上的最早完整实现，被 `atomicmilkshake` 等多个下游 fork 引用为上游来源。

**KV 类型（仅运行时，不进 GGUF）**：

| 类型 | 枚举 | 块 | 字节/块 | bpv | 相对 f16 |
|---|---|---|---|---|---|
| `turbo2` | `GGML_TYPE_TURBO2_0` (43) | 128 值 | 34 B | 2.125 | 7.5× |
| `turbo3` | `GGML_TYPE_TURBO3_0` (44) | 128 值 | 50 B | 3.125 | 5.1× |
| `turbo4` | `GGML_TYPE_TURBO4_0` (47) | 128 值 | 66 B | 4.125 | 3.9× |
| `turbo5` | `GGML_TYPE_TURBO5_0` (51) | 128 值 | 82 B | 5.125 | 3.1× |
| `turbo6` | `GGML_TYPE_TURBO6_0` (52) | 128 值 | 98 B | 6.125 | 2.6× |

**算法**：固定 128×128 正交 Walsh-Hadamard 旋转 → 高斯化 → Lloyd-Max 码本量化 → 反量化后逆旋转。`turbo5` 使用反对称码本（存幅值索引 + 1bit 符号，CUDA 内退化为单字节 permute 查表）；`turbo6` 为 4bit 低位 + 2bit 高位组合。head dim 非 128 倍数时补零到 128 的倍数；MLA 模型跳过 V 旋转。

**工程亮点（本 fork 最值得学习的部分）**：

- **层自适应精度**：`TURBO_LAYER_ADAPTIVE`（未设置时 turbo2 + ≥8 层模型自动启用 “Boundary V” 模式：首尾各 2 层 V 用 q8_0，其余用 turbo2）。
- **大 GQA 自动非对称**：`TURBO_AUTO_ASYMMETRIC=1` 时，GQA ratio ≥6 的模型把对称 turbo K 自动改写为 q8_0 K。
- **稀疏 V 反量化跳过**：`TURBO_SPARSE_V=1`（Metal，turbo3 V）。
- **后端矩阵明确**：`turbo2/3/4` 支持 CPU/CUDA/HIP/Metal/Vulkan/SYCL；`turbo5/6` 仅 CPU/CUDA/HIP；`GET_ROWS` 未实现（影响 cache 导出/复用路径）。
- **支持矩阵写进文档**：`docs/KV-cache-quantization.md` 明确列出 CUDA FA 支持的 K/V 组合，并说明 `-DGGML_CUDA_FA_ALL_QUANTS=ON` 可扩展更多组合。
- **fork 研发纪律**：`AGENTS.md` 固化测试门限、覆盖率要求、已知陷阱与上游同步流程。

**已知问题与代价**：

- Metal FA 只接受三种混合组合（turbo+turbo、q8_0+turbo、turbo+q8_0），其他组合在 `ggml_metal_op_flash_attn_ext` 内 assert 崩溃。
- 自报质量数据：**Qwen2.5-0.5B（GQA 7:1）上 turbo6 K 约 22 PPL、turbo5 K 约 32，而 f16 为 8.0**；turbo6 V 与 f16 差异在噪声内。→ **结论：极低比特 K 在小模型上不可用，V 可以。**
- 旋转矩阵与 kernel 需逐后端实现，维护成本高（其 README 明确声明该 fork 不是上游的超集）。

### 3.2 `LL4nc33/llama-tq`（MIT，`75395340608e`）— 生态中最完整的 KV 量化方案

**定位**：本手册的**主要参考实现**。它同时覆盖码本、trellis、离群值、旋转、混合精度、专用内核与完整评测体系。

#### 3.2.1 类型族与格式

| 族 | 类型 | 枚举 | 索引 bit | bpv | 块大小 | 备注 |
|---|---|---|---|---|---|---|
| K 码本 | `ktq1_1` | 45 | 1 | 2.5 | 32 值 / 10 B | 极端压缩，质量不可用 |
| K 码本 | `ktq2_1` | 42 | 2 | 3.5 | 32 值 / 14 B | |
| K 码本 | `ktq3_1` | 43 | 3 | 4.5 | 32 值 / 18 B | |
| K 码本 | `ktq4_1` | 44 | 4 | 5.5 | 32 值 / 22 B | 优于 `q4_0`（Qwen3-4B） |
| K trellis | `ktq2_3s` | 62 | 2 | 3.0 | 128 值 / 48 B | 含 4 个 fp16 离群值 |
| K trellis | `ktq3_3s` | 63 | 3 | 4.0 | 128 值 / 64 B | |
| K trellis | `ktq4_3s` | 64 | 4 | 5.0 | 128 值 / 80 B | |
| V 码本 | `vtq1_1` | 46 | 1 | 1.5 | 32 值 / 6 B | 质量断崖 |
| V 码本 | `vtq2_1` | 47 | 2 | 2.5 | 32 值 / 10 B | |
| V 码本 | `vtq3_1` | 48 | 3 | 4.0 | 32 值 / 16 B | 12 B 索引 + 2 B padding |
| V 码本 | `vtq4_1` | 49 | 4 | 4.5 | 32 值 / 18 B | 接近 `q8_0` |
| V trellis | `vtq{2,3,4}_2` | 50–52 | 2/3/4 | 2.25/3.25/4.25 | 128 值 | 16bit 移位寄存器（65536 状态） |
| V trellis | `vtq{2,3,4}_2s` | 59–61 | 2/3/4 | 2.25/3.25/4.25 | 128 值 | 12bit 状态（4096），速度优先 |
| V trellis+离群 | `vtq{2,3,4}_3` | 54–56 | 2/3/4 | 3.0/4.0/5.0 | 128 值 | 每块 4 个 fp16 离群值 |
| V trellis+2 离群 | `vtq3_v8` | 58 | 3 | 3.625 | 128 值 | |

#### 3.2.2 KTQ（K 侧）算法链

```
float[32] → 归一化 → 逐块符号翻转 → FWHT(32, 1/√32) → 码本尺度搜索 → 无偏尺度 → 打包
                     ↑ Philox 2×32 6 轮 PRNG 生成（2026-10-04 起全块共享同一符号模式）
```

- **码本**：Lloyd-Max 最优，针对理论后 RHT 边际 `Beta((d-1)/2,(d-1)/2)=Beta(15.5,15.5)`（d=32）拟合。
- **尺度搜索**：在 32 个候选尺度（0.36×–1.60×）上分别做最近质心分配，选“与原块夹角最小”的那个（2026-10-11 起）。
- **无偏尺度**：存 `‖x‖ / ⟨x̂,c⟩`，保持重建沿输入方向的分量精确；最小二乘尺度会整体缩小并被 attention 平均保留。
- **Hadamard 域点积**：不逐块做逆 FWHT，而是对 Q 每 tile 做一次 FWHT 后与码本值点积：`⟨sign·FWHT⁻¹(cb), Q⟩ = ⟨cb, FWHT(sign·Q)⟩`。因为符号模式共享，旋转后的 Q 每个 query 只算一次。**这是把 O(块数 × log d) 的旋转成本摊薄的范例。**

#### 3.2.3 VTQ（V 侧）与 trellis

- v1 码本：图级预旋转（`self_v_rot`）+ FA 内 `codebook[idx]*scale`（约 8 个寄存器，`__forceinline__`），attention 累加后由图级 `Rᵀ` 逆旋转还原。
- v2 trellis：**组级 Viterbi** + 逆高斯 CDF 码表；块布局 `[d:fp16][start_state:u16][packed indices]`。CUDA 编码器在 shared memory 上做“蝴蝶”DP：`2^K` 个前驱共享最优前驱，DP 每步只保留 `2^(L-K)` 个值。L≤14 全部 DP 行放 shared memory；L=16 时行占 16–64 KiB，改用寄存器 + 32 KiB shared 交换缓冲 + L2 回读。
- v3：在 v2 上叠加每块 4 个 fp16 离群值。

#### 3.2.4 内核工程（最值得抄的部分）

| 内核 | 文件（该 fork 内） | 作用 |
|---|---|---|
| WMMA tensor-core decode | `ggml/src/ggml-cuda/fattn-tq-wmma.cu` | D=128/256/512，64/32/16 行 tile，16×16×16 WMMA，支持 GQA ratio 2–16、attention sink、2–16 query 的投机校验批 |
| GQA decode | `ggml/src/ggml-cuda/fattn-vec-gqa.{cu,cuh}` | 一个 block 处理一个 GQA 组，每 warp 一行 K/V；2bit 码本放寄存器，3/4bit 放 shared memory |
| MMA split-dequant | `ggml/src/ggml-cuda/fattn-mma-ktq.{cu,cuh}` | prompt 批：bulk K/V → f16 后走标准 MMA-F16 tensor core |
| Warp SET_ROWS | `ggml/src/ggml-cuda/set-rows.cu` | 写缓存时一个 warp 量化一个 32 值块，每 lane 评估一个候选尺度 |
| trellis 编码器 | `ggml/src/ggml-cuda/trellis-encode.cuh` / `trellis.cu` | shared memory Viterbi + 回溯池（每 SM 2 MiB@L=16 / 128 KiB@L=12） |
| CPU 侧 | `ggml/src/ggml-quants.c`、`ggml/src/ggml-cpu/ops.cpp` | 参考实现、AVX2 逆旋转 `kktq_rht_inverse_sb` |

**工程纪律要点**：

- **CPU 与 CUDA 编码器逐比特一致**（同 butterflies、同 FMA 顺序、CUDA 侧用 IEEE 与 CPU 同序计算范数与尺度）→ 消除“换后端结果不同”的争议。
- **deferred staging**：prefill 用 f16 暂存 K（与 trellis V），在 prefill→decode 边界一次性转换（`--tq-deferred-k/--no-tq-deferred-k`、`--tq-deferred-v/--no-tq-deferred-v`）；`llama-perplexity` 默认关闭暂存（即评测时真量化）。
- **边界层保护** `--tq-protect-layers N`：首尾 N 个注意力层用 q8_0。
- **sink 保护** `--tq-protect-sinks N`：第一个注意力层的 V 保持 f16。
- **head size 回落**：trellis 要求 head size 为 128 的倍数，否则该层回落到同位宽的码本类型（如 gpt-oss head=64）。

#### 3.2.5 实测证据（自报，可复现口径清晰）

KLD（对 f16 KV，wikitext-2，40×512 chunk，prefill 真量化，2×RTX 2060）：

| K/V | 平均 bpv | Qwen3-4B Q4_K_M | gpt-oss-20b MXFP4 | Gemma-4-12B Q4_K_M |
|---|---|---|---|---|
| f16/f16（FA off，噪声底） | 16 | 0.00065 | 0.015 | 0.15 |
| `q8_0`/`q8_0` | 8.5 | 0.00083 | 0.021 | 0.11 |
| `q4_0`/`q4_0` | 4.5 | 0.030 | 0.37 | 0.52 |
| `ktq4_1`/`vtq4_1` | 5.0 | **0.022** | 0.36 | 0.51 |
| `ktq3_1`/`vtq3_1` | 4.25 | 0.079 | 1.25 | 0.99 |
| `ktq2_1`/`vtq2_1` | 3.0 | 0.40 | 3.64 | 2.10 |
| `ktq4`/`vtq4`（trellis） | 4.6 | **0.0066** | — | — |
| `ktq3`/`vtq3`（trellis） | 3.6 | 0.020 | — | — |
| `ktq2`/`vtq2`（trellis） | 2.6 | 0.086 | — | — |
| `ktq1`/`vtq1` | 2.0 | 4.36 | — | — |

**长上下文复制检索**（约 29k token 合成变更日志，逐字复制指定章节；36 prompts，RTX 2060）：

| K/V | Qwen3-4B | Qwen3.6-35B-A3B |
|---|---|---|
| f16/f16 | 32/36 | 12/12 |
| `q8_0`/`q8_0` | 31/36 | 12/12 |
| `ktq4_1`/`vtq4_1` | 32/36 | 12/12 |
| `ktq3_1`/`vtq3_1` | 28/36 | — |
| `ktq2_1`/`vtq2_1` | **0/36（完全失效）** | 12/12 |
| `ktq2_1`/f16 | 0/12 | — |
| `ktq2`/`vtq2`（trellis） | 26–29/36 | — |
| `ktq2`/`q8_0` | 29–30/36 | — |
| `ktq4`/`vtq4` | 32/36 | — |
| `q8_0`/`vtq3` | 33–34/36 | — |

**速度代价**：

- trellis 类型 decode：空上下文慢 12–14%，8K 慢 21–22%，32K 慢 31–34%。
- 16bit trellis 编码器（旧全局内存实现）在 RTX 2060 上每层 13.7 ms → decode 仅 1–3 t/s；换 shared-memory 编码器后 `vtq3_2s` 达 78 t/s（vs `vtq3_2` 26.3、`vtq3_1` 88.5）。
- CPU Viterbi：12 状态 bit 约 0.6 ms/块，16 bit 约 9 ms/块（单线程，Ryzen 7 4800H）。
- 微基准（16k 上下文）：D=128/GQA4 时 f16 229 µs、`q8_0` 216 µs、`ktq4_1` 212 µs；D=512/GQA16 时 f16 315 µs、`q8_0` 410 µs、`ktq4_1` 372 µs（早期实现曾达 6636 µs）。

#### 3.2.6 码本校准文档（`docs/calibrating-ktq.md`）的方法学价值

- 提供 `scripts/calibrate_ktq_codebook.py`：`--mode synthetic`（按 Beta 拟合）或 `--mode samples`（真实后 RHT 样本上直接跑 Lloyd-Max）。
- 输出对比表（`MSE_old`/`MSE_new`/reduction），示例 2bit 0.01%、3bit 0.05%、4bit 2.43%。
- **诚实标注的局限**：仅全局单一码本、未做 per-layer-class 码本、参数拟合强制对称、无样本提取工具、**标定后的收益尚未在困惑度上验证**、且替换头文件尚未接入构建。
- → 方法论启示：**码本重拟合的收益通常很小（≤2.4% MSE），远小于“尺度搜索 + 离群值保护 + 分组粒度”的收益；不要把时间花在码本微调上，应先确保 scale 策略与分组正确。**

### 3.3 `unixsysdev/llama-turboquant`（MIT，`51e5c9afbbcc`，主分支）— TQ3_0

- **格式**：块 32 值 = `qs[8]`（2bit 码本索引）+ `qr[4]`（1bit QJL 残差符号）+ `gamma`（fp16）= **14 B = 3.5 bpv**。
- **算法**：WHT32 + 固定 ±1 符号图案 + 高斯最优 4 质心码本 `{-1.51,-0.453,+0.453,+1.51}` + QJL 残差符号纠偏。
- **自报数据**：Qwen3.5-0.8B wikitext-2 PPL 15.49 → 16.20（+4.6%）；Q4_K_M 20.05 → 21.21（+5.8%）。ROCm gfx1151 上 pp512 7358 vs f16 7656（−3.9%），tg128 177.9 vs 181.8（−2.1%）。
- **关键代价（必须注意）**：**该实现对 TQ3_0 自动关闭 Flash Attention**，回退到“反量化到 F32 + cuBLAS MUL_MAT”。也就是说它的“更低 bit、更好质量”是在**更换了注意力计算路径**的前提下得到的，与同路径对比不等价。→ 方法论启示：**任何质量/速度对比都必须写明 FA 开关与注意力路径。**
- 分支说明：仓库默认分支是 `llama-dualdeadline`（MoE 专家预取研究），TurboQuant 在 `main`。

### 3.4 `tsuyu122/TurboQuant-Vulkan`（AGPL-3.0 声明，`fe50364412bc`，已弃用）— 半量化 Flash Attention

**这是全生态中最值得学习“内核思维”的样本**。

- **核心主张**：标准路径是 `dequantize → FP16 向量 → shared memory (kvsh[]) → QK 点积 + PV 累加`；TurboQuant 路径直接 `packed bits → fused QK dot / PV accum`，**不构造 FP16 中间量，完全跳过 shared memory staging**（每 workgroup 省约 16 KB → 提高 occupancy）。
- **格式**：`TQ3_0`（8 质心 Lloyd-Max 码本，32 值/14 B = 3.5 bpv）、`TQ2_0`（代数质心 `{-1,-⅓,+⅓,+1}×scale`，32 值/10 B = 2.5 bpv）、`TQ3_2`（2bit + 启发式逐 quad 调整：QK 路径 `1+0.02×n_extreme`，PV 路径 `0.03125×n_outer` 平滑内侧两值）。
- **实现位置**：`vulkan-shaders/flash_attn_base.glsl`（`semi_quant_qk_dot` / `semi_quant_pv_accum`）、`flash_attn.comp`（`USE_SEMI_QUANT` 编译期开关）、`ggml/src/ggml-vulkan/ggml-vulkan.cpp`（`shmem_staging=0`、强制 `FA_SCALAR` 路径）、`ggml/src/ggml-quants.c/h`。
- **A/B 实验设计（教科书级）**：编译开关 `-DSEMI_QUANT_DISABLE=ON` 提供 `dequantize4() → dot()` 回退，**用同一份数据格式隔离“数据格式 vs 计算路径”的性能差异**。
- **质量数据**：Claude 判分 7 题（气象技术报告长上下文）：F16 100%、TQ3_0 93.3%、TQ2_0 50.3%；16K 上下文 VRAM 620/136/97 MiB；每 token-head 字节 192 B（混合 TQ3_0/TQ3_2）vs f16 1024 B（5.3×），全 2bit 160 B（6.4×）。
- **诚实的失败记录**：尝试把 TQ2_0 代数码本换成 Lloyd-Max 正态码本 → 质量无提升（Jaccard 0.2529 vs 0.2510，落在噪声带内），吞吐反而低 14%，且根因在 **SPIR-V 变体缓存**而非 GLSL 代码；结论：要真正省内存必须改块几何（32→64 元素共享 scale，可再省约 11%），但需要新 CPU kernel + 新 GGML 类型 + FA 内核处理 K(32)/V(64) 不同 stride。
- **已知限制**：仅标量路径（放弃 CooperativeMatrix）、PV 累加用 FP16、在线量化在 CPU 侧完成（影响 prefill）、仅 Vulkan 后端、项目已弃用。
- **合规提示**：README 声明 AGPL-3.0（商用需开源或购买商业授权），且 **HEAD 无 LICENSE 文件** → 任何代码搬运前必须先解决授权。

### 3.5 `atomicmilkshake/llama-cpp-turboquant`（MIT，`f67e13573ab3`）— TurboQuant + TriAttention

- 分支：`feature/triattention`（默认，含 TriAttention）、`feature/turboquant-kv-cache`（纯 TurboQuant）、`master`（上游基线）。
- **TurboQuant 权重类型**：`turbo4_0`（≈4.0 bpw，旋转聚类，替代 q4_0）、`turbo3_0`（≈3.0 bpw，Hadamard 预旋转）、`turbo2_0`（≈2.0 bpw，WHT 空间质心）；CUDA kernel 覆盖 SM75/80/86/89/120/121。
- **TriAttention**：GPU 加速的 KV 剪枝，算法出处为 arXiv:2604.04921《TriAttention: Efficient Long Reasoning with Trigonometric KV Compression》（已核验标题）。
- 自报性能：Qwen3-8B / RTX 3080 达 75 tok/s。
- 说明其 README 明确致谢 `TheTom/llama-cpp-turboquant` 为原始 TurboQuant fork。

### 3.6 `Aristo94/GSQHalo.cpp`（MIT，`16f0929d1da1`）— 混合精度 + 多 slot + SSD 分层

- **不是新格式，而是“正确使用 Q8_0 + 系统级工程”**：为该 fork 所称的 QSA 稀疏注意力内核（README 未展开该缩写）提供 Q8_0 K/V，注意力 cache 减半 → 4 个 256K 会话 + MTP 装进 96 GB。
- **质量口径值得学习**：Q8_0 K/V 的 KLD 为 f16 噪声底的 **1.06×** → 明确把“已达噪声底”作为停止降精度的依据。
- **多 slot KV 流**：不用 `-kvu`（统一 cache），每 slot 一条 KV 流 → QSA 内核、块选择、索引器 key cache、磁盘层全部按流工作，4 路 256K 会话全部找到 needle（4/4），最后一路 decode 从 12.1 → 37.2 t/s。
- **SSD KV 分层**：会话落盘后恢复 2.5 s（对比重新 prefill 33.7 s），且在无 MTP 时与“从未离开 slot”的会话**逐比特一致**（restore oracle）。
- 血统：`ggml-org/llama.cpp → halo-box/llama.cpp → halo-box/strix-llama.cpp@4b4ec2dbd7a6 → GSQHalo.cpp`；磁盘层源自 `rulith-dev/rulith-inference@d878c07985f0`。

### 3.7 `PrismML-Eng/llama.cpp`（MIT，`ba8becbe83fc`）— 产品量化路线

- 主线为 Bonsai 三元模型，提供 `*-PQ2_0.gguf`（group-128 PQ2，ggml id 142）。
- **与上游的交叉验证**：上游 PR #33243 明确提到“已在 Prism fork 用其 Vulkan/CUDA 的 PQ2 实现验证，并移植为 `Q2_0M`”。这是**论文/私有 fork → 上游**的少见路径，说明上游会吸收经过第三方验证的 KV 专用格式。
- 教训：PQ（把 head 向量切成子空间、每子空间查码本）天然适合“头内通道近似等方差”的假设，而 KV 恰恰是**通道间极不均衡** → 必须先做旋转或离群值分离才有效。

### 3.8 其他（低证据等级，供感知，不建议直接借鉴）

| 仓库 | SHA | 情况 |
|---|---|---|
| `destroyor/llama-vulkan-dflash` | `029f4f638473` | MIT；Vulkan + DFlash（源自 bunn-llama-cpp）分支，主张用 **Trellis-Coded Quantization** 压缩 KV；**HEAD 无 README**，文档缺失 → 证据等级 C |
| `iamwavecut/llama-cpp-triattention` | `9b9fa25ff7f7` | MIT；README 与 `atomicmilkshake` 版本逐字相同 → 疑似镜像/重复实现 |
| `adamjen/llama-cpp-turboquant` | `36c2afe6d27b` | MIT；活动仅 1 天，完成度未验证 |
| `AndreTelles1988/llama.cpp-daqe` | `bd1f995193b4` | 声称“per-layer KV cache 量化（DAQE）”，但仓库规模为 0 且**无 LICENSE 文件** → 占位项目 |
| `Alperen012/TurboQuant` | `6e70633f512d` | 非 fork；称在 llama.cpp 之上做 ultra-low-bit KV 的 CUDA kernel，声称省 75–80% VRAM；**未提供可核验实验细节** → C |
| `sophatvathana/turboquant.cpp` | `e985be22848f` | 非 fork；C++ 实现“对压缩 key 的 fused attention + 多头 cache + llama.cpp 适配层”，算法方向正确、规模小，适合作为内核思路参考 |
| `mickeyperlstein/llama-turbo` | `913ca1076899` | MIT；名为 TurboQuant 但实为“Sprint 式”学习型 KV 量化项目：Sprint 0 基线 7.05 tok/s（Mistral-7B 8K，Ollama/llama.cpp），Sprint 1 进行中。**其价值在于反面教材：没有误差指标、没有对照、无法区分“量化收益”与“实现开销”** |
| `zellige-ai/basinkv` | `d62fec30ebd5` | Apache-2.0，★198；面向 llama.cpp/SGLang/vLLM 的有界显存稀疏 KV 服务（非量化）；价值在“稀疏 + 分层”的系统级组合思路 |

### 3.9 社区评测与实验仓库（未逐一核验 commit，仅供工具选型）

| 仓库 | 用途 |
|---|---|
| `thecoldestm0ment/memory-cliff` | 研究“KV 量化如何移动小显存 GPU 上的长上下文检索悬崖” |
| `ranajahanzaib/kv-cache-quality-benchmark` | llama.cpp KV 压缩质量的本地基准与仪表盘 |
| `back2matching/kvcache-bench` | “一条命令跑遍 KV 压缩方法”的对比工具（支持 Ollama + llama.cpp） |
| `vikawork/kv-cache-measured` | 单 CPU 上每 token 字节数、cache 何时超过权重、q8_0/q4_0 实测 |
| `manishklach/kv-cache-foundry` | CPU/GPU KV 缓存与传输实验记录 |
| `keshavmp/CMSC473-Exploring-Quantization-Stability-using-Llama.cpp` | 量化稳定性、重要性矩阵能否预测 KV 精度需求 |
| `sauravsingla/MemVanta` / `trickymind1324/axon-infer` | **不是 fork**，是从零实现的运行时，其 KV 量化工作只可作为设计参考，不可作为 llama.cpp 集成方案 |

---

## 4. 为什么 fork 往往优于原版：机理、代价与失效条件

> 本章是全手册的核心。每条机制都按 **机理 → 上游为何没有 → 代价 → 失效条件** 四段展开，避免“吹捧式”结论。

### M1 旋转去相关 + 最优码本：把重尾压成近高斯再量化

**机理**：标量均匀量化（如 `q4_0`）假设块内元素近似均匀分布且以 0 为中心。KV 实际是重尾、非零中心、通道相关。随机正交旋转（WHT/FWHT/Polar）使任意分布的边际在理论上趋近高斯（中心极限定理），此时固定的 Lloyd-Max 码本可获得近最优 MSE，且**无需任何数据依赖标定**。

- 上游只有均匀网格标量量化（`q4_0/q5_0/q8_0`），没有旋转。
- `llama-tq` 用 Philox 随机符号 + 32 点 FWHT，把码本解析地拟合到 `Beta(15.5,15.5)`【B】；`TurboQuant-Vulkan` 用 8 质心 Lloyd-Max 码本【B】；`TheTom` 用 128×128 WHT + 码本 + 修正 L2 范数【B】。
- 学术侧：`TurboQuant`（arXiv:2504.19874）、`PolarQuant`（arXiv:2502.02617）、`QJL`（arXiv:2406.03482）、`GHA`（arXiv:2612.01389，AACL 2026 oral，报告其在 KV 量化上收益最强）。

**代价**：需要额外的正交变换与逆变换算子、每个后端各写一遍、旋转矩阵显存（上游估算每层约 16 B）、head dim 不整除时需要补零或回落。

**失效条件**：
- 旋转不改变**异常通道的集中度**本身 → 必须配合离群值保护（M3）才在 2–3bit 生效。
- 补零会稀释能量并改变范数分布：头维度 64/40 的模型要特别小心。
- 旋转后的 Q 需要同步旋转（否则内积错），这是实现中最易出错的一步。

### M2 向量量化优于标量量化：注意力吃的是内积

**机理**：注意力计算 `⟨Q,K⟩`，误差在通道间累积。标量量化逐通道独立取整，产生的误差是**各向同性**的；向量量化（VQ/PQ/trellis）在整块上最小化 MSE，得到的误差方向更“正交于主要信号方向”，在后续层与多 token 平均中更易被吸收。

**代价**：需要码本查表（要放寄存器或 shared memory，天然与硬件向量宽度对齐）；trellis 需要 Viterbi 编码，复杂度与状态位数指数相关（16bit → 65536 状态）。

**失效条件**：
- trellis 的 16bit 状态编码器在 RTX 2060 上每层 13.7 ms，decode 掉到 1–3 t/s【B】；必须降到 12bit 或改为“延迟编码 + deferred staging”。
- 码本查表若落到 L2/DRAM 而非寄存器/shared memory，速度收益会被完全吃掉。

### M3 异常值通道显式保护：K 的能量高度集中

**机理**：`llama-tq` 实测 Qwen3-0.6B 上，**单一通道占 `‖k‖²` 的 27–87%，且 99% 的 token 是同一个通道**【B】。这意味着：
- 标量分块的 step size 被该通道撑大，其他通道的有效位数被浪费；
- 旋转之后，该块接近“±c 的近二值模式”，用码本很难拟合，用 trellis（固定高斯重建值）更不划算 → 必须**先抽离离群值**再旋转编码。

**做法**：每块保留 4 个（或 2 个）最大绝对值的 fp16 离群值，其余部分旋转 + trellis（`ktq{2,3,4}_3s` / `vtq{2,3,4}_3` / `vtq3_v8`）。

**代价**：离群值是 fp16，每块 8 B；bpv 计算必须计入（`ktq3_3s` 标称 4.0 bpv 就是这么来的）。

**失效条件**：
- 没有离群值的 trellis-K 在真实模型上**输给**码本-K（`llama-tq` 报告 KLD 4.54/0.256/0.036 vs 码本 `ktq2_1` 0.326 / `ktq3_1` 0.073 / `ktq4_1` 0.024）【B】——**在合成高斯数据上 trellis 更优，在真实 KV 上反而更差**。这是“合成数据评测误导研发”的经典案例。
- 离群值选在旋转前还是旋转后不同：先选离群值再旋转（`ktq*_3s` 的做法）才有效。

### M4 非对称与分层精度：K、V、层、头、sink 的敏感度差异

**机理**：
- K 误差 → logits 变化 → 检索/排序变化；V 误差 → 输出数值变化。
- 实测：`gpt-oss-20b` 对 **K** 敏感（`q4_0/q4_0` KLD 0.37，而仅 V 用 4bit 码本只掉 0.04）；`Gemma-4-12B` 对 **V** 敏感（`vtq2_1` 达 1.53）【B】。
- 首层/末层最敏感（误差继承与直接进输出）。

**做法（可直接抄的策略矩阵）**：

| 策略 | 出处 | 效果 |
|---|---|---|
| K/V 不同类型 | 所有 fork | 通用 |
| 大 GQA 自动把 K 升到 q8_0 | `TheTom`（`TURBO_AUTO_ASYMMETRIC`） | GQA ratio ≥6 时 |
| 边界层保护（首尾 N 层 q8_0） | `llama-tq`（`--tq-protect-layers`） | gpt-oss：KLD 0.235（4/24）→ 0.180（8/24）→ 0.087（16/24） |
| attention sink 保护（首层 V 保持 f16） | `llama-tq`（`--tq-protect-sinks`）、`KV4-RL`（arXiv:2610.14448：INT4 KV + sink/近期位置 INT8 保护，rollout 1.80×） | 抑制长上下文分布漂移 |
| 层自适应（Boundary V） | `TheTom`（`TURBO_LAYER_ADAPTIVE` mode 7） | turbo2 时首尾 2 层 V 用 q8_0 |
| 预算感知的粒度分配 | `MultiAlloc`（arXiv:2610.18642）、`PN-Mix`（arXiv:2610.19605，RoPE 通道对 pair-norm 显著性，2.26 bpv 达到 2.32–2.39 bpv 基线的水平）、`CoMixKV`（arXiv:2611.10096，在线敏感度估计） | 固定显存预算下的最优分配 |

**代价**：策略越多，配置矩阵越大，必须提供“自动档位”（如按 GQA ratio、层数自动选型），否则用户无法使用。

### M5 把量化下沉进 Flash Attention：消除反量化中间量

**机理**：上游路径是 `dequant → FP16 向量 → shared memory → 点积`。在长上下文 decode 中：
- 反量化产生大量中间写回，增加寄存器与 shared memory 压力；
- shared memory staging 占用每 workgroup 约 16 KB，直接压低 occupancy；
- 结果是 **4bit 缓存可能比 8bit 更慢**。

**两种下沉方式**：
1. **直接对 packed 位做点积**（`TurboQuant-Vulkan`）：`semi_quant_qk_dot` / `semi_quant_pv_accum` 直接读 global memory 的 packed 数据，编译期排除 `kvsh[]` staging，host 端 `shmem_staging=0`）。
2. **把变换摊到 Q 侧**（`llama-tq`）：Hadamard 域点积，FWHT 从“每 K 块一次”变为“每 Q tile 一次”。

**代价**：
- 半量化内核通常只能走标量路径（放弃 CooperativeMatrix/tensor core）→ **质量提升与吞吐提升不可兼得**，必须二选一并明确声明。
- 每个后端（CUDA/HIP/Metal/Vulkan/SYCL/CPU）都要重写，矩阵爆炸；`TheTom` 的做法是明确列出支持矩阵并对不支持组合直接报错，而不是静默回退。

**失效条件**：
- Metal 上混合 K/V 组合会 assert（`TheTom` 只允许三种组合）。
- 头尺寸 512、GQA ratio 8 时寄存器压力剧增（`llama-tq` 记录 sm_75 上 232–255 寄存器、无 spill，但 26.8 KB static shared memory）。

### M6 编码器吞吐与 staging 策略：质量方案常常死于速度

**机理**：低比特格式的编码（量化/熵编码）成本可能远超解码收益。
- `llama-tq` 12bit 状态 trellis：CPU 0.6 ms/块，CUDA shared-memory 版让 `vtq3_2s` 达到 78 t/s；16bit 版 9 ms/块 → 20–27 t/s，旧全局内存实现 → 1–3 t/s。
- `TurboQuant-Vulkan` 的在线量化在 CPU 侧完成 → 影响 prefill（明确列为已知限制）。

**对策**：
- **deferred staging**：prefill 用 f16 暂存，prefill→decode 边界统一转换（`llama-tq`；并让 `llama-perplexity` 默认关闭暂存以免“测了假量化”）。
- **分层编码状态位**（12bit 优先，16bit 只在离线场景）。
- **并行化**：一个 warp 处理一个块、每 lane 评估一个候选尺度（`llama-tq` SET_ROWS）。
- **CPU/CUDA 逐比特一致**：同 butterflies、同 FMA 顺序、禁用 `use_fast_math` 导致的范数差异。

**失效条件**：任何“精度提升”的方案，如果没有编码器吞吐数据，都必须视为未验证。

### M7 工程纪律与“选型即工程”：fork 的隐性竞争力

上游有算法、有 CI，但没有 KV 专用格式与选型文档。fork 的隐性优势在于**把工程决策写清楚**：

| 实践 | 出处 |
|---|---|
| 后端 × 类型 × 组合的显式支持矩阵 + 不支持时报错而非静默回退 | `TheTom` `docs/KV-cache-quantization.md` |
| 环境开关表（默认值 + 语义 + 与代码不一致时以代码为准） | `TheTom` |
| A/B 编译开关隔离“数据格式 vs 计算路径” | `TurboQuant-Vulkan`（`SEMI_QUANT_DISABLE`） |
| 每一处改动都配一个开关与一组测量（可回滚） | `GSQHalo.cpp` 的 `docs/gsqhalo/README.md` |
| 记录“试过并放弃”的方案与原因 | `llama-tq` 的 “Tried and discarded”、`TurboQuant-Vulkan` 的 “Attempted Codebook Optimization” |
| fork 研发规则固化（测试门限、覆盖率、上游同步策略） | `TheTom` 的 `AGENTS.md` |
| 评测口径统一（KLD 表 + 检索表 + 速度表 + 噪声底） | `llama-tq` |

**这一条往往是“同样算法，别人跑得动、跑得稳”的真正原因。**

### 4.8 结论必须条件化：一张“能不能用”速查表

| 场景 | 建议起步 | 依据 |
|---|---|---|
| 显存不是瓶颈 | 保持上游 f16 | 更简单且同样快（`llama-tq` 明确写入 “When *not* to use TurboQuant”） |
| 只需 ~2× 压缩 | `q8_0` K/V | `llama-tq` 实测 `q8_0/q8_0` 已达 f16 噪声底（Qwen3-4B KLD 0.00083 vs 噪声底 0.00065） |
| 需要 ~3× 且质量敏感 | `q4_0` K/V 或 `ktq4`/`vtq4`（trellis） | 0.030 vs 0.0066 KLD @4.6 bpv |
| 需要 4–6× | `ktq{2,3}`/`vtq{2,3}` trellis + 边界层保护 | 3.6 bpv 时 KLD 0.020；检索 30–31/36 |
| 需要 ≥6× | 极低比特 + 离群值 + sink 保护，且**必须**做长上下文检索验收 | `ktq2`/`vtq2` 2.6 bpv 时检索 26–29/36；纯 2bit 码本 K → 0/36 |
| attention-sink 模型（gpt-oss 等） | K 保持 f16 / 至少 q8_0 | `TheTom`：连 `q8_0` K 都会改变输出分布；`llama-tq`：4bit K 全部掉到 KLD 0.36+ |
| head size 非 128 倍数 | 选 32 倍数块类型（码本系）或做补零 | trellis 要求 128 倍数，否则回落；上游要求块大小整除 |
| 投机解码在用 | K 用 q8_0 或更高 | 草稿模型 K 精度影响接受率；`llama-tq` 实测草稿接受率对 V 精度敏感 |
| 只做 CPU 推理 | 优先标量类型；trellis 在 CPU 上编码成本高 | CPU Viterbi 0.6–9 ms/块 |

---

## 5. 通用研发流程 Stage 0–8

> 这套流程与具体格式无关，适用于任何新 KV 量化方案。每个 Stage 都有**输入、动作、产出、门限**。

### Stage 0：需求与预算建模

**动作**
1. 明确目标函数：**容量优先**（跑更大模型/更长上下文/更多并发）还是**质量优先**（在现有上下文内不掉点）。
2. 计算 KV 预算：`bytes/token = 2 × n_attn_layer × n_kv_head × head_dim × bpv/8`（叠加 scale/padding/离群值开销）。
3. 列出硬约束：模型族（GQA ratio、head size、sink、MLA/SWA/混合）、后端（CUDA/CPU/Metal/Vulkan/SYCL）、是否投机解码、是否多 slot、是否需要 cache 落盘/复用。

**产出**：一页《KV 预算与约束表》，含目标 bpv 区间与必须保住的质量基线。

**门限**：若预算只能通过 <3 bpv 达成，必须在立项文档中写明“长上下文检索能力将显著下降”的预期（参考 `ktq2_1` 的 0/36 记录）。

### Stage 1：统计画像（不要跳过）

**动作**：在目标模型上导出并统计
- 每层、每头的 K/V 分布：均值、标准差、峰度、偏度、离群通道占比与能量占比；
- RoPE 前 vs RoPE 后的分布差异；
- 逐 token 的 `‖k‖` 分布（决定 scale 是否需要 per-token）；
- head size、n_kv_head、attention 层数、GQA ratio、是否存在 sink token。

**工具**：优先复用上游 `llama-perplexity`/调试输出与 fork 的 dump 脚本；`llama-tq` 的 `scripts/kld-*.sh`、`scripts/tq_calibrate_outliers.py` 是现成范式【B】。

**产出**：《分布画像报告》，至少包含：能量集中度曲线、RoPE 前后对比、per-token 范数分布。

**门限**：若未做画像就进入格式设计，视为流程违规（历史教训：trellis-K 在合成高斯上更优、真实 KV 上更差）。

### Stage 2：搭建评测体系（先建尺子，再造刀）

**动作**
1. 生成 f16 基线 KLD 文件（`llama-perplexity --kl-divergence-base base.kld`）。
2. 固定对照组：`f16/f16`、`q8_0/q8_0`、`q4_0/q4_0`，以及**最佳公开 fork 的对应档位**。
3. 建立噪声底：同一模型 FA on vs off 的差异即为“数值噪声底”，任何 KLD 低于该值的比较无意义。
4. 固定评测口径：`--chunks`、`-b`（batch 必须与序列数一致，否则一个 batch 里多个 chunk 会互相影响，KLD 会有几个百分点的漂移）。
5. 准备长上下文检索集与任务集（见第 6 章）。

**门限**：噪声底未测量之前，禁止发布任何精度结论。

### Stage 3：格式设计（块结构与码率分配）

**必须逐项确定**：

| 项 | 决策点 | 经验参考 |
|---|---|---|
| 块大小 | 32 / 64 / 128 值 | 32 适合标量码本；128 适合 trellis/离群值（能量更集中，共享 scale 更划算） |
| 索引位宽与排列 | 2/3/4 bit 子字节打包 | 4bit 便于单字节 permute 查表；3bit 需 12B/32 值 |
| scale 存储 | fp16 / fp32 / 共享超块 scale | `TQ3_4S` 用 4 个 32 值子块共享 1 个 fp16 scale + 6bit 子 scale |
| 符号/残差 | 单独符号位 / 对称码本 | `turbo5` 用反对称码本 → 幅值索引 + 1bit 符号，CUDA 内单字节查表 |
| 离群值 | 是否保留、每块几个、存 fp16 还是更低 | `llama-tq` 每块 4 个 fp16 |
| 零点/偏置 | 是否需要 per-block 零点 | KV 非零中心 → 仿射 min/max 更稳（上游 `Q2_0M` 思路） |
| 分组粒度 | per-token / per-channel / per-group | K per-channel、V per-token（`KIVI`）；块内共享 scale 会被离群值拖累（`CATR` arXiv:2612.04275 提出“按注意力校正后误差”重新分组 token） |
| 旋转 | 无 / FWHT / WHT / Polar / 学习式（GHA） | 旋转 + 码本；GHA 用标定数据构造贪心符号-置换预条件器，报告 KV 量化收益最强 |
| 头部预算 | 字节/块、bpv、相对 f16 | 必须包含 scale/符号/离群值/padding 全部开销 |

**产出**：《格式规格表》（可直接当实现依据）+ 比特布局图。

**门限**：bpv 与字节数必须与实现后的实测占用一致（对账表）。

### Stage 4：变换（旋转）选型与成本核算

**决策表**：

| 变换 | 成本 | 适用 |
|---|---|---|
| 无（原始域） | 最低 | K 非零中心明显时（上游 `Q2_0M` 的 min/max 路线） |
| 标量仿射 min/max | 极低（存 d+m） | 2–3bit 的稳健基线 |
| FWHT 32/128 + 随机符号 | 中（每块 O(d log d)，但可摊到 Q） | 码本路线标配 |
| 固定 WHT 128 | 中（需补零到 128） | `TheTom` turbo 系 |
| Polar 变换 | 中 | `PolarQuant` |
| 学习式（GHA 等） | 离线标定成本 | 追求极致；报告称 KV 量化收益最大（arXiv:2612.01389） |

**关键实现点**：旋转必须在 **K 与 Q 两侧同时**（或等价地把旋转搬到 Q 侧一次计算）；V 侧旋转后必须在 attention 输出侧做逆旋转。

**门限**：给出“旋转开销 vs 质量收益”的实测曲线（在 2/3/4bit 上各测一次），若收益 <10% 则不做。

### Stage 5：编码器设计（CPU 参考实现先行）

**动作**
1. 先写 **CPU 参考实现**（标量、可读、逐比特确定）：`quantize_row_X` / `dequantize_row_X`。
2. 写 **往返测试**：`max_abs_err`、MSE、余弦相似度、每块重建比例统计。
3. 若是 trellis：写 Viterbi 编解码 + butterfly DP 的**标量版**，并统计每块的状态数、码表命中率。
4. 定义 **CPU/CUDA 逐比特一致**的规范（同 butterflies、同 FMA 顺序、范数计算不用 `fast_math`）。

**门限**：CPU 参考实现的往返误差必须有解析上界或经验分布；trellis 必须报告状态位数与编码耗时。

### Stage 6：内核与图集成（CUDA 优先）

**动作**（详见第 8 章）：
1. `ggml` 类型注册：枚举、`type_size`、`blck_size`、type traits、`from_float`/`quantize_row`。
2. `SET_ROWS`（写缓存）与 `GET_ROWS`（读回/落盘）路径 —— **`GET_ROWS` 缺失会让 cache 落盘/复用不可用**（`TheTom` 明确未实现）。
3. FA 集成：至少覆盖 (a) 目标类型 K/V 组合、(b) 与 `q8_0`/`f16` 的常用混合组合。
4. 专门 decode 内核：GQA 分组 decode、tensor-core decode（Warp/MMA）、大 head size 变体。
5. 图级旋转/逆旋转节点、`llama_mul_mat_hadamard` 等价路径接入。
6. CUDA graph 捕获兼容性验证（上游 issue #27330 有 q8_0 KV + graph 挂死的记录）。

**门限**：`test-backend-ops` 全通过（含 `perf` 微基准）；CPU 与 CUDA 产出逐比特一致块（抽样哈希比对）。

### Stage 7：混合精度与调度策略

**动作**
1. 敏感度画像：逐层 KLD 贡献 → 得到“层敏感度曲线”。
2. 策略设计：K/V 异型、边界层保护、sink 保护、按 GQA ratio 自动选型、预算分配器。
3. 提供**自动档位**（例如 `auto` 模式：按模型族与目标 bpv 自动选组合），避免配置矩阵爆炸。
4. 若实现动态分配：参考 `CoMixKV` 的在线敏感度估计、`MultiAlloc` 的离线画像 + 预算分配。

**门限**：策略必须是**单调可解释**的：能说清“哪一层为什么用了更高精度”。

### Stage 8：消融、回归与发布门限

**必做消融**（逐项开关，报告 Δ 指标）：

1. 有/无旋转；2. 有/无尺度搜索；3. 有/无无偏尺度；4. 有/无离群值；5. 有/无 QJL 残差符号；6. 码本 vs trellis；7. deferred staging on/off；8. 边界层保护 0/2/4/8；9. sink 保护 on/off；10. FA on/off。

**回归清单**：模型族（dense/MoE/混合/SWA/MLA）× head size（64/128/256）× GQA ratio（1/4/8/16）× 后端（CPU/CUDA）× 上下文（4K/32K/128K）× 功能（单 slot/多 slot/投机/落盘）。

**发布门限（建议）**：
- 同 bpv 下 KLD 优于最强公开基线，或在更低位宽下达到其质量；
- 长上下文检索不低于同档 `q8_0` 的水平；
- decode 吞吐不低于同档 `q8_0` 的 90%；
- 显存实测占用与预算表一致（±2%）；
- `test-backend-ops` 全通过；CPU/CUDA 逐比特一致；
- 文档写齐：支持矩阵、环境开关表、已知限制、许可证归属。

---

## 6. 评测与验收规范

### 6.1 指标体系

| 类别 | 指标 | 采集方式 | 判定 |
|---|---|---|---|
| **分布偏移** | KL 散度（对 f16 KV 基线） | `llama-perplexity --kl-divergence --kl-divergence-base base.kld` | 主指标，越低越好 |
| **困惑度** | PPL 增量（%） | 同上，默认输出 | 辅助指标（长上下文任务上不敏感） |
| **Top-1 稳定性** | same-top-p 比例 | `--kl-divergence` 输出 | 辅助指标；对 Gemma 4 这类数值敏感模型比 KLD 更可靠【B】 |
| **检索能力** | needle/复制任务命中率 | 自建脚本，参考 `llama-tq` 的 29k 复制任务 | **K 量化的一票否决项** |
| **任务正确率** | GSM8K / HumanEval / AIME / 长上下文 QA | 外部 harness | 最终判据 |
| **显存** | bytes/token、KV 总量、并发会话数 | `llama-server` 日志 + `nvidia-smi` / `rocm-smi` | 容量指标 |
| **吞吐** | pp（prefill）t/s、tg（decode）t/s、TTFT | `llama-bench` | 系统指标 |
| **编码开销** | 每块编码时间、prefill 额外耗时 | 微基准 | 决定方案是否可用 |
| **稳定性** | NaN/崩溃、长时间运行、CUDA graph 兼容 | 压力测试 | 一票否决项 |

### 6.2 标准命令模板

```bash
# 0) 基线（f16 KV）
llama-perplexity -m model.gguf -f wikitext-2-raw/wiki.test.raw -c 512 -b 512 --chunks 40 \
  -fa on --kl-divergence-base base.kld

# 1) 候选类型（务必关闭 deferred staging，确保 prefill 真量化）
llama-perplexity -m model.gguf -f wikitext-2-raw/wiki.test.raw -c 512 -b 512 --chunks 40 \
  -fa on -ctk K_TYPE -ctv V_TYPE --no-tq-deferred-k --no-tq-deferred-v \
  --kl-divergence-base base.kld --kl-divergence

# 2) 噪声底（FA on vs off）
llama-perplexity -m model.gguf -f wikitext-2-raw/wiki.test.raw -c 512 -b 512 --chunks 40 \
  -fa off --kl-divergence-base base.kld --kl-divergence

# 3) 吞吐（同一 batch/上下文设置下对比类型）
llama-bench -m model.gguf -fa 1 -p 512 -n 128 -ctk K_TYPE -ctv V_TYPE

# 4) 内核正确性
./build/bin/test-backend-ops -o FLASH_ATTN_EXT
./build/bin/test-backend-ops perf -o FLASH_ATTN_EXT
```

**口径纪律**：
- `-b 512` 保证一个序列一个 batch；默认 `-b 2048` 会让 4 个 chunk 共享 batch，数值会有几个百分点漂移【B：`llama-tq` 文档】。
- 全部对比必须使用同一 `-b/-ub`、同一 `--chunks`、同一语料、同一随机种子。
- `llama-bench` 的 `pp` 与 `tg` 必须分别报告；只报 tg 会掩盖 prefill 编码开销。

### 6.3 对照组与判定矩阵

| 对照 | 作用 |
|---|---|
| `f16/f16` | 绝对参照 |
| `f16/f16`（FA off） | **噪声底**，低于它的差异不可解释 |
| `q8_0/q8_0` | 工程基线（多数模型已达噪声底） |
| `q4_0/q4_0` | 4.5 bpv 传统基线 |
| 最佳公开 fork 同档位 | 竞争基线（如 trellis 4.6 bpv、turbo3 3.125 bpv） |
| 自己的消融组 | 归因每项设计 |

**判定模板**（填表后交由评审）：

| 档位 | bpv | KLD | same-top-p | 检索命中 | decode t/s | 显存 | 结论 |
|---|---|---|---|---|---|---|---|
| 候选 A | | | | | | | 通过/不通过 |
| 对照 q8_0 | 8.5 | | | | | | |
| 对照 q4_0 | 4.5 | | | | | | |

### 6.4 长上下文验收（必做，最易被跳过）

**理由**：K 量化对“精确取回某个 token/数字”的破坏远大于对流畅度的影响。`llama-tq` 的记录显示 `ktq2_1`/`vtq2_1` 在 36 题复制任务中 **0/36**，输出仍然“流畅但内容错误”——**只看流畅度会完全误判**。

**建议验收集**：
1. **逐字复制**：在 8K/32K/128K 合成文档中复制指定段落（strict string match）。
2. **多跳问答**：在长上下文中定位数字并计算（`llama-tq` 的 Q2/Q3 型链式题）。
3. **needle 检索**：单点/多点 needle，目标位置覆盖 10%–90% 上下文。
4. **长输出稳定性**：在长上下文下生成 ≥2K token，观察是否退化、重复、NaN。

**记录要求**：每个配置 ≥30 题，报告命中数；不同 KV 类型使用**完全相同**的题目与文档。

---

## 7. 陷阱清单：踩过的坑与规避方式

> 全部条目来自本次调研中可核验的记录（含 fork 文档、issue、PR 原文）。每条给出**现象 → 根因 → 规避**。

### 7.1 评测方法类

1. **只测困惑度**：长上下文任务上 PPL 几乎不动，但检索已崩（`ktq2_1`/`vtq2_1` PPL 尚可，复制任务 0/36）。→ 必须配检索与任务集。
2. **不测噪声底**：FA on/off 本身的差异就是误差下界（`llama-tq`：Qwen3-4B 0.00065、Gemma 4 0.15）。→ 先测噪声底，任何低于它的结论无效。
3. **deferred staging 造成“假量化”**：prefill 用 f16 暂存、decode 阶段才转 → 若评测也沿用暂存，等于没测量化。→ 评测时显式关闭暂存（`--no-tq-deferred-k/--no-tq-deferred-v`）。
4. **一个 batch 里混多个 chunk**：默认 `-b 2048` 会让 4 个 chunk 共享 batch，KLD 漂移数个百分点。→ 固定 `-b 512`。
5. **混淆“路径变更”与“格式收益”**：`unixsysdev` 的 TQ3_0 自动关闭 FA、改走反量化 + cuBLAS，其 PPL/吞吐数据与 FA 路径不可比。→ 报告中必须写明 FA 开关与注意力实现路径。
6. **只看单题/小样本**：`TurboQuant-Vulkan` 的 93.3% 质量分基于 7 题判分；Jaccard 0.25–0.27 只说明“输出不同”，不等于更差。→ 区分“相似度指标”与“正确性指标”。
7. **合成数据代替真实 KV**：trellis-K 在合成高斯上更优，在真实模型 K 上反而输给码本-K。→ 格式选型必须以真实模型统计为准。
8. **高估码本重拟合收益**：实测重拟合仅降低 MSE 0.01%–2.43%，且对困惑度收益未验证。→ 优先投入 scale 策略与分组粒度，而非码本微调。
9. **把 Jaccard/相似度当质量**：低重叠不代表错误。→ 以任务正确率与检索命中为准。
10. **未做多模型验证**：gpt-oss 对 K 敏感、Gemma 4 对 V 敏感、Qwen3-4B 对两者中等。→ 至少覆盖 3 个不同敏感度画像的模型。

### 7.2 格式与算法类

11. **对称低比特用于 KV**：非零中心浪费一半动态范围。→ 用仿射 min/max（上游 `Q2_0M` 思路）。
12. **只存量值不存符号/残差**：低比特下残差符号（QJL 式 1bit）对内积误差影响显著。→ 评估“索引 bit + 1bit 残差”组合。
13. **尺度用最小二乘拟合**：整体收缩被 attention 平均保留。→ 用无偏尺度（保持沿输入方向的分量精确）。
14. **不在码本上搜索尺度**：固定尺度对不同幅度块失配。→ 在候选尺度上搜索并按夹角择优。
15. **旋转后选离群值**：旋转后异常通道已被打散。→ 先选离群值、再旋转。
16. **trellis 状态位数贪多**：16bit → 65536 状态 → 编码 9 ms/块（CPU）/13.7 ms/层（CUDA 旧实现）→ decode 1–3 t/s。→ 优先 12bit + shared memory 编码器。
17. **遗忘 trellis 需要“开放起始状态”**：块首状态必须随块存储（`start_state`），否则块边界处误差显著。
18. **把码本放到 L2/DRAM**：查表变慢 → 收益归零。→ 2bit 放寄存器，3/4bit 放 shared memory（`llama-tq` 的做法）。
19. **忽略 padding 对范数的影响**：补零改变能量分布与 scale 搜索范围。→ 头尺寸非块倍数时明确回落策略，不要隐式补零。

### 7.3 内核与工程类

20. **只实现 SET_ROWS，不实现 GET_ROWS**：`TheTom` 明确未实现 turbo 类型的 `GET_ROWS` → cache 落盘/复用不可用。→ 若要支持持久化/复用，GET_ROWS 是硬需求。
21. **量化 V + FA off**：上游直接报错退出。→ 启动时校验并给出可读提示。
22. **混合 K/V 组合在 Metal 上 assert**：`ggml_metal_op_flash_attn_ext` 只接受 3 种组合。→ 不支持的组合**显式报错**，不要静默回退。
23. **CUDA graph 与量化 cache**：上游 issue #27330 记录 q8_0 KV + CUDA graph 在 sm_120 上挂死（RC watchdog / Xid 8），规避 `GGML_CUDA_DISABLE_GRAPHS=1`。→ 编码路径必须 graph-safe（无主机同步、无分配），并在目标架构上做长压测。
24. **CPU 与 CUDA 编码结果不一致**：norm/scale 计算顺序或 `fast_math` 差异导致块不一致。→ 固定运算顺序、禁用 `fast_math`、抽样哈希比对。
25. **旋转只做单侧**：K 旋转必须同步旋转 Q；V 旋转必须在 attention 输出后逆旋转。→ 在图构建处统一处理，避免各模型重复实现。
26. **把旋转摊销逻辑搞错**：符号模式若每块不同，Q 侧无法一次旋转 → 退化为逐块逆变换，性能崩溃。→ 统一符号模式（`llama-tq` 2026-10-04 起的做法）。
27. **头尺寸 512 / GQA ratio 8 的寄存器爆炸**：`llama-tq` 记录 sm_75 上 232–255 寄存器、26.8 KB static shared memory。→ 为大 head 单独设计 4-column block 变体并做 spill 检查。
28. **忽略 prefill 编码开销**：在线量化在 CPU 侧完成会拖慢 prefill（`TurboQuant-Vulkan` 明确列为限制）。→ 同时报告 pp 与 tg。
29. **把“压缩”当“加速”**：4bit 省显存但可能更慢（反量化开销 + shared memory 压力）。→ 必须给出 pp/tg 双指标。
30. **多 slot 统一 cache 引起索引串扰**：GSQHalo 记录统一 KV（`-kvu`）在多 slot + QSA 下出现容量上限与争用，改为“每 slot 一条 KV 流”后 4×256K 会话才装得下且最后一路 decode 从 12.1 → 37.2 t/s。→ 多 slot 场景必须显式设计隔离策略。
31. **只在单一硬件上测**：Turing/CC7.5、Ada、Blackwell 的瓶颈不同（shared memory、寄存器、occupancy）。→ 至少覆盖 2 个架构族。
32. **只看 `test-backend-ops` 通过数**：若新类型没有对应 case，会显示“跳过”而非“通过”。→ 显式为新类型补 case，并核对用例数。
33. **忽略 fp8 路径**：上游已支持 `F8_E4M3` 缓存（`llama-context.cpp:4543-4546`）。→ 低比特方案需与 fp8 档位对比，说明何时 fp8 已足够。
34. **MLA 当普通 MHA 处理**：MLA 无独立 V cache（V 是 K 的视图），V 旋转与补零要跳过，且 K/V 类型必须相同（上游 `llama-context.cpp:4538-4541`）。→ 为 MLA 单列测试矩阵。
35. **混合架构按总层数估算预算**：线性递归层不产生 KV。→ 用实际注意力层数计算 bytes/token。
36. **把 K 误差与 V 误差合并汇报**：两者的失效模式不同（排序 vs 数值）。→ 分开报告 K-only、V-only、K+V。

### 7.4 流程与合规类

37. **未固定 commit 就引用 fork 结论**：fork 更新频繁（`llama-tq` 的文档里同一张表跨 2026-10-04/10-11/10-13/10-15/10-16/10-17/10-21 多次重测）。→ 引用一律带 `@sha` 与日期。
38. **引用二手文档的论文标题/编号**：`llama-tq` 文档把 PolarQuant 写作 “Polar Coordinate Transformation”，实际标题为 “PolarQuant: Quantizing KV Caches with Polar Transformation”（已核验 arXiv:2502.02617）。→ 论文信息以 arXiv API 为准。
39. **许可证污染**：TurboQuant-Vulkan 声明 AGPL-3.0，且 HEAD 无 LICENSE 文件；其余多为 MIT。→ 搬运算法可以，搬运代码必须先过附录 D。
40. **不记录失败方案**：导致后人重复试错。→ 建立 “Tried and discarded” 章节，记录方案、数据与放弃理由。
41. **把“快”当结论、把“准”当结论**：质量、速度、容量三者是独立维度。→ 交付物必须三维成表。

---

## 8. 工程实施指南：CPU 参考实现与 CUDA 优先路径

> 本章给出**接口契约与实现骨架**，不含可直接编译的完整实现。所有路径以 `ggml-org/llama.cpp@a105b192467c` 为基准，其他 fork 的等价文件见第 3 章。

### 8.1 ggml 类型契约（新增一种 KV 类型要满足的全部条件）

| 契约 | 位置 | 要求 |
|---|---|---|
| 类型枚举 | `ggml/include/ggml.h` | 新增唯一枚举值；**保留已废弃 id**（`llama-tq` 保留了 53/57 两个空位） |
| 类型大小与块大小 | `ggml/src/ggml.c` 的 `type_traits` | `type_size`（每块字节）、`blck_size`（每块元素数）；二者必须与格式规格表一致 |
| 量化入口 | `ggml_quantize_chunk` / `from_float` | 提供 `quantize_row_<type>`；运行时类型（不进 GGUF）需在量化路径上明确拒绝 |
| 反量化 | `to_float` / `dequantize_row_<type>` | 提供 `dequantize_row_<type>` |
| 向量点积 | `ggml_vec_dot_<type>` | 供 CPU FA 使用；K 侧点积与 V 侧加权累加可共用 |
| 类型判定 | `ggml_is_quantized` 等 | 新类型若被标记为量化，会触发上游“量化 V 必须 FA”与“块大小整除”两条硬约束（这正是期望行为） |
| 后端 type traits | `ggml/src/ggml-cuda/ggml-cuda.cu` 等 | 每个后端登记支持/不支持；**不支持必须显式报错** |

### 8.2 CPU 参考实现要点

- **先标量、后向量化**：参考实现必须逐比特可复现（这是与 CUDA 对齐的前提）。
- **码本常量化**：`static const float PQ_CODEBOOK_2BIT[] = {...}`；2bit 放寄存器友好（4 个 float），4bit 16 个 float 可放 shared/常量内存。
- **符号处理无分支**：`(1 - 2*bit) * norm` 代替三元表达式，避免 warp divergence（`llama-tq` 的 `branchless sign × norm`）。
- **AVX2 逆旋转**：旋转的逆变换可用 FWHT 的蝶形网络在 AVX2 下实现（`kktq_rht_inverse_sb` 为例）。
- **一致性要求**：CUDA 侧用 IEEE 运算、禁用 `-use_fast_math` 对范数/尺度的影响，或显式用 `__fmaf_rn` 固定顺序。

### 8.3 KV cache 集成点（llama.cpp 侧）

| 集成点 | 文件 | 需要做的事 |
|---|---|---|
| 每层类型选择 | `src/llama-kv-cache*.cpp` | 支持逐层类型（边界层保护、层自适应）；类型需按 head size 回落（如 trellis 要求 128 倍数） |
| 类型查询 | `src/llama-memory*.cpp` | `get_k_rot()` / `get_v_rot()` 提供旋转矩阵；量化类型时提供旋转 |
| 图构建 | `src/llama-graph.cpp` | K 路径：`Q ← Hadamard(Q)`、`K ← Hadamard(K)`；V 路径：`V ← Hadamard(V)`，attention 输出 `← Hadamard⁻¹(out)` |
| 延迟量化（可选） | `src/llama-kv-cache*.cpp` | prefill→decode 边界的批量转换；需预留 f16 暂存区（显存账要算进去） |
| CLI | `common/arg.cpp` | `-ctk/-ctv` 解析、`get_all_kv_cache_types()` 列表、draft 变体 |
| 评测工具 | `tools/perplexity/perplexity.cpp` | 提供关闭暂存的开关，避免“测了假量化” |
| 保护策略 | `common/arg.cpp` + cache 层 | 边界层 / sink / 自动档位参数 |

### 8.4 CUDA 侧实现要点

| 组件 | 文件（上游路径） | 要点 |
|---|---|---|
| 写缓存 | `ggml/src/ggml-cuda/set-rows.cu` | 一个 warp 处理一个块；每 lane 评估一个候选尺度；避免线程分歧 |
| 读回/转换 | `ggml/src/ggml-cuda/convert.cu` | `GET_ROWS`/连续与 NC 两条路径都要实现 |
| FA 向量核 | `ggml/src/ggml-cuda/fattn-vec.cu` | 通用回退路径；新类型至少先支持这里 |
| FA tensor-core 核 | `ggml/src/ggml-cuda/fattn-mma*.cu` | 量化 K/V 的 split-dequant 后走 MMA-F16 |
| GQA decode 核 | 新增（如 `fattn-vec-gqa.cu`） | 一个 block 处理一个 GQA 组，每 warp 一行 K/V；score 按行存储使 V 循环一次载入多列权重 |
| trellis 编码器 | 新增 | shared memory Viterbi（butterfly DP）；L=16 需寄存器 + 32 KiB 交换缓冲 + L2 回读 |
| dispatch | `ggml/src/ggml-cuda/ggml-cuda.cu` | 按 (K 类型, V 类型, head size, GQA ratio, query 数) 选择内核；不覆盖时回退到通用路径并打日志 |

**内核设计准则（从 `llama-tq` 与 `TurboQuant-Vulkan` 归纳）**：

1. **专用 decode 内核优于通用路径**：通用路径会把 K/V 逐步转 f16，长上下文下 decode 随上下文线性变慢（`llama-tq` 记录 `ktq4_1`/`q8_0` 在 32K 从 10 t/s 恢复到 41 t/s，靠的就是 GQA decode 内核）。
2. **大 head size 要有专门变体**：D=512 且 GQA ratio 8 时，Q 与 V 累加器会超过 255 寄存器 → 必须分列处理。
3. **码本驻留层级**：2bit → 寄存器；3/4bit → shared memory（16 KB 表时 16 warp/SM）。
4. **少用 shared staging**：能直读 packed 就不 staging（换 occupancy）。
5. **投机校验批（2–16 query）**需要独立 mask 行处理，不能只写 1-query 路径。

### 8.5 CUDA graph 与内存安全

- 编码路径禁止：主机同步、动态分配、依赖上一个 kernel 的主机可见结果。
- 量化写入若使用设备端工作区（如 trellis 回溯池），池必须**预分配**并固定地址（`GGML_CUDA_VTQ_POOL_SLOTS` 之类的旋钮）。
- 在目标架构上做长时压测（≥30 分钟持续 decode）以暴露 graph/驱动级问题（参照上游 issue #27330 的排查方式：先 `GGML_CUDA_DISABLE_GRAPHS=1` 二分）。
- 显存账必须包含：暂存区、旋转矩阵、码本、回溯池、CUDA graph 私有池。

### 8.6 多后端移植提示

| 后端 | 关键约束 | 参考 |
|---|---|---|
| CPU | 必须有标量参考；SIMD 路径要与标量逐比特一致 | `llama-tq` 的 `ggml-quants.c` + `ggml-cpu/ops.cpp` |
| CUDA/HIP | 主力路径；注意 SM75 与 SM80+ 的寄存器/shared 差异 | `llama-tq`、`TheTom` |
| Metal | FA 只接受少数 K/V 组合；`turbo3` V 支持稀疏反量化跳过 | `TheTom` |
| Vulkan | GLSL compute；**shader 变体会被驱动 shader cache 以不同速度缓存** → 换算子实现可能引入 14% 吞吐回退（实测），且无法在 GLSL 层修复 | `TurboQuant-Vulkan` |
| SYCL | 通用反量化路径可能让数据停留在旋转域 → 需专用 kernel 或禁用该类型 | `TheTom`（`TQ3_1S` 在 SYCL 上不可用） |

### 8.7 新 KV 类型的“完成定义”（DoD）

- [ ] `ggml.h` 枚举 + `type_traits`（`type_size`/`blck_size`）与规格表一致
- [ ] CPU：`quantize_row` / `dequantize_row` / `vec_dot` + 往返测试
- [ ] CUDA：`SET_ROWS`、`GET_ROWS`、FA（至少向量核）、decode 专用核
- [ ] CPU/CUDA 逐比特一致（抽样哈希）
- [ ] `test-backend-ops` 中有该类型的显式用例（不是跳过）
- [ ] `-ctk/-ctv` 可用；draft 变体可用；不支持组合显式报错
- [ ] head size 非整除时有明确回落/报错策略
- [ ] KLD / PPL / 检索 / 吞吐四表齐全，且有噪声底与对照组
- [ ] 预算是显存实测对账（±2%）
- [ ] 文档：支持矩阵、环境开关表、已知限制、许可证归属、失败方案记录

---

## 9. 2025–2026 前沿技术地图与接入点

> 论文编号与标题均已通过 arXiv API 核验（2026-12-05）。「接入点」指在 llama.cpp 中最小可行落点；「风险」为工程/合规风险。

| 论文 | 一句话思想 | llama.cpp 接入点 | 预期收益 | 风险 |
|---|---|---|---|---|
| **KIVI**（2402.02750）【A】 | K 按 per-channel、V 按 per-token 的 2bit 非对称量化 | 改造 `q4_0` 式标量块的分组方式；无需新内核 | 低比特可用性基线 | 与旋转路线竞争；需重做分组 |
| **KVQuant**（2401.18079）【A】 | RoPE 前量化 K + per-channel 零点 + 离群值保留 | 在 RoPE 前插入量化/反量化节点 | 省掉 RoPE 冗余 | RoPE 前后的图改造成本 |
| **QJL**（2406.03482）【A】 | 1bit 残差符号纠偏，零额外开销 | 在索引旁加 1bit 符号位 | 低比特内积保真 | 符号位使 packing 变复杂 |
| **TurboQuant**（2504.19874）【A】 | 随机旋转 + Lloyd-Max 码本在线 VQ | 已有多个 fork 实现 | 2–3bpv 的失真下限 | 编码/查表开销 |
| **PolarQuant**（2502.02617）【A】 | 极坐标变换做旋转 | 替换 FWHT 旋转 | 分布整形更贴合 | 与 Hadamard 的工程复杂度对比 |
| **TriAttention**（2604.04921）【A】 | 正弦式 KV 压缩（剪枝 + 三角注意力） | 与量化叠加的“稀疏 × 低比特”组合 | 进一步降 KV 占用 | 稀疏索引与量化内核的耦合 |
| **Local Affine Quantization**（2612.03029）【A】 | 去掉 K 投影的持久通道偏置（在量化前减、量化后加），修复 4bit 严重退化 | 编码前减去偏置、解码后加回 | 修复“同模型时好时坏”的 4bit 不稳定 | 偏置需按模型/架构估计 |
| **GHA**（2612.01389）【A】 | 用标定数据贪心构造符号-置换 Hadamard 预条件器 | 替换固定随机符号模式 | 报告称 KV 量化收益最强 | 需要标定流程与数据管理 |
| **CATR**（2612.04275）【A】 | 按“注意力输出误差（含 Jensen 校正）”重排 token 分组 | 改动分组/块边界策略 | 同 bit 下更低有效位宽 | 需要 token 交换的在线/离线实现 |
| **Dovetail**（2612.04377）【A】 | FP4 持久存储 + 保真 K 变换 + 融合内核，实现“低 bit 存储 + FP8 计算” | KV 存储用 FP4、attention 内核用 FP8 累加 | decode attention 1.69× FA3 | 需 FP8 硬件与双格式路径 |
| **MiSTiQ**（2611.21216）【A】 | trellis + 微缩放（MX）格式，约 1.25 有效 bpv | 与 llama-tq 的 trellis 路线合并；MX 元素格式 | 极限压缩 | MX 累加与现有 tensor core 路径冲突 |
| **RAQ-MLA**（2610.33625）【A】 | 按“latent 提供值、位置键决定分数”的角色分工拟合可逆变换，MLA cache ≈2.5 bpv | MLA 专用路径（上游对 MLA 已有专门分支） | MLA 模型 6.5× 理论容量 | MLA 模型种类少、评测面窄 |
| **MeltKV**（2611.18652）【A】 | 变位宽索引打包 + 内存对齐 + head 级码本共享 | 打包布局与对齐层 | 同 PPL 下 −48% 内存、−53% 延迟 | 变位宽解码分支多 |
| **PN-Mix**（2610.19605）【A】 | RoPE 通道对(pair)的 query-key 范数显著性决定混合精度 | 与 `--tq-protect-layers` 同层级的通道级策略 | 2.26 bpv 达到更高位宽基线水平 | 显著性估计需 prefill 阶段 |
| **MultiAlloc**（2610.18642）【A】 | 固定显存预算下，在“层精度”与“token 保留”间分配 | 预算分配器 | 同预算下更优 | 需要离线画像流程 |
| **CoMixKV**（2611.10096）【A】 | 在线敏感度估计 + 多 agent 联合位宽分配 | 在线估计器接入 cache 写入 | 多会话场景收益 | 多 agent 场景不在 llama.cpp 主线 |
| **KV4-RL**（2610.14448）【A】 | INT4 KV + sink/近期位置 INT8 保护 | 与 `--tq-protect-sinks` 同思路；强化“近期窗口” | rollout 1.80× | 训练场景专用 |
| **TRQ**（2611.26334）【A】 | 时间相邻块的在线正交旋转（2×2 平面旋转树 + 固定 Hadamard） | 视频/时序 KV 场景 | 2bit 质量提升 | 依赖时序局部平稳性 |
| **TempoKV**（2610.15324）【A】 | 预测式残差量化（线性回归预测 K/V，只存残差） | 需要预测器与残差编码 | 6.71× 压缩下质量更优 | 视频生成场景 |
| **StrataFlux**（2611.08363）【A】 | 用主机内存/SSD 做“精度精修流”，弥补低 bit 损失 | 与 SSD KV 分层（GSQHalo 路线）结合 | 低 bit + 高精度召回 | 传输延迟与调度复杂 |
| **LoopVQ**（2611.05304）【A】 | 循环模型跨 loop 联合码本，0.5 bpv | 循环/looped 架构专用 | 极限压缩 | 架构专用 |
| **ResidualQuant**（2610.10381）【A】 | 以末 loop 的 KV 为基准，低比特残差 + 最小二乘尺度 + 旋转 | 残差编码路线 | INT2 可用 | 架构专用；需重新推导尺度（注意与 M3“无偏尺度”的冲突） |
| **QuantStream3D**（2611.27901）【A】 | 几何引导的混合精度 + 量化感知蒸馏 | 几何任务专用 | 特定领域 | 领域专用 |
| **RAM-Net**（2610.11214）【A】 | 把 KV 量化与线性注意力的软地址分配统一 | 架构级改动 | 理论新框架 | 需改模型 |
| **KV 量化 for dLLM**（2610.39853）【A】 | 扩散语言模型的缓存复用误差使 KIVI/KVQuant 失效，需重选高精度条目 | dLLM 推理路径 | 特定场景 | 生态外 |

**选型建议（面向 llama.cpp 主线）**：优先落地 **GHA/旋转 + 码本 + 尺度搜索 + 离群值 + 边界/sink 保护** 这条已被多个 fork 验证的组合（收益确定、风险可控）；把 **CATR / Local Affine / PN-Mix / MultiAlloc** 视为第二阶段的“策略层”增强；把 **Dovetail / MiSTiQ / MeltKV** 视为需要新硬件特性的第三阶段。

---

## 10. 研发路线图、角色分工与风险登记

### 10.1 三阶段路线图

| 阶段 | 周期 | 目标 | 关键产出 | 退出标准 |
|---|---|---|---|---|
| **P0 立项与尺子** | 1–2 周 | 明确目标位宽与模型范围；搭好评测流水线 | 预算表、分布画像报告、基线 KLD 文件、噪声底、对照组四表 | 噪声底已测；检索集已就绪；误差目标与位宽达成一致 |
| **P1 格式与 CPU 参考** | 2–4 周 | 候选格式（2/3/4bit）在 CPU 上闭环 | 格式规格表、CPU 编码/解码、往返误差分布、码本/旋转选型消融 | 往返误差达标；CPU/CUDA 设计定稿 |
| **P2 CUDA 内核** | 3–6 周 | CUDA 打通写/读/FA/decode | SET_ROWS/GET_ROWS/FA/专用 decode 内核、逐比特一致验证 | `test-backend-ops` 全通过；decode 吞吐 ≥ 同档 q8_0 的 90% |
| **P3 策略与系统** | 2–4 周 | 混合精度、sink/边界保护、多 slot、落盘 | 自动档位、保护策略、显存对账 | 长上下文检索不劣于同档基线；显存账 ±2% |
| **P4 发布与文档** | 1–2 周 | 可交付 | 支持矩阵、环境开关表、已知限制、失败方案记录、复现脚本 | DoD 清单全勾；文档评审通过 |

### 10.2 角色分工

| 角色 | 职责 | 关键交付 |
|---|---|---|
| 量化算法 | 格式、旋转、码本、编码器、CPU 参考实现 | 格式规格表、CPU 参考、消融报告 |
| GPU 内核 | SET_ROWS/GET_ROWS、FA、decode 内核、graph 安全 | CUDA 实现、逐比特一致报告、perf 数据 |
| 评测质量 | 噪声底、KLD/检索/任务集、统计口径 | 评测脚本、门限表、验收报告 |
| 系统/服务 | 显存预算、多 slot、落盘、并发 | 容量模型、并发压测 |
| 技术负责人 | 选型、门限裁决、对外文档 | 立项书、评审记录、发布说明 |

### 10.3 风险登记

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| 上游 API 漂移（`llama_memory`/`llama-kv-cache` 重构频繁） | 高 | 中 | 固定上游基线 commit；把改动收敛到少数文件；定期同步 |
| 头尺寸/模型族覆盖不足（新模型头尺寸奇怪） | 高 | 中 | 设计回落链（128 → 64 → 32 → 标量）并在日志中明示 |
| 长上下文检索崩盘 | 中 | **高** | 把检索集设为发布一票否决；默认配置不追求极限位宽 |
| 编码器吞吐拖垮 decode | 中 | 高 | 优先 12bit 状态、shared memory 编码器、deferred staging、CPU/CUDA 一致性 |
| CUDA graph / 驱动级挂死 | 中 | 高 | graph-safe 编码；目标架构长压测；提供降级开关 |
| 多后端矩阵爆炸导致长期不可维护 | 高 | 中 | 明确“优先后端”并把其余后端标为“未验证”；用显式报错代替静默回退 |
| 许可证污染（AGPL 代码混入） | 低 | **高** | 代码来源登记；只借鉴算法；引入前过法务/许可证检查 |
| 结论过时（上游或 fork 更新） | 高 | 中 | 全部引用带 `@sha` + 日期；手册设定复核周期（建议季度） |
| 评测被“路径变更”污染 | 中 | 中 | 报告中强制标注 FA 开关、注意力路径、暂存开关 |

---

## 11. 附录

### 附录 A：格式与内存账速查

| 类型 | 块元素 | 块字节 | bpv | 相对 f16 | 出处 |
|---|---|---|---|---|---|
| f16 | — | — | 16 | 100% | 上游基线 |
| bf16 | — | — | 16 | 100% | 上游 |
| `q8_0` | 32 | 34 | 8.5 | 53% | 上游 |
| `q4_0` | 32 | 18 | 4.5 | 28% | 上游 |
| `q4_1` | 32 | 20 | 5.0 | 31% | 上游 |
| `q5_0` | 32 | 22 | 5.5 | 34% | 上游 |
| `q5_1` | 32 | 24 | 6.0 | 38% | 上游 |
| fp8 `F8_E4M3` | — | — | 8 | 50% | 上游 |
| `Q2_0M` / `Q2_1`（上游 PR） | 64 | 20 | 2.5 | 16% | 上游 PR #33243 |
| `turbo2` | 128 | 34 | 2.125 | 13% | `TheTom` |
| `turbo3` | 128 | 50 | 3.125 | 20% | `TheTom` |
| `turbo4` | 128 | 66 | 4.125 | 26% | `TheTom` |
| `turbo5` | 128 | 82 | 5.125 | 32% | `TheTom` |
| `turbo6` | 128 | 98 | 6.125 | 38% | `TheTom` |
| `TQ2_0`（Vulkan） | 32 | 10 | 2.5 | 16% | `TurboQuant-Vulkan` |
| `TQ3_0`（Vulkan / unixsysdev） | 32 | 14 | 3.5 | 22% | 两处独立实现 |
| `ktq2_1` | 32 | 14 | 3.5 | 22% | `llama-tq` |
| `ktq3_1` | 32 | 18 | 4.5 | 28% | `llama-tq` |
| `ktq4_1` | 32 | 22 | 5.5 | 34% | `llama-tq` |
| `vtq3_1` | 32 | 16 | 4.0 | 25% | `llama-tq` |
| `vtq4_1` | 32 | 18 | 4.5 | 28% | `llama-tq` |
| `vtq2_2s` / `vtq3_2s` / `vtq4_2s` | 128 | 36/52/68 | 2.25/3.25/4.25 | 14%/20%/27% | `llama-tq` |
| `ktq2_3s` / `ktq3_3s` / `ktq4_3s` | 128 | 48/64/80 | 3.0/4.0/5.0 | 19%/25%/31% | `llama-tq` |
| `vtq3_v8` | 128 | ≈58（由标称 3.625 bpv 反推） | 3.625 | 23% | `llama-tq` |

**内存公式**（K+V 均量化时）：
```
bytes_per_token = n_attn_layer × n_kv_head × head_dim × (bpv_K + bpv_V) / 8
```
例：`ktq4`(5.0) + `vtq4`(4.25)、n_kv_head=8、head_dim=128、28 个注意力层、32K 上下文：
`28 × 8 × 128 × (5.0+4.25)/8 = 33,152 B/token ≈ 32.4 KiB/token` → 32K ≈ **1.01 GiB**；
同配置 f16 为 `28 × 8 × 128 × 4 = 114,688 B/token = 112 KiB/token` → 32K ≈ **3.5 GiB**（占比 28.9%，与 bpv 比值 4.625/16 = 28.9% 一致）。
（粗算易错点：上式的 `(bpv_K + bpv_V)/8` 已同时包含 K 与 V 两份，不要再乘 2。）

### 附录 B：术语中英对照

| 中文 | 英文 | 说明 |
|---|---|---|
| 键缓存 / 值缓存 | K cache / V cache | |
| 每值比特数 | bits per value (bpv) | 含全部结构开销 |
| 分组量化 | grouped quantization | 共享 scale 的元素集合 |
| 码本 | codebook | 质心集合 |
| 向量量化 | vector quantization (VQ) | |
| 产品量化 | product quantization (PQ) | 子空间分解 + 多码本 |
| 格点（trellis）编码 | trellis-coded quantization | Viterbi 序列最优的熵编码方案 |
| 离群值 | outlier | 能量集中的通道/元素 |
| 旋转 | rotation / orthogonal transform | WHT、FWHT、Polar、随机符号 |
| 尺度 | scale | 块级乘性因子 |
| 无偏尺度 | unbiased scale | 保持沿输入方向分量精确 |
| 注意力汇 | attention sink | 吸走大量注意力质量的少数 token |
| 边界层保护 | boundary-layer protection | 首尾层保留高精度 |
| 延迟暂存 | deferred staging | prefill 暂存、边界转换 |
| 噪声底 | noise floor | FA on/off 造成的数值差异下界 |
| 检索悬崖 | retrieval cliff | 长上下文取回能力的断崖式下降 |
| 归一化 | normalization | 块/向量归一化 |
| 比特打包 | bit packing | 子字节索引布局 |
| 工作组 | workgroup | GPU 调度单位（shared memory 配额） |

### 附录 C：完整参考清单（抓取日期 2026-12-05）

**上游**

| 对象 | 标识 |
|---|---|
| 仓库 | `ggml-org/llama.cpp@a105b192467c`（master） |
| PR #33534 | 移除量化 FA 的非法 head size 实例化并加 `static_assert`（2026-12-03 合并） |
| PR #33243 | `Q2_0M` KV 量化类型（CPU + Vulkan，draft） |
| Issue #33261 | RFC：`Q2_1`（2.50 bpw）KV 类型 |
| Issue #27330 | CUDA graph 与 q8_0 KV cache 在 sm_120 上的挂死（规避：`GGML_CUDA_DISABLE_GRAPHS=1`） |
| 关键源码位置 | `common/arg.cpp:2433-2457,4173-4197,311`；`src/llama-context.cpp:348,602-606,4538-4541,4543-4546,4582-4591,4593-4611,2949-2954`；`src/llama-graph.cpp:3477-3478,3524-3531,3573-3575,3806-3815,3864-3866` |

**Fork（均以 `owner/repo@short-sha` 固定）**

| 仓库 | SHA | 许可证 | 角色 |
|---|---|---|---|
| `TheTom/llama-cpp-turboquant` | `f7c3638e83ff` | MIT | TurboQuant 原始 fork（turbo2–6 + TQ/ConvRot 权重类型） |
| `LL4nc33/llama-tq` | `75395340608e` | MIT | KTQ/VTQ 码本 + trellis + 离群值 + 专用内核 + 完整评测 |
| `unixsysdev/llama-turboquant` | `51e5c9afbbcc` | MIT | TQ3_0（WHT32 + 码本 + QJL 残差符号） |
| `tsuyu122/TurboQuant-Vulkan` | `fe50364412bc` | AGPL-3.0（声明；HEAD 无 LICENSE 文件） | 半量化 Flash Attention（Vulkan） |
| `atomicmilkshake/llama-cpp-turboquant` | `f67e13573ab3` | MIT | TurboQuant + TriAttention |
| `iamwavecut/llama-cpp-triattention` | `9b9fa25ff7f7` | MIT | 与上一项 README 逐字相同，疑似镜像 |
| `Aristo94/GSQHalo.cpp` | `16f0929d1da1` | MIT | Q8_0 K/V + 多 slot KV 流 + SSD KV 分层 |
| `PrismML-Eng/llama.cpp` | `ba8becbe83fc` | MIT | PQ2_0M（group-128）产品量化路线 |
| `destroyor/llama-vulkan-dflash` | `029f4f638473` | MIT | Vulkan + DFlash，宣称 trellis-coded KV 压缩 |
| `mickeyperlstein/llama-turbo` | `913ca1076899` | MIT | Sprint 式学习型 KV 量化（方法学反面样本） |
| `zellige-ai/basinkv` | `d62fec30ebd5` | Apache-2.0 | 有界显存稀疏 KV 服务（非量化） |
| `adamjen/llama-cpp-turboquant` | `36c2afe6d27b` | MIT | TurboQuant fork（活动 1 天，完成度未验证） |
| `AndreTelles1988/llama.cpp-daqe` | `bd1f995193b4` | 无 LICENSE 文件 | per-layer KV 量化（占位项目） |
| `Alperen012/TurboQuant` | `6e70633f512d` | 未核验 | 非 fork，CUDA 低比特 KV 层 |
| `sophatvathana/turboquant.cpp` | `e985be22848f` | 未核验 | 非 fork，对压缩 key 的 fused attention |
| `halo-box/strix-llama.cpp` | `4b4ec2dbd7a6` | 未核验 | GSQHalo 的上游血统 |
| `rulith-dev/rulith-inference` | `d878c07985f0` | 未核验 | SSD KV 磁盘层来源 |

**论文（arXiv 编号与标题已核验）**

| arXiv | 标题 |
|---|---|
| 2402.02750 | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache |
| 2401.18079 | KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization |
| 2406.03482 | QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead |
| 2504.19874 | TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate |
| 2502.02617 | PolarQuant: Quantizing KV Caches with Polar Transformation |
| 2604.04921 | TriAttention: Efficient Long Reasoning with Trigonometric KV Compression |
| 2612.04275 | Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization |
| 2612.03029 | Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error |
| 2612.01389 | Less Random, More Incoherent: Greedy Hadamard Alignment for LLM Quantization |
| 2612.04377 | Dovetail: Enabling FP4 KV Cache for Efficient LLM Serving on FP8-Capable GPUs |
| 2611.21216 | MiSTiQ: MicroScaling Trellis Quantization for Extreme KV Cache Compression |
| 2611.18652 | MeltKV: Memory-Aligned KV Cache Compression via Variable-Bit Packed Vector Quantization for Long-Context LLMs |
| 2611.27901 | QuantStream3D: Geometry-Aligned Low-Bit KV Cache Quantization for Streaming Visual Geometry Transformers |
| 2611.26334 | Online Temporal Rotations for 2 Bit KV-Cache Quantization in Video Diffusion Transformers |
| 2611.10096 | Coordinated Mixed-Precision KV Cache Quantization for Efficient LLM-based Multi-agent Systems |
| 2611.08363 | StrataFlux: Memory-Hierarchy-Native Low-Bit LLM Inference |
| 2611.05304 | LoopVQ: Sub 1-bit KV Cache Quantization for Looped Transformers |
| 2610.39853 | KV Cache Quantization for Diffusion Language Models |
| 2610.33625 | RAQ-MLA: Role-Aware Quantization for Multi-Head Latent Attention Caches |
| 2610.19605 | PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference |
| 2610.18642 | MultiAlloc: Budget-Aware Precision Allocation for KV Cache Quantization |
| 2610.15324 | TempoKV: Predictive KV Cache Quantization for Autoregressive Video Generation |
| 2610.14448 | KV4-RL: Unlocking Faster Asynchronous Rollouts for RLVR with INT4 KV Cache Quantization |
| 2610.11214 | Bridging KV-Cache Quantization and Linear Attention: From Theory to Pretrained Weight Migration |
| 2610.10381 | ResidualQuant: KV Cache Quantization for Looped Transformers with 2-Bit Residuals |
| 2610.07121 | SoloQ: Calibration-Free Quantization for Diffusion Language Models |

### 附录 D：许可证与合规矩阵

| 仓库 | 声明许可证 | 搬运代码风险 | 建议 |
|---|---|---|---|
| `ggml-org/llama.cpp` | MIT | 无 | 可自由使用 |
| `TheTom/llama-cpp-turboquant`、`LL4nc33/llama-tq`、`unixsysdev/llama-turboquant`、`atomicmilkshake/...`、`Aristo94/GSQHalo.cpp`、`PrismML-Eng/llama.cpp`、`destroyor/...`、`iamwavecut/...`、`mickeyperlstein/...`、`adamjen/...` | MIT | 低（保留版权声明） | 可搬运，保留声明 |
| `tsuyu122/TurboQuant-Vulkan` | README 声明 AGPL-3.0；**HEAD 无 LICENSE 文件** | **高**：AGPL 具传染性（网络服务亦触发），且缺少 LICENSE 文件导致授权文本不完整 | 仅借鉴算法思想；如需使用代码，先取得明确授权或商业许可 |
| `zellige-ai/basinkv` | Apache-2.0 | 低（需保留 NOTICE 与变更说明） | 可搬运，注意 Apache-2.0 专利条款 |
| `AndreTelles1988/llama.cpp-daqe` | 无 LICENSE 文件 | **高**：无许可证默认保留全部权利 | 不可使用 |
| `Alperen012/TurboQuant`、`sophatvathana/turboquant.cpp`、`halo-box/*`、`rulith-dev/*` | 未核验 | 需先核验 | 使用前核验 LICENSE |

**合规建议**：新方案应优先以“算法描述 + 自研实现”方式落地；对任何参考仓库，记录其 SHA、许可证与被借鉴的具体算法点，形成《来源登记表》。

### 附录 E：复现命令清单

```bash
# 0) 基线与噪声底
llama-perplexity -m M.gguf -f wikitext-2-raw/wiki.test.raw -c 512 -b 512 --chunks 40 \
  -fa on  --kl-divergence-base base.kld --kl-divergence
llama-perplexity -m M.gguf -f wikitext-2-raw/wiki.test.raw -c 512 -b 512 --chunks 40 \
  -fa off --kl-divergence-base base.kld --kl-divergence

# 1) 候选类型（关闭暂存，确保 prefill 真量化）
llama-perplexity -m M.gguf -f wikitext-2-raw/wiki.test.raw -c 512 -b 512 --chunks 40 \
  -fa on -ctk K_TYPE -ctv V_TYPE --no-tq-deferred-k --no-tq-deferred-v \
  --kl-divergence-base base.kld --kl-divergence

# 2) 吞吐
llama-bench -m M.gguf -fa 1 -p 512 -n 128 -ctk K_TYPE -ctv V_TYPE

# 3) 内核
./build/bin/test-backend-ops -o FLASH_ATTN_EXT
./build/bin/test-backend-ops perf -o FLASH_ATTN_EXT

# 4) 服务端长上下文（观察显存与稳定性）
llama-server -m M.gguf -ngl 99 -fa on -ctk K_TYPE -ctv V_TYPE -c 32768 --cache-reuse 256

# 5) 关闭 CUDA graph 二分（排查挂死）
GGML_CUDA_DISABLE_GRAPHS=1 llama-server -m M.gguf -ctk K_TYPE -ctv V_TYPE
```

### 附录 F：方案自查清单（可直接用于评审任意 KV 量化方案）

**目标与预算**
- [ ] 目标位宽、模型范围、后端范围、上下文范围均已写明
- [ ] 显存预算表包含 scale/符号/离群值/padding/暂存区/旋转矩阵/码本/工作池
- [ ] 明确“何时不该用”（如显存充裕时保持 f16）

**格式**
- [ ] 块大小、索引位宽与排列、scale 类型与存储、零点/偏置、离群值策略均已定义
- [ ] bpv 与实测占用对账（±2%）
- [ ] 头尺寸非整除时的回落/报错策略明确
- [ ] 旋转与码本方案及其理论依据已给出（含是否需要标定）

**实现**
- [ ] CPU 参考实现 + 往返测试
- [ ] CPU/CUDA 逐比特一致（抽样哈希）
- [ ] `SET_ROWS` + `GET_ROWS` 齐备
- [ ] FA 路径覆盖目标类型与常用混合组合；不支持组合显式报错
- [ ] decode 专用内核（或明确说明走通用路径的代价）
- [ ] CUDA graph 安全（无主机同步/动态分配）+ 长压测通过
- [ ] `test-backend-ops` 有显式用例且全通过

**评测**
- [ ] 噪声底已测
- [ ] 四组对照（f16 / q8_0 / q4_0 / 最佳公开 fork 同档）
- [ ] KLD / PPL / same-top-p 三表
- [ ] 长上下文检索集（≥30 题，跨上下文档位）通过
- [ ] pp / tg / 编码开销三表
- [ ] 评测时关闭 deferred staging，且报告标注 FA 开关与注意力路径
- [ ] 逐层敏感度与保护策略的消融数据

**交付**
- [ ] 支持矩阵（后端 × 类型 × 组合 × head size）
- [ ] 环境开关表（默认值 + 语义 + 回滚方式）
- [ ] 已知限制清单（含不适用场景）
- [ ] “Tried and discarded” 记录
- [ ] 许可证来源登记表
- [ ] 引用全部带 `@sha` / arXiv 编号 + 抓取日期

### 附录 G：URL 索引（2026-12-05 全部返回 HTTP 200）

**上游与官方记录**

| 对象 | URL |
|---|---|
| 主仓库 | https://github.com/ggml-org/llama.cpp |
| PR #33534（量化 FA 头尺寸约束） | https://github.com/ggml-org/llama.cpp/pull/33534 |
| PR #33243（`Q2_0M` KV 类型） | https://github.com/ggml-org/llama.cpp/pull/33243 |
| Issue #33261（RFC `Q2_1`） | https://github.com/ggml-org/llama.cpp/issues/33261 |
| Issue #27330（CUDA graph + q8_0 KV 挂死） | https://github.com/ggml-org/llama.cpp/issues/27330 |

**Fork 仓库**

| 仓库 | URL |
|---|---|
| TurboQuant 原始 fork | https://github.com/TheTom/llama-cpp-turboquant |
| KTQ/VTQ 码本 + trellis | https://github.com/LL4nc33/llama-tq |
| TQ3_0 | https://github.com/unixsysdev/llama-turboquant |
| 半量化 Vulkan FA | https://github.com/tsuyu122/TurboQuant-Vulkan |
| TurboQuant + TriAttention | https://github.com/atomicmilkshake/llama-cpp-turboquant |
| TriAttention 镜像 | https://github.com/iamwavecut/llama-cpp-triattention |
| GSQ/Q8_0 + 多 slot + SSD KV | https://github.com/Aristo94/GSQHalo.cpp |
| Prism PQ2 | https://github.com/PrismML-Eng/llama.cpp |
| Vulkan + DFlash（trellis KV） | https://github.com/destroyor/llama-vulkan-dflash |
| Sprint 式学习型 KV（反面样本） | https://github.com/mickeyperlstein/llama-turbo |
| 有界显存稀疏 KV 服务 | https://github.com/zellige-ai/basinkv |
| TurboQuant fork（完成度未验证） | https://github.com/adamjen/llama-cpp-turboquant |
| per-layer DAQE（占位） | https://github.com/AndreTelles1988/llama.cpp-daqe |
| 低比特 KV CUDA 层 | https://github.com/Alperen012/TurboQuant |
| 压缩 key 的 fused attention | https://github.com/sophatvathana/turboquant.cpp |
| GSQHalo 血统 | https://github.com/halo-box/strix-llama.cpp |
| SSD KV 磁盘层来源 | https://github.com/rulith-dev/rulith-inference |

**关键原始文档（可直接阅读的一手材料）**

| 文档 | URL |
|---|---|
| KTQ/VTQ 全量技术文档 | https://raw.githubusercontent.com/LL4nc33/llama-tq/HEAD/docs/turboquant.md |
| 码本校准方法学 | https://raw.githubusercontent.com/LL4nc33/llama-tq/HEAD/docs/calibrating-ktq.md |
| TurboQuant KV 使用与后端矩阵 | https://raw.githubusercontent.com/TheTom/llama-cpp-turboquant/HEAD/docs/KV-cache-quantization.md |
| 半量化 Vulkan FA 报告 | https://raw.githubusercontent.com/tsuyu122/TurboQuant-Vulkan/HEAD/README.md |

**论文**

| arXiv | URL |
|---|---|
| 2402.02750 KIVI | https://arxiv.org/abs/2402.02750 |
| 2401.18079 KVQuant | https://arxiv.org/abs/2401.18079 |
| 2406.03482 QJL | https://arxiv.org/abs/2406.03482 |
| 2504.19874 TurboQuant | https://arxiv.org/abs/2504.19874 |
| 2502.02617 PolarQuant | https://arxiv.org/abs/2502.02617 |
| 2604.04921 TriAttention | https://arxiv.org/abs/2604.04921 |
| 2612.04275 CATR | https://arxiv.org/abs/2612.04275 |
| 2612.03029 Local Affine Quantization | https://arxiv.org/abs/2612.03029 |
| 2612.01389 GHA | https://arxiv.org/abs/2612.01389 |
| 2612.04377 Dovetail | https://arxiv.org/abs/2612.04377 |
| 2611.21216 MiSTiQ | https://arxiv.org/abs/2611.21216 |
| 2611.18652 MeltKV | https://arxiv.org/abs/2611.18652 |
| 2611.27901 QuantStream3D | https://arxiv.org/abs/2611.27901 |
| 2611.26334 TRQ | https://arxiv.org/abs/2611.26334 |
| 2611.10096 CoMixKV | https://arxiv.org/abs/2611.10096 |
| 2611.08363 StrataFlux | https://arxiv.org/abs/2611.08363 |
| 2611.05304 LoopVQ | https://arxiv.org/abs/2611.05304 |
| 2610.39853 dLLM KV 量化 | https://arxiv.org/abs/2610.39853 |
| 2610.33625 RAQ-MLA | https://arxiv.org/abs/2610.33625 |
| 2610.19605 PN-Mix | https://arxiv.org/abs/2610.19605 |
| 2610.18642 MultiAlloc | https://arxiv.org/abs/2610.18642 |
| 2610.15324 TempoKV | https://arxiv.org/abs/2610.15324 |
| 2610.14448 KV4-RL | https://arxiv.org/abs/2610.14448 |
| 2610.11214 RAM-Net | https://arxiv.org/abs/2610.11214 |
| 2610.10381 ResidualQuant | https://arxiv.org/abs/2610.10381 |
| 2610.07121 SoloQ | https://arxiv.org/abs/2610.07121 |

> 说明：上游“注意力旋转 PR #21038”仅见于 `TheTom` fork 文档转述，2026-12-05 因 GitHub API 速率限制未能独立核验其编号与状态，故本手册不给出链接；上游旋转的**代码位置**（`src/llama-graph.cpp` 的 `self_k_rot` / `self_v_rot` 与 `llama_mul_mat_hadamard`）已直接核验。

### 附录 H：本次复核记录（可追溯）

| 复核项 | 方法 | 结果 |
|---|---|---|
| 仓库存在性与 commit | `git ls-remote`（不占用 API 配额） | 19 个仓库成功取回 HEAD SHA；`ik_llama.cpp`、`Sani905/llama.cpp` 旧路径已不可访问（未纳入引用） |
| 上游 PR/Issue 内容 | GitHub API 抓取正文 | #33534、#33243、#33261、#27330 正文与数值已逐条摘录 |
| arXiv 编号与标题 | arXiv API `id_list` 批量查询 | 26 篇编号与标题全部核对（其中 PolarQuant 实际标题为 “Quantizing KV Caches with Polar Transformation”，纠正了 fork 文档中的二手表述） |
| 引用数值 | 与 fork 文档原文比对 | KLD 表、检索命中表、吞吐表、bpv 表均照录并标注来源；bpv 与字节数已重新验算 |
| 链接可达性 | `curl` 逐条 | 附录 G 共 52 条链接全部 HTTP 200 |
| 算术自洽 | 手工复算 | 修正了内存示例中的一个 32 倍量级错误（已按 `bytes/token = 层数 × KV头数 × head_dim × (bpv_K+bpv_V)/8` 重算），并把 `vtq3_v8` 的块字节数标注为“由标称 bpv 反推” |

---

## 12. 扩展：SeaVow Hyperion-preview——保留高质量、降低占用的系统化方向

> 本章是 2026-12-05 后的扩展研究，配套姊妹文档《SeaVow-Hyperion-preview-技术指导书.md》（下称《指导书》）。视角从"怎么做好一种格式"升级为"怎么组成一个系统"：**保留高质量、降低占用**不是单点技术，而是编码、补偿、调度三层能力的组合。

### 12.1 从 bpv 到 B_eff：把"占用"度量升级为系统级

本手册第 1 章的 **bpv** 是格式级指标（由块布局决定），适合格式间横向对比。SeaVow 引入的 **Effective Bits per Element（B_eff）** 把度量对齐到用户真正付的账：

```
B_eff = 8 × 实际总存储字节数 / KV 标量元素总数
```

与 bpv 的三个区别：

1. **计入全部开销**：scale、zero-point、metadata（trellis 的 start_state 等）、离群值通道（如 `vtq*_3` 每块 4 个 fp16）、残差级、对齐/补零、调度常驻（码本、profile、工作池）。本手册附录 A 的"块字节"只覆盖前三类——因此 **B_eff ≥ bpv 恒成立**，宣称 bpv=2.0 而实测 B_eff=2.6 时以 2.6 为准。
2. **含调度后果**：混合精度方案里，"平均位宽"必须按每层每头**实际选中**的档位加权，而不是按设计意图加权。llama-tq 的 `--tq-protect-layers` 就是典型：保护 8/24 层后实际 B_eff 显著高于名义 3.0 bpv（其文档同时给出名义 bpv 与分层后果，正是对的做法）。
3. **对账强制**：任何方案的宣称值必须与 `get_storage_size` 类实测入口对账 ±2%（本手册附录 A 的内存公式即此用途）。

**实践建议**：给评测流水线加一个 B_eff 审计步骤（成本≈0），所有表格同时报告 bpv 与 B_eff。这是第 6 章指标体系的超集，向后兼容。

### 12.2 "保留高质量、降低占用"的组合菜单

把第 4 章七条机制按"谁在省、省在哪"重新组织，可以看清组合空间。**高质量不是某个单一技术，而是"把预算花在刀刃上"的一组决策**：

| 层次 | 机制（本手册章节） | 省的是什么 | 保留的是什么 |
|---|---|---|---|
| **表示层** | 旋转 + 最优码本（M1）、向量量化/trellis（M2） | 同一失真下所需比特数 | 内积结构（Hadamard 域点积保 ⟨Q,K⟩） |
| **信息层** | 离群值分离（M3）、无偏尺度（M1） | 不为离群值浪费整块位宽 | 主信号方向的精确性（无偏尺度防整体收缩） |
| **分配层** | K/V 非对称、边界层/sink 保护（M4） | 敏感度低的部位 | 首层/末层/sink/大 GQA 的 K |
| **执行层** | 量化下沉进 FA（M5）、编码器吞吐与 staging（M6） | 反量化中间量与 shared memory | decode 带宽收益不被执行开销吃掉 |
| **系统层** | 评测纪律（M7） | — | 结论的边界条件（防止"省了字节、丢了结论"） |

**组合优先级**（依据本手册全部实测证据）：

1. **先分配后压缩**：同样的预算，"K 用 5.5bpv + V 用 2.5bpv"（llama-tq `ktq4_1/vtq2_1` 平均 4.0）在 K 敏感模型上远优于"K/V 都 4bpv"。分配层是免费的午餐，永远先做。
2. **先尺度后码本**：尺度搜索 + 无偏尺度的收益远大于码本重拟合（0.01–2.43% MSE，本手册 §3.2.6）；极低比特的成败取决于离群值与零点，而不是码本微调。
3. **先检索后 KLD**：K 侧压缩的唯一一票否决项是长上下文检索（0/36 教训）；KLD 只是必要条件。
4. **谱结构是新的低垂果实**：KV 的低秩 + 残差分解（详见 §12.3 的 eOptShrinkQ）提示了一条正交路线——**把"易量化部分"（低秩共享上下文）和"难量化部分"（per-token 残差）分开处理**，残差部分因坐标离域化天然适合无标定量化，从根上缓解离群值问题。

### 12.3 新增可核验论文速览（2025–2026，编号均经 arXiv API 核验）

| 论文 | 一句话思想 | 对本手册的增量 |
|---|---|---|
| `arXiv:2502.04420` **KVTuner** | 逐层 (K,V) 精度**配对**的离线敏感度搜索：Llama-3.1-8B 近无损 3.25-bit、Qwen2.5-7B 4.0-bit；吞吐比 KIVI-KV8 +21.25%；理论解释了 **K 通常比 V 更重要** | 把 M4 的"手工非对称"升级为可搜索的自动配置；与 M7 互补（其 intra-layer 剪枝 + inter-layer 聚类是敏感度画像的成本控制方案） |
| `arXiv:2607.01065` **GSRQ** | Gain-Shape K-means 修复欧氏质心收缩的角度失真；残差量化推 KV 到 sub-1-bit：LLaMA-3-8B **1-bit LongBench 11.34→33.54**（+22.20 pp over VQLLM） | 证明"多级残差 + 方向保持码本"是极低比特的正解；与 `ktq1_1` 0/36 的教训共同划定"纯 1-bit 不可行、残差化可行"的边界 |
| `arXiv:2604.18556` **GSQ** | Gumbel-Softmax 联合学习逐坐标网格分配 + 逐组 scale；对称网格 + 组量化保持**标量核兼容**，且可作用于 GGUF K-Quant 并投影回原格式 | 提供低档位网格质量的离线提升路径，且不破坏现有内核生态（与 M7 的兼容性纪律一致） |
| `arXiv:2605.00649` **RCO 路线** | 黎曼流形上的**精确**预算约束压缩（总字节 = B 的等式约束求解） | 预算分配从"搜索离散档位"升级为"精确约束求解"；与 KVTuner 互为粗/细两档 |
| `arXiv:2604.19157` **SAW-INT4** | System-Aware 4-bit KV：把分页布局、规则访存、融合 attention 等**真实 serving 约束**放进优化目标 | 印证 M5/M6 的观点：离线精度好不等于可部署；系统约束应进入算法设计而非事后适配 |
| `arXiv:2605.02905` **eOptShrinkQ** | KV = 低秩 shared context + per-token residual（spiked 随机矩阵模型）；最优奇异值收缩 + 残差用 TurboQuant 量化；**谱去噪后残差坐标离域，不再需要离群值处理与内积偏差校正** | 本手册 M3（离群值）在谱分解视角下的替代解；"低秩/残差能量比"同时是逐头敏感度的免费指标 |
| **apex-quant（APEX）** | `localai-org/apex-quant@d0d3a0e9235b`（MIT），全称 "APEX – Adaptive Precision for EXpert Models"：MoE 权重的张量角色分类（routed/shared/attention）+ 逐层精度梯度 + 敏感度扰动扫描（KL/GB 成本曲线 → 自动分配） | SeaVow 所称 APEX 的**已核验公开锚点**；边缘层敏感度实测曲线跨 15.3×；**原版针对 MoE 权重、不含 KV 算法**，迁移设计见《指导书》§6。注意与 `arXiv:2608.11688`（同名，专家预取主题）无关 |
| `KVTQ`（OpenReview `eZAlb8fX5y`） | 《KVTQ: Compressing the KV Cache to Hardware Efficient Ternary Digits by Fine-Grained Dynamic Quantization》：KV 三元化省空间且**大幅减少 attention 乘法** | 本手册 §4/《指导书》§4.2 免乘法推导的直接先例；**ICLR 2024 投稿被拒、未上 arXiv**，引用须注明"未通过同行评审"【C】 |

### 12.4 SeaVow 三技术扩展导览（详见《指导书》）

SeaVow Hyperion-preview 把上述思想收敛为三个正交组件，全部位于**默认关闭、双门槛激活、可随时回退**的实验壳内（不影响原版任何行为）：

| 组件 | 回答的问题 | 对应本手册机制 |
|---|---|---|
| **Ternary 多级残差编码** | 数据用什么形式保存（L2） | M1/M2/M3 的极限化：三元主干免乘法 QK + 多级残差 + Gain-Shape 码本 |
| **GSQ-RCO 预算器** | 固定显存预算下怎样分配最优（L3） | M4 的自动化：GSQ 离线学网格 + RCO 精确预算求解（KVTuner 为其离散先例） |
| **APEX 敏感度调度** | 哪里用多少精度（L3） | M4 的产品化：Layer×Head×K/V×区域的敏感度画像 → 档位表 |

三者经 `kv_alloc_table` + `kv_codec` 接口组合为 HAT-KV 融合架构；接口契约、失效条件、验收标准与 B_eff 审计流程见《SeaVow-Hyperion-preview-技术指导书.md》§2–§9。

**一句话总结本章**：保留高质量、降低占用的系统化路径是——**先用分配层（敏感度/预算）决定钱花在哪，再用表示层（旋转/残差/谱分解）决定每块钱怎么花，最后用执行层（融合内核/审计）保证账面收益落在真实推理上**。本手册第 4 章的七条机制在这一框架下各归其位，而不是互相竞争。

---

## 结语：集大成者的三条底线

1. **质量优先靠“正确的误差目标”，不是更激进的位宽。** 2-bit K 在真实检索任务上可以 0/36；trellis + 离群值 + 边界/sink 保护能让 4.6 bpv 达到 0.0066 KLD。**先对齐误差度量，再谈压缩。**
2. **fork 优于原版的根因是“专用化 + 工程纪律”，不是某个神秘算法。** 旋转、码本、trellis、离群值、混合精度、半量化内核各自都有明确代价与失效条件；把它们与**后端矩阵、逐比特一致性、评测口径、失败记录**组合起来，才是可交付的方案。
3. **每一条结论都必须带边界条件。** 模型族、head size、GQA ratio、上下文长度、后端、FA 开关、暂存开关——任何一项不同，结论就可能反转。本手册的所有数字都标了出处与条件，请照此引用，不要脱离条件复述。

> 复核建议：本手册基于 2026-12-05 的上游与生态快照，建议按季度复核上游 `master` 与头部 fork 的进展，并更新第 2、3、9 章与附录 C。

