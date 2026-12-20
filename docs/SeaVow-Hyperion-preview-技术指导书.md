# SeaVow Hyperion-preview 技术指导书

> **Ternary × GSQ-RCO × APEX：llama.cpp KV Cache 量化系统的三个可插拔扩展技术**
> 版本 v1.0 ｜ 基准日期 2026-12-05 ｜ 性质：**技术指导书（Design Guidance）**，非实施计划（不含排期与人员分配）
> 上游基线：`ggml-org/llama.cpp@a105b192467c`（master）｜ 姊妹文档：《KV上下文缓存量化研发指导手册.md》（下称"研发手册"）

---

## 0. 文档定位与三条铁律

### 0.1 本文档是什么、不是什么

| 是 | 不是 |
|---|---|
| 三个扩展技术（Ternary / GSQ-RCO / APEX）的技术设计指导 | 实施排期表、人员分工表 |
| 接口契约、数学基础、存储布局、失效条件、验收标准 | 可编译代码 |
| SeaVow 纲领的工程化落法 | 对上游行为的任何修改授权 |

### 0.2 三条铁律（优先级高于本文一切内容）

1. **不动原版**。llama.cpp 原生 KV Cache 类型（F16/BF16/Q8_0/Q5_1/Q5_0/Q4_1/Q4_0/IQ4_NL/FP8）、`--cache-type-k/-v` 语义、全部现有行为**零修改**。任何 Hyperion 代码不得改变未激活时的可观测行为。
2. **默认关闭**。Hyperion 全部能力处于 **Hyperion-preview 计划**之下：编译期不开启则不进库，运行期不显式激活则不生效。不存在"顺手带上"的路径。
3. **可回退、可对照**。任何层、任何 Head、任何时刻都可以回退到原生类型；每个技术开关独立，允许"只开一个技术"做对照实验。

### 0.3 证据纪律（与研发手册一致）

- 引用格式：`arXiv:XXXX.XXXXX` / `owner/repo@sha`，抓取日期 2026-12-05。
- 本文档所有公开论文编号与标题已通过 arXiv API 逐一核验（见附录 B）。
- **未能核验的术语按内部口径处理并显式标注**，不得伪装成已发表工作。

---

## 1. 项目纲领：一句话与四个原则

### 1.1 核心一句话

> **以 llama.cpp 原生 KV Cache 为基础，构建一套模块化、可组合、自适应的 KV Cache 量化系统，在尽可能保持模型推理质量的前提下，实现实际内存占用与推理性能的综合最优。**

### 1.2 四个原则

1. **质量优先**：尽可能保留原始 KV Cache 的信息与模型能力。
2. **占用优化**：降低 KV Cache **实际**存储成本，而非理论低比特。
3. **性能兼顾**：量化、反量化与调度的开销不得抵消内存收益。
4. **技术融合**：量化、误差补偿、精度分配技术自由组合（如 TurboQuant + Residual + Mixed Precision + Fused Attention）。

### 1.3 关键指标：Effective Bits per Element（B_eff）

研发手册第 1 章的 **bpv** 是**格式级**指标（由块布局决定）；SeaVow 的 **B_eff** 是**系统级实测**指标：

```
B_eff = 8 × 实际总存储字节数 / KV 标量元素总数
```

**必须计入的全部项**（缺一即无效）：

| 计入项 | 说明 | 常见漏算 |
|---|---|---|
| 主数据 | 索引/码本索引/三元码 | — |
| Scale | 每块/每组 scale | 忘记 3bit 组的 2 字节 scale |
| Zero point / 偏置 | 仿射量化的 m、通道偏置 | Local-Affine 类方法的减偏置 |
| Metadata | start_state、编码长度、稀疏索引 | trellis 的 16bit start_state |
| Outlier | 离群值通道（fp16） | `vtq*_3` 每块 4 个 fp16 |
| Residual | 残差级编码 | 多级残差每级的 scale |
| 对齐填充 | 块对齐、head 补零 | head=40/64 时补零 |
| 调度开销 | 每层精度表、码本常驻 | 码本显存、profile 文件 |

**B_eff 与 bpv 的关系**：`B_eff ≥ bpv`（B_eff 是含全部开销后的地板之上的实测值）；格式宣称 bpv=2.0 而实测 B_eff=2.6 时，以 2.6 为准。

### 1.4 Pareto 三实验（验收的唯一标准形态）

| 实验 | 固定量 | 比较量 | 结论形态 |
|---|---|---|---|
| E1 质量固定 | KLD/PPL/检索命中 | B_eff + 吞吐 | "同质量下谁的占用最低" |
| E2 占用固定 | B_eff | 质量 | "同占用下谁的质量最高" |
| E3 综合最优 | — | 质量 × 占用 × 速度 | Pareto 前沿图 |

**指导原则（不变）**：不为创造更低 bit 的格式而研发，而为**相同质量下占用更低、相同占用下质量更高**而研发。

### 1.5 "保留高质量、降低占用"的组合逻辑（与研发手册 §12 同源）

高质量不是某个单一技术，而是"把预算花在刀刃上"的一组决策。研发手册第 4 章的七条机制（M1–M7）按"谁在省、省在哪"重新组织，构成 SeaVow 三层架构的机理依据：

| 层次 | 机制（研发手册章节） | 省的是什么 | 保留的是什么 | 落到 SeaVow 哪一层 |
|---|---|---|---|---|
| **表示层** | 旋转 + 最优码本（M1）、向量量化/trellis（M2） | 同一失真下所需比特数 | 内积结构（Hadamard 域点积保 ⟨Q,K⟩） | L2 Codec（TurboQuant/Ternary） |
| **信息层** | 离群值分离（M3）、无偏尺度（M1） | 不为离群值浪费整块位宽 | 主信号方向的精确性 | L2 Codec + 谱分解（eOptShrinkQ 路线） |
| **分配层** | K/V 非对称、边界层/sink 保护（M4） | 敏感度低的部位 | 首层/末层/sink/大 GQA 的 K | L3（APEX + GSQ-RCO） |
| **执行层** | 量化下沉进 FA（M5）、编码器吞吐与 staging（M6） | 反量化中间量与 shared memory | decode 带宽收益不被执行开销吃掉 | 统一 Attention Backend |
| **系统层** | 评测纪律（M7） | — | 结论的边界条件 | §9 评价体系 + B_eff 审计 |

**组合优先级（四条，均有实测证据支撑）**：

1. **先分配后压缩**：同样的预算，"K 用 5.5bpv + V 用 2.5bpv"（`llama-tq` `ktq4_1/vtq2_1` 平均 4.0）在 K 敏感模型上远优于"K/V 都 4bpv"。分配层是免费的午餐，永远先做——这正是 SeaVow 把 L3 放在 L2 之前设计的原因。
2. **先尺度后码本**：尺度搜索 + 无偏尺度的收益远大于码本重拟合（0.01–2.43% MSE，研发手册 §3.2.6）；极低比特的成败取决于离群值与零点，而不是码本微调。
3. **先检索后 KLD**：K 侧压缩的唯一一票否决项是长上下文检索（0/36 教训）；KLD 只是必要条件。所有 SeaVow 验收沿用此序。
4. **谱结构是新的低垂果实**：KV 的低秩 + 残差分解（`arXiv:2605.02905` eOptShrinkQ）是 M3（离群值）的替代解——把易量化的低秩共享上下文与坐标离域的 per-token 残差分开处理，从根上缓解离群值问题；"低秩/残差能量比"同时是 APEX 逐头敏感度的免费指标。

**新增论文对本体系的增量**（核验状态见附录 B）：

- **KVTuner**（`2502.04420`）：把 M4 的"手工非对称"升级为可搜索的逐层 (K,V) 配对配置；其剪枝+聚类同时是敏感度画像的成本控制方案。
- **GSRQ**（`2607.01065`）+ `ktq1_1` 0/36 教训：共同划定"纯 1-bit 不可行、多级残差化可行"的边界——Ternary 设计的直接依据。
- **GSQ**（`2604.18556`）：低档位网格质量的离线提升路径，且保持标量核兼容（与研发手册 M7 的兼容性纪律一致）。
- **RCO 路线**（`2605.00649`）：预算分配从离散档位搜索升级为精确约束求解。
- **SAW-INT4**（`2604.19157`）：印证 M5/M6——离线精度好不等于可部署，系统约束（分页、规则访存、融合 attention）应进入算法设计。

---

## 2. Hyperion-preview 激活机制（"不影响原版"的具体保证）

> 本章是全部扩展的**安全壳**。设计目标是：一个不知道 Hyperion 存在的用户，使用行为与原版 llama.cpp 完全一致。

### 2.1 双门槛激活

```
门槛 1（编译期）:  cmake -B build -DGGML_HYPERION_PREVIEW=ON
                  → 未开启：Hyperion 目标文件不参与编译，库里不存在相关符号

门槛 2（运行期）:  --hyperion-preview on          （或 env GGML_HYPERION_PREVIEW=1）
                  → 未传入：运行时拒绝进入任何 Hyperion 路径
                  → 双门槛都过：进入 preview，且每个子特性仍需独立开关
```

### 2.2 运行期接口（仅示意，`--cache-type-k/-v` 官方参数保持原义不动）

```bash
# 原生路径（永远可用，零改动）
--cache-type-k q8_0 --cache-type-v q5_1

# Hyperion-preview 路径（必须先 --hyperion-preview on）
--hyperion-preview on
--cache-type-k turbo3 --cache-type-v ternary        # L2 新格式（示意，非上游参数）
--kv-quant-mode adaptive                             # L3 自适应调度
--kv-memory-budget 4096                              # 预算约束（MiB）
--kv-quant-policy apex-gsq-rco                       # 策略组合选择
```

### 2.3 未激活状态的零差异保证（检查表）

| 检查项 | 保证 |
|---|---|
| `get_all_kv_cache_types()` 输出 | 与上游逐字节一致（Hyperion 类型不进列表） |
| `llama-bench -ctk/-ctv` 支持类型 | 与上游一致；传 Hyperion 类型报 `unsupported cache type` |
| 显存占用 | 无额外常驻（码本、profile、工作池均不分配） |
| 启动日志 | 无 Hyperion 字样 |
| `test-backend-ops` | 原有用例集合与结果一致 |
| GGUF 兼容 | 不引入新元数据键；不改变读写路径 |

### 2.4 激活状态的行为纪律

1. **不支持组合显式报错**，绝不静默回退（研发手册陷阱 22/32 的教训）。
2. **版本显式**：日志输出 `hyperion-preview vX.Y (commit)`；preview 期内 API 可破坏性变更，不提供兼容承诺。
3. **逐层回退**：任意层可指定回退原生类型；`--hyperion-preview off`（或不传）立即回到纯原生，已有会话按原生语义重建。
4. **实验性标注**：所有文档与 `--help` 输出中，Hyperion 选项一律带 `[HYPERION-PREVIEW, experimental]` 前缀。

### 2.5 代码隔离布局（指导性约定）

```
ggml/src/ggml-hyperion/          # 全部新内核与新格式（独立 CMake target）
ggml/include/ggml-hyperion.h     # kv_codec 接口与类型注册
src/hyperion/                    # llama 层集成：调度器、预算器、profile 加载
common/hyperion-arg.cpp          # CLI/env 解析（独立文件，arg.cpp 只留一个分派点）
```

上游文件中允许的改动上限：**新增 `#include` + 一个显式开关分派点**（形如 `if (hyperion_enabled) return hyperion_dispatch(...);`）。除此之外不得触碰上游函数体。

---

## 3. Unified KV Quantization Engine：三层架构

### 3.1 架构总览

| 层 | 名称 | 成员 | 关键约束 |
|---|---|---|---|
| **L1** | 原生量化层 | F16/BF16/Q8_0/Q5_1/Q5_0/Q4_1/Q4_0/IQ4_NL/FP8 | **零修改**；上游 PR 在途能力（SWA 层独立 K/V 类型等）继续由上游演进，Fork 跟进 |
| **L2** | 高级量化层（KV Codec） | TurboQuant/Hadamard、Ternary 多级残差、Residual Quantization、Sparse V、GSQ 学习网格 | 可插拔；不覆盖原生实现；逐层可与 L1 混用 |
| **L3** | 自适应调度层 | APEX 敏感度、GSQ-RCO 预算、Layer/KV Adaptive、Memory Budget | 只产出"配置表"，不碰内核 |

**统一 Attention Backend**：L1 走上游原生内核；L2 各 Codec 自带压缩域内核；两条路径不混跑同一层的同一个 op。

### 3.2 为什么不把新格式硬塞进 `ggml_type`

| 技术 | 是纯数据格式吗 | 原因 |
|---|---|---|
| Q8_0 / Q4_0 | 是 | 块布局 + scale 即全部 |
| TurboQuant/Hadamard | 不完全是 | 依赖旋转域与 Q 侧配合，是"格式 + 变换"复合体 |
| Ternary 多级残差 | 不完全是 | 多级编码与注意力算法（免乘法 QK）绑定 |
| GSQ | 不是 | 离线学习过程，产物才是网格参数 |
| RCO / APEX | 不是 | 纯调度策略，无数据格式 |

结论：**编码类**技术可注册为"运行时-only 的 ggml 类型"（参照 TurboQuant fork 的 turbo2–6 先例：只在运行时使用、不进 GGUF），**学习/调度类**技术走独立 `kv_codec`/策略接口。`ggml_type` 只留给"块布局自描述"的编码。

### 3.3 `kv_codec` 接口契约（示意）

```cpp
struct kv_codec {
    // 生命周期
    int      (*init)  (const kv_codec_ctx*);      // 分配工作区、装载码本
    void     (*free)  (kv_codec_ctx*);

    // 编码（写入 KV cache 时调用；必须 CUDA graph 安全：无主机同步、无动态分配）
    ggml_tensor* (*encode_k)(kv_codec_ctx*, ggml_tensor* k_rot, int il);
    ggml_tensor* (*encode_v)(kv_codec_ctx*, ggml_tensor* v_rot, int il);

    // 解码（GET_ROWS / 落盘 / 复用路径）
    ggml_tensor* (*decode_k)(kv_codec_ctx*, ggml_tensor* packed, int il);
    ggml_tensor* (*decode_v)(kv_codec_ctx*, ggml_tensor* packed, int il);

    // 压缩域注意力（可选能力；未提供时回退到 decode + 原生 attention）
    bool     (*supports_compressed_attention)(void);
    ggml_tensor* (*build_attention)(kv_codec_ctx*, const kv_attn_args*);

    // 账目（B_eff 审计用）
    size_t   (*get_storage_size) (const kv_codec_ctx*, int il);
    size_t   (*get_metadata_size)(const kv_codec_ctx*, int il);
    float    (*get_bpe)          (const kv_codec_ctx*, int il);   // 该层实测 B_eff
};
```

**接口纪律**：
- `encode_*` 与 `decode_*` 必须在后端间逐比特一致（研发手册 §8.2 的 CPU/CUDA 一致性要求）。
- `build_attention` 缺席的 Codec 仍可用（回退路径保证可用性），但**吞吐数据必须按回退路径如实报告**。
- `get_bpe` 是 B_eff 审计的强制入口：任何 Codec 的宣称值必须与 `get_storage_size` 实测对账（±2%）。

---

## 4. 技术指导书 A：Ternary（多级残差三元编码）

### 4.1 定位

**KV 底层编码格式**，回答"数据用什么形式保存"。目标不是把 llama.cpp 变成 1.58-bit 模型引擎，而是把 KV Cache 的表示推向 sub-2-bit 有效位宽（B_eff 计），同时保留检索质量。

### 4.2 数学基础：三元表示的注意力改写

设 K 量化为三元码 `K ∈ {-1, 0, +1}`（带逐组 scale `s`），则：

```
QK^T = Σ_i Q_i·K_i·s = s·( Σ_{K_i=+1} Q_i − Σ_{K_i=−1} Q_i )
```

即 **乘法退化为按符号分段求和**。这是三元路线在内核层面的独特价值：QK 计算从乘加链变为加减 + 一次 scale，理论上显著降低 decode 期 QK 的算力与访存。

### 4.3 已知证据边界（必须先读）

| 证据 | 结论 | 对设计的约束 |
|---|---|---|
| 研发手册 `LL4nc33/llama-tq@75395340608e` 实测 | `ktq1_1`/`vtq1_1`（1bit 码本）KLD 4.36，**长上下文检索 0/36**【B】 | **纯 1-bit / 纯三元直接用于 K 不可行**；必须多级残差或更高位宽档位 |
| `arXiv:2607.01065` GSRQ【A】 | Gain-Shape 残差量化在 LLaMA-3-8B 上 **1-bit LongBench 11.34 → 33.54**（+22.20 pp over VQLLM） | 多级残差 + 方向保持码本可将 sub-1-bit 拉回可用区间 |
| `arXiv:2607.01065` 机理 | 欧氏 K-means 质心平均引发**质心收缩**，削弱角度保真 | 码本学习必须改用 Gain-Shape K-means（方向保持） |
| `KVTQ`（OpenReview `eZAlb8fX5y`，ICLR 2024 投稿**被拒**）【C】 | 全称《KVTQ: Compressing the KV Cache to Hardware Efficient Ternary Digits by Fine-Grained Dynamic Quantization》；摘要确认三元化 KV 不仅省空间，还**大幅减少 attention 块的乘法**，超低位宽下可保持模型质量 | 本指导书 §4.2 免乘法推导的直接先例；**引用必须注明"未通过同行评审"**（venueid = `ICLR.cc/2024/Conference/Rejected_Submission`，未上 arXiv） |

### 4.4 设计要点

1. **多级残差结构（核心）**：
   ```
   K = s₀·T₀ + r₁；   T₀ ∈ {-1,0,+1}^d        ← level-0 三元主干
   r₁ = s₁·T₁ + r₂；   T₁ ∈ {-1,0,+1}^d        ← level-1 三元残差（可选）
   r₂ = fp16 / 低bit 标量残差                    ← level-2 尾部（按层/按头开关）
   ```
   - level 数按层配置（L3 调度层决定）；**至少 level-0 + fp16 尾部**作为可用档位。
   - QK 计算可用两级展开：`s₀·(Σ±Q_i) + ⟨r₁_dequant, Q⟩`，第二项用普通点积。
2. **分组粒度**：K 采用 **per-channel 分组**（通道间能量极不均衡，研发手册 M3），V 采用 **per-token 分组**（KIVI 思路，`arXiv:2402.02750`【A】）。
3. **scale 结构**：每通道（K）/每 token（V）一个 fp16 scale + 一个 8bit 零点偏置（KV 非零中心，仿射必须，见研发手册 §7.1 第 11 条）。
4. **码本学习**：残差级码本用 **Gain-Shape K-means**（GSRQ），禁止直接使用标准 K-means。
5. **三元码生成**：逐通道对称阈值 `Δ`（如 `abs > Δ·s → ±1`），阈值由离线 profile 或实时统计给出；**不要**用全局固定阈值。
6. **V 侧稀疏三元**：V 的 per-token 分布更集中，允许"level-0 三元 + 跳零累加"（attention 输出累加时跳过 0 元素）。

### 4.5 存储布局草案与 B_eff 账（示意，以 level-0 + fp16 尾部、d=128 为例）

| 字段 | 大小 | 说明 |
|---|---|---|
| 三元码 L0 | 128 × 2bit = 32 B | 每元素 2bit（-1/0/+1 需 2bit） |
| L0 scale（per-channel） | 2 B | fp16 |
| L0 零点 | 1 B | int8 仿射 |
| 尾部残差（fp16，稀疏跳零） | ≈ 20–40 B | 稀疏率由实测决定，**必须实测后填账** |
| metadata | 2 B | 块长/级别标记 |
| **合计** | ≈ 57–77 B / 128 元素 | **B_eff ≈ 3.6–4.8** |

> 注：此账说明"1.58-bit"只是主干的理论码率；**系统级 B_eff 预计落在 3.5–5 之间**。立项时禁止用"1.58-bit"对外表述，统一用 B_eff。

### 4.6 内核思路

- **QK 免乘法**：对每个 query，先按 `+1/−1` 分段求和（两次归约），再乘 scale 加残差点积。适配 CUDA：每 warp 负责一个 K 行的符号归约；Q 预先按块载入寄存器/shared。
- **PV 跳零**：`Σ_i p_i·V_i` 中 `T=0` 的元素跳过，稀疏率越高收益越大；不足时回退 dense。
- **graph 安全**：分段归约的临时 buffer 全部预分配（§3.3 契约）。

### 4.7 失效条件与验收标准

**失效条件**（出现任一即不得进入默认档位）：
1. 检索命中率低于同 B_eff 的 `q4_0` 基线（研发手册 §6.4 检索集）。
2. level-2 残差稀疏率 < 50% 时 B_eff 超过 `q4_0`（4.5）——此时该层应回退原生。
3. 长上下文（≥32K）输出出现系统性复读/漂移。

**验收标准**：
- [ ] 同 B_eff 下 KLD ≤ `q4_0/q4_0` 的 50%（研发手册基线 0.030 @4.5bpv → 目标 ≤0.015 @同 B_eff）
- [ ] 检索命中 ≥ `q8_0/q8_0` 水平（31/36 参照）
- [ ] decode 吞吐 ≥ 同 B_eff 基线的 90%，或明确报告"免乘法 QK 收益 > 残差开销"的分解数据
- [ ] B_eff 实测与 §4.5 账目对账 ±2%

---

## 5. 技术指导书 B：GSQ-RCO（学习网格 + 精确预算分配）

### 5.1 定位

**预算优化系统**，回答"每部分数据分配多少精度、用什么网格"。它**不是编码格式**——产物是网格参数与配置表，编码本身仍走 L1/L2。

### 5.2 两个组件

| 组件 | 公开锚点 | 核心机制 |
|---|---|---|
| **GSQ**（Gumbel-Softmax Quantization） | `arXiv:2604.18556`【A】，代码 `IST-DASLab/GSQ`（已核验可访问） | 用 Gumbel-Softmax 松弛**联合学习 per-coordinate 网格分配与 per-group scale**；对称网格 + 组量化，**保持与现有标量推理核兼容**；可作用于 GGUF K-Quant 并投影回原格式 |
| **RCO**（Riemannian Constrained Optimization） | `arXiv:2605.00649`《Model Compression with Exact Budget Constraints via Riemannian Manifolds》【A】（按标题与机制匹配；GSQ 论文摘要未直接提及 RCO，二者组合属 SeaVow 集成设计） | 在**精确等式预算约束**（总字节 = B）下求解逐张量/逐层位宽分配 |

> 引用纪律：对外表述用"GSQ（arXiv:2604.18556）+ 预算约束优化（arXiv:2605.00649 一类方法）"，**不要**杜撰"GSQ-RCO 已有联合论文"。

### 5.3 迁移到 KV Cache 的三大改造（SeaVow 核心论点）

1. **优化目标改写**：权重量化优化"模型输出误差"；KV 量化必须优化 **attention 分数 → softmax → 输出/检索质量** 的端到端误差。
   - 可操作形式：损失 = `α·KLD(token 分布) + β·检索命中损失 + γ·PPL 增量`，其中 KLD 为主项（研发手册 §6.1 主指标）。
2. **离线/运行时分工（硬约束）**：
   - **GSQ 网格学习 = 离线**（校准阶段，GPU 训练式流程；绝不允许在 token 生成时训练量化器）。
   - **RCO = 启动时/运行时轻量**：只做"给定预算 B → 输出逐层位宽表"的求解，复杂度 O(n_layer × n_group)，毫秒级。
3. **校准数据覆盖长上下文与检索场景**：纯 wikitext 校准会系统性低估 K 敏感度（gpt-oss 类模型教训，研发手册 M4）。校准集必须包含 needle/复制/长程推理样本。

### 5.4 与 KVTuner 的关系（先例与升级）

`KVTuner`（`arXiv:2502.04420`【A】，代码 `cmd2001/KVTuner`）已证明：
- 逐层 (K,V) 精度**配对搜索**有效：Llama-3.1-8B 近无损 3.25-bit、Qwen2.5-7B 需 4.0-bit；吞吐比 KIVI-KV8 +21.25%；
- **K 通常比 V 更重要**（理论分析 + 实测一致，与研发手册 M4 互证）；
- 用 intra-layer 剪枝 + inter-layer 聚类压缩搜索空间，**离线搜索 + 在线直接用配置**。

GSQ-RCO 相对 KVTuner 的升级点：KVTuner 是离散档位搜索（硬件友好粒度），RCO 是**精确预算约束下的连续分配**（预算紧张时收益更大）；GSQ 补上"每个位宽档的最优网格"，使低档位失真更小。**三者是搜索空间（RCO）× 网格质量（GSQ）× 搜索成本（KVTuner 剪枝/聚类思想）的正交组合。**

### 5.5 运行时预算分配器接口（示意）

```cpp
struct kv_budget_solver {
    // 输入
    const kv_sensitivity_profile* prof;   // 逐层/逐head敏感度（APEX 产物，§6）
    size_t                        budget; // 总预算（字节）
    // 输出：逐层逐组件位宽表（离散档位，来自 GSQ 网格库）
    // 档位集合 = {f16, q8_0, q5_1, q4_0, tq3, tq2, ternary_l0, ternary_l0+l1, ...}
    kv_alloc_table (*solve)(const kv_budget_solver*, size_t budget);
};
```

**约束**：
- 档位集合必须**包含原生类型**（f16/q8_0/q4_0…），保证任何层可零成本回退（§0.2 铁律 3）。
- 分配结果必须是**离散档位表**，不引入运行时精度渐变（硬件友好 + 可复现）。
- 求解失败（预算不可行）时显式报错并给出最小可行预算。

### 5.6 失效条件与验收标准

**失效条件**：
1. 校准集与部署分布偏移（例如用短文本校准、部署长上下文检索）→ 分配质量崩坏；必须强制校准场景覆盖（§5.3-3）。
2. 运行时做任何梯度计算 → 违反设计，直接否决。
3. 档位表不含原生类型 → 违反回退铁律。

**验收标准**：
- [ ] 同预算下，GSQ-RCO 分配的检索命中 ≥ KVTuner 风格均匀降档基线
- [ ] 预算 ±10% 变化时分配表平滑变化（无震荡）
- [ ] 求解耗时 ≤ 100 ms（万级层数×组数规模）
- [ ] 分配表可导出为 JSON profile、可人工覆写（可解释、可审计）

---

## 6. 技术指导书 C：APEX（敏感度感知精度调度）

### 6.1 定位与来源声明

**全局精度调度器**，回答"哪里用多少精度"。按 SeaVow 内部定义：吸收 LocalAI APEX（Adaptive Precision for eXperts 风格）的思想——**边缘层更敏感、中间层可更激进、组件角色决定精度**，原版针对 MoE 权重，迁移到 KV Cache 的层/Head/K/V 组件。

> **证据声明（必须随文档传播）**：APEX 的公开锚点已核验——`localai-org/apex-quant@d0d3a0e9235b`（MIT），全称 **"APEX – Adaptive Precision for EXpert Models"**，是面向 llama.cpp 的 MoE 感知混合精度量化配方：按**张量角色**（routed expert / shared expert / attention）分类 + **逐层精度梯度**（边缘层高精度、中间层激进压缩），五档位从 21.3 GB（I-Quality）到 12.2 GB（Mini），产出 stock llama.cpp 可直接运行的 GGUF。**原版针对 MoE 权重，不含 KV Cache 量化算法**——这正是本指导书做迁移设计的前提。注意：arXiv 同名论文《APEX: Adaptive Expert Prefetching for Memory-Efficient Edge MoE Inference》（`arXiv:2608.11688`）主题为**专家预取**，与本项目无关；OpenReview 与 arXiv 均无 APEX 精度分配的对应论文（其方法记录在仓库内与 SENSITIVITY.md 等技术文档中）。

### 6.2 技术内核的可核验锚点

| 锚点 | 公开来源 | 提供的能力 |
|---|---|---|
| **张量角色 × 层位置敏感度（APEX 原版）** | `localai-org/apex-quant@d0d3a0e9235b`【B】 | routed/shared/attention 角色分类 + 逐层精度梯度（边缘 Q6_K、中间 IQ2_S–Q5_K）；**扰动扫描工具**（`generate_sensitivity_configs.py` 测每张量组 KL/GB 成本曲线，`generate_opt_config.py` 转为分配）——本指导书 APEX→RCO 接口的原型；实测敏感度曲线跨 15.3×，FFN 边缘层每字节成本为中间层 2.63× |
| 层敏感度理论 | `KVTuner`（`arXiv:2502.04420`）【A】 | 注意力模式与 KV 量化误差的层间相关性分析；**K 比 V 重要**的理论解释 |
| 敏感度搜索成本控制 | `KVTuner` intra-layer 剪枝 + inter-layer 聚类【A】 | 大模型上敏感度画像的可行成本 |
| 谱结构敏感度 | `eOptShrinkQ`（`arXiv:2605.02905`）【A】 | KV 分解为低秩 shared context + per-token residual；**低秩能量占比可作逐头敏感度指标**（spike 强、低秩占比高的 head 对量化更敏感/更不敏感，需实验标定方向） |
| 残差能量敏感度 | `GSRQ`（`arXiv:2607.01065`）【A】 | 残差能量谱决定残差级数分配 |
| 离群通道敏感度 | 研发手册 M3（`llama-tq` 实测：单通道占 27–87% `‖k‖²`）【B】 | 通道级敏感度画像 |

### 6.3 调度矩阵（APEX 的输出形态）

```
敏感度画像 S[layer][head][{K,V}][region]      ← region ∈ {sink, 近端, 远端}
        ↓
策略规则（可解释、可人工覆写）：
  - 边缘层（首 2–4 层、末 1–2 层）：K 升至 q8_0，V 至少 q4_0
  - sink region（前若干 token 的 V）：保持 f16
  - 高 spike head（谱敏感度 Top-k）：K 提高档位或保留离群通道
  - 中间层低敏感段：三元 L0 / turbo2 档位
  - K/V 非对称：同层允许 K=5.5bpv、V=2.5bpv
        ↓
输出：kv_alloc_table（与 GSQ-RCO 同一数据结构）
```

**APEX 与 GSQ-RCO 的分工**：APEX 产出**敏感度先验**（连续分数），RCO 在**精确预算**下把先验转成离散档位表。APEX 可以独立工作（无预算约束时给规则档位表），RCO 也可以独立工作（均匀敏感度时退化为预算均分）。

### 6.4 与现有机制的复用映射（不重写，只调度）

| 已有机制 | 位置 | 在 APEX 中的角色 |
|---|---|---|
| draft 模型独立 cache 类型 | 上游 `--spec-draft-type-k/-v` | APEX 动作词汇之一（草稿 K/V 精度可被策略下调） |
| SWA 层独立 K/V 类型 | 上游在途 PR（研发手册 §3.1） | APEX 的"层类型"输出直接复用该接口 |
| 边界层保护 | `llama-tq --tq-protect-layers`【B】 | APEX 规则的特例（边缘层升档） |
| sink 保护 | `llama-tq --tq-protect-sinks`、`KV4-RL`（`arXiv:2610.14448`）【A】 | APEX region 策略的特例 |
| 大 GQA 自动非对称 | `TheTom TURBO_AUTO_ASYMMETRIC`【B】 | APEX K/V 非对称规则的特例 |
| Boundary V 自适应 | `TheTom TURBO_LAYER_ADAPTIVE mode 7`【B】 | APEX 层策略的特例 |

**设计含义**：APEX 不新增底层机制，它是把上述散落的"手工策略"统一为**一个可学习、可覆写、可审计的调度器**。

### 6.5 失效条件与验收标准

**失效条件**：
1. 敏感度画像在部署分布上失效（同 §5.6-1）。
2. 策略不可解释（无法回答"为什么这层用 2bit"）→ 不可发布。
3. 调度器本身成为吞吐瓶颈（目标：单次分配 ≤100 ms，解码期零开销）。

**验收标准**：
- [ ] 同预算下 APEX+RCO 分配优于均匀降档与 KVTuner 风格搜索（检索 + KLD 双指标）
- [ ] 敏感度画像跨模型可迁移性有数据（同族模型画像复用 vs 重算）
- [ ] 人工覆写接口生效（覆写任一层档位后行为立即改变）

---

## 7. 三技术融合：Hybrid Adaptive Ternary KV（HAT-KV）

### 7.1 融合流水线

```
            ┌─────────────────────────────────────────────────────────┐
            │  APEX 敏感度画像（逐层/逐head/逐组件/逐区域）              │
            └───────────────────────┬─────────────────────────────────┘
                                    ↓
            ┌─────────────────────────────────────────────────────────┐
            │  RCO 预算求解（精确字节预算 → 离散档位表 kv_alloc_table）  │
            └───────────────────────┬─────────────────────────────────┘
                                    ↓
            ┌─────────────────────────────────────────────────────────┐
            │  GSQ 网格库（离线学习好的各档位最优网格，按档位取用）        │
            └───────────────────────┬─────────────────────────────────┘
                                    ↓
            ┌─────────────────────────────────────────────────────────┐
            │  Ternary/RQ 编码（L2 Codec 按档位执行多级残差编码）         │
            └───────────────────────┬─────────────────────────────────┘
                                    ↓
            ┌─────────────────────────────────────────────────────────┐
            │  Fused Attention（压缩域读取：三元归约 QK + 跳零 PV）       │
            └─────────────────────────────────────────────────────────┘
```

### 7.2 融合的核心思想（不变式）

> **不应先决定 KV 用几 bit 再想办法保证质量；而应先分析信息的重要性，再决定每一部分 KV 用什么表示方式。**

工程化表述：`kv_alloc_table` 的每一格（层 × head × K/V × 区域）都是**独立决策**，且决策依据（敏感度分数、预算、档位、网格）全部可导出、可覆写、可审计。

### 7.3 研发顺序逻辑（按依赖关系，非排期）

| 顺序 | 工作 | 依赖 | 交付判据 |
|---|---|---|---|
| 1 | Ternary + 多级残差 Codec（含 Gain-Shape 码本） | 无 | 同 B_eff 下 KLD/检索达 §4.7 标准 |
| 2 | APEX 敏感度画像器（Layer/Head/K/V/region） | 1 的 B_eff 审计入口 | 画像可复算、可导出 |
| 3 | RCO 预算求解器 + kv_alloc_table | 2 | §5.6 验收 |
| 4 | GSQ 网格库 + 融合 Attention Kernel | 1、3 | E3 Pareto 前沿优于基线 |

> 此顺序与"简单加一个 `--cache-type-k ternary` 选项"的本质区别：后者是加格式，前者是造**引擎**（多种编码算法 + 自动精度分配 + 专用 Attention Kernel 的 KV Cache 引擎）。

### 7.4 HAT-KV 的定位声明

HAT-KV 是 **SeaVow 设想中的下一代 KV Cache 架构，不是现成项目**。对外沟通时必须使用该表述；三个组件各自可独立交付（Ternary Codec、APEX 调度器、GSQ-RCO 预算器），融合架构按 §7.3 依赖顺序渐进形成。

---

## 8. 与 llama.cpp 的集成纪律（"不影响原版"的实施细则）

### 8.1 改动隔离

| 层面 | 规则 |
|---|---|
| 目录 | 新代码全部进 `ggml/src/ggml-hyperion/`、`src/hyperion/`、`common/hyperion-arg.cpp`（§2.5） |
| 上游文件改动上限 | 仅 `#include` + 一个显式开关分派点；不得修改上游函数体 |
| 类型注册 | Hyperion 类型**不进** `get_all_kv_cache_types()`；由 Hyperion 自身解析器处理 `--cache-type-k turbo3/ternary` 之类取值（preview 开启时） |
| ggml_type 枚举 | 编码类格式如需 ggml 类型，用**运行时-only 注册**（不进 GGUF、不进上游类型列表）；调度/学习类技术禁止进入类型系统（§3.2） |

### 8.2 逐层混合与回退

- `kv_alloc_table` 的档位集合**永远包含原生类型**；任何层可单独指定 `f16/q8_0/q4_0/...`。
- 混合层（如 L1 的 q8_0 K + L2 的 ternary V）走各自的 Attention 路径，禁止为省事把两者塞进同一内核分支。
- 回退测试必须自动化：任意 `kv_alloc_table` 中将任一层改为原生类型后，行为必须正确（类型边界处的 batch/列存取正确性）。

### 8.3 测试矩阵（最小集）

| 测试 | 内容 | 通过标准 |
|---|---|---|
| 原版回归 | 不开 preview 的完整上游测试 | 与上游基线逐项一致 |
| 零差异测试 | 编译不带 `-DGGML_HYPERION_PREVIEW=ON` 的库 | 无 Hyperion 符号；`nm` 检查 |
| 门槛测试 | 编译开启但不传 `--hyperion-preview on` | 行为与原版一致（§2.3 检查表） |
| Codec 单测 | 每种 Codec 的 encode/decode 往返 + CPU/CUDA 逐比特一致 | 研发手册 §8.7 DoD |
| 混合回退 | 随机档位表 + 强制回退 | 无崩溃、数值正确 |
| 门槛组合 | preview 开启 × 各子开关独立组合 | 任何单开关组合可工作；不支持组合显式报错 |

### 8.4 Hyperion 内部的陷阱映射（从研发手册 41 条中挑出与本方案直接相关的）

| 陷阱（研发手册编号） | 在 SeaVow 中的具体化 |
|---|---|
| #1 只测 PPL | Ternary/GSQ-RCO 的验收必须含检索集（§4.7、§5.6） |
| #3 deferred staging 假量化 | profile/评测时强制关闭暂存 |
| #11 对称低比特失效 | Ternary 的仿射零点为必选项（§4.4-3） |
| #15 旋转后选离群值 | 若 Ternary 叠加旋转域，先选离群值再旋转 |
| #20 GET_ROWS 缺失 | `kv_codec::decode_*` 为必选接口（§3.3） |
| #22 不支持组合静默回退 | preview 行为纪律（§2.4-1） |
| #23 CUDA graph 挂死 | encode 必须 graph 安全（§3.3 注释、§4.6） |
| #37 引用不固定 commit | 全部生态引用带 `@sha` |
| #38 二手论文表述 | 附录 B 的核验表强制执行 |
| #39 许可证 | GSQ 为公开代码（`IST-DASLab/GSQ`），引用算法实现前核验其 LICENSE；KVTuner 同理 |

---

## 9. 评价体系（B_eff + Pareto 三实验）

### 9.1 B_eff 审计流程

1. 运行目标负载（固定模型/上下文/并发）。
2. 逐层调用 `kv_codec::get_storage_size/get_metadata_size` 汇总实际字节。
3. 计入常驻项：码本显存、profile、工作池、旋转矩阵、暂存区。
4. `B_eff = 8 × 总字节 / (2 × Σ层 KV 元素数)`。
5. 与格式 bpv 宣称对账（±2%）；超差即记账错误，禁止发布。

### 9.2 三实验的固定配置

| 配置项 | E1 质量固定 | E2 占用固定 | E3 综合 |
|---|---|---|---|
| 对照组 | f16、q8_0、q4_0、最佳公开 fork 同档 | 同左 | 同左 |
| 质量指标 | KLD、same-top-p、检索命中、任务正确率 | 同左（为自变量） | 同左 |
| 占用指标 | B_eff（审计） | 固定为锚点（如 4.0 B_eff） | B_eff |
| 性能指标 | pp/tg、TTFT | pp/tg | pp/tg、编码开销 |
| 模型集 | ≥3 个敏感度画像不同的模型（研发手册 §7.1-10） | 同左 | 同左 |
| 上下文 | 4K / 32K / 128K | 同左 | 同左 |

### 9.3 发布门限（Hyperion-preview 退出条件）

一个技术从 preview"毕业"（进入默认可用）需同时满足：
1. E1/E2 至少一档优于最强公开基线，且另一档不劣于；
2. 检索命中 ≥ 同 B_eff 的 `q8_0` 水平；
3. decode 吞吐 ≥ 同 B_eff 基线 90%（或提供"免乘法收益 > 开销"的分解证据）；
4. B_eff 对账通过；`test-backend-ops` 全过；CPU/CUDA 逐比特一致；
5. 文档完整（支持矩阵、开关表、已知限制、许可证归属、失败记录）。

---

## 10. 附录

### 附录 A：SeaVow 术语表

| 术语 | 定义 |
|---|---|
| **Hyperion-preview** | SeaVow 实验性扩展的总体计划名；双门槛激活、默认关闭、可随时回退 |
| **kv_codec** | L2 编码层接口（encode/decode/build_attention/账目），见 §3.3 |
| **kv_alloc_table** | L3 调度层的输出：逐层 × head × {K,V} × 区域的离散档位表 |
| **档位（tier）** | 离散精度配置（f16/q8_0/q4_0/tq3/tq2/ternary_l0/...），GSQ 网格按档位离线学习 |
| **B_eff** | 系统级有效平均位宽，含 scale/zero-point/metadata/outlier/residual/padding 全部开销 |
| **bpv** | 格式级位宽（块布局决定），B_eff ≥ bpv |
| **HAT-KV** | Hybrid Adaptive Ternary KV：APEX + RCO + GSQ + Ternary + Fused Attention 的融合架构（设想，非现成项目） |
| **敏感度画像（profile）** | APEX 产物：S[layer][head][K/V][region] 连续分数 |
| **三元主干（T₀）** | Ternary 编码 level-0：`{-1,0,+1}` + scale + 零点 |
| **Gain-Shape K-means** | 方向保持的码本学习原语（GSRQ），替代标准 K-means |

### 附录 B：引用核验表（抓取/核验日期 2026-12-05，arXiv API）

| 术语 | 核验状态 | 锚点 | 备注 |
|---|---|---|---|
| KVTuner | ✅ 已核验 | `arXiv:2502.04420`《KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference》 | 代码 `cmd2001/KVTuner`；Llama-3.1-8B 近无损 3.25-bit、Qwen2.5-7B 4.0-bit、吞吐 +21.25% vs KIVI-KV8 |
| GSRQ | ✅ 已核验 | `arXiv:2607.01065`《GSRQ: Gain-Shape Residual Quantization for Sub-1-bit KV Cache》 | LLaMA-3-8B 1-bit LongBench 11.34→33.54（与 SeaVow 内部数字一致） |
| GSQ | ✅ 已核验 | `arXiv:2604.18556`《GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling》 | 代码 `IST-DASLab/GSQ`（已验证可访问）；对称网格 + 组量化，标量核兼容；GGUF K-Quant 可投影回原格式；摘要未提及 RCO |
| RCO | ✅ 锚点已核验 | `arXiv:2605.00649`《Model Compression with Exact Budget Constraints via Riemannian Manifolds》 | 按机制匹配（精确预算约束 + 黎曼流形）；GSQ 与 RCO 的组合是 SeaVow 集成设计，不是既有联合工作 |
| SAW-INT4 | ✅ 已核验 | `arXiv:2604.19157`《SAW-INT4: System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving》 | 面向真实 serving 约束（分页布局、规则访存、融合 attention） |
| eOptShrinkQ | ✅ 已核验 | `arXiv:2605.02905`《eOptShrinkQ: Near-Lossless KV Cache Compression Through Optimal Spectral Denoising and Quantization》 | KV = 低秩 shared context + per-token residual；eOptShrink + TurboQuant 量化残差；消除离群值处理需求 |
| APEX | ✅ 已核验 | `localai-org/apex-quant@d0d3a0e9235b`（MIT），全称 "APEX – Adaptive Precision for EXpert Models" | MoE 权重的张量角色分类 + 逐层精度梯度 + 敏感度扰动扫描工具；**不含 KV Cache 算法**（迁移前提）；无 arXiv/OpenReview 论文，方法记录在仓库内；注意与 arXiv:2608.11688（专家预取）无关 |
| KVTQ | ✅ 已核验（OpenReview） | 《KVTQ: Compressing the KV Cache to Hardware Efficient Ternary Digits by Fine-Grained Dynamic Quantization》，forum `eZAlb8fX5y` | **ICLR 2024 投稿被拒**（venueid=`Rejected_Submission`），未上 arXiv；摘要确认三元 KV 免乘法 + 超低位宽保质量；引用必须注明"未通过同行评审"【C】 |
| TurboQuant | ✅ 已核验 | `arXiv:2504.19874` | 研发手册已详述；eOptShrinkQ 将其用作残差量化器 |
| KIVI | ✅ 已核验 | `arXiv:2402.02750` | per-channel K / per-token V 的分组依据 |
| KVQuant | ✅ 已核验 | `arXiv:2401.18079` | RoPE 前量化、离群值保留 |
| QJL | ✅ 已核验 | `arXiv:2406.03482` | 1-bit 残差符号纠偏（Ternary 尾部级可参考） |
| PolarQuant | ✅ 已核验 | `arXiv:2502.02617` | 极坐标旋转；注意实际标题为 "Quantizing KV Caches with Polar Transformation"（纠正二手表述） |
| TriAttention | ✅ 已核验 | `arXiv:2604.04921` | 正弦式 KV 压缩（剪枝，可与 Ternary 正交组合） |

### 附录 C：与《研发手册》的章节映射

| 本文档 | 研发手册对应 |
|---|---|
| §1.3 B_eff | §1.1 bpv 成本模型（bpv 是格式级，B_eff 是系统级） |
| §2 Hyperion-preview | §7 陷阱清单 #20–#24、#32、#39（隔离与回退） |
| §3.3 kv_codec | §8.1–8.4 ggml 类型契约与集成点 |
| §4 Ternary | M1–M3（旋转/码本/离群值）、§7.1 #11、§6.4 检索验收 |
| §5 GSQ-RCO | M4（非对称/分层精度）、Stage 7（混合精度与预算分配） |
| §6 APEX | M4 全部机制 + Stage 1 统计画像（敏感度画像 = Stage 1 的产品化） |
| §9 评价体系 | §6 评测与验收规范（指标、口径、对照组完全复用） |
| 附录 B 核验表 | §3 生态版图的证据纪律 |

---

## 结语

SeaVow 不是"拥有更多量化格式的 llama.cpp"，而是"拥有多种编码算法、自动精度分配和专用 Attention Kernel 的 KV Cache 引擎"。

实现它依赖三个正交组件：**Ternary 决定数据如何表示，APEX 决定哪里用多少精度，GSQ-RCO 决定在固定预算下怎样分配最优**。三者通过 `kv_alloc_table` 与 `kv_codec` 接口组合成 HAT-KV，并全部生活在 Hyperion-preview 的安全壳内——**任何新算法都必须能与原生 Q8/Q5/Q4 并存、允许逐层混合、允许随时回退**。

研发的最终判据只有一条：**不为更低 bit 而研发，而为相同质量下占用更低、相同占用下质量更高而研发。**

