# SeaVow — Adaptive KV Quantization

> 自适应 KV 缓存量化体系 · 独立技术文档
> 摘自《LLM KV Context Cache 量化研发指导手册》第 6 章
> 上游基准 `ggml-org/llama.cpp` master `a105b19` · 编制日期 2026-12-05

---

## 本文件说明

本文件是手册第 6 章的独立版本，供单独阅读与分发。正文与手册完全一致，未做改写。

**证据分级约定**：

| 等级 | 含义 | 可信度 |
|:--|:--|:--|
| **A** | 直接读到源码、官方文档、GitHub API/页面状态字段 | 可作为事实依据 |
| **B** | 论文/PR 作者自报的实验数据，未独立复现 | 方向可信，数值需自行复现 |
| **C** | 仓库自述、README 宣传、二手转述 | 线索级，需自行验证 |
| **D** | 无法核实的引用 | 仅记录，不作为依据 |

**行号约定**：代码引用统一为 `文件路径:行号 @ commit SHA`，上游 master 每日变动，引用时请以 SHA 锁定。

**为什么"fork 更好"不是本文件的前提**：本文件不预设任何方案普遍优于其他方案，只陈述机制、成立条件与失效边界。

---

## 目录

- [6.0 一句话纲领](#60-一句话纲领)
- [6.1 项目定位：四层核心架构](#61-项目定位四层核心架构)
- [6.2 技术矩阵与三条组合规则](#62-技术矩阵与三条组合规则)
- [6.3 重点技术详解（本手册新增核实项）](#63-重点技术详解本手册新增核实项)
- [6.4 核心指标：有效位宽 B_eff](#64-核心指标有效位宽-beff)
- [6.5 三类 Pareto 实验范式](#65-三类-pareto-实验范式)
- [6.6 五阶段研发路线](#66-五阶段研发路线)
- [6.7 五项最终目标与验收](#67-五项最终目标与验收)
- [6.8 SeaVow 与全书的关系](#68-seavow-与全书的关系)

---
## 6. SeaVow：自适应 KV 量化框架（项目纲领与技术扩展）

本章把前 5 章的调研结论收敛为一个**可执行的项目纲领**。它不是又一份调研，而是研发 SeaVow 时的宪法：**架构怎么分层、技术怎么组合、结果怎么衡量、什么情况下判定失败。**

### 6.0 一句话纲领

> **以 llama.cpp 原生 KV Cache 为基础，构建一套模块化、可组合、自适应的 KV Cache 量化系统，在尽可能保持模型推理质量的前提下，实现实际内存占用与推理性能的综合最优。**

这句话里有四个不可拆分的限定条件，每一条都是前面章节踩坑换来的：

| 限定 | 为什么必须有 |
|:--|:--|
| "以 llama.cpp 原生 KV Cache 为基础" | 原生 10 种类型是稳定性基线；任何新算法必须能与 Q8/Q5/Q4 逐层共存、可随时回退（第 5.2 节） |
| "模块化、可组合" | TurboQuant/Residual/Outlier/KVTuner 作用在不同层，混为一谈就无法独立验证（3.3 节 kv_codec 边界） |
| "自适应" | llama-tq 与 KVTuner 都证明：层间/组件间敏感度差异巨大，均匀分配是主要质量损失来源 |
| "实际内存占用与推理性能" | 不是名义位宽。turbo2 理论的 7× 加速不可作承诺；反量化开销能吃掉全部收益（上游 #27796） |

### 6.1 项目定位：四层核心架构

```
┌──────────────────────────────────────────────────────────────┐
│  L4  Attention Backend      高效读取与 Attention 计算          │
│      （FA kernel / vec_dot / 变换域点积 / 降级路径）              │
├──────────────────────────────────────────────────────────────┤
│  L3  Precision Optimizer    自适应精度分配                     │
│      （Layer / Head / K-V 粒度，预算约束）                      │
├──────────────────────────────────────────────────────────────┤
│  L2  Error Compensation     误差补偿与信息恢复                  │
│      （Rotation / Residual / Outlier / Spectral）             │
├──────────────────────────────────────────────────────────────┤
│  L1  Quantization Codec     KV 数据编码与存储                  │
│      （ggml_type / block 布局 / 码本 / trellis）                │
└──────────────────────────────────────────────────────────────┘
        下层是上层的输入；上层改动不要求下层改；每层可被替换
```

**与 llama.cpp 既有设施的精确对应**（A 级，第 2 章锚点）：

| 层 | llama.cpp 对应物 | 主线是否已有 | 对 SeaVow 的含义 |
|:--|:--|:--|:--|
| L1 | `ggml_type` + `type_traits` + block 结构（`ggml/src/ggml-common.h:198-256`） | ✅ 已有 10 种 | 原生类型**原样保留**；新 codec 新增，不改旧 |
| L1 | 写入路径 `cpy_k/cpy_v` → `ggml_set_rows`（`src/llama-kv-cache.cpp:1497-1586`） | ✅ | codec 只需实现 `from_float` 侧 |
| L2 | Hadamard 旋转（`src/llama-kv-cache.cpp:311-345`） | ✅ **已有** | SeaVow 只需做"旋转结构选择"，不必从零实现 |
| L3 | `llama_context_params.type_k/type_v` | ⚠️ **仅单一大类型** | `llama_kv_cache` 构造只接受一个 `type_k/type_v`（`:65-80`），且 `:233` 对所有层用同一 `type_k` → **逐层必须 fork 扩展** |
| L4 | `ggml_cuda_get_fattn_vec_case`（`ggml/src/ggml-cuda/fattn.cu:505-596`） | ✅ 有分派表 | 新组合靠 `GGML_CUDA_FA_QUANTS` 接入 |

**这张表最容易被忽略的一行是 L3**：很多人以为"逐层混合精度"上游已支持。事实是——**上游只支持 K/V 两个全局类型**；逐层切换、按 head 分配都需要 SeaVow 自行扩展。这正是 KVTuner 论文的价值所在，也是它必须被认真移植的原因。

### 6.2 技术矩阵与三条组合规则

SeaVow 不是单一算法，是一个**技术坐标系**。每个技术声明自己属于哪一层：

| 技术方向 | 代表技术 | 所属层 | 作用对象 | 本手册证据等级 |
|:--|:--|:--|:--|:--|
| 基础量化 | Q8/Q5/Q4、KIVI、IQ4_NL | **L1** | 数值表示 | A（上游代码）/ B（论文） |
| 旋转量化 | TurboQuant、SAW-INT4 | **L2** | 分布整形 | A（llama-tq 源码）/ A（SAW-INT4 论文） |
| 混合精度 | KVTuner、APEX 层梯度、llama-tq `--tq-protect-layers` | **L3** | 预算分配 | A（KVTuner 论文+仓库）/ A（llama-tq 文档） |
| 残差补偿 | Residual Quantization、GSRQ | **L2** | 误差恢复 | A（GSRQ 论文，1-bit LongBench 11.34→33.54） |
| 离群值处理 | Outlier-aware、KVQuant per-vector dense-and-sparse | **L2** | 极端值 | B（KVQuant）/ A（llama-tq `ktq*_3s` 实测） |
| 谱去噪 | eOptShrinkQ | **L2** | 低秩结构 | A（论文，~2.2 bits 胜 TurboQuant 3.0 bits） |
| 极低比特 | Ternary、Turbo2 | **L1+L2** | 极限压缩 | B/A 混合（见下） |

**三条组合规则**（违反任意一条都会导致"叠加无效"）：

1. **L2 内部互斥原则**：eOptShrinkQ 的核心论点是"谱去噪恢复了标量量化所假设的各向同性，因此 **outlier 处理与 inner-product 偏差校正都不再需要**，这些位可以还给我们重建"（arXiv 2605.02905 摘要原文）。这意味着 **谱去噪 + outlier sidecar 是互斥的，不是叠加的**——同时上两者会互相抵消收益。同理，TurboQuant 的 RHT 旋转与谱去噪的收缩估计作用在同一分布上，也必须择一。
2. **L3 的输入必须是实际 B_eff，不是名义位宽**。用 4.0 名义 bpw 做预算，实际可能因 trellis 状态位与 outlier 膨胀到 5.2；预算 optimizer 会在错误的目标上收敛。
3. **L4 必须声明降级路径**：没有专用 kernel 的 K/V 组合会走"反量化到 F16"（`ggml/src/ggml-cuda/fattn.cu:598-616`），此时 L1 的收益归零。**降级必须写日志**（上游 #28455 的教训：静默回退让用户以为自己在用量化）。SeaVow 的规则是：**允许降级，但必须可观测，且默认在启动日志里声明本会话实际使用的组合.**

### 6.3 重点技术详解（本手册新增核实项）

以下四项在前 5 章未覆盖，是 SeaVow 的直接技术输入。全部为 **A 级**（读 arXiv 摘要/官方仓库）。

#### (a) TurboQuant + SAW-INT4：高质量低比特的"反复杂化"证据

[SAW-INT4](https://arxiv.org/abs/2604.19157)（System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving，2026-04）的核心发现，对 SeaVow 是最有价值的：

> "a simple design — token-wise INT4 quantization with block-diagonal Hadamard rotation — consistently achieves the best accuracy-efficiency trade-off... more complex methods such as vector quantization and Hessian-aware quantization provide only marginal additional gains once serving compatibility is taken into account."

三条可移植结论：

| 结论 | 对 SeaVow 的含义 |
|:--|:--|
| 一旦计入 serving 约束（paged 布局、规则访存、融合 attention），**复杂方法（VQ / Hessian-aware）的额外增益很小** | 不要盲目上 trellis/VQ；先用"简单旋转 + INT4"做基线，再证明复杂方法值得 |
| **块对角 Hadamard 旋转**（非 d×d 全局 WHT）已足够 | 与 RotorQuant/PlanarQuant/IsoQuant 的结论一致（3.2c），实现成本远低于 d×d 变换 |
| 融合 rotation-quantization kernel **"introduces zero measurable end-to-end overhead"** | L2 的旋转开销可以通过 kernel 融合抹掉——这是 L4 反哺 L2 的实例 |

同时，TurboQuant 侧（llama-tq）的实测给出了上界：`ktq4_1/vtq4_1` 在 5.0 bpw 达到 KLD 0.022，`ktq4/vtq4` 在 4.6 bpw 达到 0.0066。**两者结合意味着：SAW-INT4 是性价比起点，TurboQuant 是精度上限。**

#### (b) KVTuner + Mixed Precision：逐层精度分配的完整方法论

[KVTuner](https://arxiv.org/abs/2502.04420)（ICML 2025，[cmd2001/KVTuner](https://github.com/cmd2001/KVTuner)）是目前**唯一公开发布的、专门做逐层 KV 混合精度且给出可复用配置**的工作：

- **理论分析**：层间 transformer attention pattern 与 KV 量化误差的内在相关性，并解释**为什么 key cache 通常比 value cache 更重要**（这为第 4.2 节 K/V 敏感度差异提供了理论支撑）。
- **方法**：多目标优化 + **离线搜索、在线直接用**；用 **intra-layer KV precision pair pruning + inter-layer clustering** 压缩搜索空间（这是把搜索从指数级降到可用的关键）。
- **结果**：Llama-3.1-8B **3.25-bit 近无损**，敏感模型 Qwen2.5-7B **4.0-bit**；相比 KIVI-KV8**吞吐最高 +21.25%**。
- **工程形式**：`FlexibleVanillaQuantizedCache` + `FlexibleQuantizedCacheConfig`（`nbits_key/nbits_value/axis_key/axis_value/asym/q_group_size`）——**这是一个可直接对照的配置模型**，SeaVow 的 L3 输出格式应向它对齐。

**SeaVow 的关键移植要求**：KVTuner 的"离线搜配置"与前面说的 GSQ 不可在线训练是同一原则——**所有学习/搜索必须离线完成，运行时不重建量化器**。

#### (c) Residual + Spectral Denoising：质量-占用平衡点的突破口

这是 SeaVow 最有原创空间的方向，两篇论文构成完整闭环：

| 技术 | 机制 | 效果（论文自报，B 级） |
|:--|:--|:--|
| **eOptShrinkQ**（[arXiv 2605.02905](https://arxiv.org/abs/2605.02905)） | KV cache 分解为**低秩 shared context + 全秩 per-token 残差**，服从 spiked random matrix 模型；最优奇异值收缩自动提取共享结构；残差因"thin shell property"而可被 TurboQuant 标量量化 | Llama-3.1-8B / Ministral-8B：**~2.2 bits 在 LongBench（16 任务）上胜过 TurboQuant 的 3.0 bits**；多针检索 2.2 bits 接近甚至超过 FP16；每 entry 省近 1 bit |
| **GSRQ**（[arXiv 2607.01065](https://arxiv.org/abs/2607.01065)） | 指出 ℓ2 K-means 的 Euclidean centroid averaging 会引发 **centroid shrinkage**，削弱角对齐项；提出 Gain-Shape K-means（drop-in 替换）+ 残差量化流水线 | LLaMA-3-8B **1-bit LongBench 平均 11.34 → 33.54**（vs VQLLM） |

**为什么这个组合对 SeaVow 重要**：

1. 它直接反驳"位宽决定一切"。**2.2 bits 打赢 3.0 bits**，说明 L2 的收益可以支付 L1 的代价。
2. eOptShrinkQ 明确说谱去噪**移除了 outlier 处理与 inner-product 偏差校正的开销，把位释放给重建**。这就是"误差补偿换位宽"的量化证据。
3. 对 K 尤其相关：注意力分数是内积，**方向（角）保真比幅值保真更重要**——GSRQ 的 gain-shape 分解正切中这一点。

#### (d) Ternary：KVTQ 已核实（ICLR 2024 被拒投稿）

关于第 5 章清单中的 KVTQ：**本手册此前标注为"无法核实"（D 级），该结论已被推翻——KVTQ 真实存在。**

**核验结果（A 级：OpenReview 原始记录，2026-12-05 经 `api2.openreview.net` 检索命中）**：

| 项 | 内容 |
|:--|:--|
| OpenReview forum | `eZAlb8fX5y`（ICLR 2024 Submission4580） |
| 标题 | *KVTQ: Compressing the KV Cache to Hardware Efficient Ternary Digits by Fine-Grained Dynamic Quantization* |
| 作者 | Ruipeng Kang、xiao zheng、patrick lp、Liufeng Wang、minquan fang、Zhengbiao Wu、Xiantao Zhang |
| **评审状态** | **`venueid: ICLR.cc/2024/Conference/Rejected_Submission`（被拒）**；未上 arXiv；无官方代码仓库 |
| 摘要原话 | "compressing the KV cache to ternary digits can not only compress the space occupied by the KV cache, but also **greatly reduce the required multiplication operation in the attention block**" |
| 结论原话 | "the KVTQ method which compresses the KV cache to ultra-low bits can still preserve the model quality" |
| 证据等级 | **C**（原始记录已核实；未通过同行评审，无代码可复现） |

**KVTQ 机制与本手册前文的对应**：

- **免乘法 QK**：KVTQ 摘要是"三元化消掉 attention 块内乘法"这条路径的公开先例。
- **细粒度动态量化**（Fine-Grained Dynamic Quantization）对应 L2 的分组粒度（K per-channel / V per-token）与 L3 的逐层自适应。
- **关键缺口**：KVTQ 摘要声称"超低位宽仍保质量"，但**未披露长上下文检索集命中率**——这正是 llama-tq `ktq1_1` 0/36 教训的位置。**引用 KVTQ 时必须同时引用该失败案例，否则读者会得出"纯 1-bit 三元可行"的错误结论。**

**引用纪律**：对外只能写作"KVTQ（ICLR 2024 投稿，被拒；未发表）"，不得写"KVTQ 论文证明…"。它提供方向线索，**不是可复现基线**。

三元方向的**其他可核实来源**：

| 技术 | 来源 | 内容 |
|:--|:--|:--|
| GSQ 的 `GumbelQuantizerTernary` | [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ)，arXiv 2604.18556 | 独立 sign/mask logits，码本 `{-1,0,+1}×scale`，~1.58 bpw；**输出仍是标量 + 分组 scale，可复用 INT kernel** |
| BitNet b1.58 | 三元权重量化范式 | `{-1,0,+1}` 的加法内核可行性已被硬件验证 |
| SPARTA（[arXiv 2610.34824](https://arxiv.org/abs/2610.34824)） | 稀疏三元 LLM 加速器 | 长上下文下 KV 流量是主要瓶颈；自适应注意力 |
| Gumbel-Softmax 松弛搜索 | GSQ | "3–8 levels for ternary and 3 bpp respectively"——温度退火的松弛搜索是三元表示的标准训练法 |

**数学改写的修正**：`QK^T = Σ_{K_i=1}Q_i − Σ_{K_i=−1}Q_i` 在代数上成立，但**注意分组 scale 仍是乘法**（`scale·(Σ⁺−Σ⁻)`），且 decode 阶段瓶颈是带宽不是 FLOPs。因此三元的真实收益是**字节数下降**，不是"把乘法变加减"。

### 6.4 核心指标：有效位宽 B_eff

这是 SeaVow 区别于"又一个量化格式"的关键。**任何位宽声明都必须通过 B_eff 复核。**

$$B_{\mathrm{eff}} = \frac{8 \times \text{实际总存储字节数}}{\text{KV 标量元素总数}}$$

分子必须包含：

| 成分 | 常见遗漏 |
|:--|:--|
| Block scale / zero-point | q4_0 的 fp16 `d` 使 4.0 名义变成 **4.5 bpw**（`ggml/src/ggml-common.h:198-199`） |
| 量化参数存成 FP8 而非 FP16 | SKVQ：FP8 参数让 2-bit 方案真实是 **2.5 bpw**，FP16 参数是 3.0 |
| Metadata | trellis 的 `start_state`(u16) + 每块 `d`；码本版本号；outlier 索引 |
| Outlier sidecar | llama-tq `ktq*_3s`：每 128 值 4 个 FP16 |
| Residual plane | 残差量化/多级残差的额外存储 |
| 对齐与填充 | block 需整除 head_dim（`src/llama-context.cpp:4593-4613`）造成的尾部浪费；paged 布局的页内碎片 |
| 逐层类型切换的索引表 | per-layer 配置本身也是字节 |

**工作示例**（用第 3.2 节已核实的 llama-tq 数据，显式 vs 名义）：

| 方案 | 名义 bpw | **B_eff 口径判定** |
|:--|:--:|:--|
| 上游 `q4_0/q4_0` | 4.0 | **4.5**（+12.5%，fp16 scale） |
| TurboQuant `ktq4/vtq4` | 4.0 | 仓库标注 **4.6**（trellis `d`+`start_state`） |
| TurboQuant `ktq3/vtq3` | 3.0 | 仓库标注 **3.6** |
| TurboQuant `ktq2/vtq2` | 2.0 | 仓库标注 **2.6**（含 outlier sidecar） |
| eOptShrinkQ | 2.0 名义 | 论文报 **~2.2** |

**规则**：跨方案比较**只在同 B_eff 下进行**。若某方案拒绝披露 B_eff，视为不可比较。

### 6.5 三类 Pareto 实验范式

SeaVow 的判定不靠单一指标，靠三种对照：

| 范式 | 固定项 | 变项 | 问题 |
|:--|:--|:--|:--|
| **质量固定** | KLD ≤ 阈值 | B_eff、TBT | 同等质量下谁占用最低？ |
| **占用固定** | B_eff = 目标 | KLD、任务分数 | 同等占用下谁质量最高？ |
| **综合** | 三维自由 | 三维 | 谁在质量×占用×速度上不被支配？ |

**一个可直接使用的 Pareto 判定示例**（数据全部来自第 3.2 节已核实的 llama-tq 表格，Qwen3-4B）：

| 方案 | bpw | KLD | 关系 |
|:--|--:|--:|:--|
| `q4_0/q4_0`（上游） | 4.5 | 0.030 | 基线 |
| `ktq3/vtq3` | 3.6 | 0.020 | **帕累托支配**：占用更低且质量更高 |
| `ktq4/vtq4` | 4.6 | 0.0066 | 质量更高但占用略高 → **权衡，非支配** |
| `q8_0/vtq4_1` | 6.5 | 0.0029 | 质量最高但占用高 → 权衡 |

**读法**：`ktq3/vtq3` 对 `q4_0` 是严格改进，`ktq4/vtq4` 对 `q8_0/vtq4_1` 是权衡。SeaVow 的每个候选都要能画出这张图；画不出来说明还没测够。

### 6.6 五阶段研发路线

以**技术依赖**而非日历组织。每阶段的出口条件是技术判定，不是时间。

| 阶段 | 内容 | 出口条件（技术判定） |
|:--|:--|:--|
| **P0 统一评测体系** | 建 KV Cache Benchmark：原生精度基线、重建误差（NRMSE/内积保真）、PPL/KLD、长上下文检索、prefill/decode、B_eff | 能对任意方案产出三维数字 + B_eff 复核；基线（f16、q8_0、q4_0）已固化 |
| **P1 基础量化** | KIVI、TurboQuant、SAW-INT4 各自跑通 | 三种都在 llama.cpp 上可运行，给出精度/占用/prefill/decode/后端兼容性四列数字 |
| **P2 质量与占用优化** | Mixed Precision（KVTuner/APEX 层梯度）、Residual、Outlier-aware、Spectral Denoising | **同一 B_eff 下，任一组合优于 P1 最优单项**；且至少完成一次"互斥组合"的失败对照 |
| **P3 极低比特突破** | Ternary、Turbo2、KIVI 2-bit | 在 ≤2.6 bpw 下，长上下文检索命中率不低于 f16 的 85%（参照第 9.4 节门槛） |
| **P4 Kernel 与部署** | 融合量化/反量化、压缩域 attention、CUDA/SIMD、完整后端适配 | `dram__bytes_read` 随位宽下降；decode 加速兑现；降级路径可观测 |

**两个阶段间的硬依赖**：
- P2 依赖 P0 的 B_eff（否则预算优化在错误目标上收敛）。
- P4 依赖 P0 的 `dram__bytes_read` 量测（否则无法判断 kernel 是否兑现了 L1 的收益）。

### 6.7 五项最终目标与验收

| 目标 | 技术含义 | 验收 |
|:--|:--|:--|
| **原生兼容** | 完整保留原 10 种 KV 类型与 `-ctk/-ctv` 用法 | 关闭扩展开关时，输出与未打 patch 的 llama.cpp **逐位一致**（守护条款，见第 9.5 节） |
| **算法可插拔** | L1 codec 独立注册，互不影响 | 新增一个 codec 不需要改动其他 codec 的任何一行 |
| **精度自适应** | Layer/Head/K/V 粒度分配 | 给定字节预算，输出 per-layer 配置；预算刚性满足 |
| **技术可组合** | L2 各补偿手段可声明互斥/叠加关系 | 组合规则可被程序校验（规则 1–3） |
| **性能可落地** | CUDA/CPU 高效存储与 attention | 32k ctx decode ≥1.3×；ITL p99 不劣化 >10% |

### 6.8 SeaVow 与全书的关系

| 手册章节 | 在 SeaVow 中的角色 |
|:--|:--|
| 1–2（问题定义、上游解剖） | L1/L4 的约束清单 |
| 3–4（市场版图、论文库） | 技术选型的候选池 |
| 5（归因） | "值不值得做、相对谁做"的判定标准 |
| **6（本章）** | 项目纲领、架构、B_eff、Pareto 范式 |
| 7（研发流程 P0–P6） | SeaVow 五阶段的执行细节与门禁 |
| 8（算法设计） | L1/L2 的具体设计决策 |
| 9（工程实现） | L4 与 llama.cpp 集成细节 |
| 10（评测体系） | P0 的落地：四层质量 + B_eff + 性能四层 |
| 11（陷阱） | 各阶段的负向清单 |

**最后重申纲领的核心判据**：

> **不要为了创造一个更低 bit 的量化格式而研发，而要为了在相同质量下占用更低、相同占用下质量更高而研发。**

这句话是 SeaVow 的立项过滤器。任何候选技术先用它筛一遍：如果它只在"位宽更低"上有优势，而在"同质量占用"或"同占用质量"上没有改进，它就不该进入 SeaVow。

---

