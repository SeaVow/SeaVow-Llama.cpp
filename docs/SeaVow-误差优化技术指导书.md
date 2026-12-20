# SeaVow 误差优化技术指导书

> **同 BPW 下降低重建误差：SQNR/NRMSE 驱动的六条技术路线、修正与实验规范**
> 版本 v1.0 ｜ 基准日期 2026-12-05 ｜ 性质：技术指导书（Design Guidance），非实施计划
> 上游基线：`ggml-org/llama.cpp@a105b192467c` ｜ 姊妹文档：《KV上下文缓存量化研发指导手册.md》（研发手册）、《SeaVow-Hyperion-preview-技术指导书.md》（指导书一）

---

## 0. 文档定位与总裁决

### 0.1 三份文档的分工

| 文档 | 回答的问题 |
|---|---|
| 研发手册 | KV 量化全景方法论：格式、评测、陷阱、生态 |
| 指导书一（Hyperion-preview） | 三技术（Ternary/GSQ-RCO/APEX）的架构契约与集成纪律 |
| **本文档** | **误差优化的数学目标与技术路线：同 BPW 下如何把重建误差做到最低，并转化为模型质量收益** |

### 0.2 对《量化优化方案》的总裁决

**核心判断：同意。** "在相同实际 BPW 下尽可能降低量化误差"正是研发手册 §4.8 结论（同质量下占用更低 ⇔ 同占用下质量更高）的误差侧表述，与 SeaVow 纲领完全一致。以下三点需要修正或强化：

| # | 方案判断 | 裁决 | 依据 |
|---|---|---|---|
| 1 | 六条路线中"优化码本"为最高优先级之一 | **⚠️ 部分修正**：码本路线在 KV 场景的实测收益有明确上界（0.01–2.43% MSE，研发手册 §3.2.6），应降级；**解析拟合 + 尺度搜索**才是收益大头 | `llama-tq` 校准文档实测；本文件 §2.2 |
| 2 | 分组/自适应分组最优先、最容易开展 | ✅ 完全同意，并补充物理依据（K per-channel、V per-token）与 trellis 块长证据 | KIVI；`llama-tq` 块 128 设计 |
| 3 | "Gaussian 测试只能作为初步基准" | ✅ 强烈同意，且升格为**一票否决项**：trellis-K 在合成高斯上赢、真实 KV 上输给码本（KLD 4.54 vs 0.326）是铁证 | 研发手册 M3 失效条件 |
| 4 | SQNR 与 NRMSE 是同一目标的两面 | ✅ 同意，并给出精确换算与定义约束（§1.2）；两者都是**代理指标**，最终裁决仍是 KLD/检索（§4） | 本文件 §1、§4.1 |

---

## 1. 优化目标的数学定义

### 1.1 三个指标的关系

```
重建误差（归一化）:  NRMSE = ‖X − X̂‖_F / ‖X‖_F
信噪比:              SQNR = −20·log₁₀(NRMSE)      [dB]
系统级位宽:          B_eff = 8 × 实际总字节 / 元素总数
```

**换算表**（等间距，可直接查）：

| SQNR (dB) | NRMSE | 含义 |
|---|---|---|
| 13.98 | 0.2000 | 5% 相对误差 |
| 15.74 | 0.1633 | 方案基线示例 |
| 16.90 | 0.1429 | 1/7 相对误差 |
| 20.00 | 0.1000 | 方案目标示例 |
| 23.52 | 0.0667 | 1/15 |
| 26.02 | 0.0500 | 5% → 2% 参照 |
| 30.00 | 0.0316 | 近似无损区起点 |
| 33.98 | 0.0200 | |

方案中的示例算术自洽：15.74 dB → 20.00 dB（+4.26 dB）对应 NRMSE 0.1633 → 0.1000（10^(−15.74/20)=0.1633；10^(−20/20)=0.1000）。✅

### 1.2 定义约束（必须先钉死，否则比较无意义）

1. **归一化分母必须统一**：`‖X‖` 用全体 KV 元素的 RMS 还是逐块范数，结果不可互比。SeaVow 规范：**逐 tensor（逐层×K/V）计算后按元素数加权平均**。
2. **SQNR 与 NRMSE 的换算只在同一定义下成立**（方案已指出，此处固化为规范）。
3. **B_eff 必须与 SQNR 同表报告**：离开 B_eff 的 SQNR 没有意义（任何方案都能靠加 bit 涨 SQNR）。

### 1.3 代理指标警示（本文件最重要的扩展之一）

**SQNR/NRMSE 是重建域指标，与模型质量不是单调关系。** 两个已核验的反例：

1. **`arXiv:2612.03029`（Local Affine Quantization）**：实测"局部重建误差与 attention 发散改善的同时，预测损失可能恶化"；2-bit 下相邻块输出变得关键，归因依赖所选坐标。
2. **研发手册 M3（`llama-tq` 实测）**：无离群值的 trellis-K 在**合成高斯数据**上失真更低，在**真实 KV** 上反而输给码本（KLD 4.54/0.256/0.036 vs 0.326/0.073/0.024）——重建域指标在错误的数据分布上会系统性误导。

**规范**：SQNR/NRMSE 用于**内核与格式层的快速迭代**（每秒可跑），每轮优化的"放行"必须过 KLD（主）、检索命中（一票否决）、任务正确率（终审）三道闸（研发手册 §6）。

---

## 2. 六条技术路线：逐条裁决、证据与验收

> 每条按方案原顺序编号，标注裁决（✅ 同意 / ⚠️ 修正 / ➕ 扩展），并给出 llama.cpp 场景的实测锚点、预期收益上界与验收标准。

### 2.1 路线一：优化量化分组与数据分布匹配（✅ 同意，最高优先级）

**物理依据**（方案的直觉 + 量化证明）：

- **K 用 per-channel**：通道间能量极不均衡——`llama-tq` 实测 Qwen3-0.6B 单通道占 `‖k‖²` 的 27–87%，且 99% 的 token 是同一通道【B】。per-channel scale 让离群通道单独承担大 step，不污染其他通道。
- **V 用 per-token**：V 逐 token 分布集中、通道间相对均匀（KIVI 的结论，`arXiv:2402.02750`【A】）。
- **Group size 的实测证据**：`llama-tq` 码本系用 32、trellis 系用 128——块越长，scale 摊销越省（B_eff 越低）但离群容忍越差；**这正是 Adaptive Group Size 要优化的一维**。其 v3 系（trellis+4 离群值）= "长块 + 离群值抽取"的组合，就是"Adaptive Grouping + Outlier"的手工版。

**扩展（本文件新增）**：

1. **Adaptive Group Size 的落点不是"运行时变块长"**（会破坏内核覆盖矩阵），而是**格式层提供 2–3 种块长变体 + L3 按层选择**（与研发手册 §8.3 "逐层类型选择"同机制，零新增内核）。
2. **分组与旋转耦合**：旋转后的最优块长不同（旋转打散通道结构，块长可加长）。消融时分组 × 旋转必须联合扫描（§4.2 矩阵）。
3. **非均匀区间**：对 2–3bit 的标量量化，非均匀格（如 Lloyd-Max 网格）等价于"码本路线"（§2.2），不单独列为第五种分组。

**验收**：同 B_eff 下，per-channel/per-token 分组相对 per-tensor 的 SQNR 增益 ≥ +2 dB（KIVI 与 `llama-tq` 的均指向两位数百分比改善；该门限是保守下界）。

### 2.2 路线二：优化量化码本（⚠️ 修正：降级为"解析拟合 + 尺度搜索"）

**方案的直觉正确（等距网格浪费编码能力），但 KV 场景有实测上界**：

- `llama-tq` 的码本校准文档（`docs/calibrating-ktq.md`【B】）：用真实后旋转样本重跑 Lloyd-Max，MSE 降低仅 **0.01%（2bit）/ 0.05%（3bit）/ 2.43%（4bit）**；且校准头文件的接入当时未实现，对 PPL 的影响未验证。
- 同 fork 的"尺度搜索"（32 个候选尺度上按夹角择优，2026-10-11 起）才是把 `ktq4_1` KLD 从 0.045 降到 0.022 的功臣——**scale 策略 > 码本形状**。
- 理论解释：码本路线的码本已针对旋转域边际（Beta(15.5,15.5)）解析最优；真实分布对解析边际的偏离，主要被 per-block scale 吸收，而非被码本形状吸收。

**裁决**：

| 子项 | 优先级 | 理由 |
|---|---|---|
| 解析 Lloyd-Max（旋转域闭式拟合） | **高（必做）** | 成本≈0，`llama-tq`/`TheTom` 均已验证 |
| **尺度搜索（多候选 scale + 夹角/角度准则）** | **最高（必做）** | 实测收益的直接来源 |
| 无偏尺度（保内积方向分量） | **高（必做）** | 最小二乘尺度会被 attention 平均保留为整体收缩（研发手册 M1） |
| 数据学习式码本（K-means/learned） | **低（第四阶段后再说）** | 实测收益 ≤2.43% MSE，且引入分布偏移风险（方案自己提醒的"跨数据集验证"正是此处） |
| 非均匀间距 / Asymmetric | 中 | 对 2bit 有价值（上游 Q2_0M 的 min/max 仿射即此路线），已由 KVNonSymmetric 变体覆盖 |

**验收**：任何码本变更必须报告"相对解析码本 + 尺度搜索基线"的 SQNR 增量；<0.5 dB 不采纳（实测上界 2.43% MSE ≈ 0.2 dB，留半档余量）。

### 2.3 路线三：Hadamard / 旋转优化（✅ 同意，补强证据链）

**方案要点全部成立**，并补充已核验的强化素材：

| 素材 | 锚点 | 对路线的贡献 |
|---|---|---|
| **RotateKV**（方案引用） | `arXiv:2501.16383`《…2-Bit KV Cache Quantization via **Outlier-Aware Adaptive Rotations**》✅ 核验 | "不要默认所有 Layer/Head 适合同一种旋转"的直接依据：离群值感知的自适应旋转 |
| **FlagRot**（新发现） | `arXiv:2611.03992`《**Selective Rotation** for Low-Bit KV Caches》 | 旋转**按头选择性启用**——与 L3 调度天然契合（旋转与否本身成为档位的一维） |
| **OSCAR**（新发现） | `arXiv:2605.17757`《**Offline Spectral Covariance-Aware Rotation** for 2-bit KV Cache Quantization》 | 用离线协方差谱定制旋转（非随机 Hadamard）——连接第三与第五条路线 |
| **GHA** | `arXiv:2612.01389`（研发手册已核验，AACL 2026 oral） | 标定数据驱动的贪心符号-置换预条件器；报告称 **KV 量化收益最强** |
| 工程摊销 | `llama-tq` Hadamard 域点积【B】 | FWHT 从"每 K 块一次"摊到"每 Q tile 一次"——旋转成本不随块数增长的关键 |

**实现纪律**（研发手册陷阱 25/26 的固化）：K 侧旋转必须同步旋转 Q；V 侧旋转必须在 attention 输出侧逆旋转；符号模式全块共享（否则 Q 侧无法一次旋转）。

**验收**：旋转消融在 2/3/4bit 各测一次（研发手册 Stage 4 门限：收益 <10% 不做）；自适应旋转（RotateKV 式）需报告"逐头旋转选择表"的可解释性。

### 2.4 路线四：Outlier + Residual 误差补偿（✅ 同意，实测证据最硬的一条）

**这是六条中证据最强、收益最确定的方向**：

- **离群值抽取**：`llama-tq` 无离群值的 trellis-K（`ktq*_2s`）KLD 4.54/0.256/0.036，加 4 个 fp16 离群值后（`ktq*_3s`）同位宽下 KLD 降至 0.227/0.050/0.016（2bit 项降 **20 倍**）【B】。
- **残差级量化**：`GSRQ`（`arXiv:2607.01065`【A】）把 RQ + 方向保持码本推到 sub-1-bit：LLaMA-3-8B 1-bit LongBench 11.34 → 33.54（+22.20 pp）。`QJL`（`arXiv:2406.03482`【A】）的 1bit 残差符号是零开销变体。
- **谱-残差组合**：`eOptShrinkQ`（`arXiv:2605.02905`【A】）证明残差满足 thin-shell 性质、坐标离域，恰好适合无标定标量量化（TurboQuant），且**消除离群值处理需求**——即"谱去噪做好了，离群值问题自动消失"（与 §2.5 的衔接点）。

**扩展（设计模式表）**：

| 模式 | 表示 | 适用 | 成本要点 |
|---|---|---|---|
| 精确 FP16 outlier | 每块 k 个最大值存 fp16 | 通用（`vtq*_3` 用 k=4） | 8B/块；B_eff 账必计 |
| 稀疏残差 | `X ≈ Q(X) + sparse(Δ)` | 残差高度稀疏时 | 索引开销 |
| 低比特残差量化 | `X ≈ Q₄(X) + Q₂(R)` | 均匀残差 | 两级 scale |
| 多级 RQ | 逐级码本逼近 | 极限压缩（GSRQ 路线） | 编码复杂度、B_eff 逐级记账 |
| QJL 符号 | 索引 + 1bit 残差符号 | 内积保真 | 零开销级 |
| 自适应残差 | 误差超阈值才存 | 长尾分布 | 需误差侧信息 |

**验收**：逐级残差必须逐级记账 B_eff（指导书一 §1.3 强制项）；同 B_eff 下 SQNR 增益与 KLD 改善同表报告。

### 2.5 路线五：Spectral Denoising（✅ 同意，前沿；补实时性方案）

**同意方案"计算与元数据成本高、需验证实时性"的判断**，并给出落地方案：

- **理论依据**：`eOptShrinkQ`（`arXiv:2605.02905`【A】）——KV 分解为低秩 shared context + 全秩 per-token residual（spiked 随机矩阵模型）；最优奇异值收缩 + 残差 TurboQuant；残差 thin-shell/坐标离域 → 免离群值处理、免内积偏差校正。
- **补充素材（本轮新核验）**：
  - `OSCAR`（`2605.17757`）：离线谱协方差感知旋转——把谱信息用于旋转而非分解，实时成本更低；
  - `AttSVD`（`2610.06927`）：attention 引导的 prompt 自适应低秩压缩——谱与 attention-aware 的交叉点；
  - 《KV Cache Compression Through the Lens of Transform Coding》（`2608.14191`）：变换编码统一视角。

**实时性落地方案（本文件新增）**：

1. **prefill 一次性 SVD**：prompt 结束时对全上下文 K 做一次随机化 SVD（Randomized SVD，成本 O(nnz·k)），子空间缓存；decode 期用**子空间跟踪**（增量正交迭代 / sliding-window 更新）摊销，避免逐 token 全量分解。
2. **粒度选择**：按 head 或按层（per-head 低秩秩 r 可入 L3 档位表），不要 per-tensor 全局。
3. **降级链**：SVD 超时/失败 → 回退到纯旋转 + 离群值路线（§2.3/§2.4），保证可用性（指导书一 §0.2 铁律 3）。

**验收**：低秩成分的 SVD 更新必须在 CUDA graph 内完成（无主机同步）；报告 prefill SVD 耗时与 decode 摊销后的每 token 开销；收益判定以"分解+残差压缩"整体对"直接压缩"同 B_eff 比较。

### 2.6 路线六：Attention-aware Quantization（✅ 同意，终局方向；对接 L3）

**方案定位正确**（从 `X≈X̂` 转向保护 `QKᵀ` 与 `Attention(Q,K,V)`），素材核验与扩展：

| 素材 | 锚点 | 核验 |
|---|---|---|
| **NOVA-KV**（方案引用） | `arXiv:2608.04074`《Spend Bits Where Queries Look: KV Cache VQ with **Attention-Preserving Transforms**》 | ✅；按 query 注意力分布分配 bit |
| KVC-Q（方案引用） | ScienceDirect 来源 | ⚠️ 未在 arXiv 核验，按惯例标注"期刊来源，编号未核验" |
| **QAQ**（新发现） | `arXiv:2403.04643`《Quality Adaptive Quantization for LLM KV Cache》 | ✅；质量自适应量化早期锚点 |
| **AKVQ-VL**（新发现） | `arXiv:2501.15021`（VLM 的 attention-aware 2-bit） | ✅ |
| 理论（方案提到） | `KVTuner`（`2502.04420`）K>V；`CATR`（`2612.04275`）按注意力校正后误差重排分组 | ✅ 已在研发手册 §12.3 |

**关键架构判断（本文件的核心扩展）**：Attention-aware 不是第六个独立算法，而是 **L3 调度层的输入端**——它产生更准的敏感度画像 S[layer][head][{K,V}][region]，消费方仍是 APEX/GSQ-RCO 的档位表。落地顺序上，它依赖 §2.1–2.4 把"每档位的 SQNR-B_eff 曲线"建好（否则分配器没有可优化的对象）。NOVA-KV 的 attention-preserving transform 则是 L2 Codec 侧的正交增强。

**验收**：任何 attention-aware 策略必须报告"逐层/逐头/逐区域分配表"（可解释、可覆写，指导书一 §6.5）；最终指标只有 KLD + 检索 + 任务（SQNR 仅供参考）。

---

## 3. 研发顺序：对方案四阶段的裁决与映射

| 方案阶段 | 内容 | 裁决 | 对应本体系 |
|---|---|---|---|
| 第一阶段：基础量化优化 | Adaptive Group Size、Lloyd-Max、Per-Channel/Per-Token | ✅ 同意，但码本子项降级为"解析拟合 + 尺度搜索"（§2.2） | L2 Codec 骨架 = 研发手册 Stage 3/5 |
| 第二阶段：误差补偿 | Outlier、Sparse Residual、RQ | ✅ 同意（证据最硬） | `ktq/vtq` v3 模式 + GSRQ/QJL；研发手册 Stage 5 |
| 第三阶段：数据分布优化 | Hadamard、Adaptive Rotation、Spectral Denoising | ✅ 同意；谱去噪保持本阶段，**必须带增量更新子课题**（§2.5） | 旋转域重构 + eOptShrinkQ 路线 |
| 第四阶段：模型感知优化 | Attention-aware、Layer/Head 敏感度、Adaptive Precision | ✅ 同意；落点 = **L3 的输入端**，与指导书一的 APEX/GSQ-RCO 合流 | NOVA-KV/QAQ/CATR → kv_alloc_table |

**与已有排期的衔接**：指导书一 §7.3 的四步（Ternary→APEX→RCO→GSQ/Kernel）不变；本文档的第一、二阶段对应其"第 1 步（Ternary+残差）"的内部细分，第三阶段对应其"第 4 步（融合 Kernel）"的前置，第四阶段与其"第 2/3 步（APEX/RCO）"合流。**不产生新的排期冲突。**

---

## 4. 实验规范：同 BPW 的 SQNR 对比协议

### 4.1 指标表（方案表格 + 手册指标合并）

| 指标 | 角色 | 优化方向 |
|---|---|---|
| **B_eff** | 约束（锚点） | 不增，最好降 |
| **SQNR / NRMSE** | 快速迭代指标（§1.3 警示） | SQNR ↑（= NRMSE ↓） |
| **编码/解码速度** | 约束 | 不明显下降 |
| **元数据占用** | 约束 | 尽可能低 |
| **KLD（对 f16 基线）** | **主放行指标** | ↓ |
| **检索命中** | **一票否决** | ≥ 同档 `q8_0` 水平 |
| **任务正确率** | 终审 | 不降 |

### 4.2 同 BPW 扫描协议（方案"INA 3.5 BPW"示例的规范化）

```
固定锚点: B_eff ∈ {2.5, 3.0, 3.5, 4.0, 4.5, 5.0}（用 metadata/outlier/residual 调到锚点）
扫描维度: 分组{per-tensor, per-channel, per-token, per-group 8/16/32/64/128}
        × 码本{uniform, 解析LM, LM+尺度搜索, LM+无偏尺度}
        × 旋转{none, FWHT32, FWHT128, OSCAR式, RotateKV式}
        × 残差{none, fp16-outlier(k=2/4), 2bit残差, RQ两级, QJL符号}
输出:     每 (分组, 码本, 旋转, 残差) 组合 → (B_eff, SQNR, 编码t/s, 解码t/s)
放行:     同锚点 SQNR 前三 → 送 KLD/检索闸门（§4.1）
```

**算例锚定（方案的示例，直接进协议）**：目标 3.5 B_eff 档，基线 SQNR 15.74 dB（NRMSE 0.1633）→ 优化后 20.00 dB（NRMSE 0.1000），**+4.26 dB 为采纳线**（同定义、同锚点、同测试集）。

### 4.3 测试集要求（方案"Gaussian 只能作初步基准"的固化）

| 层级 | 数据 | 用途 | 禁止 |
|---|---|---|---|
| T0（冒烟） | 高斯/Beta/Laplace 合成 | 格式往返、内核正确性 | **不得用于任何设计决策**（M3 铁证） |
| T1（必需） | 真实 K/V dump：≥3 模型 × {首/中/末层} × {大/小 GQA head} × {短/长上下文} | 分布画像、分组/旋转选型 | 缺任一维度即无效 |
| T2（放行） | wikitext-2 KLD + 长上下文检索集（研发手册 §6.4） | 指标放行 | — |
| T3（终审） | GSM8K/HumanEval/长上下文 QA | 任务级确认 | — |

---

## 5. Adaptive Hybrid Quantization：组合方案的落地映射

方案的"数据分布分析 → Adaptive Grouping → Rotation → Non-uniform Codebook → Outlier+Residual → Precision Optimization"不是新算法，而是 **L2+L3 的装配顺序**。落到指导书一的接口：

```
                    ┌─ 数据分布分析（Stage 1 画像）──→ APEX 敏感度先验
                    │
Adaptive Grouping ──┤  格式层: 块长变体 {32, 128} × 分组 {channel, token}
                    │  选择权: L3 档位表（每层每头）
                    │
Hadamard/Rotation ──┤  格式层: {none, FWHT32, FWHT128} × 共享符号模式
                    │  选择权: L3（FlagRot 式逐头开关）
                    │
Non-uniform Code ───┤  格式层: 解析 LM + 尺度搜索 + 无偏尺度（§2.2 裁决）
                    │
Outlier+Residual ───┤  格式层: {fp16-outlier k∈{2,4}, 2bit残差, RQ两级, QJL}
                    │  级数与 k 值: L3 档位表
                    │
Precision Opt ──────┴→ RCO 预算求解 → kv_alloc_table → kv_codec 执行
```

**消融顺序**（对应方案"研发优先级"四条，逐项可回退）：

1. **Lloyd-Max(解析) + Adaptive Grouping**：先建好每格的 SQNR-B_eff 曲线；
2. **Outlier + Residual**：在同曲线上叠补偿（预期最大增量，§2.4 证据）；
3. **Hadamard + Spectral**：结构层改善（注意与 1/2 的联合效应，避免重复计账）；
4. **Attention-aware**：把 T2/T3 的失败案例反哺敏感度画像，闭合回路。

**合规提醒**：全部组合运行于 Hyperion-preview 壳内（指导书一 §2），默认关闭、双门槛、逐层可回退。

---

## 6. 附录

### 附录 A：核验表（新增引用，抓取/核验日期 2026-12-05）

| 术语 | 状态 | 锚点 | 备注 |
|---|---|---|---|
| NOVA-KV | ✅ | `arXiv:2608.04074`《Spend Bits Where Queries Look: KV Cache Vector Quantization with Attention-Preserving Transforms》 | 方案第 6 条引用，吻合 |
| RotateKV | ✅ | `arXiv:2501.16383`《RotateKV: Accurate and Robust 2-Bit KV Cache Quantization for LLMs via Outlier-Aware Adaptive Rotations》 | 方案第 3 条引用，吻合 |
| FlagRot | ✅（新发现） | `arXiv:2611.03992`《FlagRot: Selective Rotation for Low-Bit KV Caches》 | 逐头选择性旋转 → L3 档位一维 |
| OSCAR | ✅（新发现） | `arXiv:2605.17757`《OSCAR: Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache Quantization》 | 谱定制旋转，连接路线三/五 |
| QAQ | ✅（新发现） | `arXiv:2403.04643`《QAQ: Quality Adaptive Quantization for LLM KV Cache》 | 质量自适应早期锚点 |
| AKVQ-VL | ✅（新发现） | `arXiv:2501.15021`《AKVQ-VL: Attention-Aware KV Cache Adaptive 2-Bit Quantization for Vision-Language Models》 | VLM 场景 |
| AttSVD | ✅（新发现） | `arXiv:2610.06927`《AttSVD: Prompt-Adaptive Low-Rank KV Cache Compression via Attention-Guided SVD》 | 谱×attention 交叉 |
| 变换编码视角 | ✅（新发现） | `arXiv:2608.14191`《KV Cache Compression Through the Lens of Transform Coding》 | 统一理论视角 |
| KVC-Q | ⚠️ 未核验 | ScienceDirect 来源 | arXiv 无结果；按惯例标注"期刊来源，编号未核验"，不以编号形式引用 |
| eOptShrinkQ / GSRQ / GSQ / KVTuner / KIVI / KVQuant / QJL / TurboQuant / CATR / Local-Affine | ✅ | 见研发手册 §12.3 与指导书一附录 B | 本文件直接复用 |

### 附录 B：与其他文档的映射

| 本文件 | 研发手册 | 指导书一 |
|---|---|---|
| §1.1 指标换算 | §1.1 成本模型、附录 A bpv | §1.3 B_eff |
| §1.3 代理指标警示 | M3 失效条件、§7.1 #1 | — |
| §2.1 分组 | M3、KIVI 锚点 | kv_alloc_table 档位 |
| §2.2 码本降级 | §3.2.6 校准实测、M1 无偏尺度 | — |
| §2.3 旋转 | M1、陷阱 #25/#26 | L2 Codec（TurboQuant/Ternary） |
| §2.4 离群+残差 | M3、§3.2 vtq*_3 | Ternary 多级残差 |
| §2.5 谱去噪 | M3 替代解、§12.3 | L2（eOptShrinkQ 路线） |
| §2.6 attention-aware | M4、§12.3 | **L3 输入端（APEX/GSQ-RCO 合流）** |
| §4 实验规范 | §6 评测规范（完全兼容，SQNR 为新增快速指标） | §9 B_eff 审计 |
| §5 组合落地 | §4 七机制 | kv_codec / kv_alloc_table 装配 |

### 附录 C：SQNR–NRMSE 快速换算（dB ↔ 比值，三位有效）

```
NRMSE = 10^(−SQNR/20)
0.0 dB=1.000 │ 6.0=0.501 │ 10.0=0.316 │ 14.0=0.200 │ 15.74=0.163 │ 16.9=0.143
20.0=0.100 │ 23.5=0.0667 │ 26.0=0.0500 │ 28.0=0.0398 │ 30.0=0.0316 │ 34.0=0.0200 │ 40.0=0.0100
```

---

## 结语

方案的六个方向全部成立，本文档的工作是把它们**钉在已核验的证据上**并排好依赖：分组与离群值/残差是收益最确定的两条（实测证据最硬），码本要降级为"解析拟合 + 尺度搜索"（实测上界 0.01–2.43% MSE），旋转与谱去噪提供结构层改善（注意增量更新成本），attention-aware 是终局但落在 L3 的输入端。

所有路线共享同一个验收铁律：**同 B_eff 锚点下的 SQNR 增量只是入场券；KLD 是主指标，长上下文检索是一票否决，任务正确率是终审。** Gaussian 测试永远只配当冒烟测试——trellis-K 在合成数据上赢、真实 KV 上输的 20 倍差距，就是这条铁律的全部理由。
