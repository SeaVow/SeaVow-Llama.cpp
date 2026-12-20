# LLM KV Context Cache 量化研发指导手册

> 面向 llama.cpp 生态的 KV Cache（键值上下文缓存）量化技术调研与自主研发指南
> 版本 1.9 · 编制日期 2026-12-05 · 更新 2026-12-20（§12.15–12.17：32K 分档共享解包、真实后缀质量、寄存器查表实测与 CUDA 跟踪）· 上游调研基准 `ggml-org/llama.cpp` master `a105b19`

---

> **公开版说明**：历史命令与数据来自多个构建。公开副本已移除本机路径、原始语料、提示和可还原文本的 token ID；链接指向公开汇总或经裁剪的证据。运行与目录说明见 [研发工具](../_ppl/README.md)。

## 关于本手册

本手册有两个目标：

1. **把市场做透**：系统梳理 llama.cpp 主线及其 fork 支线在 KV Cache 量化上的全部公开成果，说明它们**为什么在某些条件下优于原版**，以及**在什么条件下反而更差**。
2. **把研发做实**：提供一份可以从零走通到"做出更优秀量化"的方法论文档——数值机理、算法选型、ggml 集成、CUDA kernel、评测体系、验收门槛、陷阱清单。

手册覆盖 2 / 3 / 4 / 8 bit 全档位，CUDA 优先，兼顾 CPU / Metal / Vulkan / SYCL 后端的可移植性讨论。第 6 章给出本项目（SeaVow：自适应 KV 量化框架）的纲领、四层架构、有效位宽指标 B_eff 与 Pareto 判定范式；第 7 章起为其执行细节。

### 证据分级约定（全文通用）

| 等级 | 含义 | 可信度 |
|:--|:--|:--|
| **A** | 直接读到源码、官方文档、GitHub API/页面状态字段 | 可作为事实依据 |
| **B** | 论文/PR 作者自报的实验数据，未独立复现 | 方向可信，数值需自行复现 |
| **C** | 仓库自述、README 宣传、二手转述 | 线索级，需自行验证 |

**行号约定**：所有代码引用统一为 `文件路径:行号 @ commit SHA`。上游行号对应 `a105b192467c08611c1a00aec4f322bb947275ee`（2026-12-05 的 master）。上游 master 每日变动，**引用时请以 SHA 锁定**。

**"fork 更好"这一前提的处理**：本手册不预设 fork 普遍优于上游。第 5 章用四条机制解释 fork 的优势来源，同时用六类情形说明 fork 的失效边界，并给出条件化选型表。**任何把 fork 宣传语直接当结论的做法，本手册视为未完成的调研。**

---

## 目录

- [0. 一页速查](#0-一页速查)
- [1. 问题定义：KV Cache 的成本模型与量化收益边界](#1-问题定义kv-cache-的成本模型与量化收益边界)
- [2. llama.cpp 上游基线解剖](#2-llamacpp-上游基线解剖)
- [3. 市场版图：fork、PR 与跨栈实现](#3-市场版图forkpr-与跨栈实现)
- [4. 学术方法库](#4-学术方法库)
- [5. 归因：为什么 fork 常优于原版，以及何时更差](#5-归因为什么-fork-常优于原版以及何时更差)
- [6. SeaVow：自适应 KV 量化框架（项目纲领与技术扩展）](#6-seavow自适应-kv-量化框架项目纲领与技术扩展)
  - [6.10 MiniCPM5 的固定预算配方](#610-minicpm5-的固定预算配方)
- [7. 研发流程：从需求到发布的阶段门禁](#7-研发流程从需求到发布的阶段门禁)
- [8. 算法设计指南](#8-算法设计指南)
- [9. 工程实现指南](#9-工程实现指南)
- [10. 评测体系](#10-评测体系)
- [11. 风险与陷阱清单](#11-风险与陷阱清单)
- [12. 案例研究](#12-案例研究)
  - [12.7 CUDA 小码本查找与检索复测](#127-cuda-小码本查找与检索复测)
  - [12.8 最大误差查询头加权与配对检索](#128-最大误差查询头加权与配对检索)
  - [12.9 K/V 分路诊断与等字节换层](#129-kv-分路诊断与等字节换层)
  - [12.10 三档 AP-Pro 等字节复测与 ORI 服务性能](#1210-三档-ap-pro-等字节复测与-ori-服务性能)
  - [12.11 搜索预算与跨语料验证](#1211-搜索预算与跨语料验证)
  - [12.12 CUDA 单行写入与 KL 评测工具](#1212-cuda-单行写入与-kl-评测工具)
  - [12.13 等长位置对照与关键层复测](#1213-等长位置对照与关键层复测)
  - [12.14 双槽恢复和 32K 预览包验收](#1214-双槽恢复和-32k-预览包验收)
  - [12.15 四头共享解包实验](#1215-四头共享解包实验)
  - [12.16 32K 真实后缀质量评测](#1216-32k-真实后缀质量评测)
  - [12.17 LUT 服务实测与 CUDA 跟踪](#1217-lut-服务实测与-cuda-跟踪)
- [13. 附录](#13-附录)

---

## 0. 一页速查

### 0.1 按目标选型

| 你的目标 | 推荐方案 | 依据 |
|:--|:--|:--|
| 只想要 8-bit、全后端、稳定 | 上游 `-ctk q8_0 -ctv q8_0` | KLD 0.00083 已在模型噪声底附近（Qwen3-4B），53% 内存 |
| 消费级 NVIDIA GPU + 长上下文 + 想 <5 bpw 且保质量 | `llama-tq` 的 TurboQuant `ktq4_1/vtq4_1`（码本）或 `ktq4/vtq4`（trellis） | 4.6 bpw 时 KLD 0.0066，上游 q4_0 为 0.030 |
| 需要 2-bit 极限压缩 | TurboQuant trellis `ktq2/vtq2`（2.6 bpw），**不可用 2-bit 码本** | 码本 2-bit 检索命中 0/36，trellis 为 26–29/36 |
| 通用 CPU 推理 / 需要 MLA / 要追新模型 | 上游 | 上游支持全后端；ik_llama.cpp 2024-08 后未同步主线 |
| Apple Silicon | MLX-LM `--kv-bits 8 --kv-group-size 64` | 融合量化 SDPA；但 **MLA + 量化会崩**，量化与滚动淘汰互斥 |
| 需要 attention sink 精确保护 | 上游 `--keep`（仅保留 sink） | 无通用 sink API；TurboQuant `--tq-protect-sinks` 只保首层 V |
| 自主研发（本手册读者） | 4bit 无损打底 → 2bit 攻坚；K/V 非对称；旋转整形；CUDA 直读 kernel | 见第 6–9 章 |
| 想要开箱即用的非均匀 KV 档位（2.25–8.5 bpw 连续阶梯） | 本 fork：`-ctk hrs_ori -ctv hrs_ori`（8 档任选）或 `-ap ap_ori_pro`（层梯度三档预设） | §6.9 实测表；完整数据见《HRS 指导书》§8 |

### 0.2 十条关键结论

1. 上游 KV 类型白名单只有 10 种，且**全部是权重量化格式的复用**（`common/arg.cpp:281-292`），最低 4 bit（Q4_0 / IQ4_NL）——**没有 2-bit，也没有 1.5-bit**。（A）
2. 上游**已经内置 Hadamard 旋转**：量化 K/V 且 `head_dim % 64 == 0` 时自动启用（`src/llama-kv-cache.cpp:311-345`）。这是很多 fork 曾经的优势，如今已成为上游基线能力。（A）
3. 上游有 **per-layer 额外 scale 张量**（`src/llama-kv-cache.cpp:1477-1494`），但 `ggml_needs_scale()` 目前只对 `NVFP4` / `F8_E4M3` 返回 true（`ggml/src/ggml.c:1379-1389`）——即 Q4_0/Q5_0/Q8_0 系列的 scale 全部藏在块内，**没有块外全局 scale 的表达**。（A）
4. CUDA 侧默认只编译 5 组量化 KV 组合（`ggml/CMakeLists.txt:208`）；未编译的组合会**静默降级为 F16 并告警**（`ggml/src/ggml-cuda/fattn.cu:598-616`），性能收益直接归零。（A）
5. 三条硬约束会直接决定你的方案能否落地：**MLA 模型强制 K/V 同型**（`src/llama-context.cpp:4538-4541`）、**量化 V 必须开 FlashAttention**（`:4582-4591`）、**块大小必须整除 head_dim**（`:4593-4613`）。（A）
6. K/V 敏感性严重不对称：K 的误差经 softmax 指数放大，V 的误差只是线性加权。K 用 per-channel、V 用 per-token 是被多篇论文独立验证的结论（KIVI Table 2）。（B）
7. fork 优于上游的**首要机制不是"位宽更低"，而是"分布建模更贴合 KV"**：非均匀码本 + 旋转整形 + outlier 旁路 + sink 保护，这四件套上游都没有。（A/B）
8. fork 优于上游的**第二机制是 kernel 直读**：上游部分量化 KV 组合会先反量化成 F16 再算，fork 直接在 kernel 里读压缩字节（如 TurboQuant 的 FWHT 域点积）。（A）
9. **"量化 = 压缩"是错误命题**。量化降位宽，不降 token 数；与 eviction / 稀疏化是不同维度。eviction 路线有独立的幻觉与安全风险（MiKV 论点）。（B）
10. 上游自己也踩过量化 KV 的大坑：DeepSeek-V4 量化 K 产生乱码（#25202）、GLM-4.7-Flash + FA 崩溃（#19724）、sparse-FA 下 q8_0 KV 反而慢 2.8×（#28454）、HIP 上量化 KV 比 f16 更慢（#27796）。**"上游 = 稳"同样不成立。**（A）

### 0.3 阅读路线

| 你的角色 | 建议路径 |
|:--|:--|
| 决策者 / 架构师 | 0 → 1 → 3 → 5 → 9.4 |
| 算法工程师 | 1.2 → 4 → 5.1 → 7 → 9.1 |
| kernel 工程师 | 2 → 6 → 8 → 9.2 |
| 评测 / QA | 2.6 → 9 → 10 |
| 只想复现别人的成果 | 3 → 附录 D（复现命令速查） |

---

## 1. 问题定义：KV Cache 的成本模型与量化收益边界

在讨论任何算法之前，先把"我们要优化什么"讲清楚。绝大多数 KV 量化项目的失败，根源不是算法不好，而是**优化错了目标**。

### 1.1 内存成本模型

单条序列、每 token 的 KV 字节数：

```
bytes_per_token = 2 × n_layer_kv × n_kv_head × head_dim × bytes_per_element
```

其中 `bytes_per_element` 随量化格式变化。举例，Llama-3.1-8B（32 层、8 个 KV head、head_dim 128）：

| 格式 | bytes/elem | KV 大小（8K ctx） | KV 大小（128K ctx） |
|:--|--:|--:|--:|
| F16 | 2.000 | 1.00 GiB | 16.00 GiB |
| Q8_0（块 32，2B scale） | 1.0625 | 0.53 GiB | 8.50 GiB |
| Q4_0（块 32，2B scale） | 0.5625 | 0.28 GiB | 4.50 GiB |
| 理想 2-bit（块 32，2B scale） | 0.3125 | 0.16 GiB | 2.50 GiB |

**关键提醒**：计算内存时**必须把量化参数算进去**。一个 2-bit + 每 32 元素一个 FP16 scale 的格式，实际是 2.5 bpw 而不是 2.0 bpw。跨论文比较时若忽略这一点，结论会系统性偏向参数开销小的方案。

上游 `block_q4_0` 定义为 `fp16 d + 16 bytes`，即 18 字节 / 32 元素 = 4.5 bpw（`ggml/src/ggml-common.h:198-199`）；`block_q8_0` 为 34 字节 / 32 元素 = 8.5 bpw（`:255-256`）。这也是为什么 TurboQuant 文档里 `q4_0/q4_0` 标注 4.5 bpw 而非 4.0。

### 1.2 带宽成本模型与 roofline 判断（最重要的一节）

Decode 阶段每生成一个 token，必须完整读一遍 KV cache。这一步是**纯带宽操作**：

```
required_bandwidth ≈ bytes_per_token × n_tokens / TBT
```

其中 TBT 是相邻 token 间隔。判断量化是否值得做，只需一次计算：

- 若 `required_bandwidth` 远低于 HBM 带宽（如 A100 约 1.5–2 TB/s），说明 decode **不是带宽瓶颈**，量化省下的字节换不来吞吐——**这时量化只能省显存，不能提速**。
- 若接近或超过 HBM 带宽，说明已经带宽饱和，量化收益会**直接转化为 TBT 收益**。

**这条判据是整个研发项目的第一步 gate。** 在一个 8K 上下文、7B 模型的 decode 循环里，KV 读取通常只占几百 GB/s 量级，远未饱和；而在 128K 上下文或大 batch 服务场景下，KV 读取会直接打满带宽。**这解释了为什么 TurboQuant 在 32K 上下文上 decode 能快 16–46%，在空上下文上几乎没差别。**

> **决策规则**：立项前先测三个数——当前 ctx 长度下的 KV 字节数、实测 decode TBT、以及由此推出的有效带宽需求。三者对照 HBM 带宽，决定本次研发的目标是"省显存"还是"提吞吐"。两者对应的算法选择完全不同（见 7.8）。

### 1.3 量化 ≠ 压缩：三个正交维度

这是最容易被混淆的地方。KV 压缩有三个互相独立的维度：

| 维度 | 手段 | 减少什么 | 风险 |
|:--|:--|:--|:--|
| **数值量化** | 降位宽（2/3/4/8 bit） | 每元素字节数 | 数值误差 |
| **稀疏 / 驱逐** | 丢弃部分 token 的 KV | token 数 | 信息永久丢失，幻觉与安全风险 |
| **分层存储** | KV 放 CPU/SSD，按需取回 | GPU 显存 | 搬运延迟 |

本手册聚焦**数值量化**，但必须清楚它的边界：

- 量化**不减少 token 数**。128K 上下文从 f16 换成 2-bit，token 数还是 128K，只是每个 token 便宜了。
- 量化与 eviction 可以叠加（MiKV 式：被驱逐的 token 降精度保留而非丢弃），但那是另一条技术线。
- **注意力稀疏性不是 KV 压缩的免费午餐**。KIVI 观测到 Llama-2-13B 的注意力稀疏度达 84.3%（论文 Table 2，B 级），但这意味着 15.7% 的注意力权重不可忽略，单纯按重要性丢弃会直接损失质量。

### 1.4 何时**不该**做 KV 量化

在以下场景，量化的投入产出比为负：

1. **上下文很短（< 4K）且单请求**：KV 占用可忽略，省下的显存不如模型权重重要。
2. **decode 不是带宽瓶颈**：见 1.2，量化只省显存不提速，却要付出全部研发成本。
3. **模型是 MLA 架构且需要 K/V 非对称**：上游强制 K/V 同型（`src/llama-context.cpp:4538-4541`），KIVI 式非对称方案直接不可用，需要为 latent KV 单独做数值研究。
4. **首要目标是极限速度而非显存**：量化 kernel 的解码开销可能超过收益（2-bit 码本 K 的检索任务 0/36 命中就是活例）。
5. **需要完全无损的推理复现**：量化必然引入数值误差，哪怕 8-bit 也在模型噪声底附近而非严格为零。

### 1.5 术语约定

| 术语 | 含义 | 备注 |
|:--|:--|:--|
| **bpw** | bits per value，含量化参数 | 跨论文比较的唯一公平口径 |
| **K cache / V cache** | 注意力键 / 值缓存 | K 对误差敏感，V 可更激进 |
| **per-channel** | 沿 head_dim 方向分组，组内共享 scale | 适合 K |
| **per-token** | 沿 token 方向分组，组内共享 scale | 适合 V |
| **sink** | attention sink，序列开头若干 token 的巨幅激活 | 误量化会全局崩溃 |
| **outlier** | 分布中的极端值 | 需旁路保留或旋转消除 |
| **FA** | Flash Attention | 量化 V 的硬前提 |
| **KLD** | 相对 f16 基线的 KL 散度 | 比 PPL 更灵敏的质量门禁 |
| **TBT / ITL** | 相邻 token 间隔均值 / 分布 | ITL 必须报 p50/p90/p99 |
| **GQA / MQA** | 分组 / 多查询注意力 | 决定 KV head 数，直接影响绝对占用 |
| **SWA** | 滑动窗口注意力 | 只有部分层有 KV |
| **hybrid** | 混合层（线性注意力 + 全注意力） | 只有全注意力层的 KV 可量化 |

---

## 2. llama.cpp 上游基线解剖

搞研发必须先精确知道原版"已经有什么"。这一章全部结论为 **A 级**（直接读 master 源码），行号对应 `a105b19`。

### 2.1 数据流全景

```
模型前向
  └─ K/V 计算 (llama-graph.cpp)
       └─ RoPE / Hadamard 旋转 (llama-kv-cache.cpp:2270-2313)
            └─ cpy_k / cpy_v → ggml_set_rows 写入缓存 (llama-kv-cache.cpp:1497-1586)
                 └─ 缓存张量类型 = type_k / type_v（量化在此发生，后端 set_rows 内核完成）
                      └─ 读取：build_attn_mha (llama-graph.cpp:3197-3360)
                           ├─ FA 路径：q *= k_scale; flash_attn_ext; out *= v_scale
                           └─ 非 FA 路径：mul_mat_ext(k, q, k_scale); mul_mat_ext(v, kq, v_scale)
```

**关键结论：上游的量化是"写入即量化"**——`cpy_k`/`cpy_v` 直接用 `ggml_set_rows` 把 F32 的 K/V 写进已经是量化类型的缓存张量，量化由后端的 set_rows 内核完成。**上游没有"先存 F16、稍后再批量转码"的延迟量化机制**——而这正是 TurboQuant 的关键设计（见 3.2）。

### 2.2 支持的 KV 类型

白名单在 `common/arg.cpp:281-292`（A）：

```cpp
const std::vector<ggml_type> kv_cache_types = {
    GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3,
    GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
};
```

CLI 参数：`common/arg.cpp:2433`（`-ctk/--cache-type-k`）、`:2446`（`-ctv/--cache-type-v`）、`:4173`/`:4186`（`--spec-draft-type-k/-v`，投机解码草稿模型单独指定）。默认值 F16/F16。

**读法**：这 10 种里有 6 种是 4–5 bit 的**权重量化格式复用**（Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/Q8_0）。它们是为**权重分布**设计的块状对称/非对称量化，**不是为 KV 分布设计的**。这是本手册全部算法讨论的起点。

### 2.3 上游的三个"隐性但重要"的能力

很多 fork 宣传的能力，上游其实已经有了。研发前必须分清，否则会重复造轮子。

#### (a) Hadamard 旋转（自动启用）

`src/llama-kv-cache.cpp:311-345`（A）：

```cpp
bool attn_rot_k = !attn_rot_disable && n_embd_head_k_all > 0 &&
                  ggml_is_quantized(type_k) && hparams.n_embd_head_k() % 64 == 0;
...
bool attn_rot_v = !attn_rot_disable && n_embd_head_v_all > 0 &&
                  ggml_is_quantized(type_v) && hparams.n_embd_head_v() % 64 == 0;
```

即：**只要 KV 类型是量化类型且 head_dim 是 64 的倍数，上游自动对 K 和 V 施加正交 Walsh-Hadamard 旋转**（矩阵生成见 `:21-23` `ggml_gen_hadamard`）。K 在 RoPE 前转、V 在读取后转（`:2270-2313`），使缓存里的数值分布更接近各向同性。

**研发含义**：你不需要自己实现 Hadamard。但要注意两点：
- 旋转规模是**自动选择**的：K 的旋转矩阵按 `n_embd_head_k_all` 逐级加倍（`:329-335`），V 固定 64（`:337-343`）。如果你需要特定尺寸的旋转（如 128 点 FWHT），得自己改上游逻辑。
- **旋转配置会被写入 session state**（`:2553-2559` 存 `n_rot_k`/`n_rot_v`，`:2850-2881` 读回时校验），跨版本恢复不匹配会报错。PR #28498 修的就是这个。

#### (b) per-layer 额外 scale 张量

`src/llama-kv-cache.cpp:1477-1494`（A）提供 `get_k_scale(il)` / `get_v_scale(il)`，返回**每层一个 F32 标量张量**。消费点在 `src/llama-graph.cpp:3233-3234`（`q = ggml_mul(q, k_scale)`）、`:3283-3284`（`cur = ggml_mul(cur, v_scale)`）、`:3312`/`:3349`（`ggml_mul_mat_ext` 的 scale 参数）。

**但**：`ggml_needs_scale()` 目前只对 `NVFP4` 和 `F8_E4M3` 返回 true（`ggml/src/ggml.c:1379-1389`）。也就是说，Q4_0/Q5_0/Q8_0/IQ4_NL 的 scale 全在块内，**per-layer 外部 scale 通道虽然存在，但对这些类型不启用**。

**研发含义**：如果你的新类型需要"块内 scale × 层级 scale"两级结构，上游的 `ggml_needs_scale()` 扩展点就是切入点——改这一处，你的类型就能自动获得 per-layer scale 支持。

#### (c) 状态序列化已经考虑旋转元数据

`src/llama-kv-cache.cpp:2553-2559` 写、`:2850-2881` 读。PR #28498 已合并。**你的新类型若引入额外的元数据（如码本版本号、outlier 索引格式），必须同步扩展这里的读写，否则 session 恢复会静默出错。**

### 2.4 三条硬约束（决定方案能否落地）

全部在 `src/llama-context.cpp`（A）：

#### 约束 1：MLA 架构强制 K/V 同型（`:4538-4541`）

```cpp
if ((model->hparams.is_mla() || model->hparams.arch == LLM_ARCH_DEEPSEEK4 ||
     model->hparams.arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
    LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", ...);
    return nullptr;
}
```

**影响**：DeepSeek-V2/V3/V4、GLM-DSA 这类 MLA 模型上，KIVI 式"K 4bit / V 2bit"非对称方案**完全不可用**。这直接砍掉了一大类方案的可适用范围。

#### 约束 2：量化 V 必须开 FlashAttention（`:4582-4591`）

```cpp
if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
    if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
        LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", ...);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", ...);
        return nullptr;
    }
}
```

**影响**：量化 V 的所有实验都必须在 `-fa on` 下做；不能量化 V 的后端（部分 CPU/OpenCL 路径）直接出局。

#### 约束 3：块大小必须整除 head_dim（`:4593-4613`）

```cpp
if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
    const uint32_t blck_size = ggml_blck_size(params.type_k);
    ...
    if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
        LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n", ...);
```

**影响**：group size 不能自由取。head_dim=128 时 G=32/64/128 合法，G=96 非法；head_dim=80（部分模型）时 G=32 合法、G=64 非法。**这要求你的类型在设计时就考虑多 head_dim 兼容性**，或者提供多个 group size 变体。

#### 约束 4（补充）：FP8 cache 的架构黑名单（`:4543-4580`）

FP8 KV 在 MLA、DEEPSEEK32/4/41、GLM_DSA、GLM5_NEXT、MISTRAL_LARGE4、HY_V4、MINIMAX_M3、QWEN4EXP、DFLASH 等架构上被明确拒绝，且要求 scale 有限非零。**新类型应参照这个模式建立自己的架构兼容性矩阵。**

### 2.5 后端支持矩阵（A）

| 后端 | 量化 KV 支持情况 | 关键锚点 |
|:--|:--|:--|
| **CPU** | `vec_dot` 通用路径支持对称量化类型（Q4_0/Q5_0/Q8_0 等）；`to_float` 支持则 V 可用。断言文案："fattn: unsupported K-type" / "fattn: unsupported V-type" | `ggml/src/ggml-cpu/ops.cpp:9049-9055` |
| **CUDA** | 支持 F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/F8_E4M3。**但默认只编译 5 组组合**，其余降级 F16 | `ggml/src/ggml-cuda/fattn.cu:627-642`；`ggml/CMakeLists.txt:208` |
| **Metal** | vec kernel 支持量化 KV；**tensor kernel 路径要求 K/V 为 F16 或 BF16**，否则先反量化成 F16 | `ggml/src/ggml-metal/ggml-metal-ops.cpp:3364-3367` |
| **Vulkan** | `fa_kv_ok` 白名单同上；反量化路径要求 **K 与 V 同时为量化类型**；Intel xe_fa 快路径仅 F16 | `ggml/src/ggml-vulkan/ggml-vulkan.cpp:17794-17815`、`:9512-9513`、`:9560-9577` |
| **SYCL** | oneDNN 已扩展到 Q4_0–Q8_0 与 FP32（PR #25874 已合并）；DPAS 量化 KV FA 已合并（#31125） | PR #25874 / #31125 |
| **OpenCL** | 支持 F16/F32/Q8_0/Q4_0 组合；**禁 kv_rows、禁 bias**；Adreno A7X 直接拒绝混合/量化组合 | PR #23501 相关 |

**CUDA 降级机制的具体代码**（`ggml/src/ggml-cuda/fattn.cu:598-616`，A）：

```cpp
fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
if (vec_case == nullptr) {
    ...
    GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, "
                  "converting K and V to f16 instead (slow). Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n", ...);
    vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
}
```

**这是 fork 优于上游的一条重要机制**：上游的量化 KV 若走的是"先反量化 F16 再算"路径，量化带来的**带宽收益被完全抵消**，甚至因反量化开销而变慢（PR #27796 报告 HIP 上就是这样）。fork 的做法是写专用 kernel **直接读压缩字节**。

**默认编译组合**（`ggml/CMakeLists.txt:206-209`，A）：

```cmake
option(GGML_CUDA_FA_ALL_QUANTS "ggml: compile all quants for FlashAttention" OFF)   # 已弃用
set(GGML_CUDA_FA_QUANTS "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" CACHE STRING ...)
```

`ggml/cmake/common.cmake:60-134` 负责把字符串展开为模板实例，`FA_TYPES` 为 8 种（q4_0/q4_1/q5_0/q5_1/q8_0/bf16/f16/f8_e4m3），`all` 展开为 64 对。**你的新类型要接进这个机制，必须在 `FA_TYPES` 里加名字，并生成 `template-instances/fattn-vec-instance-<K>-<V>.cu` 文件。**

### 2.6 上游 PR 图景

#### 已合并（当前基线能力）

| PR | 标题 | 作者 | 意义 |
|:--|:--|:--|:--|
| [#7372](https://github.com/ggml-org/llama.cpp/pull/7372) | ggml: implement quantized KV cache for FA | JohannesGaessler | **量化 KV 进入 FA 的奠基 PR**。作者自报 pp2048 33.43→35.29 t/s、tg512 10.59→10.71 t/s，wdata 仅增 KiB 级（B） |
| [#14120](https://github.com/ggml-org/llama.cpp/pull/14120) | Pass --keep to llama-server | MightyAlex200 | 把 slot 的 `keep_n` 接到 server，实现 StreamingLLM 式 **sink 保留** |
| [#28392](https://github.com/ggml-org/llama.cpp/pull/28392) | Add FP8 KV-cache support | ORippler | FP8 路径，带 per-layer scale |
| [#28498](https://github.com/ggml-org/llama.cpp/pull/28498) | kv-cache: fix restoring mismatched KV cache rotation by saving exact rotation metadata | eapache | 旋转元数据持久化 |
| [#25202](https://github.com/ggml-org/llama.cpp/pull/25202) | llama: fix quantized kv-cache for dsv4 | am17an | 修 DeepSeek-V4 量化 KV 乱码 |
| [#25391](https://github.com/ggml-org/llama.cpp/pull/25391) | llama: fix DeepSeek-V4 quantized K-cache garbage（禁用该架构的 Hadamard 旋转）+ 回归测试 | Mermiges | **已关闭**：真正的修复在 #25202 |
| [#30541](https://github.com/ggml-org/llama.cpp/pull/30541) | fix on-device state copy sizes for quantized KV caches | wanghqc | 量化 KV 的 state copy 尺寸 |
| [#33382](https://github.com/ggml-org/llama.cpp/pull/33382) | budget graph nodes for KV cache rotation | am17an | 旋转引入的图节点预算 |
| [#31073](https://github.com/ggml-org/llama.cpp/pull/31073) | keep rotation constants on the GPU | anton-iermolenko | 旋转常量常驻 GPU |
| [#32309](https://github.com/ggml-org/llama.cpp/pull/32309) | reuse SWA cells shared by several sequences | am17an | SWA cell 复用 |
| [#31802](https://github.com/ggml-org/llama.cpp/pull/31802) | ggml-cuda: fused q8_0/q4_0/f8_e4m3 KV dequant in the MMA flash-attention kernels | diabluz | **MMA kernel 内融合反量化**——正是"直读量化字节"的上游化努力 |
| [#33534](https://github.com/ggml-org/llama.cpp/pull/33534) | metal: remove the quantized FA kernels for head sizes that are not multiples of 32 | ggerganov | Metal 侧量化 FA 收窄（反向证据） |
| [#21551](https://github.com/ggml-org/llama.cpp/pull/21551) | only warn when using unsupported kv cache types | Green-Sky | 类型不支持时的告警 |
| [#25874](https://github.com/ggml-org/llama.cpp/pull/25874) | Extended SYCL oneDNN SDPA to non-FP16 KV caches | johnkarlhill | SYCL 扩展 |
| [#31125](https://github.com/ggml-org/llama.cpp/pull/31125) | [SYCL] add DPAS flash attention kernel for quantized KV cache | Torchit1 | SYCL DPAS |
| [#19724](https://github.com/ggml-org/llama.cpp/pull/19724) | CUDA backend crash on GLM-4.7-Flash with FA on and quantized KV cache | — | 已合并修复 |
| [#25530](https://github.com/ggml-org/llama.cpp/pull/25530) | GGML_ASSERT in ggml_cuda_op_concat with DeepSeek V4 + quantized KV cache | — | 已合并修复 |

#### 未合并 / 已关闭（重要线索来源）

| PR/Issue | 标题 | 状态 | 价值 |
|:--|:--|:--|:--|
| [#2969](https://github.com/ggml-org/llama.cpp/pull/2969) | KV cache quantized to q8_0 | 关闭未合并 | **最早的量化 KV PoC**。自报 PPL 5.9679→5.9668，但 **CUDA 33 层卸载 pp512 从 585.59→519.90（0.89× 回归）**（B）——量化让 KV 变小，但 kernel 开销吃掉了收益。这是本领域第一课 |
| [#21385](https://github.com/ggml-org/llama.cpp/issues/21385) | Per-head adaptive KV cache quantization: lossless q4_0 on hybrid models, +8% quality on standard models | Issue | **按 head 自适应**的构想，唯一带质量收益数字的上游提案（B） |
| [#33243](https://github.com/ggml-org/llama.cpp/pull/33243) | ggml: add Q2_0M quantization for KV cache (CPU + Vulkan) | 开放 | 2-bit KV 的上游推进 |
| [#33261](https://github.com/ggml-org/llama.cpp/issues/33261) | RFC: Add Q2_1 (2.50 bpw min/max) quantization type for KV cache | 开放 Issue | 2.5 bpw 的 RFC 阶段 |
| [#25352](https://github.com/ggml-org/llama.cpp/pull/25352) | Add E8 lattice 2-bit KV cache quantization (GGML_TYPE_E8_2) | 关闭未合并 | 2-bit 格点码 |
| [#24050](https://github.com/ggml-org/llama.cpp/pull/24050) / [#24049](https://github.com/ggml-org/llama.cpp/pull/24049) | Add TQ3_0 3.5bpw symmetric KV cache quantization | 关闭未合并 | TurboQuant 风格 3.5bpw |
| [#21131](https://github.com/ggml-org/llama.cpp/pull/21131) | Add TurboQuant KV cache quantization (4.57× compression) | 关闭未合并 | TurboQuant 上游化尝试（被上游拒绝） |
| [#21192](https://github.com/ggml-org/llama.cpp/pull/21192) | kv-cache: TurboQuant random orthogonal rotation before K/V quantization (Alg.1) | 关闭未合并 | 随机正交旋转 |
| [#21241](https://github.com/ggml-org/llama.cpp/pull/21241) | ggml: add PolarQuant KV cache quantization | 关闭（AI policy violation） | PolarQuant |
| [#21307](https://github.com/ggml-org/llama.cpp/pull/21307) | ggml: add TurboQuant KV cache quantization | 关闭（AI policy violation） | — |
| [#22441](https://github.com/ggml-org/llama.cpp/pull/22441) | ROCm: Add TurboQuant 4-bit KV-cache quantization for RDNA4 | 关闭未合并 | AMD 侧移植 |
| [#23501](https://github.com/ggml-org/llama.cpp/pull/23501) | Optimized FA for OpenCL, add Q4/Q8 KV cache quantization with FA for Adreno GPUs | 关闭未合并 | 移动端 |
| [#23912](https://github.com/ggml-org/llama.cpp/pull/23912) | --split-mode=tensor KV cache quantization support | 关闭未合并 | 多卡张量并行 |
| [#27583](https://github.com/ggml-org/llama.cpp/pull/27583) | llama: add StreamingLLM-style KV eviction for bounded long-context memory | 关闭未合并 | **最完整的驱逐实现尝试**。自报 PPL 6.31→6.48（1024 窗口）（B）。物理缓存固定为 `n_seq_max*(sink+recent)+ubatch`，禁用 context shift |
| [#32240](https://github.com/ggml-org/llama.cpp/pull/32240) | llama: allow separate KV cache types for SWA layers | 开放 | SWA 层单独 KV 类型（Gemma4/gpt-oss） |
| [#33636](https://github.com/ggml-org/llama.cpp/pull/33636) | vulkan: support quantized KV cache in Intel xe_fa FA kernels | 开放 | 最新在途后端支持 |
| [#33664](https://github.com/ggml-org/llama.cpp/pull/33664) | ggml-cpu: support quantized and asymmetric KV in tiled flash attention | 开放 | CPU tiled FA 支持量化与非对称 |
| [#33682](https://github.com/ggml-org/llama.cpp/pull/33682) | CUDA: sparse flash attention decode for a q8_0 K/V cache | 开放 | 稀疏 FA + 量化 |
| [#29368](https://github.com/ggml-org/llama.cpp/pull/29368) | ggml: add Half-Quadratic Quantization type, based of Q4_1 | 关闭未合并 | HQQ，附 PPL 对比表 |
| [#20977](https://github.com/ggml-org/llama.cpp/issues/20977) | Feature Request: TurboQuant support | 关闭 `not_planned` | **上游明确表态不接 TurboQuant** |
| [#5492](https://github.com/ggml-org/llama.cpp/pull/5492) | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | 关闭 | 社区请求 KIVI，无实现 |
| [#7916](https://github.com/ggml-org/llama.cpp/pull/7916) | Any idea of PyramidKV? | 关闭 | 社区询问，无实现 |

**读法**：上游对"新 KV 类型"持谨慎态度——#33243（Q2_0M）、#25352（E8_2）、#24050（TQ3_0）、#21131（TurboQuant）**全部未合并**。这说明：

1. **自研 KV 类型的上游 PR 成功率很低**，研发定位应当是 fork 或插件。
2. 但上游在**持续吸收通用机制**：Hadamard 旋转（来自 fork 思路）、MMA 内融合反量化（#31802）、FP8 KV（#28392）。**通用机制会回流，专用类型不会。** 研发时优先把精力放在"上游缺的通用机制"上，价值更大。

### 2.7 上游已知性能悬崖与 bug（反面证据，全部 A）

| 编号 | 现象 | 对研发的含义 |
|:--|:--|:--|
| [#28454](https://github.com/ggml-org/llama.cpp/pull/28454) | CUDA sparse-fa（DSV4/GLM）无量化 K 路径，q8_0 KV 导致 **~2.8× decode 变慢** | **架构/注意力形态与量化方案强耦合**。稀疏 FA、MLA 的组合必须单独实测，不能从 MHA 的结论外推 |
| [#27796](https://github.com/ggml-org/llama.cpp/pull/27796) | HIP/gfx1201：量化 KV decode **慢于 f16**，且越低比特越慢 | 解包开销可以超过带宽收益。**"位宽更低必然更快"是错的** |
| [#28455](https://github.com/ggml-org/llama.cpp/pull/28455) | 量化 KV（q5_x/q4_x）+ `-fa on` **静默回退 CPU attn** | 静默降级是评测的头号陷阱。**每次跑 benchmark 都要确认 kernel 路径** |
| [#29371](https://github.com/ggml-org/llama.cpp/pull/29371) | CUDA FA 处理量化 KV 效率低，**随上下文变差** | 量化 KV 的性能衰减曲线与 f16 不同，必须扫上下文深度 |
| [#26409](https://github.com/ggml-org/llama.cpp/pull/26409) | SYCL `--split-mode tensor` 量化 KV 下 3× 变慢 + 挂死 | 多卡 + 量化是雷区 |
| [#21915](https://github.com/ggml-org/llama.cpp/pull/21915) | 量化 KV 下第二轮对话乱码 | **多轮场景的累积误差**必须单独评测 |
| [#25530](https://github.com/ggml-org/llama.cpp/pull/25530) | DeepSeek V4 + 量化 KV 时 `ggml_cuda_op_concat` assert | 特殊架构 + 量化需要专门的回归测试 |
| [#19724](https://github.com/ggml-org/llama.cpp/pull/19724) | GLM-4.7-Flash + FA + 量化 KV 触发 CUDA 崩溃 | 同上 |
| [#31802](https://github.com/ggml-org/llama.cpp/pull/31802) | MMA FA 内融合 q8_0/q4_0/f8_e4m3 反量化 | **正面信号**：上游正在把"直读量化字节"变成标准能力（已合并） |
| [#25391](https://github.com/ggml-org/llama.cpp/pull/25391) | DeepSeek-V4 量化 K 产生乱码（已关闭，修复见 #25202） | **Hadamard 旋转不是普适安全**。特定架构下旋转会破坏分布 |

---

## 3. 市场版图：fork、PR 与跨栈实现

本章的调研口径：**只收录有代码或可运行产物**的方案，论文-only 的方法放在第 4 章。

### 3.1 图谱总览

```
                     KV Cache 量化方法族
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
   数值量化              稀疏/驱逐            系统层
   (本手册重点)          (正交维度)          (正交维度)
        │                   │                   │
   ┌────┼────┐         ┌────┴────┐        ┌────┴─────┐
   │    │    │         │         │        │          │
 KIVI KVQuant      Streaming SnapKV     ShadowKV  FlexKV
 SKVQ RotateKV       H2O    PyramidKV
 QAQ  ZipCache
 TurboQuant(llama-tq)  MLX-LM      ik_llama.cpp
 RotorQuant/PlanarQuant/IsoQuant
 llama-tq    TurboQuant-Vulkan
 0xSero/turboquant(vLLM)  TheTom/turboquant_plus
```

### 3.2 llama.cpp 专用 fork（重点）

#### (a) ik_llama.cpp — 功能先行型

| 项 | 内容 | 等级 |
|:--|:--|:--|
| 仓库 | https://github.com/ikawrakow/ik_llama.cpp | A |
| 许可证 | MIT | A |
| 分叉状态 | README 自述"2024-06 起 fork，**2024-08 最后同步上游**"，2026 年底已大幅分叉 | A |
| 后端覆盖 | **仅 CPU（AVX2/NEON）与 CUDA**，README 明确不支持 ROCm/Vulkan/Metal | A |

**KV 相关能力**（README 明确列出）：

| 能力 | PR | 状态 |
|:--|:--|:--|
| Hadamard 变换用于 K-cache | [CPU #1033](https://github.com/ikawrakow/ik_llama.cpp/pull/1033)、[CUDA #1034](https://github.com/ikawrakow/ik_llama.cpp/pull/1034) | 均已合并 |
| Hadamard 变换用于 V-cache | [#1527](https://github.com/ikawrakow/ik_llama.cpp/pull/1527) | 已合并 |
| 低 PPL 的 Q4_0 KV cache | [#1547](https://github.com/ikawrakow/ik_llama.cpp/pull/1547) | 已合并 |
| `Q8_KV` 8-bit KV 类型 | [#208](https://github.com/ikawrakow/ik_llama.cpp/pull/208) | README 记载 |
| MLA 允许 `Q8_0` cache | [#206](https://github.com/ikawrakow/ik_llama.cpp/pull/206) | README 记载 |
| CPU FlashMLA 允许全部量化类型 | [#1641](https://github.com/ikawrakow/ik_llama.cpp/pull/1641) | README 记载 |
| 融合 `dequant_hadamard` 算子 | [#1852](https://github.com/ikawrakow/ik_llama.cpp/pull/1852) | README 记载 |
| 修量化 K-cache 的 `vec_dot` | [#2887](https://github.com/ikawrakow/ik_llama.cpp/pull/2887) | 已合并 |

**PR #2887 是本手册最重视的一条 fork 教训**（README 原文，A）：修复通用 CPU FA 的量化 K-cache `vec_dot`，此前 **`-ctk q6_0` 会导致 PPL 937**。

> **教训 1**：fork 也会写出"能跑但结果错"的量化 kernel，而且**只有跑 PPL 才发现**。这直接证明了第 9 章"质量门禁必须前置到每次 kernel 改动"的设计原则。

**其他已知限制**（README，A）：
- `-rtr` 会把 RAM 张量全部 repack，k-quant 无 CUDA 行交错实现 → 回落 CPU，PP 变慢。
- FlashMLA-3 需 Ampere+。
- `-cuda graphs=0` 可规避 graph split + 部分卸载下的乱码。

**定位**：ik_llama.cpp 的价值是**证明了 KV 专属特性可以先行落地**（Hadamard K/V、Q8_KV、MLA+量化组合），但它 2024-08 后未同步主线，新模型支持与 bug 修复都需要自己 backport。**作为研发参照而非生产依赖。**

#### (b) llama-tq（TurboQuant）— 目前最完整的 KV 量化栈

| 项 | 内容 | 等级 |
|:--|:--|:--|
| 仓库 | https://github.com/LL4nc33/llama-tq | A |
| 文档 | `docs/turboquant.md`（含完整算法与数据表）、`docs/benchmarks/README.md` | A |
| 分支 | 默认分支 `turboquant` | A |
| 后端 | **CUDA-only**（CPU 有慢参考实现），其他后端沿用上游类型 | A |

**这是本手册研究得最深的方案**，因为它是目前唯一在 llama.cpp 上完整落地"现代 KV 压缩栈"的实现。

##### 算法架构

**KTQ（K-cache）**：

- **v1 码本型**（`ktq{1..4}_1`）：RHT（共享随机符号模式 + FWHT）→ Lloyd-Max 码本 → 无偏 scale 搜索。**关键设计：Attention kernel 对 Q 做一次 FWHT，直接与码本值点积，K 在 decode 路径上从不显式反量化。**
- **v3 trellis 型**（`ktq{2,3,4}_3s`）：128 个 K 值一块，保留 4 个最大值为 FP16 outlier，其余做 128 点 FWHT + Viterbi trellis（12 状态位）。

**VTQ（V-cache）**：

- **v1 码本型**（`vtq{1..4}_1`）：固定 D×D 旋转（graph 级的 `self_v_rot`）+ 块内码本查表。
- **v2 trellis**（`vtq*_2` / `vtq*_2s`）：组级 Viterbi trellis，共享状态 + 共享 scale。`_2` 用 16 位移位寄存器（65536 状态），`_2s` 用 12 位（4096 状态）。
- **v3 outlier-split**（`vtq*_3`）：trellis + 每块 4 个 FP16 outlier。
- `vtq3_v8`：trellis 3-bit + 每块 2 个 FP16 outlier。

**块布局**（A，文档原文）：

- KTQ 码本块：`[d(fp16)][qs 索引][sb[4] 32 位符号（全块共享）]`
- trellis 块：`[d(fp16)][start_state(u16)][packed indices]`
- outlier 变体：每 128 值块附 4 个 fp16 outlier

**无仿射 zero-point，而是码本 + 每块归一化因子 `d`。**

##### 质量数据（Qwen3-4B Q4_K_M，wikitext-2，KLD vs f16）

以下为 `docs/turboquant.md` 原始表格（A，仓库自测数据）：

| K / V | bpw (K+V)/2 | KLD | Same top p |
|:--|--:|--:|--:|
| f16/f16（FA off，模型噪声底） | 16 | 0.00065 | 99.0% |
| q8_0/q8_0 | 8.5 | 0.00083 | 98.6% |
| **q4_0/q4_0（上游格式）** | 4.5 | **0.030** | 93.0% |
| ktq4_1/vtq4_1（码本） | 5.0 | 0.022 | 93.6% |
| ktq3_1/vtq3_1（码本） | 4.25 | 0.079 | 88.8% |
| **ktq2_1/vtq2_1（2-bit 码本）** | 3.0 | **0.40** | **73.5%** |
| **ktq4/vtq4（trellis）** | 4.6 | **0.0066** | 96.5% |
| **ktq3/vtq3（trellis）** | 3.6 | **0.020** | 94.1% |
| **ktq2/vtq2（trellis）** | 2.6 | **0.086** | 88.0% |
| **ktq1/vtq1（1-bit 码本）** | 2.0 | **4.36** | **19.0%** |

**交叉验证（gpt-oss-20b MXFP4 与 Gemma-4-12B Q4_K_M，同表）**：

| K / V | gpt-oss KLD | Gemma-4 KLD |
|:--|--:|--:|
| q8_0/q8_0 | 0.021 | 0.11 |
| q4_0/q4_0 | 0.37 | 0.52 |
| ktq4_1/vtq4_1 | 0.36 | 0.51 |
| ktq2_1/vtq2_1 | 3.64 | 2.10 |

**这张表里有四个极重要的结论**：

1. **在 4-bit 档，上游 `q4_0` 与 TurboQuant 码本型 `ktq4_1` 质量几乎相同（0.030 vs 0.022）**，但 trellis 型 `ktq4/vtq4` 在**更低的 4.6 bpw** 上做到 0.0066，**接近 q8_0 的 5 倍精度**。
2. **2-bit 码本彻底失效**（KLD 0.40，top-p 73.5%）。**这是"位宽越低越好"最直接的反例。**
3. **gpt-oss 对 K 极敏感**（任何 4-bit K 类型 KLD ≈ 0.35），而 V 4-bit 只贡献 0.04。**K/V 敏感度必须逐模型实测，不能用通用结论。**
4. **Gemma-4 对 V 敏感**（`vtq2_1` KLD 1.53）。**敏感性方向在不同模型上是相反的。**

##### 长上下文检索（29k token 精确复制任务，Qwen3-4B，36 prompt）

| K / V | 命中 |
|:--|--:|
| f16/f16 | 32/36 |
| q8_0/q8_0 | 31/36 |
| q4_0/q4_0 | 28/36（另一处记录） |
| ktq4_1/vtq4_1 | 32/36 |
| ktq3_1/vtq3_1 | 28/36 |
| **ktq2_1/vtq2_1** | **0/36（完全丢失）** |
| **ktq2/vtq2（trellis）** | **26–29/36** |
| ktq4/vtq4 | 32/36 |
| ktq3/vtq3 | 30–31/36 |

**这是整个 KV 量化领域最重要的一张表**：同为 2-bit 级别，**trellis（带 outlier + 旋转 + 全局最优块内码）能保住检索能力，纯码本则完全崩溃**。差异不来自位宽，来自**异常值处理与分布整形**。

##### 性能数据（RTX 2060，Qwen3-4B，decode t/s：空 ctx / 16k / 32k）

| K / V | bpw | decode | prefill 32k |
|:--|--:|--:|--:|
| f16/f16 | 16 | 92.2 / 53.0 / 37.3 | 762 |
| q8_0/q8_0 | 8.5 | 89.8 / 59.5 / 43.9 | 718 |
| q8_0/vtq4_1 | 6.5 | 87.4 / 60.2 / 45.3 | 707 |
| ktq4_1/vtq4_1 | 5.0 | 88.3 / 60.8 / 46.4 | 734 |
| q4_0/q4_0 | 4.5 | 89.5 / 64.0 / 50.1 | 724 |
| ktq2_1/vtq2_1 | 3.0 | 88.6 / 63.4 / 49.2 | 733 |

**关键观察**：**空上下文时所有方案几乎一样（88–92 t/s）**；**32k 上下文时量化方案快 17–35%**。这完美印证了 1.2 节的 roofline 判断——**量化的收益只在长上下文下显现**。

##### 对比上游的直接实测

`docs/benchmarks/README.md` 记录了同一 upstream commit 与 fork 的对跑（A，仓库自测）：

- **双 RTX 2060、32k 上下文**："Decode with a quantized KV cache at long context is where the fork is furthest ahead (its flash attention decode kernels read `q8_0` and the TurboQuant types directly): **1.24–2.2 times upstream at 32k**"
- **RTX 3090 / 4060Ti / 5090**（`q8_0` KV，upstream → llama-tq）：
  - RTX 3090：74.0 → **103.3** t/s
  - RTX 4060 Ti：40.6 → **48.7** t/s
  - RTX 5090：140.9 → **183.2** t/s
- **空上下文 decode 变化在 ±0.5% 以内**——**收益完全来自带宽**。

##### 代价与失效模式（必须写进手册）

| 代价 | 数据 |
|:--|:--|
| trellis 类型 decode 比码本慢 | 空 ctx 12–14%，8k 21–22%，32k 31–34% |
| trellis 类型首次 prompt 慢 | **1.5–4.5×**（编码器在 prompt 后集中跑一遍） |
| `vtq*_2`（16 状态位）比 `vtq*_1` 慢约 3× | RTX 2060 20–27 t/s |
| head_size 必须是 128 的倍数 | gpt-oss（head 64）自动回落到同位宽码本型 |
| 延迟量化（f16 staging）占额外显存 | 7k prompt 约 69 s vs 5 s（关闭 `--no-tq-deferred-k/v` 时） |
| `--tq-mixed-v` 分层/分头 V 类型 | **未测精度**，文档明确标注 "Not measured for accuracy" |

**研发含义**：TurboQuant 用**"首 prompt 慢、稳态快"**换取了极致压缩比。若你的使用场景是长文档一次性问答（prefill 主导），这个取舍是错的；若是长会话/多轮（decode 主导），它是对的。**这必须写进需求文档。**

##### 源码锚点（自研时的必读清单）

| 文件 | 内容 |
|:--|:--|
| `ggml/src/ggml-common.h` | 块结构：`block_ktq*_1`、`block_vtq*_1`、`block_vtq*_2`、`block_vtq*_3`、`block_vtq3_v8` |
| `ggml/src/ggml-trellis.{c,h}` | trellis 码表、CPU 组编码器/解码器、outlier 选择；`GGML_TRELLIS_L=16`、`GGML_TRELLIS_L_S=12` |
| `ggml/src/ggml-cuda/fattn-tq.cuh` | `vec_dot_fattn_vec_KQ_ktq`、`vec_dot_fattn_vec_KQ_ktq_trellis`、`dequantize_V_ktq`、`dequantize_V_vtq*` |
| `ggml/src/ggml-cuda/fattn-vec-dispatch-ktq-trellis.cu` | trellis K 类型的 vector kernel 分派 |
| `ggml/src/ggml-cuda/set-rows.cu` | KV 写入：`k_set_rows_pq`、`k_set_rows_pq_warp`、trellis 编码器实例 |
| `ggml/src/ggml-cuda/trellis-encode.cuh` | CUDA Viterbi 编码器（蝶形共享内存 DP，L≤14 放 shared memory，L=16 走寄存器 + 共享交换缓冲） |
| `ggml/src/ggml-cuda/fattn-tq-wmma.cu` | tensor-core decode：D=128/256/512 的 tile 反量化到 f16 + WMMA 16×16×16 |
| `ggml/src/ggml-cuda/fattn-vec-gqa.cu` | GQA decode：每 GQA 组一个 block，一 warp 一行 |
| `ggml/src/ggml-cuda/trellis.cu` | 每设备码表 + 回溯池（L=12: 32 MiB，L=16: 2 MiB/SM） |
| `ggml/src/ggml-quants.c` | CPU 侧 KTQ/VTQ 量化/反量化 + `PQ_CODEBOOK_*` 常量 |
| `src/llama-kv-cache.cpp` | per-layer 类型、sink/层保护、延迟 K/V staging、V 旋转 |

#### (c) RotorQuant / PlanarQuant / IsoQuant — 旋转结构降复杂度

| 项 | 内容 | 等级 |
|:--|:--|:--|
| 仓库 | https://github.com/scrya-com/rotorquant | A |
| llama.cpp fork | https://github.com/johndpope/llama-cpp-turboquant ，分支 `feature/planarquant-kv-cache` | A |
| 论文 | https://www.scrya.com/rotorquant.pdf | C（自托管 PDF，未见 arXiv） |

**核心论点**（README，A）：TurboQuant 用 d×d Walsh-Hadamard 变换（butterfly network，log₂(d) 级，跨全部 128 维），**PlanarQuant（2D Givens）与 IsoQuant（4D 四元数）用独立的小块正交旋转，O(d) 而非 O(d log d)，完全可并行、无元素间依赖**。

| 方案 | 旋转 | 参数量 | 状态 |
|:--|:--|--:|:--|
| TurboQuant | WHT butterfly 128 维 | 16,384 | Production (llama.cpp) |
| PlanarQuant | Givens 2D | 256 | Production (llama.cpp) |
| IsoQuant | 四元数 4D | 512 | Production (llama.cpp) |

**自报对比**（Llama 3.1 8B Instruct Q4_K_M，RTX 5090，对称 3-bit，C 级——README 自报，未独立验证）：

| 指标 | TurboQuant 3-bit | IsoQuant 3-bit |
|:--|--:|--:|
| PPL (wiki-2) | 7.07 | **6.91** |
| Decode (tok/s) | 93 | **119（+28%）** |
| Prefill (tok/s) | 722 | **3,822（5.3×）** |

**研发价值**：这是"旋转结构"这一维度的独立探索，证明 **d×d 正交变换不是必需的**。小旋转在 llama.cpp 里实现成本低得多（无跨元素依赖，可完全向量化），是一个值得验证的低成本起点。**但其数据为 C 级，必须自行复现。**

#### (d) TurboQuant-Vulkan（Trellis-coded，AMD/Intel/NVIDIA）

https://github.com/tsuyu122/TurboQuant-Vulkan ，C 级：3-bit KV、Lloyd-Max 高斯码本、自述 4.57× 压缩、Vulkan 后端。业余项目，无质量数据。

#### (e) 其他 fork（速览）

| 仓库 | 特点 | 等级 |
|:--|:--|:--|
| https://github.com/atomicmilkshake/llama-cpp-turboquant | TurboQuant + TriAttention GPU KV 剪枝，自述 Qwen3-8B / RTX 3080 达 75 t/s | C |
| https://github.com/unixsysdev/llama-turboquant | TurboQuant 3-bit KV | C |
| https://github.com/BoFan-tunning/llama.cpp-MTP-TurboQuant | TurboQuant + MTP 投机解码 | C |
| https://github.com/iamwavecut/llama-cpp-triattention | TurboQuant + TriAttention | C |
| https://github.com/Aristo94/GSQHalo.cpp | AMD Strix Halo，GSQ 量化 + Q8_0 KV + 每 slot 单 KV 流 + SSD 持久化 | C |
| https://github.com/destroyor/llama-vulkan-dflash | Vulkan + DFlash，trellis-coded KV | C |
| https://github.com/KaiFelixBennett/gemma4-turboquant-rdna4 | Gemma-4-31B 256K on RDNA4，TurboQuant KV + HIP-graph-safe FA | C |
| https://github.com/AndreTelles1988/llama.cpp-daqe | DAQE：per-layer KV 量化 | C（★0） |
| https://github.com/tsuyu122/TurboQuant-Vulkan | 见上 | C |

### 3.3 跨栈实现（不在 llama.cpp，但方法可迁移）

| 项目 | 栈 | KV 量化能力 | 等级 |
|:--|:--|:--|:--|
| [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) | MLX (Apple) | `QuantizedKVCache(group_size=64, bits=8)`，仿射量化，存储 `(packed uint32, scales, biases)`，`step=256` 分块增长；`KVCache.to_quantized()` 支持事后转换；**反量化融合进 `quantized_scaled_dot_product_attention`**，不落地 FP16 KV | A |
| [0xSero/turboquant](https://github.com/0xSero/turboquant) | vLLM | TurboQuant 3b K / 2b V + Triton kernel；8×RTX 3090 上 Qwen3.5-27B-AWQ，131k ctx 释放 30 GB KV | A/C |
| [TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus) | Python | TurboQuant Python 实现；其 PR "Phase B: port TurboQuant to llama.cpp" 已关闭 | C |
| [scrya-com/rotorquant](https://github.com/scrya-com/rotorquant) | llama.cpp | 见 3.2(c) | A/C |
| [RyanCodrai/turbovec](https://github.com/RyanCodrai/turbovec) | Rust | 基于 TurboQuant 的向量索引（非 KV） | C |

**MLX-LM 的已知限制（A，来自其 issue/PR）**：

- **量化分支直接拒绝 attention sink**：`Quantized SDPA does not support attention sinks.`（抛 `ValueError`）。而 `RotatingKVCache(max_size, keep=4)` 的 `keep=4` 正是 sink 近似——**量化与滚动淘汰不可组合**：`to_quantized()` 抛 `NotImplementedError`。
- **MLA 模型 + 量化 KV 直接崩溃**：[issue #2057](https://github.com/ml-explore/mlx-lm/issues/2057) 报 `'list' object has no attribute 'swapaxes'`，修复 PR [#2058](https://github.com/ml-explore/mlx-lm/pull/2058) 仍开放。
- 3/5/6-bit 时 packed 宽度计算错误（[PR #2008](https://github.com/ml-explore/mlx-lm/pull/2008)）。
- `step=256` 重分配在 24GB Apple Silicon 触发 macOS 内核 panic（[issue #1920](https://github.com/ml-explore/mlx-lm/issues/1920)）。

> **MLX-LM 的教训直接适用于 llama.cpp**：量化 KV 与 sink、量化 KV 与滚动淘汰、量化 KV 与 MLA，这三对组合都是雷区。

### 3.4 稀疏 / 驱逐方向（正交维度，速览）

| 方法 | 核心 | llama.cpp 落地状态 |
|:--|:--|:--|
| StreamingLLM | 保留开头 sink + 最近窗口，丢弃中间 | 上游部分落地：PR #14120 接通 `--keep`；完整驱逐 PR #27583 关闭未合并 |
| H2O | 累积注意力打分 + heavy-hitter + recent | 无 llama.cpp 实现 |
| SnapKV | 观察窗打分 + 池化选 top-k + 保 sink | 无 llama.cpp 实现 |
| PyramidKV | 层间预算金字塔分配 | 仅上游 issue #7916 提及 |
| MiKV | **不丢弃**，被驱逐的 KV 降精度保留 | 无实现，但**方法论价值最高**（见 4.3） |

### 3.5 系统层方向（正交维度，速览）

| 方法 | 核心 | 与量化的关系 |
|:--|:--|:--|
| ShadowKV（ICML 2025 Spotlight） | 低秩 K/V + CPU 卸载 + 精确 KV 选择 | **不是数值量化**。但"量化后再卸载"的组合是可行方向 |
| FlexKV | GPU→CPU→SSD 三层 KV store + RadixTree 索引 | **不是数值量化**。与量化正交，可叠加 |
| basinkv（llama.cpp/SGLang/vLLM） | Bounded-VRAM 稀疏 KV serving | C 级，新仓库（★199） |
| MemVanta | 低内存 C++20 运行时，mmap 权重 + paged KV | C 级 |

---

## 4. 学术方法库

论文方法为算法设计提供组件，但**几乎没有一个直接落在 llama.cpp 上**。本章给出"机制—可外推性—落地难度"的映射。

### 4.1 核心方法对照表

| 方法 | 论文 / 会议 | 官方仓库 | 核心机制 | 报告结论（B 级） | 在 llama.cpp 的可落地性 |
|:--|:--|:--|:--|:--|:--|
| **KIVI** | arXiv:2402.02750, ICML 2024 | [jy-yuan/KIVI](https://github.com/jy-yuan/KIVI) | **K per-channel + V per-token**，group=32，2-bit 非对称 + residual R=128 全精度窗口；融合 dequant+matmul | Llama-2-13B GSM8K 22.67→20.77（fake 2bit 仅 12.21）；峰值显存 −2.6×（含权重）；batch ×4；吞吐 2.35–3.47× | **可外推**。但需新增 2-bit 类型 + per-channel K 布局；post-RoPE 缓存与 per-channel 组合需改写入路径 |
| **KVQuant** | arXiv:2401.18079, NeurIPS 2024 | [SqueezeAILab/KVQuant](https://github.com/SqueezeAILab/KVQuant) | ① per-channel Key ② **pre-RoPE Key** ③ NUQ 非均匀码本 ④ per-vector dense-and-sparse outlier | WikiText-2：4bit **<0.02 PPL**（3.7× 节省）、3bit **<0.1 PPL**（4.8×）、2bit <0.5 PPL（6.9×）；pre-RoPE 改善 0.82 PPL；per-vector sparse 额外改善 0.19 PPL | **强烈可外推**，是最适合 llama.cpp 的低风险基线。③ 需离线标定，④ 需稀疏 kernel |
| **QAQ** | arXiv:2403.04643（预印本） | [ClubieDong/QAQ-KVCacheQuantization](https://github.com/ClubieDong/QAQ-KVCacheQuantization) | K/V 敏感度分离 + 注意力感知 outlier（两端 α% 分位数外保留 FP16）+ attention window 5 | 最高 10× 压缩；**不处理 outlier 时下游任务下降 12%–26%**，处理 outlier 代价仅约 4% 压缩率 | **结论可外推**，尤其"outlier 不处理掉 12–26%"。无正式会议版本，引用需标注 |
| **SKVQ** | arXiv:2405.06219, COLM | [cat538/SKVQ](https://github.com/cat538/SKVQ) | ① channel reorder（KMeans 聚类分组，索引可融合进投影权重）② clipped dynamic quant（组级裁剪）③ sliding window w=128 保 FP16 ④ sink 前 5 token 保 FP16 ⑤ 量化参数用 **FP8(E4M3)** 存 | K 2bit + V 1.5bit 几乎无损；LongBench 掉点 <5%；NIAH 32k：SKVQ 272.2 vs KIVI 244.5；**FP8 参数下真实位宽 2+8×2/32=2.5bit**（FP16 参数为 3bit） | **可外推**。reorder + FP8 参数对 llama.cpp 尤其友好（离线、低算力）。1.5bit 需新类型。论文的 7× 加速是理论值，不可作验收承诺 |
| **ZipCache** | arXiv:2405.14256, NeurIPS 2024 | [ThisisBillhe/ZipCache](https://github.com/ThisisBillhe/ZipCache) | ① channel-separable tokenwise 量化（参数开销低）② normalized attention score 做显著性 ③ 解耦近似 → 与 FA 兼容 | Mistral-7B GSM8K：4.98× 压缩，精度仅降 0.38%；LLaMA3-8B 4k：prefill −37.3%，decode −56.9%，GPU 内存 −19.8% | 压缩/精度可外推；**延迟与内存数字是其自有 baseline 下的结果，llama.cpp 必须重测**。② 需注意力分数，与 FA 路径耦合深 |
| **RotateKV** | arXiv:2501.16383, IJCAI 2025 | [ZunhaiSu/RotateKV](https://github.com/ZunhaiSu/RotateKV) | ① Outlier-Aware Rotation：channel reorder + **FWHT** ② Pre-RoPE Grouped-Head Rotation ③ Attention-Sink-Aware Quant | 2bit WikiText-2 LLaMA-2-13B **PPL 退化 <0.3**；GSM8K 退化 <1.7%；峰值内存 −3.97×；batch ×5.75；decode 加速 2.32× | 部分可外推。需实现 FWHT + 分组 head 旋转。**仓库自述部分吞吐声明需自写 CUDA kernel 才能复现**，吞吐结论必须自行复现 |
| **TurboQuant** | arXiv:2504.19874 | —（论文无官方代码；实现见 3.2/3.3） | 随机旋转 → 坐标服从 Beta 分布 → 近独立 → 每坐标独立标量量化；MSE 量化器有偏 → 加 **1-bit Quantized JL (QJL)** 残差变换 | KV cache 量化 **3.5 bits/channel 绝对质量中性**，2.5 bits/channel 轻微退化；与信息论下界差常数因子 ≈2.7 | 已被 llama-tq 落地。**QJL 残差在 llama-tq v5 被移除**（文档记载），说明实现代价高 |
| **MiKV** | arXiv:2402.18096 | **无官方仓库** | 重要性感知混合精度：重要 KV 高精度，被 eviction 的 KV **降精度保留**（不丢弃） | 观测纯 eviction 导致安全破坏 / 幻觉 / 上下文丢失；保留极少量被 evict 信息（低精度）即可显著恢复 | **方法论价值最高**。与量化正交，强烈建议纳入设计。引用须标注无官方代码 |
| **KVSharer** | arXiv:2410.18517（ICLR 2025 **Withdrawn**） | [yangyifei729/KVSharer](https://github.com/yangyifei729/KVSharer) | 跨层 KV 共享：**反直觉结论——共享"更不相似的" KV 反而更能保住性能** | KV cache 计算量 −30%，生成加速 ≥1.3×，性能无显著下降 | 结论可作设计原则。**官方实现仅 HF-Transformers Python**，无 C++ 实现，需自研 |
| **ShadowKV** | arXiv:2410.21465, ICML 2025 Spotlight | [ByteDance-Seed/ShadowKV](https://github.com/ByteDance-Seed/ShadowKV) | 低秩 key cache + value cache 卸载到 CPU + 精确 KV 选择 | A100 上 batch 最大 ×6，吞吐最高 3.04× | **不是数值量化**。仅作为"量化 + 卸载 + 稀疏选择"的系统参照 |
| **FlexKV** | arXiv:2512.16148 | [taco-project/FlexKV](https://github.com/taco-project/FlexKV) | 分布式 KV store + GPU→CPU→SSD 三层 + RadixTree 索引 | 已并入 SGLang 与 NVIDIA Dynamo | **不是数值量化**。属于"量化后 KV 放哪、怎么搬"的系统层问题 |
| **QuaRot / SpinQuant** | arXiv:2404.00456 / 2405.16406 | — | Hadamard 旋转的权重量化版本 | — | **注意**：KVQuant 论文**不含** Hadamard；Hadamard 在 KV 场景的实例是 RotateKV / TurboQuant / ik_llama.cpp |

### 4.2 数值机理的四条硬结论

这些结论跨架构成立，是算法设计的物理基础。

#### (a) K 与 V 的敏感性来源不同

- **K 的误差经 softmax 指数放大**进入注意力权重。KIVI Table 2（LLaMA-2-13B）给出量化证据（B 级）：

| 指标 | per-token | per-channel | 倍数 |
|:--|--:|--:|--:|
| K 相对重建误差 `‖X_K−X'_K‖_F/‖X_K‖_F` | 13.67 | **4.55** | per-channel 好 ~3× |
| 注意力分数误差 `‖A−A'‖_F/‖A‖_F` | 47.00 | **9.60** | per-channel 好 ~5× |
| V 对输出的相对误差 `Δ=‖A·X_V−A·X'_V‖_F/‖A·X_V‖_F` | **3.55** | 49.89 | per-token 好 ~15× |

- **设计结论**：K → per-channel（沿 head_dim 分组，隔离 outlier channel）；V → per-token（沿 token 分组，把误差限制在单个 token 内）。
- **但必须逐模型验证**：TurboQuant 的实测显示 gpt-oss 对 K 极敏感、Gemma-4 对 V 敏感——**方向会反转**（见 3.2(b)）。

#### (b) K 的 outlier 是"固定 channel"型，V 的 outlier 是"token"型

- K cache 有少数固定 channel 幅值极大，**跨 token 稳定**（KIVI §3.2、KVQuant §2）。这正是 per-channel 对 K 有效的原因。
- V cache 无固定 channel 模式，但存在 outlier token（KIVI Fig.2）。
- **RoPE 后** K 的 channel 结构会被打散（RoPE 对成对 channel 施加不同角度，混合了幅值不同的 channel），但**这反而让 post-RoPE 量化更均匀**——这解释了为什么上游选择缓存 post-RoPE K 也能工作。

#### (c) pre-RoPE vs post-RoPE 量化

| 项 | 结论 | 证据 |
|:--|:--|:--|
| K **pre-RoPE** 优于 post-RoPE | 3bit LLaMA-7B 上 **PPL 改善 0.82** | KVQuant 附录 H（Table 10），B 级 |
| 机理 | RoPE 按位置对成对 channel 施加不同角度 → 混合幅值不同的 channel，outlier 结构被打散 | KVQuant §3.2 |
| 实现代价 | 需"反量化后再做 RoPE"的融合 kernel；改 K 写入路径 | — |

**在 llama.cpp 的落地难度**：中等偏大。当前 `src/llama-kv-cache.cpp:2270-2313` 的 K shift 路径是"量化 K → cast F32 → RoPE → 回写"。改成 pre-RoPE 意味着缓存 pre-RoPE K、attention 内做 dequant→RoPE，**会与上游已内置的 Hadamard 旋转顺序冲突**（上游是 RoPE 前后各转一次）。

#### (d) 注意力稀疏性不等于可以随便丢

KIVI 观测 LLaMA-2-13B 注意力稀疏度 84.3%（Table 2，B 级）。含义是：
- **量化比驱逐更适合做"无损压缩"**——量化保留全部 token 的信息（只是变粗糙），驱逐则永久删除。
- MiKV 的观察更直接：**纯 eviction 路线引入安全破坏、幻觉、上下文丢失**；即使保留极少量低精度信息，也能大幅恢复退化。

### 4.3 常见误引（研究时必须避开的坑）

以下错误在二次资料中流传甚广，**本手册逐条纠正**：

| 错误说法 | 实际情况 |
|:--|:--|
| "KVQuant 用了 Hadamard 变换" | **错**。arXiv:2401.18079v6 全文 "hadamard" 出现 0 次，README 亦无。Hadamard 在 KV 场景对应 RotateKV / TurboQuant / ik_llama.cpp |
| "EvalPlus 是 arXiv:2309.12288" | **错**。2309.12288 是 "The Reversal Curse"。EvalPlus 正确为 arXiv:2305.01210 |
| "MATH 数据集是 arXiv:2109.01177" | **错**。2109.01177 是天文论文。正确为 arXiv:2103.03874 |
| "NIAH 有 arXiv:2307.07170 + gkamita/llama-needle-leh" | **错**。2307.07170 是物理论文；该仓库当前 404。**NIAH 请用 RULER 内置任务** |
| "KVSharer 有 llama.cpp 实现" | **错**。官方仓库只有 HF-Transformers Python 实现（`DynamicDictCache`），无 C++ 代码 |
| "KIVI 已在 llama.cpp 落地" | **错**。只有上游 issue #5492（已关闭），无实现 |
| "H2O/SnapKV/PyramidKV 在 llama.cpp 有实现" | **错**。均为论文或个人实验，无 llama.cpp fork 实现 |

---

## 5. 归因：为什么 fork 常优于原版，以及何时更差

这一章是本手册的**核心论证**。结论不是"fork 更好"，而是：**fork 在特定维度上做了上游没做的事，因此在这些维度上更好；但 fork 放弃了通用性、稳定性与持续维护，因此在这些维度上更差。**

### 5.1 四条正向机制

#### 机制 1：分布建模贴合 KV，而非复用权重格式（最主要）

**上游的做法**：`common/arg.cpp:281-292` 的白名单里，6 种 4–5 bit 类型（Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/Q8_0）全部是为**权重分布**设计的块状量化。这些格式假设：块内数值大致服从对称或简单非对称的钟形分布，用一个 FP16 scale（Q4_0）或 scale+min（Q4_1）描述。

**KV 的实际分布**：K 有少数固定 channel 的极端幅值（KIVI §3.2、KVQuant §2），V 有 outlier token。这种分布下，"一个 scale 管 32 个元素"会把正常元素挤到量化区间的一小段，**有效位宽被 outlier 吃掉**。

**fork 的做法**：
- TurboQuant：RHT 旋转 + Lloyd-Max 码本 + 无偏 scale 搜索（3.2(b)）。
- KVQuant：per-channel + 非均匀 datatype（NUQ）+ per-vector dense-and-sparse outlier。
- SKVQ：channel reorder + 组级裁剪。

**可量化的证据**：同为 4–4.6 bpw，TurboQuant `ktq4/vtq4` KLD 0.0066 vs 上游 `q4_0/q4_0` 0.030（Qwen3-4B，A 级仓库数据）。**同等字节下，误差小 4.5 倍。** 这不是"位宽更低"，是"分布建模更准"。

#### 机制 2：kernel 直读压缩字节，消除反量化开销

**上游的现状**：CUDA 侧未编译的 K/V 组合会先转成 F16 再算（`ggml/src/ggml-cuda/fattn.cu:598-616`）；Metal 的 tensor kernel 路径要求 K/V 为 F16/BF16，否则先反量化（`ggml-metal-ops.cpp:3364-3367`）；Vulkan 的反量化路径要求 K 与 V 同时量化（`ggml-vulkan.cpp:9560`）；HIP 上量化 KV 甚至比 f16 更慢（上游 issue #27796）。

**fork 的做法**：
- TurboQuant 的 KTQ 码本：**Attention kernel 对 Q 做一次 FWHT，直接与码本值点积，K 在 decode 路径上从不显式反量化**（3.2(b) 源码锚点 `fattn-tq.cuh`）。
- TurboQuant 的 GQA decode kernel：2-bit 码本放寄存器，3/4-bit 码本放 shared memory，block scale 每元素应用一次。
- ik_llama.cpp 的 `dequant_hadamard` 融合算子（PR #1852）。

**可量化的证据**：llama-tq 对比上游 commit，32k 上下文 decode **1.24–2.2×**（A 级仓库数据）。

**上游正在收敛**：[PR #31802](https://github.com/ggml-org/llama.cpp/pull/31802) 已合并，把 q8_0/q4_0/f8_e4m3 的反量化融进 MMA FA kernel。**这条机制会持续回流上游——想做出持久价值的研发，应该做上游缺的通用机制，而不是再写一个 4-bit 格式。**

#### 机制 3：KV 专属的结构化处理

上游缺失、fork 已有的四类结构：

| 结构 | 解决的问题 | 代表实现 |
|:--|:--|:--|
| **Attention sink 保护** | 序列开头 token 的巨幅激活被误量化会导致全局崩溃 | 上游 `--keep`（仅保留 sink，PR #14120）；llama-tq `--tq-protect-sinks`（保首层 V）；SKVQ（sink 前 5 token FP16） |
| **Recent window 保精度** | 最近的 token 权重最高 | KIVI residual R=128；SKVQ sliding window w=128 |
| **Outlier 旁路** | 少量极端值主导量化范围 | KVQuant per-vector dense-and-sparse；llama-tq `ktq*_3s`（每 128 值 4 个 FP16）、`vtq*_3`、`vtq3_v8` |
| **分层/分头预算** | 不同层/头的敏感度差异巨大 | llama-tq `--tq-protect-layers`（首尾 N 层用 q8_0）；上游 issue #21385（按 head 自适应） |

**分层保护的可量化证据**（llama-tq，A 级）：gpt-oss-20b 上，`ktq4_1/vtq4_1` 配 `--tq-protect-layers 2/4/8`（对应 4/8/16 层用 q8_0），KLD 从 0.36 降到 **0.235 / 0.180 / 0.087**。**而且"首层比末层更重要"——只保护前 8 层得到 0.144。**

#### 机制 4：数据流设计（延迟量化 / 批量编码）

上游是"写入即量化"（`src/llama-kv-cache.cpp:1497-1586`，`ggml_set_rows` 直接写入量化张量）。

llama-tq 引入了**延迟量化**：prefill 阶段 K/V 先以 F16 暂存，在 prefill→decode 边界**一次性批量转码**（文档记载 `deferred V quantization enabled`）。收益：
- 转码只在边界跑一次，而不是每个 token 都跑（trellis 的 Viterbi 编码器对每个新 token 都要执行，是主要开销来源）。
- 通过 `--no-tq-deferred-k/v` 可关闭暂存以省显存。

**代价**：额外一层 F16 暂存显存 + 首次 prompt 慢 1.5–4.5×。

### 5.2 六类反向情形：fork 更差的六个地方

**必须写进决策文档，否则就是在做技术宣传。**

#### (a) 通用性与后端覆盖

| 方案 | 后端覆盖 | 后果 |
|:--|:--|:--|
| llama-tq (TurboQuant) | **CUDA-only**（CPU 慢参考实现），其他后端沿用上游类型 | 非 NVIDIA 用户拿不到任何收益 |
| ik_llama.cpp | **仅 CPU + CUDA**，README 明确不支持 ROCm/Vulkan/Metal | AMD/Apple 用户无解 |
| 上游 | CPU/CUDA/Metal/Vulkan/SYCL/OpenCL/Hexagon/ROCm 全覆盖 | 通用 |

#### (b) 上游持续修复 bug，fork 不会自动获得

上游已合并的量化 KV 修复：#25202（DeepSeek-V4 乱码）、#25391（回归测试）、#30541（state copy 尺寸）、#28498（旋转元数据）、#19724（GLM-4.7-Flash 崩溃）、#25530（DeepSeek V4 assert）、#33534（Metal head size 收窄）。

**ik_llama.cpp 的等价事故**：PR #2887 修复前，`-ctk q6_0` 导致 **PPL 937**。**fork 也会写出错的量化 kernel。**

#### (c) 上游自身也有量化 KV 的性能悬崖

见 2.7 节全部条目。**"上游 = 稳"同样不成立**——上游有 sparse-FA 慢 2.8×、HIP 更慢、静默回退 CPU 等公开 bug。这些是上游在修的公开 bug，而 fork 的等价缺陷不会自动被修，也不会被广泛报道。

#### (d) 维护成本与分叉风险

- ik_llama.cpp **2024-08 后未同步主线**（README 自述）。上游新增模型需要自己 backport。
- llama-tq 是单人主导（★12）。作者即项目。
- 上游正在推进：#33243(Q2_0M)、#33261(Q2_1 RFC)、#32240(SWA 独立 KV 类型)、#33636(Vulkan xe_fa 量化 KV)、#33664(CPU tiled FA 量化+非对称)、#33682(CUDA sparse FA 量化 decode)。**其中任何一条合并，都会侵蚀 fork 的独家优势。**

#### (e) 精度退化是真实的，且方向不可预测

- 2-bit 码本 K：Qwen3-4B 长文检索 **0/36**，gpt-oss KLD 3.64。
- gpt-oss 对 K 极敏感（任何 4-bit K ≈ 0.35 KLD），Gemma-4 对 V 敏感。
- **不存在"在所有模型上都不掉点"的量化方案。** 声称如此的宣传语需要立刻警惕。

#### (f) 方案自带复杂度和陷阱

- trellis：decode 慢 12–34%，首 prompt 慢 1.5–4.5×。
- `vtq*_2`（16 状态位）比 `vtq*_1` 慢约 3×。
- head_size 必须是 128 的倍数，否则回落。
- MLX-LM：量化与 sink 不兼容、量化与滚动淘汰不兼容、MLA + 量化直接崩。

### 5.3 条件化选型表

| 场景 | 推荐 | 依据 |
|:--|:--|:--|
| 消费级 NVIDIA GPU + 长上下文 + <5 bpw 且保质量 | llama-tq `ktq4_1/vtq4_1`（速度优先）或 `ktq4/vtq4`（精度优先） | 3.2(b) 全量数据 |
| 只要 8-bit + 全后端 + 稳定性 | 上游 `-ctk q8_0 -ctv q8_0` | KLD 0.00083 在噪声底；53% 内存 |
| 通用 CPU 推理 / 需要 MLA / 要追新模型 | 上游 | 后端覆盖 + 持续修复 |
| 需要 attention sink 精确保护 | 上游 `--keep`；或 llama-tq `--tq-protect-sinks` | 无通用 sink API |
| 需要层/头级预算自适应 | llama-tq `--tq-protect-layers` / `--tq-mixed-v`（后者精度未测） | gpt-oss KLD 0.36→0.087 |
| Apple Silicon | MLX-LM `--kv-bits 8 --kv-group-size 64` | 融合量化 SDPA；避开 MLA + 滚动淘汰组合 |
| AMD GPU | 上游 + `GGML_CUDA_FA_QUANTS`（HIP 侧需自行验证） | TurboQuant 无 HIP 实现；注意 #27796 的解包开销问题 |
| 需要 KV 稀疏/有界服务 | basinkv / MemVanta 类（C 级，需自行验证） | 上游无对应物 |
| **自主研发** | 4bit 无损打底 → 2bit 攻坚；K/V 非对称；旋转整形；CUDA 直读 kernel | 见第 6–9 章 |

### 5.4 一句话结论

> **fork 的优势是"做了一件上游没做的事"，不是"fork 这个身份"。** 一旦上游把这件事做完（#31802 已经把反量化融合做进 MMA kernel），fork 的对应优势就消失了。**研发的可持续性来自"提出上游还缺的能力"，而不是"实现一个更窄的格式"。**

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

- **免乘法 QK**：KVTQ 摘要是"三元化消掉 attention 块内乘法"这条路径的公开先例，与本手册 4.2 节的 K/V 机制分析互补。
- **细粒度动态量化**（Fine-Grained Dynamic Quantization）对应 L2 的分组粒度（K per-channel / V per-token）与 L3 的逐层自适应。
- **关键缺口**：KVTQ 摘要声称"超低位宽仍保质量"，但**未披露长上下文检索集命中率**——这正是 llama-tq `ktq1_1` 0/36 教训的位置（下条）。**引用 KVTQ 时必须同时引用该失败案例，否则读者会得出"纯 1-bit 三元可行"的错误结论。**

**引用纪律**：对外只能写作"KVTQ（ICLR 2024 投稿，被拒；未发表）"，不得写"KVTQ 论文证明…"。它提供方向线索，**不是可复现基线**。

三元方向的**其他可核实来源**：

| 技术 | 来源 | 内容 |
|:--|:--|:--|
| GSQ 的 `GumbelQuantizerTernary` | [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ)，arXiv 2604.18556 | 独立 sign/mask logits，码本 `{-1,0,+1}×scale`，~1.58 bpw；**输出仍是标量 + 分组 scale，可复用 INT kernel** |
| BitNet b1.58 | 三元权重量化范式 | `{-1,0,+1}` 的加法内核可行性已被硬件验证 |
| SPARTA（[arXiv 2610.34824](https://arxiv.org/abs/2610.34824)） | 稀疏三元 LLM 加速器 | 长上下文下 KV 流量是主要瓶颈；自适应注意力 |
| Gumbel-Softmax 松弛搜索 | GSQ | "3–8 levels for ternary and 3 bpp respectively"——温度退火的松弛搜索是三元表示的标准训练法 |

**用户提出的数学改写需修正**：`QK^T = Σ_{K_i=1}Q_i − Σ_{K_i=−1}Q_i` 在代数上成立，但**注意分组 scale 仍是乘法**（`scale·(Σ⁺−Σ⁻)`），且 decode 阶段瓶颈是带宽不是 FLOPs（第 1.2 节 roofline）。因此三元的真实收益是**字节数下降**，不是"把乘法变加减"。把它当作计算优化会误判优化目标。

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

### 6.9 实装快照：Herrscher 档位家族与 AP-*-Pro（2026-12-19）

> 本节是本章纲领的第一次实装对账（证据等级：A，全部为本仓库实测）。完整数据、复现命令、与设计的逐项偏差清单见姊妹文档《SeaVow-HRS-Head级非均匀KV量化技术指导书》§8；本节只给全景与裁决。

**四层架构的实装状态**（fork `integration/upstream-518320e0`，上游 518320e0 / 468 commits 已并入）：

| 层 | 实装内容 | 状态 |
|:--|:--|:--|
| **L1 codec** | Herrscher 8 档：BLL 8.5 / KIA 7.5 / ORI 6.5 / VER 5.5 / RAT 4.5 / INA 3.5 / VEM 2.5 / FIN 2.25 bpw——真实旋转后样本拟合的 Lloyd-Max 码本 + 16/32 点逐块尺度搜索 + LS-α 旋转 + 逐档输出增益 1/γ（FIN 为三值码本 {−0.215, 0, +0.215}，7B 三进制紧排 + fp16 d） | ✅ CPU + CUDA 全通；GPU FA 原生（prefill→MMA、decode→VEC，152× 提速修复后与 f16 同级） |
| **L2 整形** | Hadamard 旋转（复用上游机制）+ 增益校准 | ✅ |
| **L3 分配** | `-ap` 保留历史层梯度；`-ap-profile` 读取 `hrs_profile_v2`。Spark ISWA 支持连续 K 头组、统一 V；MiniCPM5 每层只接受一组 K。 | 当前试用配方无头拆分，不归因于头级混配 |
| **L4 kernel** | 7 个混合 K/V FA 对进入白名单并验证直通：`bll-kia, kia-ori, ori-ver, ver-rat, rat-ina, ina-fin, vem-fin` | ✅（头分组路径的内核依赖已就绪） |

**历史层梯度实测**（Spark-X2.6-4B：9 层全注意力 + 27 层 SWA，两套均分配 KV；下表位宽和百分比仅算全注意力载荷。c512/b512/16 chunks；KLD = 2 chunks vs f16 base；带 * 者为 12-07 同协议测）：

| 配置 | B_eff | PPL (CPU) | PPL (GPU) | KLD | 全注意力载荷（vs f16） |
|:--|--:|--:|--:|--:|--:|
| f16 | 16 | 9.6388 | 9.6388 | — | 100% |
| BLL | 8.5 | 9.6647 | — | 0.00323 | 53% |
| KIA | 7.5 | 9.6514 | — | 0.00326* | 47% |
| ORI | 6.5 | 9.6172 | — | 0.00580 | 41% |
| VER | 5.5 | 9.7327 | — | 0.0119* | 34% |
| RAT | 4.5 | 9.6885 | — | 0.03696 | 28% |
| INA | 3.5 | 9.7585 | — | 0.14696 | 22% |
| **AP-ORI-Pro** | 7.61 | **9.6297** | 9.6655 | **0.00332** | 47.6% |
| **AP-RAT-Pro** | 6.22 | **9.6576** | 9.6884 | **0.00946** | 38.9% |
| **AP-VEM-Pro** | 3.22 | **9.7546** | 9.7909 | **0.2677** | 20.1% |

**裁决（对照 §6.8 立项过滤器与 §6.6 P2 门禁）**：

1. **历史收益**：AP-ORI-Pro 相比 BLL 少 0.89 bpw，KLD 接近（0.0033 vs 0.0032）。Spark 整体 KV 位宽按两套缓存实算：`(allocated_full + allocated_swa) / (2304 × slots_full + 6912 × slots_swa)`。
2. **未达成**：三档未全面胜出。ORI 的 PPL/KLD 优于旧 AP-RAT-Pro，但 6.5 高于 6.22 bpw，不构成严格支配。旧 AP-VEM-Pro 的 PPL 与 INA 接近，KLD 却高约 80%。
3. **后续验证**：Spark 分组图已修复，固定 CUDA 完整 tile 归约后，同档 RAT 分组与未分组 PPL 同为 19.7091；这只验证数值一致性。[Spark 5×5](../research/results/compare5_cuda/RESULTS.md) 与 [MiniCPM5 v3 3×3](../research/results/moe_gpu/v3/RESULTS.md) 分表。MiniCPM5 v3 对齐后 AP-ORI/RAT/VEM 分别为 6.497768/4.497628/3.382813 bpw，当时仅 ORI 在三份语料上均降低 KLD，PPL 仍微升。后续编码器见 §6.10。

### 6.10 MiniCPM5 的固定预算配方

**实验选择（2026-12-20）**：MiniCPM5-15B-A2.5B NanoPlus 原生 28 层，ORI-Pro 选 Q25 + V128，RAT-Pro 日常平衡候选为 L12 Q25 + S10，VEM-Pro 保留 Metric2。通过 `-ap-profile FILE` 读取下表 JSON；`-ap` 仍是历史层梯度。三档仍处于实验阶段。RAT 的原三份语料平均 PPL 略高于常规档，VEM 检索表现随题集变化。新构建的实际解码性能见 §12.12，§12.10 的旧数字不能用于当前构建。

| 配方 | bpw | PPL(Q) ↓ | KLD ↓ | Same top ↑ | IBIS | LARK/WREN |
|:--|--:|--:|--:|--:|--:|--:|
| 常规 ORI | 6.5 | 15.877957 | 0.016814 | 93.562% | 9/9 | — |
| [ORI-Pro Q25 + V128](../research/results/moe_gpu/family1/profiles/ori-q25-v128.json) | 6.497768 | 15.869474 | 0.014150 | 93.775% | 9/9 | — |
| 常规 RAT | 4.5 | 16.165729 | 0.075189 | 86.291% | 9/9 | 18/18 |
| [RAT-Pro Q25](../research/results/moe_gpu/family1/profiles/rat-old.json) | 4.497628 | 16.217482 | 0.056968 | 88.252% | 9/9 | 18/18 |
| [RAT-Pro Q25 + S10](../research/results/moe_gpu/family3/rat-s10.json) | 4.497628 | 16.189340 | 0.058234 | 87.761% | — | — |
| 常规 INA | 3.5 | 19.153256 | 0.290051 | 74.788% | 8/9 | 16/18 |
| [VEM-Pro Q25 + 15%](../research/results/moe_gpu/family1/profiles/vem-old.json) | 3.382813 | 18.062527 | 0.225546 | 77.206% | 6/9 | 15/18 |

常规档为标称位宽，AP 为 c512 实际 `allocated / (1792 × slots)`，含 CUDA padding。§12.10 列出 c512 和 c4096 的实配字节、[质量记录](../research/results/moe_gpu/family1/profiles/quality.csv)及 [IBIS 逐题结果](../research/results/moe_gpu/family1/ibis/retrieval.csv)。[LARK/WREN](../research/results/moe_gpu/metric2/keys/retrieval.csv) 使用另一批题，破折号表示未测。S10 的质量与新题见 §12.11。§12.9 的 L25→L8 候选在 HERON 多答对两题，但一份语料 PPL 回退 1.97%；§12.10 的 L25→L16 候选在 IBIS 少答对一题。两者均未替代 Metric2。

**为什么分别选择两种编码器？**

1. [v4](../research/results/moe_gpu/v4/RESULTS.md) 固定层表：RAT 使用 LS，L12 的 V 降至 INA；VEM 使用坐标下降，全部 K 为 INA，L3/4/6/10/14/23/25 的 V 为 VEM，其余 V 为 INA。层号从 0 开始。
2. [Metric1](../research/results/moe_gpu/metric1/RESULTS.md) 对每个 32 元素 K 块，以同一 token 的 16 个共享该 KV 头的旋转后查询切片组成 Q。取 `A = QᵀQ`，以 `M = (1−w)I + wA/mean(diag(A))` 给重构误差加权，Q25 指 `w=0.25`。只用当前查询，无未来信息。两档均关闭 V 门控加权。
3. [Metric2](../research/results/moe_gpu/metric2/RESULTS.md) 增加 `attention_error.key_mse_slack_pct`。15 表示每块平方误差至多为 LS/CD **初始**码的 1.15 倍，按实际 fp16 尺度复核。省略表示无上限；0 表示不能增加误差。加上限后，RAT 对原 Q25 的 PPL/KLD 分别升 0.46%/4.46%；VEM 分别降 0.64%/0.72%，但 Same top 降 0.751 个百分点。VEM 对常规 INA 的三项分布指标在三份语料上都更好，仍须单测检索。

---

## 7. 研发流程：从需求到发布的阶段门禁

本章给出可执行的研发流程。每阶段有明确的**输入 / 输出 / 门禁 / 退出条件**，门禁不通过不进入下一阶段。

```
P0 立项与基线 ──▶ P1 数值机理研究 ──▶ P2 算法设计 ──▶ P3 ggml 集成
                                                      │
                     P6 发布 ◀── P5 公平评测 ◀── P4 Kernel 实现
                              （与 P3 并行迭代）
```

### P0 立项与基线（1 周）

**输入**：业务场景、目标模型、目标硬件。
**动作**：

1. **锁定上游 commit**。记录 `git rev-parse HEAD`，全文引用统一用这个 SHA。
2. **建立基线矩阵**：
   ```
   {f16, q8_0, q4_0} × {K-only, K+V} × {FA on} × {单 GPU}
   ```
   每个组合记录：PPL、KLD、decode tok/s、实测 KV 显存、prefill tok/s。
3. **做 roofline 判断**（见 1.2）：算当前场景的有效带宽需求 → **确定本次研发目标是"省显存"还是"提吞吐"**。
4. **记录环境**：GPU 型号/驱动/CUDA 版本、编译 flags、模型文件 hash、llama.cpp 编译选项。

**门禁**：
- [ ] 能明确说出"本次研发的成功指标是什么"（如：32k ctx 下 decode tok/s 提升 ≥30%，且 KLD ≤0.01）
- [ ] 已确认目标模型架构（GQA / MQA / MLA / hybrid / SWA），并标注哪些方案因此不可用
- [ ] 基线数据完整，含 `llama-bench` 与 `llama-perplexity` 的原始输出文件

**退出条件**：不满足则**不开工**。没有明确指标的量化研发必然变成玄学调参。

### P1 数值机理研究（1–2 周）

**输入**：P0 基线。
**动作**：新增一个只读探针工具（建议 `tools/kv-quant-probe`），在真实模型上导出：

| 观测量 | 用途 |
|:--|:--|
| 每层 K/V 的 channel 统计（均值、方差、最大值位置） | 定位 outlier channel，验证 K 的 per-channel 假设 |
| 每 token 的 K/V 范数分布 | 验证 V 的 per-token 假设，定位 outlier token |
| per-token vs per-channel 的 NRMSE（复现 KIVI Table 2） | 确认粒度选择 |
| 注意力分数误差 `‖A−A'‖_F/‖A‖_F` | K 量化误差的真实放大器 |
| 输出误差 `Δ=‖A·X_V−A·X'_V‖_F/‖A·X_V‖_F` | V 量化误差的真实影响 |
| 前若干 token 的激活幅值 | 定位 attention sink |
| 逐层/逐头的敏感度排序 | 为分层预算提供依据 |

**模型选择**（至少 3 个，覆盖不同敏感度画像）：
- GQA + SwiGLU：Llama-3.1-8B、Qwen2.5-7B
- Sliding Window + SwiGLU：Mistral-7B-v0.3
- MLA（独立实验线）：DeepSeek-V2-Lite 或 DeepSeek-V3
- MQA 对照：Falcon-7B（KIVI 报告 2bit 下明显掉点）

**门禁**：
- [ ] 能用**自己模型上的数据**说明 K 与 V 的敏感度方向（**不要引用论文结论代替实测**）
- [ ] 已确定 outlier 处理策略（旁路 / 旋转 / 裁剪）
- [ ] 已定位 attention sink 的位置与幅值量级
- [ ] 产出一份《KV 分布基线报告》

**退出条件**：如果实测发现目标模型的 K/V 敏感度与文献相反（如 Gemma-4 对 V 敏感），**算法配方必须相应调整**，不要硬套 KIVI。

### P2 算法设计（1–2 周）

**输入**：P1 报告。
**动作**：按第 7 章的配方表选择候选方案，做**离线 fake-quant 评估**（PyTorch/NumPy 层面，不写 kernel）。

**候选方案清单（按风险/收益排序）**：

| 序 | 方案 | 风险 | 收益 | 备注 |
|:--|:--|:--|:--|:--|
| 1 | **KVQuant-lite**：per-channel K + per-token V + 1% outlier 旁路 | 低 | 4bit 近无损 | 几乎不需新 ggml 类型（Q4_0 + 稀疏旁路） |
| 2 | **TurboQuant-lite**：RHT + Lloyd-Max 码本 | 中 | 同位宽下 KLD 降 3–5× | 需新类型 + 码本表 |
| 3 | **SKVQ-lite**：离线 channel reorder + 组级裁剪 + 窗口 + sink | 低 | K 2bit 近无损 | reorder 需改投影权重或运行时重排 |
| 4 | **KVQuant 2-bit**：per-channel K + residual R=128 | 中高 | 2bit 可用 | 需 2-bit 类型 + per-channel 布局 |
| 5 | **Trellis 编码** | 高 | 2.6 bpw 下保质量 | 需 Viterbi 编码器 + 状态表，复杂度最高 |
| 6 | **MiKV-lite**：被驱逐 KV 降精度保留 | 中 | 缓解驱逐副作用 | 与量化正交，可叠加 |
| 7 | **分层/分头预算** | 低 | gpt-oss 上 KLD 0.36→0.087 | 需 per-layer 类型切换机制 |

**门禁**：
- [ ] 每个候选方案在 fake-quant 下的 KLD 已算出，与上游 `q4_0` 同 bpw 对比
- [ ] **平均 bpw 已核算量化参数开销**（含 scale、码本、outlier 索引、状态）
- [ ] 至少一个方案达到"同 bpw 下 KLD 优于上游 q4_0"的目标
- [ ] 已识别出方案的**已知失效边界**（哪些模型/架构/上下文长度下会崩）

**退出条件**：若最优候选仍不能优于上游同 bpw 表现，**回到 P1 重新审视数值机理**，而不是直接进 P3。

### P3 ggml 集成（1–2 周）

**输入**：P2 选定的方案。
**动作**：按第 8.1 节的 12 步 checklist 实现。**先只做 CPU 参考路径**（正确性优先），再进 P4。

**门禁**：
- [ ] 新 ggml 类型注册完成，CPU 侧 quantize/dequantize 通过单元测试
- [ ] CPU 侧 `ggml_mul_mat` 结果与 PyTorch fake-quant 在 1e-3 内一致
- [ ] KV cache 分配、写入（`ggml_set_rows`）、读取路径打通
- [ ] `-ctk` / `-ctv` 可正常指定新类型
- [ ] **`llama-perplexity` 的 PPL 与 fake-quant 预期一致**（这是正确性的端到端验证）
- [ ] session state 序列化/恢复通过（含新元数据）

**退出条件**：CPU 路径 PPL 不一致 = 实现有 bug，**不得进入 P4**。

### P4 Kernel 实现（2–4 周，CUDA 优先）

**输入**：P3 正确的 CPU 实现。
**动作**：按第 8.2–8.4 节设计 CUDA kernel。

**开发顺序建议**：
1. **先写直读版本**（kernel 内直接读量化字节），**不要先写"反量化到 F16 再算"** 的简单版本——后者会让你误以为已经完成任务，实际上量化收益被完全抵消（见 5.1 机制 2）。
2. 再优化：GQA 专用 kernel、shared memory 码本、寄存器驻留、WMMA tensor-core 路径。

**门禁**：
- [ ] CUDA kernel 输出与 CPU 参考实现一致（1e-3）
- [ ] `llama-perplexity` 在 CUDA 下的 KLD 与 CPU 路径一致
- [ ] **确认没有触发 F16 降级路径**（检查启动日志中 `converting K and V to f16 instead` 警告）
- [ ] 32k ctx 下 decode tok/s ≥ f16 基线（否则回 P1 复核 roofline 判断）

### P5 公平评测（1–2 周）

**输入**：P4 完成的实现。
**动作**：按第 9 章执行完整评测。

**门禁**：见 9.4 验收门槛表。**所有指标达标才进 P6。**

### P6 发布（1 周）

**动作**：
- 写 README：算法说明、块布局、复现命令、与上游的对照表
- **明确写出已知限制与失效边界**（这是专业性的标志，也是防止他人重复踩坑）
- 准备上游 PR（若通用机制足够，见 5.4 的可持续性讨论）

---

## 8. 算法设计指南

### 8.1 设计维度总览

一个 KV 量化方案由六个正交的选择构成。**研发的本质就是这六个维度的组合搜索。**

```
量化格式：  均匀标量 ▸ 非均匀码本 ▸ trellis 向量量化
粒度：      per-tensor ▸ per-channel ▸ per-token ▸ per-head ▸ per-layer
分布整形：  无 ▸ 裁剪 ▸ channel reorder ▸ 旋转（WHT / FWHT / 小块正交）
异常值：    无 ▸ 旁路保留 ▸ 稀疏存储（CSR/CSC）
混合精度：  无 ▸ recent window ▸ attention sink ▸ 分层/分头预算
实现策略：  写入即量化 ▸ 延迟批量量化
```

### 8.2 维度一：量化格式

| 格式 | 失真率特性 | 复杂度 | 适用档位 | 代表 |
|:--|:--|:--|:--|:--|
| **均匀对称** | 1/b² | 极低 | 8bit、4bit | 上游 Q8_0/Q4_0 |
| **均匀非对称** | 略优（处理偏置） | 低 | 4bit | 上游 Q4_1/Q5_1 |
| **非均匀码本** | 近最优（标量 MSE 最优） | 中（需码本表 + 查表） | 2–4bit | Lloyd-Max（TurboQuant）、NUQ（KVQuant） |
| **trellis 向量量化** | 更优（块内联合优化） | 高（Viterbi 编码器 + 状态表） | 2–3bit | llama-tq `vtq*_2`、Trellis-coded KV |

**码本设计的要点**：
- Lloyd-Max 码本由高斯假设下的最优标量量化器导出；TurboQuant 用 `Beta(15.5,15.5)`（旋转后坐标服从 Beta 分布的推论）。**注意：这是理论最优，实际 KV 分布是重尾的，所以必须做 scale 搜索**（TurboQuant 搜索 32 个候选 scale 取无偏解）。
- **码本必须离线固定并版本化**：在线学习码本会破坏 session state 的可复现性。
- 码本表大小：2-bit 16 项 → 16×FP16 = 32 B；4-bit 256 项 → 512 B。**放 shared memory 时要核算**（TurboQuant 的 12 状态 trellis 表 16 KB、16 状态 256 KB 走 L2）。

### 8.3 维度二：粒度

| 粒度 | 分组方向 | 优点 | 缺点 | 适用 |
|:--|:--|:--|:--|:--|
| per-tensor | 全张量 | 参数最少 | 最差 | 几乎不用 |
| per-layer | 每层一组 | 参数很少 | 层内差异被忽略 | 低层保护的粗粒度 |
| per-head | 每头一组 | 鲁棒 | 参数 ×heads；GQA 下头少收益有限 | 长尾/多模型 |
| **per-channel** | 沿 head_dim | **隔离 outlier channel** | 需跨 token 统计，流式实现需缓冲区 | **K** |
| **per-token** | 沿 token | **误差局限于单 token** | 无法隔离固定 channel | **V** |
| per-group（块内） | 块内若干元素 | 兼顾精度与参数 | 参数开销上升 | 主流格式（block=32） |

**工程实现要点**：per-channel 意味着 K 的缓存布局要沿 channel 维分组存储，**与当前 ggml 的 head_dim 连续布局冲突**（`src/llama-kv-cache.cpp:233-234` 创建 K 张量为 `[n_embd_k_gqa, kv_size, n_stream]`）。流式场景下 per-channel 还需要 group buffer + 全精度 residual 窗口。**这是 KIVI 式方案在 llama.cpp 上最大的工程成本。**

### 8.4 维度三：分布整形

| 方法 | 复杂度 | 效果 | 参考 |
|:--|:--|:--|:--|
| **组级裁剪**（clip） | 低 | 小幅改善，去除极端值 | SKVQ（裁剪 α） |
| **Channel reorder** | 中（需改权重或运行时重排） | 显著改善（把相似 channel 聚到一起） | SKVQ（KMeans） |
| **全局 WHT / FWHT** | 中（d×d 或 d log d） | 显著改善（分布趋于各向同性） | 上游已内置（2.3a）、RotateKV |
| **小块正交旋转** | 低–中 | 效果可能更好，但实现便宜 | PlanarQuant(2D Givens)/IsoQuant(4D 四元数) |

**关键认知：上游已有 Hadamard。** 你的增量价值应来自：
- **旋转的结构选择**（d×d vs 32/64/128 点 FWHT vs 小块）——llama-tq 实测 128 点 FWHT 对 trellis K 有效（让一个 trellis scale 看到整 128 值的能量），而 32 点 FWHT 用于码本。
- **旋转与码本的联合设计**（TurboQuant 的 RHT：共享随机符号 + FWHT，让坐标近独立）。
- **旋转与异常值的联合处理**（llama-tq 的 KTQ outlier-split：先取 4 个最大值为 FP16，其余做 128 点 FWHT）。

**旋转的代价必须实测**：llama-tq 文档记载，曾尝试在 KTQ cache 上使用图级 Q/K Hadamard 旋转，**结果更差**（文档原文："Hadamard rotation of Q/K in the graph is not applied to KTQ caches, which made them worse"）。**旋转不是越多越好。**

### 8.5 维度四：异常值处理

四种可选策略：

| 策略 | 做法 | 存储开销 | 质量收益 | 复杂度 |
|:--|:--|:--|:--|:--|
| **不处理** | 全部进量化器 | 0 | 基线 | 0 |
| **旋转消除** | 旋转后 outlier 变普通 | 0 | 高 | 中 |
| **旁路保留（FP16）** | 每块取 top-k 存 FP16 | k×2 B / 块 | 高 | 中（需要 top-k 选择 + 额外存储 + kernel 内修正） |
| **稠密-稀疏分离** | 阈值外存稀疏索引 | 变长 | 最高（KVQuant 的 per-vector dense-and-sparse） | 高（需稀疏乘 kernel） |

**关键数据点**：
- QAQ：不处理 outlier 时下游任务下降 **12%–26%**，处理代价仅约 4% 压缩率（B）。
- llama-tq `ktq*_3s`：每 128 值保留 4 个 FP16 outlier，KLD 比纯 trellis 低 3–5 倍（Qwen3-4B，A）。

**实现要点（旁路保留）**：
- 选择策略：按绝对值排序取 top-k（llama-tq 的做法），或按分位数阈值（QAQ 的两端 α%）。
- **kernel 内必须做修正项**：TurboQuant 的 trellis K 在 FA kernel 里显式加上 outlier 修正（`fattn-tq.cuh` 的 `vec_dot_fattn_vec_KQ_ktq_trellis`）。
- **位置信息要存**：outlier 在块内的索引必须记录，否则无法在 kernel 里定位。

### 8.6 维度五：混合精度

| 机制 | 保护对象 | 实现 | 证据 |
|:--|:--|:--|:--|
| **Attention sink** | 开头若干 token 的巨幅激活 | 保持 FP16 或高 bit | 上游 `--keep`；llama-tq `--tq-protect-sinks`（保首层 V）；SKVQ（sink 前 5 token FP16） |
| **Recent window** | 最近 w 个 token | 保持 FP16 | KIVI residual R=128；SKVQ w=128 |
| **分层保护** | 首/末若干层 | 单独指定类型 | llama-tq `--tq-protect-layers`：gpt-oss KLD 0.36→0.087 |
| **分头保护** | 敏感头 | 按 head 指定类型 | 上游 issue #21385（构想阶段） |
| **降精度保留** | 被驱逐的 token | 低 bit 而非丢弃 | MiKV（无官方代码） |

**重要提醒（来自 MLX-LM 的教训）**：`Quantized SDPA does not support attention sinks.` —— **如果你的方案不能同时处理 sink 与量化，它在很多真实场景下会直接不可用。** 序列开头几个 token 的激活幅值常常是其他 token 的数十倍，误量化会让整个 attention 分布崩坏。

**分层保护的优先级**（llama-tq 实测，A）：**首层比末层更重要**。只保护前 8 层得到 0.144 KLD，全保护 24 层得到 0.087。**预算有限时优先保护前面的层。**

### 8.7 维度六：实现策略

| 策略 | 优点 | 缺点 | 适用 |
|:--|:--|:--|:--|
| **写入即量化**（上游） | 简单，无额外显存 | 每 token 都编码，trellis 类编码器开销大 | 均匀格式、码本格式 |
| **延迟批量量化** | 转码只在 prefill 边界跑一次 | 额外 F16 暂存显存；首 prompt 慢 | trellis 类、需重编码的格式 |
| **分级延迟** | 近期 token 保 FP16，历史 token 批量降级 | 实现复杂 | 混合精度方案 |

### 8.8 四档位配方表（可直接执行）

**这是本手册最直接可用的部分。** 每档给出推荐配方、预期表现、已知失效边界。

#### 8 bit 档（"安全档"）

| 项 | 内容 |
|:--|:--|
| **推荐配方** | `-ctk q8_0 -ctv q8_0`（上游，无需自研） |
| **位宽** | 8.5 bpw（含块内 scale） |
| **预期质量** | KLD 0.00083（Qwen3-4B），**已在模型噪声底附近**（f16 FA off 的噪声底是 0.00065） |
| **预期性能** | 空 ctx 与 f16 持平；32k ctx decode 快 17–23% |
| **失效边界** | 几乎无。**但收益有限**（只省 47% 显存，不省 token 数） |
| **何时值得做** | 需要稳定省显存且不追求极限压缩。**这是最推荐的起点** |

#### 4 bit 档（"主力档"）

| 项 | 内容 |
|:--|:--|
| **推荐配方 A（零研发）** | `-ctk q4_0 -ctv q4_0`（上游） |
| **推荐配方 B（质量优先）** | K: 旋转 + per-channel + 1% outlier 旁路；V: per-token + 非均匀码本 |
| **推荐配方 C（速度优先）** | llama-tq `ktq4_1/vtq4_1`（码本，5.0 bpw） |
| **推荐配方 D（质量最优）** | llama-tq `ktq4/vtq4`（trellis，4.6 bpw） |
| **预期质量** | 上游 q4_0：KLD 0.030（Qwen3-4B）/ 0.37（gpt-oss）/ 0.52（Gemma-4）；trellis ktq4：0.0066（Qwen3-4B） |
| **预期性能** | 32k ctx decode 比 f16 快 16–46%（码本/trellis 视 kernel 覆盖） |
| **失效边界** | gpt-oss 对 K 极敏感（任何 4-bit K ≈ 0.35 KLD），**必须分层保护**；某些模型 4-bit K 的长文检索会掉几个 prompt |
| **研发建议** | **这是自主研发最应该发力的档位**：上游在 4-bit 档的质量已经明显落后于 TurboQuant，而 4-bit 的 kernel 复杂度远低于 2-bit |

#### 3 bit 档（"进阶档"）

| 项 | 内容 |
|:--|:--|
| **推荐配方** | K: trellis + 4×FP16 outlier/128 值 + 128 点 FWHT；V: trellis 12 状态位 或 码本 |
| **位宽** | 3.6 bpw（ktq3/vtq3） |
| **预期质量** | KLD 0.020（Qwen3-4B），**≈ 5.0 bpw 的 ktq4_1/vtq4_1（0.022）**——即 3.6 bpw 达到 5.0 bpw 的质量 |
| **预期性能** | decode 比码本型慢 12–34%；首 prompt 慢 1.5–4.5× |
| **失效边界** | **3-bit 码本 K 明显掉点**（ktq3_1 KLD 0.079 vs trellis 0.020，差 4×）；长文检索 28–31/36（f16 为 32/36） |
| **研发建议** | **trellis 是 3-bit 档的关键**。但 Viterbi 编码器实现复杂，建议先用"码本 + outlier 旁路"探路 |

#### 2 bit 档（"极限档"）

| 项 | 内容 |
|:--|:--|
| **推荐配方** | K: trellis + outlier 旁路 + 旋转；V: trellis + outlier 旁路；**必须保留 recent window 与 sink** |
| **位宽** | 2.6 bpw（ktq2/vtq2，含 trellis 结构开销） |
| **预期质量** | KLD 0.086（Qwen3-4B），top-p 88.0%；长文检索 26–29/36（f16 为 32/36） |
| **失效边界** | **2-bit 码本完全不可用**（ktq2_1 KLD 0.40，top-p 73.5%，长文检索 **0/36**）；1-bit 更差（KLD 4.36，top-p 19%） |
| **必做项** | ① outlier 旁路 ② attention sink 保护 ③ recent window 保精度 ④ 逐层/逐头预算 ⑤ 长上下文检索评测 |
| **研发建议** | **2-bit 的全部难点都在异常值处理上，不在编码器上。** 优先把 outlier 机制做对，再考虑 trellis |

### 8.9 配方选择的决策树

```
需要 K/V 不同位宽？
├─ 是 → 模型是 MLA 吗？
│       ├─ 是 → 不可用（上游强制同型）→ 只能同位宽，或为 latent KV 单独研究
│       └─ 否 → 可用：K 4bit / V 2bit 等（KIVI 式）
└─ 否 → 目标 bpw？
        ├─ 8   → 上游 q8_0（不必自研）
        ├─ 4   → 自研价值最高：旋转 + per-channel K + per-token V + outlier 旁路
        ├─ 3   → 必须 trellis 或"码本 + 强 outlier 处理"
        └─ 2   → 必须 trellis + outlier + sink + window + 分层预算；先做 4bit 再降
```

---

## 9. 工程实现指南

### 9.1 新增一个 ggml KV 类型的 12 步 checklist

以新增类型 `SVQ4`（4-bit 非均匀码本）为例。

#### 步骤 1：定义块结构（`ggml/src/ggml-common.h`）

```c
#define QK_SVQ4 128
typedef struct {
    ggml_half d;              // 块归一化因子
    uint8_t qs[QK_SVQ4 / 2];  // 4-bit 索引
} block_svq4;
static_assert(sizeof(block_svq4) == sizeof(ggml_half) + QK_SVQ4/2, "wrong svq4 block size/padding");
```

**约束**：`ggml_blck_size(type)` 返回的块大小必须整除 `head_dim`（`src/llama-context.cpp:4593-4613`）。head_dim 常见值 64/80/128/256，选块大小时要覆盖尽可能多的。llama-tq 选 128 是因为 trellis 编码器的 DP 状态数与块大小绑定。

#### 步骤 2：注册类型枚举与 trait

在 `ggml/include/ggml.h` 加枚举，在 `ggml/src/ggml.c` 的 `type_traits[]` 加条目：

```c
[GGML_TYPE_SVQ4] = {
    .type_name = "svq4",
    .blck_size = QK_SVQ4,
    .type_size = sizeof(block_svq4),
    .is_quantized = true,
    .to_float = dequantize_row_svq4,
    .from_float = quantize_row_svq4,
},
```

**关键扩展点**：若你的类型需要块外全局 scale，让 `ggml_needs_scale()` 返回 true（`ggml/src/ggml.c:1379-1389` 目前只对 NVFP4/F8_E4M3 为 true）。这样会自动获得 per-layer scale 支持（`src/llama-kv-cache.cpp:1477-1494`）和 FA/非 FA 两条路径的 scale 应用（`src/llama-graph.cpp:3233/3283/3312/3349`）。

#### 步骤 3：实现 CPU 量化/反量化（`ggml/src/ggml-quants.c`）

```c
void quantize_row_svq4_ref(const float * x, block_svq4 * y, int64_t k);
void dequantize_row_svq4(const block_svq4 * x, float * y, int64_t k);
```

**要求**：先写 `_ref` 版本（标量、可读、用于交叉验证），再写 SIMD 版本。llama-tq 的做法是 `quantize_row_svq*_0_ref` + 优化的 `quantize_svq*_0`（其 `.obj` 符号可见这一命名惯例）。

#### 步骤 4：实现 CPU `vec_dot`（`ggml/src/ggml-cpu/ops.cpp` 或 arch 目录）

CPU FA 路径依赖 `ggml_get_type_traits_cpu(k->type)->vec_dot`（`ops.cpp:9051`）与 `->from_float`（`:9050`），V 路径依赖 `ggml_get_type_traits(v->type)->to_float`（`:9052`）。断言文案在 `:9054-9055`：

```c
GGML_ASSERT((q_to_vec_dot) && "fattn: unsupported K-type");
GGML_ASSERT((v->type == GGML_TYPE_F32 || v_to_float) && "fattn: unsupported V-type");
```

> **ik_llama.cpp 的 PPL 937 事故就出在这里**（PR #2887）：`vec_dot` 的类型 traits 写错，数值全错但流程照跑。**每次新增类型都要单独验证 `vec_dot` 的类型映射。**

#### 步骤 5：加入 KV 类型白名单（`common/arg.cpp:281-292`）

```cpp
const std::vector<ggml_type> kv_cache_types = {
    ...,
    GGML_TYPE_SVQ4,
};
```

**注意**：白名单里的类型必须**所有后端都能处理**，否则会出现静默降级。上游 PR #21551（已合并）就是"仅在类型不受支持时告警"。

#### 步骤 6：实现 CPU set_rows 写入路径

`cpy_k`/`cpy_v` 通过 `ggml_set_rows` 写入（`src/llama-kv-cache.cpp:1497-1586`）。**CPU 后端的 `set_rows` 需要支持你的类型**（`ggml/src/ggml-cpu/ops.cpp` 的 `set_rows` 实现，对量化目标需要 `from_float` 路径）。

#### 步骤 7：CUDA 侧量化/反量化（`ggml/src/ggml-cuda/`）

- `quantize.cu` / `dequantize.cu` 加 `quantize_row_svq4_cuda` / `dequantize_row_svq4_cuda`
- `ggml-cuda.cu` 的 `supports_op` 加上 `GGML_OP_SET_ROWS` 对新类型的支持
- `convert.cu` 加类型转换路径

#### 步骤 8：CUDA set_rows 内核（`ggml/src/ggml-cuda/set-rows.cu`）

llama-tq 的做法是新增专用内核 `k_set_rows_pq` / `k_set_rows_pq_warp`（码本型）与 trellis 编码器实例。**如果你的编码逻辑复杂（trellis），set_rows 内核必须内联编码器**，否则每 token 都要额外的 kernel launch。

#### 步骤 9：CUDA FA 内核（`ggml/src/ggml-cuda/fattn*.cu`）

三种内核形态：

| 形态 | 文件 | 特点 | 适用 |
|:--|:--|:--|:--|
| **Vector** | `fattn-vec.cuh` + `template-instances/fattn-vec-instance-*.cu` | 一 warp 一行，通用，GQA 友好 | 通用类型、非 tensor-core 路径 |
| **GQA 专用 vector** | `fattn-vec-gqa.cu` | 一 block 一个 GQA 组，多列并行，减少 K/V 重复读取 | 高 GQA ratio（≥3） |
| **Tensor-core / WMMA** | `fattn-tq-wmma.cu`、`fattn-mma*.cu` | tile 反量化到 f16 + WMMA 16×16×16 | 大 batch / prefill / verify |

**必须生成的模板实例**：`ggml/src/ggml-cuda/template-instances/fattn-vec-instance-<K>-<V>.cu`。`ggml/cmake/common.cmake:118-131` 会检查文件存在性，缺一个就编译失败。

#### 步骤 10：接入 CMake 的 FA 组合机制

- `ggml/cmake/common.cmake:61` 的 `FA_TYPES` 列表加你的类型名
- `ggml/CMakeLists.txt:208` 的 `GGML_CUDA_FA_QUANTS` 默认值加入你要支持的组合
- `ggml/src/ggml-cuda/fattn.cu:627-642` 的 `ggml_cuda_fattn_kv_type_supported` 加入你的类型
- `ggml/src/ggml-cuda/fattn.cu:505-596` 的 `FATTN_VEC_CASES_ALL_D` 分派表加入你的组合

**分派宏的用法**（`:505-510`）：

```cpp
#define FATTN_VEC_CASE(D, type_K_case, type_V_case) \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) { \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) { \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>; \
        } \
    }
```

**注意**：`D` 只有 64/128/256 三档（`:512-515`）。**head_dim=512 的模型（Gemma-4）需要额外扩展**——llama-tq 为此专门扩展了 kernel。

#### 步骤 11：state 序列化（`src/llama-kv-cache.cpp:2553-2590` 写、`:2829-2881` 读）

如果你的类型引入额外元数据（码本版本、outlier 索引格式、旋转参数），**必须扩展这里的读写**，否则 session 恢复会静默出错。PR #28498 是这个机制的参考实现。

#### 步骤 12：其他后端

| 后端 | 必做 | 可延后 |
|:--|:--|:--|
| Metal | `supports_op` 白名单 + FA kernel 的 `kv_type` 判断（`ggml-metal-ops.cpp:3364-3367` 要求 F16/BF16，否则反量化） | tensor-core 路径直读 |
| Vulkan | `fa_kv_ok` 白名单（`:17794-17809`）+ `pipeline_dequant_transpose[type]` + `use_dequant_kv` 条件（`:9560`） | 直接读量化字节的 FA shader |
| SYCL | `ggml_sycl_fattn_kv_type_supported` + DPAS kernel | oneDNN 路径 |
| OpenCL | 维度白名单 + 类型组合限制 | — |

**优先级建议**：**CPU 参考 → CUDA 直读 → 其他后端**。其他后端可以先走"反量化到 F16"的降级路径，但必须在日志里明确告知用户。

### 9.2 CUDA kernel 设计要点

#### (a) 直读 vs 反量化：必须先做直读

| 方案 | KV 带宽 | 额外开销 | 结果 |
|:--|:--|:--|:--|
| 反量化到 F16 再算 | **不变**（甚至更高） | 反量化 kernel + F16 scratch | **量化收益归零**，可能更慢（#27796） |
| kernel 内直读压缩字节 | 降低 | 少量解包指令 | 量化收益兑现 |

**上游 PR #31802 已合并**（MMA FA 内融合 q8_0/q4_0/f8_e4m3 反量化），说明这是上游认可的方向。

#### (b) GQA 专用 kernel

llama-tq 的 `fattn-vec-gqa.cu` 设计（A，源码锚点）：
- 一个 block 处理一个 GQA 组（4 列一组，GQA ratio 3–4；ratio >4 用 8 列一组）
- 一 warp 处理一行 K/V
- 每 lane 读若干元素（2-byte 载入处理 4-bit 码）
- block scale 每元素应用一次
- 2-bit 码本放**寄存器**，3/4-bit 码本放 **shared memory**
- 分数按行存储，使 V 循环能按行读取所有列的权重

**收益**：一个 K/V 块只读一次，服务多个 query head。llama-tq 记录在 32k ctx 下比通用 vector kernel 快 18–34%。

#### (c) 变换域点积（避免显式反量化 K）

TurboQuant KTQ 码本的核心（A，文档原文）：

> Attention kernels rotate Q once per query and dot it against codebook values, so K is never explicitly dequantized on the decode path.

数学上：若 `K ≈ R^T · CB[idx] · d`（R 为正交旋转，CB 为码本），则

```
Q · K^T = (R·Q) · CB[idx]^T · d
```

因为 R 正交，可把旋转**移到 Q 上**，每个 query 做一次，然后与码本值直接点积。**这把"K 的反量化"变成了"码本查表 + 点积"**，且旋转次数从 O(KV 长度) 降到 O(query 数)。

**实现要点**：FWHT 用 warp-cooperative 方式（32 lanes × 5 次 `__shfl_xor_sync`，XOR mask 1/2/4/8/16），**零 shared memory**。

#### (d) 寄存器与 shared memory 预算

llama-tq 的实测约束（A，文档原文）：
- head_size 512 + GQA ratio 8 时，一个 GQA 组需要 8 列 × 512 维的 Q 和 V 累加器 → 需要 232–255 个寄存器（硬件上限 255），无 spill，静态 shared memory 26.8 KB（带 12 状态 trellis 表）/ 10.4 KB（不带）。
- 解决方案：用 **4 列一组**替代 8 列，每组把 trellis 行解码两次。

**教训**：**head_size × GQA ratio 的乘积直接决定寄存器压力**，这是设计 kernel 时的第一约束，不是最后才考虑的。

#### (e) trellis 编码器

llama-tq 的实现（A，源码锚点 + 文档原文）：
- 共享内存 Viterbi over butterflies：2^K 个前驱共享 2^K 个状态
- L=16 时 DP 行 16–64 KiB：每 thread 保持 DP 值在寄存器，码字在寄存器，共享内存只做交换
- L ≤ 14 时 DP 行放 shared memory；L=16 走寄存器 + 共享交换缓冲
- 回溯池：L=12 需 32 MiB，L=16 需 2 MiB/SM（可用 `GGML_CUDA_VTQ_POOL_SLOTS` 调整）
- 16 状态位编码器对每个 128 值块要搜索 65536 个状态；12 状态位只要 4096

**性能代价（A）**：16 状态 trellis 比 12 状态慢约 3×（RTX 2060：20–27 t/s vs 41–44 t/s）。

#### (f) prefill 边界批量编码

所有 trellis 类型（`vtq*_2`、`vtq*_2s`、`vtq*_3`、`vtq3_v8`）在 prefill 时以 F16 暂存 V，在 prefill→decode 边界**一次通过**编码整个 prompt；之后每个新 token 仍要跑编码器。

**代码实现**：llama-tq 的 `src/llama-kv-cache.cpp` 有 per-layer cache 类型、sink/层保护、**deferred K/V staging**、V 旋转的集中处理。

**注意**：`llama-perplexity` 默认关闭 staging（这样它评的是真正量化后的 cache）。**做精度评测时必须确保 staging 关闭**（`--no-tq-deferred-k --no-tq-deferred-v`），否则测的是假量化。

### 9.3 头尺寸与架构兼容性检查表

| 检查项 | 约束 | 来源 |
|:--|:--|:--|
| `block_size % head_dim == 0` | 硬约束，不满足直接报错 | `src/llama-context.cpp:4593-4613` |
| FA 内核的 `D` 档位 | 上游仅 64/128/256；512 需扩展 | `ggml/src/ggml-cuda/fattn.cu:512-515` |
| MLA 架构 K/V 同型 | 硬约束 | `src/llama-context.cpp:4538-4541` |
| 量化 V 需要 FA | 硬约束 | `src/llama-context.cpp:4582-4591` |
| FP8 架构黑名单 | 10+ 个架构禁用 FP8 cache | `src/llama-context.cpp:4545-4556` |
| SWA / hybrid 层 | 只有部分层有 KV；`--tq-protect-layers` 在 hybrid 模型上选层规则特殊（首层不一定是 layer 0） | llama-tq 文档 |
| GQA ratio | llama-tq 的 GQA decode kernel 支持 ratio ≥3；ratio 2 走其他路径 | llama-tq 文档 |
| 投机解码 | verify 批次需要多 query 支持；llama-tq 的 WMMA kernel 支持 2–16 query | llama-tq 文档 |
| 稀疏索引 / lightning indexer | 部分模型使用稀疏 KV 列表，量化路径需额外支持 | 上游 #33682 / #28454 |

### 9.4 与上游机制的集成点速查

| 上游机制 | 位置 | 新类型需要做什么 |
|:--|:--|:--|
| Hadamard 旋转 | `src/llama-kv-cache.cpp:311-345` | 确认 `ggml_is_quantized(type)` 为真且 `head_dim % 64 == 0`；若你要用自己的旋转，需改此处或加开关 |
| K shift 路径（RoPE） | `src/llama-kv-cache.cpp:2270-2313` | 量化 K 会走"cast F32 → RoPE → 回写"的慢路径；pre-RoPE 量化要改这里 |
| per-layer scale | `src/llama-kv-cache.cpp:1477-1494` | 扩展 `ggml_needs_scale()` 即可自动获得 |
| FA 路径 scale | `src/llama-graph.cpp:3233/3283` | 无需改动 |
| 非 FA 路径 scale | `src/llama-graph.cpp:3303-3312/3349` | 无需改动 |
| state 序列化 | `src/llama-kv-cache.cpp:2553-2590` / `:2829-2881` | **扩展元数据读写** |
| 图节点预算 | PR #33382 已合并 | 旋转 + 量化会增加节点数，确认预算足够 |
| 类型白名单 | `common/arg.cpp:281-292` | 加入类型 |
| FA 组合 | `ggml/CMakeLists.txt:208`、`ggml/cmake/common.cmake:61` | 加入类型名与组合 |
| CUDA 分派 | `ggml/src/ggml-cuda/fattn.cu:505-596/627-642` | 加入分派与支持判断 |

---

## 10. 评测体系

### 10.1 质量评测：四层递进

**原则：从便宜到昂贵，逐层加严。** 每层不通过就不必做下一层。

```
第 1 层  元素级    NRMSE / cosine         —— 秒级，定位 bug
第 2 层  分布级    KLD / Δp              —— 分钟级，主门禁
第 3 层  行为级    PPL + 长上下文检索     —— 小时级，真实质量
第 4 层  任务级    GSM8K / RULER / 代码    —— 天级，最终验收
```

#### 第 1 层：元素级误差

| 指标 | 定义 | 用途 |
|:--|:--|:--|
| NRMSE | `‖X−X̂‖_F/‖X‖_F` | 复现 KIVI Table 2，K/V 分开统计 |
| cosine | `cos(X, X̂)` | 同上 |
| 注意力分数误差 | `‖A−Â‖_F/‖A‖_F` | **K 量化误差的真实放大器**，最灵敏 |
| 输出误差 | `Δ=‖A·X_V−A·X̂_V‖_F/‖A·X_V‖_F` | V 量化误差的真实影响 |
| Outlier 召回率 | 被判为 outlier 的元素在量化后是否仍在 top-k | 检验 dense-and-sparse 是否抓准 |

**这一层的价值**：它能在 kernel 写完后几分钟内告诉你"K 的量化路径是否正确"。ik_llama.cpp 的 PPL 937 事故，用 NRMSE 几分钟就能发现。

#### 第 2 层：KLD 分布一致性（主门禁）

llama.cpp 原生支持：`tools/perplexity` 的 `--kl-divergence-base` + `--kl-divergence`。

**流程**：
```bash
# 1) 生成 f16 基线
llama-perplexity -m model.gguf -f wikitext-2.txt -c 512 -b 512 --chunks 40 \
    -fa on --kl-divergence-base base.kld

# 2) 量化配置 + 对比基线
llama-perplexity -m model.gguf -f wikitext-2.txt -c 512 -b 512 --chunks 40 \
    -fa on -ctk q8_0 -ctv q8_0 \
    --kl-divergence-base base.kld --kl-divergence
```

**关键参数**：
- `-b 512` 保证一个 chunk 一个 batch。用默认 `-b 2048` 时四个 chunk 共享 batch，数值会变（llama-tq 实测 `ktq4/vtq4` 从 0.0087 变 0.0092）。
- **必须关闭延迟量化**，否则测的是假量化（llama-tq：`--no-tq-deferred-k --no-tq-deferred-v`）。
- KLD 基线文件很大（LLaMA2 wikitext-2 约 11 GiB，LLaMA3 约 37 GiB，见 `tools/perplexity/README.md`）。**用小语料 + 分块。**

**参考门槛**：llama-tq 的做法是给出 f16 FA off 的"数值噪声底"（Qwen3-4B 为 0.00065），**任何 KLD 低于噪声底的差异都不可区分**。q8_0/q8_0 的 0.00083 就在噪声底附近。

#### 第 3 层：PPL 与长上下文检索

**PPL**：
```bash
llama-perplexity -m model.gguf -f wikitext-2.txt -c 2048 -b 2048 --ppl-stride 512
```

**长上下文检索（最容易被忽略、也最能暴露问题的一层）**：

llama-tq 的做法（A）：合成约 29k token 的 changelog，要求模型逐字复制某一段并总结，贪心解码，**复制完全一致才算命中**。36 个 prompt（6 份文档，目标段落在上下文的 10–85% 位置）。Qwen3-4B 结果：f16 32/36，q8_0 31/36，**2-bit 码本 0/36**。

**这个测试的价值在于它暴露了"KLD 看不出来的问题"**：2-bit 码本 K 的 KLD 是 0.40，看起来只是"有点差"；但在检索任务上是 0% 命中。

**推荐测试矩阵**：长度（1k/4k/8k/16k/32k）× 插入位置（头/中/尾，多个位置）× 干扰项数量。**只测中位位置会显著高估**。

#### 第 4 层：任务级评测

| 类别 | 基准 | 仓库 | 说明 |
|:--|:--|:--|:--|
| 数学推理 | GSM8K | `openai/gsm8k` | KIVI/QAQ/SKVQ/RotateKV 必测 |
| 竞赛数学 | AIME 2025/2026 | `AI-MO/aimo-validation-aime`、`opencompass/AIME2025`、`MathArena/aime_2026` | llama-eval 内置 |
| 知识推理 | GPQA (diamond) | llama-eval 内置 | **强制 `--grader-type llm`** |
| 代码 | EvalPlus（HumanEval+/MBPP+） | [evalplus/evalplus](https://github.com/evalplus/evalplus)，arXiv:2305.01210 | pass@1；`--grader-type exec` |
| 长上下文合成 | RULER（13 项，含 NIAH） | [NVIDIA/RULER](https://github.com/NVIDIA/RULER)，arXiv:2404.06654 | **NIAH 用它，不用失效的独立仓库** |
| 长上下文真实 | LongBench | [THUDM/LongBench](https://github.com/THUDM/LongBench)，arXiv:2308.14508 | 双语多任务 |
| 长上下文推理 | LongBench v2 | arXiv:2412.15204 | 更难的多任务推理 |
| 超长上下文 | InfiniteBench | [OpenBMB/InfiniteBench](https://github.com/OpenBMB/InfiniteBench)，arXiv:2402.13718 | >100k token |
| 长上下文推理 | BABILong | arXiv:2406.10149 | reasoning-in-a-haystack |
| 多轮对话 | MT-Bench | arXiv:2306.05685 | 80 题 ×2 轮，固定 judge 模型 |
| Agentic | agentic suite | llama-eval 内置 `--dataset agentic` | **多轮累积下 KV 反复读写的退化** |

**llama-eval 关键选项**（`examples/llama-eval/llama-eval.py`，A）：
- `--dataset`：`aime` / `aime2025` / `aime2026` / `gsm8k` / `gpqa` / `humaneval` / `classeval` / `agentic`
- `--grader-type`：`regex` / `cli` / `llm` / `exec`（代码套件默认 `exec`）
- `--n_cases`、`--seed`、`--dataset-source`（本地 jsonl）
- `--agentic-max-turns`、`--agentic-context-limit`（agentic 套件）

### 10.2 性能评测：四层

#### (a) 端到端吞吐与延迟

```bash
llama-bench -m model.gguf -fa 1 -p 2048 -n 128 -d 0,4096,16384,32768 \
    -ctk q8_0 -ctv q8_0 -ub 512 -r 3
```

**`-d`（`--n-depth`）是 KV 量化评测的核心参数**（`tools/llama-bench/llama-bench.cpp:464`）：扫描上下文深度，量化收益只在长上下文显现（见 1.2）。

**必须报告的指标**：

| 指标 | 定义 | 报告方式 |
|:--|:--|:--|
| TTFT | Time To First Token | ms，受 prefill + KV 初始化影响 |
| TBT / TPOT | 相邻 token 间隔均值 | ms 或 t/s 的倒数 |
| **ITL** | **逐 token 间隔的分布** | **p50/p90/p99**——量化引入的抖动主要在尾部 |
| Throughput | tok/s | `pp`（prefill）与 `tg`（decode）**分开报** |
| 实测 KV 显存 | llama_context 内存统计 + `nvidia-smi` / `rocm-smi` 进程占用 | **不要用"理论位宽 × 元素数"代替实测** |

**KV 字节数公式**（估算用，最终以实测为准）：
```
bytes/token = 2 × n_layer_kv × n_kv_head × head_dim × bytes_per_elem
            + n_layer_kv × n_kv_head × (n_groups × (scale_size + zp_size))
```

#### (b) 算子级 profiling

| 工具 | 采集 |
|:--|:--|
| CUDA `nsys` | 时间线、kernel 分布、隐式同步点 |
| CUDA `ncu --set full` | `dram__bytes_read/write`、SM 占用、achieved occupancy、**解包指令占比** |
| Metal Instruments | Metal System Trace + GPU counters |

**必看指标**：`dram__bytes_read` 是否真的随位宽下降。**如果没下降，说明 kernel 走了反量化路径——这是最重要的单点检查。**

#### (c) 带宽利用率与 roofline 验证

```
effective_bandwidth = bytes_per_token × n_tokens / TBT
```

与设备 HBM 带宽对比，验证 1.2 的判断。**若量化后 effective_bandwidth 下降但 TBT 不变，说明瓶颈在别处（计算/同步），此时继续压位宽没有意义。**

#### (d) 内存与批量扩展

- `llama-bench -fitt <MiB>`（`:443`）/ `-fitc <n>`（`:444`）：反推可用 KV 空间
- **batch 扫描**：量化 KV 的商业价值主要在"更大 batch / 更长 ctx"，**必须做 batch 扫描**。llama-tq 的 `llama-batched-bench` 展示了 1–8 并发序列的吞吐曲线。

### 10.3 公平性守则（跨论文/跨方案比较的坑）

1. **平均位宽必须含量化参数开销**。SKVQ 明确给出 FP8 参数下 `2 + 8×2/32 = 2.5bit`，FP16 参数为 3bit。**忽略这一点的比较会系统性偏向参数开销小的方案。**
2. **PPL 跨 tokenizer 不可比**（`tools/perplexity/README.md` 明确警示）；finetune 会抬高 PPL。
3. **单步解码任务（如 MMLU 类）不适合评估 KV 量化**——只解码一步直接取 logits，无法体现 KV 压缩影响（KIVI 明确说明）。**必须用多步生成任务。**
4. **同一模型、同一权重、同一 chat template**，只改 KV 量化配置。
5. **NIAH 必须覆盖多位置**：SKVQ 用 1k–32k × 20 档 × 15 个插入位置取平均。**只测中位位置会显著高估。**
6. **prefill 与 decode 分别报告**。ZipCache 的 −37.3%/−56.9% 就是分开测的。
7. **重复采样与温度固定**（`--seed`、`--n_cases`），报告多次运行的均值±方差。
8. **FA on/off 要分开测**：llama-tq 的表格里，f16 FA off 行是"模型噪声底"，FA on 本身会引入误差（Gemma-4 上 FA on vs off 差 0.15 KLD）。
9. **确认没有触发降级路径**：检查启动日志中的 `converting K and V to f16 instead`（CUDA）与 `silently fallback CPU attn` 类问题。

### 10.4 验收门槛表

| 类别 | 指标 | 4-bit 门槛 | 2-bit 门槛 |
|:--|:--|:--|:--|
| **质量（分布）** | KLD（相对 f16） | ≤ 0.01 | ≤ 0.10 |
| **质量（困惑度）** | PPL 增幅 | ≤ 0.02 | ≤ 0.1 |
| **质量（数学）** | GSM8K 绝对掉点 | ≤ 0.5 pt | ≤ 2 pt |
| **质量（长上下文）** | 长文检索命中率 | ≥ f16 的 97% | ≥ f16 的 85% |
| **质量（合成长上下文）** | RULER 平均 | ≥ f16 的 97% | ≥ f16 的 90% |
| **质量（多轮/agentic）** | 成功率掉点 | ≤ 1% | ≤ 3% |
| **质量（代码）** | EvalPlus pass@1 掉点 | ≤ 1 pt | ≤ 2 pt |
| **内存** | 实测 KV 大小 / f16 | ≤ 0.40 | ≤ 0.28 |
| **性能（decode）** | 32k ctx TBT | ≥ 1.3× 加速 | ≥ 1.2× 加速 |
| **性能（prefill）** | TTFT | 不劣化 > 5% | 不劣化 > 10% |
| **性能（尾部）** | ITL p99 | 不劣化 > 10% | 不劣化 > 15% |
| **正确性** | CUDA vs CPU 结果一致 | 1e-3 | 1e-3 |
| **正确性** | 无静默降级 | 必须 | 必须 |
| **工程** | 组合不崩 | FA on/off、多 GPU、KV offload、spec-decode 下无崩溃/无乱码 | 同 |

**门槛的来源**：4-bit 门槛对齐 KVQuant 报告的"<0.02 PPL"（B）；长文检索 97% 对齐 KIVI 的 LongBench 44.85→44.69（≈99.8%，B）；decode 1.3× 对齐 KVSharer 报告的生成加速 ≥1.3×（B）。**这些是建议值，首次项目应按自己的业务容忍度调整。**

### 10.5 上游现有工具的改造点

| 工具 | 现状 | 改造建议 |
|:--|:--|:--|
| `tools/perplexity` | 原生支持 `--kl-divergence-base` / `--kl-divergence`（`:1675`、`:2066`）；支持 `perplexity_v2`（`:296`）、`ppl_stride`（`:327`）、`n_chunks`（`:344`） | **直接可用，无需改造**。可新增：每层 K/V 的 NRMSE 输出、注意力误差探针 |
| `tools/llama-bench` | 原生支持 `-ctk`/`-ctv`（`:467`/`:468`）、`-d` 深度扫描（`:464`）、`-ub`（`:466`）、`-r` 重复（`:434`）、`-fitt`（`:443`） | **直接可用**。可新增：实测 KV 内存的直接输出、带宽利用率 |
| `examples/llama-eval` | 原生支持任务级评测（`:2393-2394` 的 dataset 列表、grader 模式 `:1910-1919`、agentic 选项 `:2549-2586`） | **直接可用**。可新增：多 seed 聚合、逐 case 的 KLD 关联 |
| `tools/server` | 提供 `/timings`（`prompt_n`/`prompt_ms`/`predicted_n`/`predicted_per_second`） | 用于线上延迟分布采集；`tools/server/bench/speed-bench/` 做服务端压测 |

**本 fork 的 AP 配方**：`llama-perplexity --kl-batch FILE` 可在一次权重加载中切换配方，每行独立创建上下文。当前 `llama-bench` 的 `-ctk/-ctv` 不能表达 `-ap-profile` 的层表与查询参数。测写入成本用 Nsight 跟踪真实配方，测检索用 `llama-server` 核对 `timings.cache_n=0`、`prompt_n=tokens_evaluated` 和无截断。两种计量的例子见 §12.7。

---

## 11. 风险与陷阱清单

按"踩坑代价"排序。每一条都对应前文的具体证据。

### 11.1 算法层

| # | 陷阱 | 证据 | 规避 |
|:--|:--|:--|:--|
| 1 | **假量化当真量化** | KIVI 论文的 fake 2bit(K-C,V-T) 在 GSM8K 只有 12.21，真 KIVI 有 20.77（差在 residual 全精度窗口） | 精度评测必须关闭延迟量化，确认 cache 里存的是量化字节 |
| 2 | **位宽越低越好** | llama-tq 2-bit 码本 K：KLD 0.40，长文检索 **0/36**；1-bit 码本 KLD 4.36 | 2-bit 必须配 trellis 或强 outlier 处理 |
| 3 | **不处理 outlier** | QAQ：不处理 outlier 时下游任务下降 **12%–26%** | 至少做旋转或旁路之一 |
| 4 | **忽略 attention sink** | MLX-LM 直接 `raise ValueError("Quantized SDPA does not support attention sinks.")` | sink 保护是必选项，不是优化项 |
| 5 | **K/V 敏感度方向照抄论文** | gpt-oss 对 K 敏感（4-bit K ≈ 0.35 KLD），Gemma-4 对 V 敏感（`vtq2_1` KLD 1.53） | 在自己的模型上实测（P1 阶段） |
| 6 | **跨论文直接比较位宽** | SKVQ 自己指出其 nuq3+1% outlier 对比不公平 | 统一折算到含参数开销的平均 bpw |
| 7 | **把量化当压缩** | 量化不减少 token 数 | 明确目标是"省显存"还是"提吞吐" |
| 8 | **纯 eviction 路线** | MiKV：纯 eviction 引入安全破坏/幻觉/上下文丢失 | 被驱逐的 KV 降精度保留而非丢弃 |
| 9 | **旋转不是越多越好** | llama-tq 文档：图级 Q/K Hadamard 旋转应用到 KTQ cache 上"made them worse" | 旋转要与码本/量化格式联合设计 |
| 10 | **Hadamard 破坏特定架构** | 上游 #25391：DeepSeek-V4 量化 K 产生乱码（需禁用该架构的旋转） | 每个目标架构都要单独验证 |

### 11.2 工程层

| # | 陷阱 | 证据 | 规避 |
|:--|:--|:--|:--|
| 11 | **kernel 静默降级** | 上游 #28455：量化 KV + `-fa on` 静默回退 CPU attn | 每次 benchmark 检查启动日志 |
| 12 | **反量化抵消收益** | 上游 #27796：HIP 上量化 KV 比 f16 更慢，且越低比特越慢 | kernel 必须直读压缩字节 |
| 13 | **`vec_dot` 类型映射错误** | ik_llama.cpp PR #2887：`-ctk q6_0` 导致 PPL 937 | NRMSE 层（秒级）先验正确性 |
| 14 | **多轮对话乱码** | 上游 #21915：量化 KV 下第二轮对话乱码 | 多轮场景单独评测 |
| 15 | **session 恢复静默出错** | PR #28498：旋转元数据不匹配 | 扩展 state 读写 + 加恢复测试 |
| 16 | **MLA + K/V 非对称** | `src/llama-context.cpp:4538-4541` 直接拒绝 | 立项时确认模型架构 |
| 17 | **group size 不整除 head_dim** | `:4593-4613` 直接报错 | 设计时覆盖 head_dim 64/80/128/256 |
| 18 | **head_size 512 无 kernel** | 上游 FA 的 `D` 只有 64/128/256（`fattn.cu:512-515`） | Gemma-4 类模型需额外扩展 |
| 19 | **寄存器溢出** | llama-tq：head 512 + GQA 8 需 232–255 寄存器，改用 4 列一组 | `head_size × GQA ratio` 作为第一约束 |
| 20 | **多卡 + 量化** | 上游 #26409：SYCL split-mode tensor 量化 KV 挂死；#23567 不支持 | 多卡场景单独验证 |

### 11.3 评测层

| # | 陷阱 | 证据 | 规避 |
|:--|:--|:--|:--|
| 21 | **只测 PPL** | PPL 对生成质量不敏感；2-bit 码本 KLD 0.40 才在检索任务上暴露 | 四层递进评测 |
| 22 | **只测 prefill** | 量化主要影响 decode 读取路径；`pp` 几乎看不出差别 | 报 `tg`，扫 `-d` |
| 23 | **忽略 FA 约束** | 量化 V 必须 `-fa on`；跨设备 fused-op 探针会禁用 FA | 全部实验固定 FA 状态并记录 |
| 24 | **batch 过大导致串扰** | llama-tq 实测：`-b 512` 与默认 `-b 2048` 的 KLD 差几个百分点 | 固定 batch 并记录 |
| 25 | **KLD 基线文件爆盘** | LLaMA2 11 GiB / LLaMA3 37 GiB | 小语料 + 分块 |
| 26 | **NIAH 位置覆盖不足** | 只测中位位置显著高估 | 多长度 × 多位置 |
| 27 | **单步解码任务** | KIVI 明确说明 MMLU 类任务无法体现 KV 压缩影响 | 用多步生成任务 |
| 28 | **基准抖动** | GPU 温度/功耗、驱动、编译 flags、FA 模式、batch、线程数任一变动都会污染对比 | 锁死环境，每组 ≥3 次取中位 |
| 29 | **只做单请求** | 量化 KV 的商业价值在更大 batch / 更长 ctx | 做 batch 扫描 |
| 30 | **PPL 跨 tokenizer 比较** | `tools/perplexity/README.md` 明确警示 | 同模型同 tokenizer |

### 11.4 项目管理层

| # | 陷阱 | 规避 |
|:--|:--|:--|
| 31 | **没有明确成功指标就开工** | P0 门禁：必须能一句话说出成功标准 |
| 32 | **追求"所有模型都不掉点"** | 不存在这种方案；按模型分档给建议 |
| 33 | **重复实现上游已有的机制** | 先读 2.3 节（Hadamard 旋转、per-layer scale 已在上游） |
| 34 | **忽略上游正在收敛** | PR #31802 已把反量化融合做进 MMA kernel；你的优势可能被吸收 |
| 35 | **上游 PR 期望落空** | #33243/#25352/#24050/#21131 全部未合并；新 KV 类型的上游 PR 成功率低 |
| 36 | **文档缺失导致不可复现** | 发布时必须写明：算法、块布局、复现命令、与上游对照表、**已知失效边界** |

### 11.5 图构造层（2026-12-19 新增，来自 AP-Pro 头分组实装的实测教训）

§9.1 的十二步 checklist 覆盖"新增一个类型"；**改动缓存张量拓扑（多张量/视图/拼接）不在其覆盖范围内**，且不能靠端到端 PPL 兜底——以下三条全部产生于同一次实装：

| # | 陷阱 | 证据 | 规避 |
|:--|:--|:--|:--|
| 37 | **把"新类型"的验收当成"新缓存拓扑"的验收** | AP-Pro 头分组：逐组张量 + 图内切片 + concat 全部新写；混合 FA 对（内核层）全部直通，图构造层却运行即崩 | 凡改缓存拓扑，先写图构造层逐节点形状断言单测，再接端到端 |
| 38 | **组视图 offset/stride 想当然** | `ggml_view_2d/3d` 越界断言（ggml.c:2042）：头组切片的 nb/offset 换算与上游 `view_3d` 实际布局（head 维在 ne[2]，相邻 head 间隔 nb2）不一致 | 切片代码以运行时 `nb[]` 实测值为准（§3.4 教训的图构造版），不按伪码维度顺序写 |
| 39 | **写入/读取形状不对称，用哑元掩盖** | `cpy_k` 组张量（256 行）vs `k_cur` 全层（1024 行）→ `set_rows` 断言（ggml.c:4280）；改哑元后崩点前移而非消失 | 切片写入与分组读取在同一张形状契约下单测；哑元/占位张量只会移动崩溃点 |

---

## 12. 案例研究

本章收集两个案例：**案例一**（12.1–12.5）为 SVQ 的符号表考古与按手册流程的差距分析；**案例二**（12.6）为 AP-*-Pro（HRS 头级非均匀 KV 量化）的实装与阶段门禁复盘——两者是同一条技术线的先后两幕。

### 12.1 案例说明与信息边界

工作区 `.\` 存在一组 SVQ 编译产物（`.obj`），是此前量化实验留下的对象文件：

| 文件 | 从符号表可读出的内容 |
|:--|:--|
| `ggml-svq-quant.obj` | 核心量化库：`quantize_row_svq{2,3,4}_0_ref`、`dequantize_row_svq{2,3,4}_0`、`quantize_svq{2,3,4}_0`、`svq_quantize_block_{2,3,4}bit`、`svq_dequant_elem_{2,3}bits`、`svq_nearest_mag_{2,3}bits`；引用了 `iq2xxs_grid`、`iq2xs_grid`、`iq2s_grid`、`iq3xxs_grid`、`iq3s_grid`、`iq1s_grid`、`kvalues_iq4nl`、`kvalues_fp4` |
| `svq_test.obj` | 标量量化对照测试，含 `quantize_row_q4_0_ref` |
| `svq_cpu_test.obj` | CPU 正确性测试：`ggml_mul_mat` + `dequantize_row_q4_0` + `dequantize_row_svq{2,3,4}_0` + `quantize_svq{2,3,4}_0` + `quantize_q4_0`；含字符串 `"q4_0"`/`"svq2"`/`"svq3"`/`"svq4"`/`"FAIL"`/`"OK"` |
| `svq_fa2_test.obj` | FA 测试变体，含 `HMquant`、`CIdequant` |
| `svq_fa_test.obj` | FA 对照测试：`ggml_flash_attn_ext`，输出格式串 `max` `\|svq - f16(dequant)\|` `= %.6g (out[0]=%.6f f16=%.6f)`（表格内竖线已转义） |
| `svq_fa3_test.obj` | FA + 旋转测试：`gen_hadamard`、`rotate_heads`、`rotation` |
| `svq_rot_test.obj` | 旋转 + 量化对照：`gen_hadamard`、`rotate`、`dequantize_row_q4_0` vs `dequantize_row_svq{2,3,4}_0` |
| `rot_test.obj` / `mm_test.obj` / `mm2_test.obj` | `ggml_mul_mat` 基础验证 |

**信息边界（必须明确）**：工作区当前**只有 `.obj` 对象文件，没有对应源码**（`git status` 显示仓库无提交，全部为未跟踪文件；`glob` 未发现 `.c/.cpp/.cu/.h` 源文件）。因此以下分析**基于符号名与字符串常量推断**，不是对源码的审阅。

### 12.2 从符号表能推断的设计选择

| 推断 | 依据 | 置信度 |
|:--|:--|:--|
| **采用非均匀（查表）标量量化**，而非线性均匀量化 | `svq_nearest_mag_2bits` / `svq_nearest_mag_3bits` 是"最近幅度"查找；`svq_mag_{2,3,4}bit` 是幅度表 | 高 |
| **码本复用了 ggml 既有 IQ 类型的值表** | 引用 `iq2xxs_grid`/`iq2xs_grid`/`iq2s_grid`/`iq3xxs_grid`/`iq3s_grid`/`iq1s_grid`/`kvalues_iq4nl`/`kvalues_fp4` | 高 |
| **有 2/3/4 bit 三档**，命名 `svq2_0`/`svq3_0`/`svq4_0` | `quantize_row_svq{2,3,4}_0_ref` | 高 |
| **有"参考实现 + 优化实现"双轨** | `_ref` 后缀 + 无后缀版本同时存在（与 llama-tq 的命名惯例一致） | 高 |
| **有块级量化函数** | `svq_quantize_block_2bits`/`3bits`/`4bit` | 高 |
| **已做 Hadamard 旋转的对照实验** | `svq_rot_test.obj` 含 `gen_hadamard`；`svq_fa3_test.obj` 含 `rotate_heads` | 高 |
| **有 CPU `ggml_mul_mat` 对照** | `svq_cpu_test.obj` 含 `ggml_mul_mat` | 高 |
| **未接入 llama.cpp 的 KV cache 路径** | 未见 `llama_kv_cache` / `ggml_set_rows` / `llama-graph` 相关符号 | 中 |
| **无 CUDA kernel** | 对象文件为 MSVC x86-64 格式（"Microsoft (R) Optimizing Compiler"），无 `__global__`/`nvcc` 痕迹 | 高 |

### 12.3 按本手册流程的差距分析

对照第 6 章的阶段门禁：

| 阶段 | 现状 | 缺口 | 优先级 |
|:--|:--|:--|:--|
| **P0 立项与基线** | 无记录 | 目标模型、目标硬件、成功指标未定义 | **P0** |
| **P1 数值机理研究** | 无探针产物 | 缺 K/V 分布统计、outlier 定位、sink 定位、per-channel/per-token NRMSE 对比 | **P0** |
| **P2 算法设计** | 有 2/3/4 bit 三档码本方案 | **缺 outlier 处理、缺 sink 保护、缺 recent window、缺 K/V 非对称粒度** | **P0** |
| **P3 ggml 集成** | 有独立量化库 + CPU 测试 | **缺 ggml type 注册、type_traits、KV 白名单、set_rows 路径** | **P1** |
| **P4 CUDA kernel** | 无 | **完全缺失**——这是"量化收益能否兑现"的决定性环节 | **P0**（若目标是提速） |
| **P5 公平评测** | 有 FA 数值对照（误差指标） | **缺 KLD 门禁、缺长上下文检索、缺任务级评测、缺性能测量** | **P0** |
| **P6 发布** | 无 | — | P2 |

### 12.4 三条最关键的补强建议

#### 建议 1：先补 P1 数值研究，再决定码本是否需要改

SVQ 目前是"**先选码本、后验证分布**"的路径。风险在于：非均匀码本的收益依赖于实际分布是否接近码本的假设分布（TurboQuant 用 Lloyd-Max 优化 Beta(15.5,15.5) 假设）。

**具体动作**：
1. 写一个只读探针，导出目标模型每层 K/V 的 channel 统计与 token 统计。
2. 计算 per-channel / per-token / per-block 三种粒度下的 NRMSE。
3. **特别验证 K 的 per-channel 优势是否成立**——如果成立，SVQ 当前的块内量化粒度可能需要改成沿 channel 分组。
4. 用实测分布重新优化码本（离线 Lloyd-Max 或 KMeans），而不是直接沿用 IQ 类型的值表。

**理由**：KIVI Table 2（B）显示 K 的 per-channel 与 per-token 重建误差相差 3×。**粒度选择的收益通常大于码本微调。**

#### 建议 2：把 outlier 与 sink 处理作为 P2 的必选项

SVQ 当前符号表里**没有 outlier 旁路、没有 sink 保护、没有 recent window 的痕迹**。这三条恰好是 2-bit 档能否可用的决定因素：

| 方案 | 长文检索（Qwen3-4B） |
|:--|:--|
| 2-bit 纯码本（无 outlier 处理） | **0/36** |
| 2-bit trellis + 4×FP16 outlier/128 值 | **26–29/36** |
| f16 基线 | 32/36 |

**具体动作**：
- 在块结构里预留 outlier 侧信道：每 128 值保留 top-k（如 k=4）的 FP16 值 + 块内索引。
- 单独把前若干 token（如 5–16）的 K/V 保持在更高精度（sink 保护）。
- 保留最近 w 个 token（如 128）为高精度的滑动窗口。

**成本很低，收益是 2-bit 从"完全失效"变成"可用"。**

#### 建议 3：CUDA kernel 是"能不能提速"的唯一分水岭

SVQ 目前止步于 CPU 数值验证。即使算法完美，**没有 CUDA 直读 kernel，量化在 32k 长上下文下不会有任何吞吐收益**（参见 5.1 机制 2 与上游 #27796 的反面数据）。

**建议的实现路径**（按性价比排序）：

| 步 | 动作 | 理由 |
|:--|:--|:--|
| 1 | 先注册为 ggml type，接入 KV 白名单，**走上游已有的 CUDA vec kernel**（通过 `GGML_CUDA_FA_QUANTS` 编译你的组合） | 快速拿到端到端可用性，验证 PPL |
| 2 | 测量 `dram__bytes_read` 是否真的下降 | 若没下降，说明走了反量化路径 |
| 3 | 写专用 vec kernel：码本放 shared memory（4-bit）或寄存器（2-bit），block scale 每元素应用一次 | llama-tq 的 `fattn-vec-gqa.cu` 是可参考的成熟设计 |
| 4 | 做 GQA 专用变体（一 block 一 GQA 组，多列并行） | 长上下文下可再快 18–34% |
| 5 | 考虑变换域点积（若采用旋转） | 避免显式反量化 K |

**前置条件**：第 8.1 节的 12 步 checklist 全部完成，且 P3 的 CPU 路径 PPL 与 fake-quant 预期一致。

### 12.5 SVQ 作为一个方法论案例的启示

SVQ 的探索顺序——**自定义非均匀码本 → CPU 数值对照 → FA 端到端对照 → 旋转对照**——在方法论上是**正确的前半段**，但缺了后半段的三个关键环节：

1. **分布研究先行**：码本设计应由实测分布驱动，而非直接复用别的类型的值表。
2. **异常值与 sink 必须显式设计**：这是 KV 量化区别于权重量化的核心，不是可选优化。
3. **kernel 直读是收益兑现的唯一路径**：数值正确 ≠ 性能可用。

**这三个环节恰好对应本手册的 P1、P2-b、P4。** 按顺序补齐，SVQ 这条线完全可以在 4-bit 档做出优于上游 `q4_0` 的方案——这正是第 5 章机制 1 所指的机会窗口。

### 12.6 案例二：AP-*-Pro（头级非均匀 KV 量化）实装与阶段门禁复盘（2026-12-19）

**与案例一的关系（闭环）**：SVQ 探索线在 2026-12-05 后被延续为 Herrscher 8 档家族，12.4 的三条建议全部落实——建议 1（分布研究先行）→ 码本改为真实旋转后样本拟合；建议 2（outlier/sink）→ FIN 离群值槽 + 三值码本；建议 3（CUDA 直读）→ vec/MMA 双内核 + FA 白名单。战果：RAT 4.5 bpw 的 KLD 优于上游 `q4_0` 27%，ORI 优于 `q5_1`、VER 优于 `q5_0`（KLD 2.09×）。**案例一的预言成立。** AP-*-Pro 是这条线的 L3 延伸（层 × 头组 × K/V 三维预算），本案例的价值在于它是一次**"门禁跳过代价"的完整实录**。

**实装范围**（fork `integration/upstream-518320e0`，提交 `8d8dda6`→`b16dccc`）：三档预设（`-ap`）、层梯度回退模式（可用）、头分组多张量路径（编译通过、运行崩溃、熔断）、7 个混合 FA 对（直通）。完整文件清单与提交哈希见《HRS 指导书》§8.2。

**按 §6.6 五阶段门禁复盘**：

| 阶段 | 门禁要求 | 实际 | 判定 |
|:--|:--|:--|:--|
| P0 评测体系 | 三维数字 + B_eff 复核 + 基线固化 | f16/q8_0/q4_0 基线、KLD 主门禁、语料锁定均已建 | ✅（继承 Herrscher 阶段） |
| P1 基础量化 | 四列数字齐 | Herrscher 8 档全通 | ✅ |
| **P2 混合精度** | **同一 B_eff 下优于 P1 最优单项** | 层梯度三档未通过（ORI 比 AP-RAT-Pro 多用约 0.28 bpw；AP-VEM-Pro KLD 为 INA 的 1.8×） | ❌ **未过门** |
| P3 极低比特 | 检索 ≥ f16 的 85% | 未测（passkey 未跑） | ⛔ 未执行 |
| P4 kernel 与部署 | 字节流量随位宽下降 + 降级可观测 | 混合 FA 对直通；头分组多张量路径图构造崩溃、熔断 | ⚠️ 半过 |
| P5 公平评测 | 四层递进 | PPL/KLD 已测；检索 / 长上下文 / 性能未测 | ⚠️ |
| P6 发布 | — | 未到 | ⛔ |

**四条代价明确的教训**：

1. **跳过校准器的代价**（§6.6 P2 输入缺失）：黄金/冗余头用静态先验（头 0 = 黄金）而非 KLD_Δ 排序，分配停留在"层 × K/V"二维，同 B_eff 增益被稀释到噪声内。与案例一 12.4 建议 1 完全同构：**分配器必须由实测敏感度驱动，先验分配只是占位**。
2. **跳过图构造层单测的代价**（§9.1 checklist 的盲区，见 11.5）：内核十二步全过 ≠ 图可用；头分组在 view/形状断言上崩溃三轮（#37–39），最终熔断收场，L3 的头维收益（设计 B_eff 6.57/4.89/2.69 vs 层梯度实跑 7.61/6.22/3.22）至今未测量。
3. **B_eff 必须按运行时实配计算**（§6.4 规则的工程版）：设计表写 6.57/4.89/2.69 bpw，回退实现把黄金组类型铺满整层，实跑 7.61/6.22/3.22——+0.7~1.3 bpw 被无声花掉。**回退/降级路径的 B_eff 也必须入账并对外如实报告。**
4. **PPL 饱和区必须用 KLD 裁决**（11.3 #21 复验）：AP-VEM-Pro 的 PPL 与 INA 打平（−0.04%）掩盖了 KLD 1.8× 劣化；v1→v2 再配平若以 PPL 为主裁会得出错误结论。**配比优化的主裁指标从第一天起就应是 KLD。**

**后续进展**：上述门禁表记录至 `b16dccc`。此后 Spark 已接入 ISWA 分组图，完成敏感度校准与固定字节配方复测。MiniCPM5 [v3](../research/results/moe_gpu/v3/RESULTS.md) 暴露了单段校准的偏差，§6.10 记录了后续多段校准与查询感知编码的选择。

### 12.7 CUDA 小码本查找与检索复测

**本轮改动**（2026-12-20，SeaVowLLama `b16dccc` 基础上的未提交工作树）：`ggml/src/ggml-cuda/set-rows.cu:144–208` 的 `ap_nearest_small` 和 `ap_set_rows_ls`。以[优化前](../research/results/moe_gpu/lookup/before/build.json)和[优化后](../research/results/moe_gpu/lookup/after/build.json)的源码 SHA-256 区分两版。仅 AP 的 2/3/4-bit 码字走新查找；码字位数不含每块的 fp16 尺度。

每个 warp 处理 32 个值。RAT 每块要尝试 24 个尺度，INA/VEM 要尝试 40 个。将 4、8 或 16 个码本值分放在线程寄存器中，固定步数二分，通过全 warp shuffle 取候选。饱和值也参与 shuffle；最后比较实际浮点距离，等距取低码。这样可以复用码本，同时保留原来的搜索网格、查询目标、打包和 FA 读取格式。

#### 写入内核耗时

RTX 5060 Laptop、CUDA 13.3、Nsight Systems 2026.1.3。两个构建分别按 RAT → VEM → VEM → RAT 运行 `corpus04`，每项 3 个 512-token chunk。按 CUDA graph 节点提取 `ap_set_rows_ls`，核对 `gridX=1024`、每层 K/V 类型及每个构建 672 次写入。每个 chunk 合计 28 层 K/V 时间，每档取 6 个合计值的中位数。

| 配方 | 旧版 ms | 新版 ms | 耗时降幅 | 对应 chunk 更快 |
|:--|--:|--:|--:|--:|
| RAT-Pro Q25 | 8.669 | 7.426 | 14.34% | 5/6 |
| VEM-Pro Q25 + 15% | 12.217 | 10.556 | 13.59% | 6/6 |

RAT 新版有一次 **20.106 ms**，保留后均值由 8.599 升至 9.521 ms。单独补测 6 次为 7.233–7.437 ms，中位数 7.351 ms，未复现该尖峰，原因未定。只据此判断预填充写入的典型耗时下降。整机吞吐、首 token 时间、解码和长尾延迟还需独立测量。[旧版明细](../research/results/moe_gpu/lookup/before/timing.csv) · [新版明细](../research/results/moe_gpu/lookup/after/timing.csv) · [RAT 补测](../research/results/moe_gpu/lookup/after/recheck/timing.csv)

#### 数值回归与干扰项诊断

- **质量**：`corpus04–06` 各 3 次，c512/b512、8 chunks，复用 v3 f16 参考。新旧两版的 [18 条记录](../research/results/moe_gpu/lookup/after/quality.csv) 逐条比较，PPL(Q)、KLD、Same top 在输出精度下一致，实际位宽相同。重复结果确定，不将 3 次重复视作独立语料。
- **检索**：单槽 c4096、输入 1760–2131 tokens，关闭提示复用，贪心生成。两档共 [36 条回答](../research/results/moe_gpu/lookup/after/keys/retrieval.csv) 与冻结记录逐题一致，包括错答。VEM 三道错题都在约 10% 位置，答案恰为第一个干扰项 A 的数字。
- **换值对照**：取两套题中全部 6 道 10% 题，仅交换干扰项 A 和 J 的数字，保持目标、位置及输入 token 数。f16 命中 6→6，INA 4→6，VEM 3→5。VEM 在 `corpus05` 的 WREN 题中，目标为 `66805`，错答随 A 从 `42834` 变为 `75864`；另外两道转对。说明数字的排列会影响这些题的结果，不能仅归因于目标距离，也无法据此定位某层 K 或 V。此为事后诊断，**不并入 18 题得分**。[换值明细](../research/results/moe_gpu/lookup/after/swap/swap.csv)

#### 复现与下一步

在工作区根目录使用 Python 3.12。下列命令记录首次采集顺序；`before` 使用原 Metric2 DLL，在前两条命令之间切换源码并重新构建。计时样本按构建冻结，重新采样时先将 `moe_lookup_timing.py` 的 `ROOT` 指向新目录。仅有新 DLL 时可将原 `before` 目录复制到新目录下，从第二条命令开始。质量及检索脚本复用同目录中已完成的结果，可中断续测。

```powershell
python -X utf8 _ppl/moe_lookup_timing.py before
python -X utf8 _ppl/moe_lookup_timing.py after
python -X utf8 _ppl/moe_lookup_verify.py
python -X utf8 _ppl/moe_lookup_recheck.py
python -X utf8 _ppl/moe_lookup_swap.py
```

所有运行固定 `GGML_CUDA_FA_WHOLE_TILES=1`、`GGML_CUDA_MOE_SCHEDULE=adaptive`、`GGML_CUDA_MOE_TRACE=0`。逐批核对 29/29 层、KV 和计算图均使用 CUDA0。交叉平衡目标深度和干扰数字排列的后续实验见 §12.8。

### 12.8 最大误差查询头加权与配对检索

**结论（2026-12-20）：VEM-Pro 保留 Metric2。** Metric3 在旧题中修复了三次误抄 A，却在新题中丢失三次原本正确的回答，且没有修复任何一道 Metric2 的新题错答。不能用旧题上的改善推断检索泛化。两版 c512 和 c4096 分别实分配 3,103,744 B 和 24,779,776 B，层表、码本与旋转相同。

#### 所测假设

在初始 LS/CD 编码后，以实际 fp16 尺度计算残差 `e₀ = K − d₀c₀`。每个 32 元素 K 块从 16 个当前查询头中取 `h* = argmax |qₕᵀe₀|`，将该行乘以 `sqrt(1 + 3p/100)`，再按 §6.10 重新计算矩阵、对角和均值归一化。若全部投影为零则不加权。选中的头在最多三轮试码中保持固定。该目标只看到当前查询的一段投影，既看不到未来查询，也没有显式比较两个历史键的分数差，因此只是排序风险的代理。

实验参数为 `attention_error.query_peak_pct`，可选整数 0–100，省略或 0 关闭，非零要求 `query_pct > 0`。固定 `query_pct=25`、`gate_pct=0`、`key_mse_slack_pct=15`。`p=25/100` 两档分别表示归一化前选中头的二次项相对权重为 1.75/4 倍。`corpus07–09` 各 2 chunks 的校准风险分为 0.09970/0.08330，均差于 Metric2（0，越低越好）。按预定规则冻结较低风险的 [peak100](../research/results/moe_gpu/metric3/vem-peak100.json) 检验假设。[校准明细](../research/results/moe_gpu/metric3/screen.csv) · [冻结选择](../research/results/moe_gpu/metric3/selection.json)

#### 同构建 GPU 复测

`corpus04–06` 各 3 次、c512/b512、8 chunks，共 27 条。常规 INA 和 Metric2 逐条复现先前记录。AP 实际位宽均为 3.3828125 bpw。下表的旧题列为 LARK/WREN，INA 的旧题成绩引自 §6.10。

| 配方 | PPL(Q) ↓ | KLD ↓ | Same top ↑ | 旧题 | FINCH 新题 |
|:--|--:|--:|--:|--:|--:|
| 常规 INA | 19.153256 | 0.290051 | 74.788% | 16/18 | 14/18 |
| Metric2 | 18.062527 | 0.225546 | 77.206% | 15/18 | 11/18 |
| Metric3 peak100 | 18.023194 | 0.226558 | 77.859% | 17/18 | 8/18 |

相对 Metric2，peak100 的 PPL 降 0.22%，Same top 升 0.653 个百分点，平均 KLD **升 0.45%**：两段改善不足以抵消 `corpus06` 从 0.241141 升至 0.256443 的退步。Nsight 同轮按 Metric2 → peak100 → peak100 → Metric2 采集，每档 6 个 512-token 样本。28 层 K/V 写入内核合计中位数从 10.440 增至 11.006 ms（+5.42%），其中 K 从 6.371 增至 6.971 ms。这里测的是预填充写入内核。[质量](../research/results/moe_gpu/metric3/quality.csv) · [逐档差值](../research/results/moe_gpu/metric3/pairs.csv) · [耗时](../research/results/moe_gpu/metric3/timing.csv)

#### FINCH：分开观察深度与干扰数字排列

校准前冻结 3 段新背景 × 3 个目标位置 × 2 种 A/J 数字排列。每段内目标数字、10 个干扰数字集合不变，配对输入 token 数一致。位置是按文本块插入的近似比例。单槽 c4096，输入 1778–2250 tokens，贪心、关闭提示复用。每格是 6 次尝试，18 题共用 3 个背景，不是 18 份独立语料。末两列按回答是否完整匹配某个干扰项的五位数分类。

| 配方 | 10% 命中 | 50% 命中 | 90% 命中 | 误抄 A | 误抄其余干扰项 / 其他错误 |
|:--|--:|--:|--:|--:|--:|
| f16 | 5 | 6 | 6 | 1 | 0 / 0 |
| INA | 3 | 5 | 6 | 3 | 0 / 1 |
| Q25 无上限（事后补测） | 3 | 4 | 3 | 7 | 0 / 1 |
| Metric2 | 2 | 4 | 5 | 4 | 0 / 3 |
| Metric3 peak100 | 1 | 4 | 3 | 6 | 2 / 2 |

连 f16 也有一次误抄 A，不能把这类错误全部归因于量化。去掉 15% 上限后，Q25 仍只有 10/18。§12.9 进一步区分 K 引起的排序翻转与 V 引起的内容误差。[固定题集](../research/results/moe_gpu/metric3/cases.json) · [逐题回答](../research/results/moe_gpu/metric3/retrieval.csv) · [Q25 补测](../research/results/moe_gpu/metric3/control.csv)

#### 复现

沿用 §12.7 的 GPU 设置。工作区根目录执行下列命令。源码、配方和题集哈希见[输入清单](../research/results/moe_gpu/metric3/plan.json)，模型、语料和 DLL 见[构建记录](../research/results/moe_gpu/metric3/inputs.json)。重新采集计时须先将 `_ppl/moe_peak.py` 的 `OUT` 指向新目录；已有记录可单独续跑 `evaluate` 或 `keys`。

```powershell
python -X utf8 _ppl/moe_peak.py screen
python -X utf8 _ppl/moe_peak.py evaluate keys timing
python -X utf8 _ppl/moe_peak_control.py
```

### 12.9 K/V 分路诊断与等字节换层

**实测结论（2026-12-20）**：在同一条查询上分开重算 K、V 后，发现 Metric2 的七个 VEM 层存在较大的 V 内容误差。把 L25 的 V 提回 INA，等量压缩 L8 的 V，能降低局部误差并改善两组短检索，但未追平常规 INA 的检索成绩。层号从 0 开始。

#### 诊断方法与校验

[独立 CUDA 工具](../_ppl/moe_split.cu) 通过 `cb_eval` 读取 MiniCPM5 的 `SET_ROWS` 输入、实际压缩缓存和 `FLASH_ATTN_EXT` 输出。每次只观测同一层的同一个查询 Q。记旋转后写入前的张量为 K、V，从真实码字及 fp16 尺度解出的张量为 K′、V′。令 `P(X) = softmax(QXᵀ / √128)`，在 GPU 上对可见前缀重算四种结果：

| 局部参照 | 仅 K 量化 | 仅 V 量化 | K/V 均量化 |
|:--|:--|:--|:--|
| `P(K)V` | `P(K′)V` | `P(K)V′` | `P(K′)V′` |

相对 L2 为 `sqrt(Σ‖分路输出−局部参照‖² / Σ‖局部参照‖²)`，先汇总平方和，再开方。参照已经包含上游各层的量化影响；指标位于 V 逆旋转、门控及输出投影之前，不能当作最终答案的因果贡献比例。两路误差也不能直接相加。工具另用 224 MiB 的 FP32 K/V 临时副本及小型工作缓冲；这些副本只用于离线观测，不参与生成、不属于部署配方。

使用 §12.8 的 FINCH 18 题。三种配置各记录提示末尾和首个空格后两个位置，合计 54 次生成、96,768 条逐头观测，回答全部与各自的 `llama-server` 记录一致。双量化重算与实际 FA 的整体相对 L2 分别为 Metric2 **0.182%**、Metric3 **0.329%**、换层 **0.158%**，按单题、位置和层汇总的最大误差为 2.390%。以下分析只取空格后、预测首个数字的位置，每个配方 18 × 28 × 32 = 16,128 条观测。

#### 误差与排序

| FINCH 配方 / 范围 | 仅 K | 仅 V | 双量化 |
|:--|--:|--:|--:|
| Metric2 全部 | 11.393% | 15.401% | 19.212% |
| Metric3 peak100 全部 | 11.301% | 15.438% | 19.165% |
| Metric2 目标与 A 合计注意力 ≥ 1% | 11.042% | 11.708% | 16.156% |
| 上述子集中 V 为 VEM 的七层 | 12.370% | 19.082% | 22.620% |
| 上述子集中 V 为 INA 的其余层 | 10.549% | 7.702% | 13.236% |

按 `P(K)` 在目标与 A 两段五位数字上的注意力之和筛选，1% 是探索性阈值。Metric2 的 5,299 条入选观测中，量化 K 后有 205 次从目标领先变成 A 领先，反向 137 次。阈值提高至 5% 后为 118 / 82。**这是两个数字片段的概率质量排序，不是答案翻转次数。** 在 1% 子集中，错题的仅 K 误差为 11.74%，略高于仅 V 的 11.32%。仅凭全层平均无法断言错答主要来自 V。各层的值域和检索负荷不同，两组层之间也不能直接推断位宽因果效应。[分组统计](../research/results/moe_gpu/split/summary.csv) · [逐层](../research/results/moe_gpu/split/layers.csv) · [逐题](../research/results/moe_gpu/split/cases.csv)

#### 一次等字节干预

L25 在七个 VEM 层中仅 V 的绝对平方误差最大，且目标与 A 的排序翻转为 66 / 12（全头）。L8 的目标注意力较低，且已通过 [v4 单层审查](../research/results/moe_gpu/v4/selection.json)。固定这一次交换：L25 V 从 VEM 升 INA，L8 V 从 INA 降 VEM，其余使用 Metric2。两层各增减 32 B/槽，c512 仍为 3,103,744 B（3.3828125 bpw），c4096 仍为 24,779,776 B。

在 FINCH 上复查，仅 V 相对 L2 在 L25 从 19.633% 降到 9.469%，在 L8 从 7.278% 升至 17.054%；全层仅 V 从 15.401% 降至 14.761%，双量化从 19.212% 降至 18.399%。L25 排序翻转变为 76 / 17，未同步改善。L8 的改变会沿网络传播，因此两次运行到达 L25 的 Q、K、V 也可能不同。[逐层对照](../research/results/moe_gpu/split/swap/probe/comparison.csv)

| 配方 | PPL(Q) ↓ | KLD ↓ | Same top ↑ | FINCH（诊断） | HERON（新题） |
|:--|--:|--:|--:|--:|--:|
| f16 | — | — | — | 17/18 | 18/18 |
| 常规 INA | 19.153256 | 0.290051 | 74.788% | 14/18 | 17/18 |
| Metric2 | 18.062527 | 0.225546 | 77.206% | 11/18 | 13/18 |
| [L25→L8](../research/results/moe_gpu/split/swap/vem-25to8.json) | 18.065862 | 0.224085 | 77.729% | 12/18 | 15/18 |

两档 AP 同轮 CUDA0 复测 `corpus04–06` 各 3 次、8 chunks；常规档质量与旧题取自 §12.8。换层对 Metric2 平均 KLD −0.65%，Same top +0.523 个百分点，PPL +0.018%。`corpus04` PPL 19.081294 → 19.456962（+1.97%），超过 1% 工程容差。FINCH 参与选层，3 题转对、2 题转错。HERON 在换层配方冻结时一并固定，使用同一批文件的其他片段、新标签与新数字，3 个背景 × 3 个位置 × 2 种排列，输入 1552–1675 tokens；2 题转对、0 题转错。仅作小样本比较，不能推断长上下文收益。下一步应检验 L8 的代价是否可以降低，同时追踪输出门控后的误差。[方案清单](../research/results/moe_gpu/split/swap/plan.json) · [质量](../research/results/moe_gpu/split/swap/quality.csv) · [逐题对照](../research/results/moe_gpu/split/swap/retrieval.csv)

#### 复现

使用 §12.8 的 DLL、模型和 GPU 设置，在已加载 VS x64 与 CUDA 13.3 环境的 PowerShell 中执行。工具单独编译到临时目录；同一构建已完成的记录按配方复用。重编工具若哈希变化，应在 `moe_split.py` 中另设 `OUT`，保留[原始清单](../research/results/moe_gpu/split/inputs.json)。

```powershell
# 源码仓库根目录
nvcc -std=c++17 -arch=sm_120 -O3 -Xcompiler=/MD -Iinclude -Iggml/include -Iggml/src '.\_ppl\moe_split.cu' build/src/llama.lib build/ggml/src/ggml.lib build/ggml/src/ggml-base.lib -o .\build\bin\moe_split.exe
# 工作区根目录
python -X utf8 _ppl/moe_split.py --smoke
python -X utf8 _ppl/moe_split.py
python -X utf8 _ppl/moe_split_report.py
python -X utf8 _ppl/moe_split_swap.py quality keys
python -X utf8 _ppl/moe_split_check.py
```

### 12.10 三档 AP-Pro 等字节复测与 ORI 服务性能

**family1 决策（2026-12-20）**：在相同实配字节下，ORI-Pro 选用 [Q25 + V128](../research/results/moe_gpu/family1/profiles/ori-q25-v128.json) 做后续质量实验。RAT-Pro 两次尝试都出现单文本 PPL 回退超过 1%，VEM-Pro 换层改善了分布指标但丢失一道检索题。两档沿用 §6.10 旧配方。这里的选择只适用于原生 28 层 NanoPlus；没有修改 `-ap` 预设或 MoE 默认调度。

#### 实配预算与选型方法

每档的新旧配方均按 `AP_AUDIT` 验证 28 层、28 组和实际分配。下表的 padding 是整个缓存的字节数。两种槽数下均不超预算。[c512 审计](../research/results/moe_gpu/family1/paired/audit.log.txt) · [RAT 第二轮](../research/results/moe_gpu/family1/rat2/paired/audit.log.txt) · [c4096 日志](../research/results/moe_gpu/family1/ibis/)

| 档位 | 载荷 B/槽 | padding B | c512 实配 B | c4096 实配 B | c512 实际 bpw / 上限 |
|:--|--:|--:|--:|--:|--:|
| ORI-Pro | 11,616 | 14,336 | 5,961,728 | 47,593,472 | 6.497768 / 6.5 |
| RAT-Pro | 8,032 | 14,208 | 4,126,592 | 32,913,280 | 4.497628 / 4.5 |
| VEM-Pro | 6,048 | 7,168 | 3,103,744 | 24,779,776 | 3.3828125 / 61/18 |

校准使用 `corpus07–09` 各 2 chunks。对本档旧 AP 取 `p=ln(PPL新/PPL旧)`，单文本损失为 `ln(KLD新/KLD旧) + p + 2·max(0,p−ln(1.01)) + (top旧−top新)/100`，top 以百分数输入。综合分取 `0.65·均值 + 0.35·最大值`，越低越好。每档在新候选中选分数最低者进入复测，即使分数高于旧版的 0 也只作为诊断。首轮 11 种配置共 33 条，RAT 后续追加 4 种配置共 12 条。[首轮校准](../research/results/moe_gpu/family1/profiles/screen.csv) · [冻结选择与 SHA-256](../research/results/moe_gpu/family1/profiles/selection.json) · [RAT 追加选择](../research/results/moe_gpu/family1/rat2/selection.json)

- **ORI**：全 K 为 ORI，仅 L19 V 为 VER，其余 V 为 ORI。旧版 LS、V64、无查询加权；比较 Q25、Q25 + V128、Q25 + CD，选中 LS、Q25、V128（−0.13450）。三者均关闭 gate、峰值加权和 K 误差上限。
- **RAT**：固定 Q25，比较把唯一的 INA V 从 L12 移到 L4（V128 或 V64），以及保留 L12 改 CD；选中 L4/V128（−0.01452）。首轮正式结果回退后，第二轮恢复 L12/V128/LS，只试 Q15、Q35、Q50。评分额外加上三段中最大的正 PPL 相对回退，选中 Q35（−0.00637）。第二轮属于看到首轮结果后的跟进实验，复用同一批评测文本。
- **VEM**：保留 CD、V64、Q25、15% 上限。L25 的 V 升回 INA，由已审查的 L12 或 L16 接替 VEM。两者校准分均落后原版，选较好的 L16（+0.03139）复测。此时 VEM 层为 L3/4/6/10/14/16/23。

#### 分布质量与检索

RTX 5060 Laptop，CUDA0 全部 29/29 层、CUDA KV 和嵌入、FA 完整 tile，MoE `adaptive`，路由跟踪关闭。`corpus04–06` 各 3 次，c512/b512、8 chunks，对同一份 f16 参考读取 `Mean PPL(Q)`、`Mean KLD`、`Same top p`。首轮 54 条、RAT 第二轮 18 条。常规 ORI/RAT/INA 采用 [v3 三次记录](../research/results/moe_gpu/v3/quality.csv)，本构建每档每文本各复核一次，共 [9 条](../research/results/moe_gpu/family1/profiles/controls.csv)。常规复核及旧 AP 三指标均逐条复现。重复测量不增加独立语料数。

| 配方 | PPL(Q) ↓ | KLD ↓ | Same top ↑ | 对旧 AP 的 PPL 最差变化 | IBIS |
|:--|--:|--:|--:|--:|--:|
| ORI 旧 AP | 15.889865 | 0.016188 | 93.497% | — | 9/9 |
| ORI Q25 + V128 | 15.869474 | 0.014150 | 93.775% | +0.07% | 9/9 |
| RAT 旧 AP | 16.217482 | 0.056968 | 88.252% | — | 9/9 |
| [RAT L4](../research/results/moe_gpu/family1/profiles/rat-l4.json) | 16.310189 | 0.058217 | 87.843% | +1.50% | 9/9 |
| [RAT Q35](../research/results/moe_gpu/family1/rat2/rat-q35.json) | 16.232570 | 0.056349 | 87.794% | +1.63% | 9/9 |
| VEM 旧 AP | 18.062527 | 0.225546 | 77.206% | — | 6/9 |
| [VEM L16](../research/results/moe_gpu/family1/profiles/vem-l16.json) | 17.999978 | 0.221042 | 77.974% | −0.20% | 5/9 |

1. **ORI** 对旧 AP 平均 PPL −0.13%、KLD −12.59%、Same top +0.278 个百分点。对常规 ORI 分别为 −0.053%、−15.84%、+0.213 个百分点。KLD 和 Same top 各胜 3/3；PPL 仅胜 1/3，最差 +0.39%。主要收益是分布更接近 f16。
2. **RAT** 的 L4 在校准时三份 PPL 都下降，正式复测三项均值却都比旧版差。Q35 的 KLD 降 1.09%，但 Same top 降 0.457 个百分点，`corpus06` PPL 从 15.569036 升到 15.822814。1% 是工程容差。旧版对常规 RAT 仍有 0.32% 的平均 PPL 差距。
3. **VEM** 的 L16 对旧版平均 PPL −0.35%、KLD −2.00%、Same top +0.768 个百分点，KLD 在 `corpus06` 升 1.94%。对常规 INA 三项各胜 3/3，但短检索仍少中三题。下一步应在门控和输出投影后检查 V 误差，检索按新题单独验证。

[首轮质量](../research/results/moe_gpu/family1/profiles/quality.csv) · [配对变化及胜数](../research/results/moe_gpu/family1/profiles/pairs.csv) · [RAT 第二轮质量](../research/results/moe_gpu/family1/rat2/quality.csv)

IBIS 在首轮校准前固定，取 `corpus04–06` 字符 `[71100:75500]`，每个背景插入十个干扰项和一个目标，位置 10/50/90%，共 9 题、1513–2031 tokens。11 种配置共 99 次生成，单槽 c4096、无截断、前缀复用为零、同题 token 数相同。只接受唯一五位数且与目标相同。f16、常规 ORI/RAT 均 9/9，INA 8/9。VEM L16 没有修复旧错题，新增 `corpus05` 的 90% 位置错答（29300 → 77327）。这里仅有三个本地背景，不能推断长上下文或外部语料表现。[题目](../research/results/moe_gpu/family1/profiles/ibis.json) · [逐题记录](../research/results/moe_gpu/family1/ibis/retrieval.csv)

#### 查表、配方增量和服务吞吐

**只换 CUDA 查表**：`set-rows.cu::ap_nearest_small` 扩至 5/6 位。VER 的 32 个码值各占一个 lane；ORI 的 64 个码值分两组，每个 lane 持有两个值，所有 lane 完成两次 shuffle 后再选半区。使用实际浮点距离，等距取低码；7 位仍走原查找。固定旧 AP 配方，Nsight 每档 6 个样本，每样本 512 tokens、28 层共 56 次 K/V 写入。ORI 合计中位数 13.270 → 12.370 ms（−6.78%），旧构建范围 8.683–13.585 ms，包含两次偏快样本，新构建 12.056–12.401 ms。RAT 7.662 → 7.606 ms，VEM 10.901 → 10.841 ms。保留全部样本。[旧构建](../research/results/moe_gpu/family1/before/trace-inputs.json) · [新构建](../research/results/moe_gpu/family1/after/trace-inputs.json) · [旧耗时](../research/results/moe_gpu/family1/before/timing.csv) · [新耗时](../research/results/moe_gpu/family1/after/timing.csv)

**同一新构建只换配方**：ORI 旧 AP → Q25 + V128 的写入中位数 12.058 → 14.378 ms（+19.24%），其中 K 为 6.062 → 8.288 ms。RAT 旧 AP → L4 为 7.521 → 7.614 ms，VEM 旧 AP → L16 为 10.741 → 10.704 ms。RAT 第二轮 Q25 → Q35 为 7.654 → 6.903 ms，但 Q35 样本在 4.647–7.639 ms 间波动，不能据此认定加速。[同构建计时](../research/results/moe_gpu/family1/paired/timing.csv) · [RAT 第二轮计时](../research/results/moe_gpu/family1/rat2/paired/timing.csv)

**ORI 服务实测**：`llama-server` 单槽 c4096、b512/ub512。取 IBIS 三个 50% 位置提示（1513、1835、2030 tokens），每轮轮换配置和提示顺序，每次启动先预热一次，随后每个提示固定生成 32 tokens（`ignore_eos=true`）。三轮共 27 条计时，禁用前缀复用。预填充和解码用服务端返回速率，墙钟从本机发起请求至读完非流式响应，排除模型加载。下表是各组中位数。[测试脚本](../_ppl/moe_family_speed.py) · [样本](../research/results/moe_gpu/family1/ori-speed/samples.csv)

| 配置 | 预填充 tokens/s ↑ | 解码 tokens/s ↑ | 请求墙钟 ms ↓ |
|:--|--:|--:|--:|
| 常规 ORI | 2689.95 | 32.12 | 1740.68 |
| ORI 旧 AP | 2171.61 | 68.87 | 1296.99 |
| ORI Q25 + V128 | 2193.77 | 67.86 | 1320.32 |

按同轮同提示先算变化再取中位数，Q25 + V128 对旧 AP 预填充 +0.85%（5/9 更快）、解码 −0.34%（4/9）、墙钟 −1.09%（6/9）。配对变化和两组中位数之比不是同一统计量。对常规 ORI，预填充 −13.80%（0/9）、解码 +125.04%（9/9）、墙钟 −27.66%（9/9）。旧 AP 已有相近的解码表现，不能将该差距归给 Q25 或本轮查表。尚未固定生成内容或分离常规与 AP 解码路径的开销，其他生成长度需另测。

#### 复现与续测

在工作区根目录执行。首次采集 `before` 时先用 Metric3 构建运行 `python -X utf8 _ppl/moe_family_time.py`。切换查表源码并完成四目标构建后执行下列命令。脚本会核对[模型与构建](../research/results/moe_gpu/family1/profiles/inputs.json)、[首轮计划](../research/results/moe_gpu/family1/profiles/plan.json)和配方哈希，已完成的记录会复用。更换输入或重采时将 `moe_family_time.py` 的 `ROOT` 指向新实验目录；保留 v3/v4 的 f16 参考供硬链接读取。

```powershell
python -X utf8 -c "import sys; sys.path.insert(0,'_ppl'); import moe_family_time as t; t.show(t.trace(t.ROOT/'after',{k+'-old':v for k,v in t.ORIGINAL.items()}))"
python -X utf8 _ppl/moe_family.py screen
python -X utf8 _ppl/moe_family.py evaluate
python -X utf8 _ppl/moe_family.py timing
python -X utf8 _ppl/moe_family_rat.py screen evaluate timing
python -X utf8 _ppl/moe_family_keys.py
python -X utf8 _ppl/moe_family_speed.py
# 只读核对质量重复号、实配字节、检索答案、计时样本和手册引用
python -X utf8 _ppl/moe_family_check.py
```

### 12.11 搜索预算与跨语料验证

**结论**：保留 ORI 的完整搜索和 VEM 的 Metric2。RAT 日常平衡实验采用 [S10](../research/results/moe_gpu/family3/rat-s10.json)，重视原语料 KLD 时仍可使用 [Q25 完整搜索](../research/results/moe_gpu/family1/profiles/rat-old.json)。RAT 的 PPL 尚未在两组语料均值上同时胜出，VEM 在 PLOVER 和历史 FINCH、IBIS 仍落后于 INA。双槽及 32K 的后续实测见 §12.14，当前仅提供本机研发预览包。

#### 可选字段和固定预算

- `search_steps`：配方顶层整数 4–16，要求 CUDA LS/CD。S10 指 10 个等距尺度，区间为块范数的 0.58–1.42 倍；另有 6 个峰值锚点和 2 轮重拟合。省略使用各编码器原始网格。这个参数可能改变码字；§12.12 的并行写入则在**给定网格**内保留搜索。
- `attention_error.layer_query_pct`：MiniCPM5 的完整 28 项整数数组，按层号覆盖 `query_pct`，范围 0–100，不与非零 `query_peak_pct` 混用。若该层保留重构上限，Q0 仍可触发各向同性复核。
- `attention_error.v_norm_pct`：0–100，非零时要求 `gate_pct=0`。令 `u=pct/100`，写入前将 V 的尺度从 `dLS` 改为 `dLS + u·(‖x‖/‖c‖ − dLS)`。仅使用当前块，未增加缓存字段。20% 和 50% 在旧题有效，在新题没有净增命中，默认关闭。

主实验沿用 §12.10 的三档层表、预算和 CUDA 审核。`corpus07–09` 校准；A 组 `corpus04–06`、B 组 `corpus01–03` 分开报告，各 3 次、8 chunks、c512/b512，参照 f16。B 组在 family3 首次选型时留出，随后用于复核，均为同批本地素材，不视为外部验证。`-ngl 99 -fa on --device CUDA0 -fit off -ot token_embd.weight=CUDA0`，完整 tile，MoE `adaptive`，关闭路由跟踪。最终构建 [A 组](../research/results/moe_gpu/warp-grid/quality-summary.csv) · [B 组](../research/results/moe_gpu/warp-grid/hold-summary.csv)。下表每格为 **PPL(Q) / KLD / Same top %**。

| 配置 | A 组 | B 组 | 单文本相对常规档最差 PPL 变化 A / B |
|:--|:--|:--|--:|
| 常规 ORI | 15.877957 / 0.016814 / 93.562 | 16.107987 / 0.017058 / 93.039 | — |
| ORI-Pro Q25 + V128 | 15.869474 / 0.014150 / 93.775 | 16.073905 / 0.014223 / 93.513 | +0.39% / +0.26% |
| 常规 RAT | 16.165729 / 0.075189 / 86.291 | 16.922078 / 0.080398 / 86.487 | — |
| RAT-Pro S10 | 16.189340 / 0.058234 / 87.761 | 16.581791 / 0.059508 / 87.467 | +0.53% / −0.28% |
| 常规 INA | 19.153256 / 0.290051 / 74.788 | 19.750890 / 0.303175 / 74.150 | — |
| VEM-Pro Metric2 | 18.062527 / 0.225546 / 77.206 | 18.493386 / 0.230385 / 77.745 | −3.55% / −4.28% |

RAT S10 相对常规 RAT，A/B 两组平均 PPL 分别 +0.146% / −2.011%，KLD −22.55% / −25.98%，Same top +1.470 / +0.980 个百分点。相对旧 Q25，A 组最差 PPL 回退（以常规 RAT 为参照）从 +1.027% 收窄到 +0.534%，但平均 KLD 从 0.056968 升至 0.058234。B 组 PPL 从 16.662824 降至 16.581791，Same top 从 88.366% 降至 87.467%。选择 S10 的理由是降低最差 PPL 回退和写入耗时，未认定全面替代旧版。

#### 候选取舍与失败记录

1. [family2](../research/results/moe_gpu/family2/selection.json) 每文本 2 chunks、19 配置。S8 将 ORI/RAT 的 [512-token 写入](../research/results/moe_gpu/family2/paired/timing.csv) 中位数分别压低 48.04%/21.09%，但 ORI Same top 93.513% 略低于常规 93.562%，RAT 的 KLD 和 Same top 比旧 Q25 差。VEM 50% 范数补偿在旧题 11→14/18，EIDER 仍为 15/18，A 组 KLD 升至 0.232635。[质量](../research/results/moe_gpu/family2/summary.csv)
2. [family3](../research/results/moe_gpu/family3/selection.json) 把校准延至 6 chunks。ORI S14 的 A 组 PPL 15.920300，未胜常规。RAT S10 同轮 [写入中位数](../research/results/moe_gpu/family3/paired/timing.csv) 7.488→6.269 ms（−16.28%）。VEM 20% 补偿在 SWIFT 修复一题又丢失一题，两组 KLD 都升高。[A](../research/results/moe_gpu/family3/quality-summary.csv) · [B](../research/results/moe_gpu/family3/hold-summary.csv)
3. [RAT 分层](../research/results/moe_gpu/rat-focus/selection.json) 在 L17/18/20/21/24/26/27 试 Q0、Q10、Q40，其他层 Q25。选出 S10 + Q40，[A 组](../research/results/moe_gpu/rat-focus/quality-summary.csv) KLD 0.056270、Same top 88.644%，但 PPL 16.243384，三段均比常规高。[追加两候选](../research/results/moe_gpu/rat-confirm/quality-summary.csv) 直接按 A 组选型，二者最差 PPL 回退均超过 1%。其中分段 Q35/Q15 在[另取片段](../research/results/moe_gpu/rat-confirm/reserve-summary.csv)平均 PPL 14.040402 对常规 14.154181，却无法消除 A 组风险。
4. [最终网格](../research/results/moe_gpu/warp-grid/selection.json) 每文本 8 chunks。ORI S15 对完整搜索的[同轮写入](../research/results/moe_gpu/warp-grid/paired/timing.csv) 7.327→4.826 ms，A 组 Same top 94.379%，PPL 15.891072，保留为速度对照；RAT S13 单文本回退 2.11%，淘汰。VEM S14 写入 5.518→3.782 ms，PLOVER 多中两题，A 组三项均值都比原配方差。各轮 GPU 耗时有明显漂移，只比较同轮配对。校准仍按 §12.10 风险分，RAT 加 PPL 惩罚、VEM 加旧题错答惩罚，系数和每轮候选见对应脚本；排名仅决定复测对象。
5. **实配字节拦截**：L18 K 从 INA 升 RAT、L8 V 从 INA 降 VEM，载荷相同，但 [c512 多 128 B](../research/results/moe_gpu/vem-budget/corpus07-vem-k18v8-0.log.txt)，在第一条审计即中止。改为额外降 L16 V 后，[严格预算候选](../research/results/moe_gpu/vem-strict/vem-k18v8-16.json) 的载荷为 6016 B/槽，c512 实配 3,087,488 B（3.365095 bpw），c4096 为 24,648,832 B，均小于旧版。PLOVER 12→14、TERN 18→17；[A](../research/results/moe_gpu/vem-strict/quality-summary.csv) / [B](../research/results/moe_gpu/vem-strict/hold-summary.csv) 平均 KLD 升至 0.232103 / 0.235262。暂不采用。

#### 跨题集检索

题集按轮次事先固定。EIDER、SWIFT、PLOVER、TERN 为三个背景 × 10/50/90% × 两种干扰项排列。KESTREL 每位置一种排列，单槽 c8192，输入 4933–5339 tokens。均为本机 `llama-server`，贪心解码、禁用提示复用，检查 `cache_n=0`、没有截断、同题输入长度一致。破折号表示该配方未跑该组；表中 RAT S10 不与 family2 的 S8 混计。

| 配置 | [EIDER](../research/results/moe_gpu/family2/eider.csv) | [SWIFT](../research/results/moe_gpu/family3/swift.csv) | [PLOVER](../research/results/moe_gpu/warp-grid/plover.csv) | [TERN](../research/results/moe_gpu/vem-strict/tern.csv) | [KESTREL](../research/results/moe_gpu/warp-long/retrieval.csv) |
|:--|--:|--:|--:|--:|--:|
| f16 | 18/18 | 18/18 | 16/18 | 18/18 | 9/9 |
| 常规 ORI | 18/18 | 18/18 | 17/18 | — | 9/9 |
| ORI-Pro | 18/18 | 18/18 | 17/18 | — | 9/9 |
| 常规 RAT | 15/18 | 18/18 | 16/18 | — | 9/9 |
| RAT-Pro S10 | — | 18/18 | 18/18 | — | 9/9 |
| 常规 INA | 13/18 | 16/18 | 16/18 | 15/18 | 5/9 |
| VEM-Pro Metric2 | 15/18 | 17/18 | 12/18 | 18/18 | 7/9 |

KESTREL 实配字节：[ORI](../research/results/moe_gpu/warp-long/ap-ori.log.txt) 95,172,608、[RAT](../research/results/moe_gpu/warp-long/ap-rat.log.txt) 65,812,352、[VEM](../research/results/moe_gpu/warp-long/ap-vem.log.txt) 49,552,384。槽数是容量，实际最长输入为 5339 tokens。VEM 在较长题上胜过 INA，但在 PLOVER 少中四题；不能按提示长度单独解释。下一轮应固定同一背景、目标与干扰项，仅改变前后填充长度，观察首位数字的排序误差。

### 12.12 CUDA 单行写入与 KL 评测工具

**适用范围**：SeaVowLLama 工作树 `b16dccc` + [本轮源码清单](../research/results/moe_gpu/warp4-check/plan.json)，CUDA 13.3、sm_120a、RTX 5060 Laptop GPU。`llama-server` 单槽 c4096，三个 IBIS 中位位置提示（1513/1835/2030 tokens），各重复 3 次，轮换配置顺序，预热后关闭前缀复用，固定生成 32 tokens。常规和 AP 各自有独立的前后对照。表中速率取组中位数，百分比先按同轮同提示配对再取中位数。

| 写入路径 | 解码 tokens/s 前 → 后 | 解码配对变化 | 预填充配对变化 | 整请求墙钟变化 |
|:--|--:|--:|--:|--:|
| 常规 ORI | 33.79 → 88.89 | +163.19% | −0.55% | −36.18% |
| 常规 VER | 36.08 → 86.53 | +139.96% | −0.40% | −33.28% |
| 常规 RAT | 55.89 → 92.77 | +66.48% | −0.44% | −19.13% |
| ORI-Pro Q25 + V128 | 89.15 → 93.01 | +4.34% | +0.03% | −0.25% |
| RAT-Pro S10 | 94.58 → 96.23 | +1.84% | +0.14% | −1.30% |
| VEM-Pro Metric2 | 90.83 → 93.06 | +2.58% | −0.25% | −1.94% |

六档解码各 9/9 配对更快，合计 54 对请求的 1728 个输出 token ID 一致。常规档改善更大，§12.10 观察到的常规 ORI 解码瓶颈已明显缩小。这里不包含模型加载、并发或长生成。小于 1% 的预填充波动不作为提速证据。[配对统计](../research/results/moe_gpu/warp4-check/speed.csv) · [常规前](../research/results/moe_gpu/decode1/before/server.csv) / [后](../research/results/moe_gpu/decode1/warp4/server.csv) · [AP 前](../research/results/moe_gpu/ap-decode/before/server.csv) / [后](../research/results/moe_gpu/ap-decode/warp4/server.csv)

- **常规 HRS**：`ggml/src/ggml-cuda/hrs-decode.cuh` 在 F32 单行写入时让每个 lane 处理一个尺度，RAT 的 16 个候选重复铺满 warp。保持原浮点累加顺序、增益和等分时最早尺度优先，按字节并行打包。多行保留原路径。独立 CUDA [测试](../_ppl/moe_decode_check.cu) 覆盖三档、I32/I64 索引、全零、极小、稀疏、同幅交错和随机输入，共 393,216 个块，[字节差异为零](../research/results/moe_gpu/warp4-check/moe_decode_check.log.txt)。
- **AP**：`set-rows.cu::ap_set_rows_ls` 对 2–6 位、单行、至多 32 个量化块的写入使用每块 4 warp，独立搜索网格与峰值锚点，按分数和原始候选序号选优；第一个 warp 完成两轮重拟合和后续 CD、查询感知、打包。预填充仍用每块 1 warp。新单行分支限 NVIDIA CUDA。[直接调用已构建后端](../_ppl/moe_ap_bytes.cpp) 对照单行与批量写入，五种码本 × 四组网格 × 四种编码组合，含乱序槽位和边界保护，[61,440 块一致](../research/results/moe_gpu/warp4-check/moe_ap_bytes.log.txt)。
- **KL 工具**：`tools/perplexity/perplexity.cpp` 只读所需 chunk 的 token，跳过剩余 ID 后再读取参考概率；分批模式只预留后半段 logits，按引用计算百分位，限制工作线程数。曾试跳过最后一行 logits，计时变差，已撤销。取 8 chunks 参考中的前 4 个，b512 和 b256 各 9 个任务，按相同 batch 对照，PPL、KLD、Same top、KLD P99 全部一致。单次整批耗时 14.299→12.395 s、15.944→15.612 s，不能分离加载和 GPU 波动。[旧](../research/results/moe_gpu/decode1/before/) · [最终](../research/results/moe_gpu/decode1/warp4/)
- **回归**：[MiniCPM5 54 条](../research/results/moe_gpu/warp4-check/quality.csv) 逐条复现；[Spark 三档](../research/results/moe_gpu/warp4-check/spark.json) 在 corpus01 与历史值一致，分别审核 full/SWA。非法网格、非整数步数、短层表、越界权重、两种不兼容组合共六例均被拒绝。`llama-perplexity`、`llama-bench`、`llama-cli`、`llama-server` 本地 Release 构建通过。

#### 复现顺序

工作区使用 Python 3.12 `-X utf8`。脚本按源码、模型、配置及 DLL 清单冻结；复核旧轮次使用对应构建。重新采样另设目录，勿覆盖旧证据。`family2`、`family3` 由 [第一轮](../_ppl/moe_family2.py) 和 [第二轮](../_ppl/moe_family3.py) 驱动；追加 RAT 见 [分层](../_ppl/moe_rat_focus.py) 与 [复核](../_ppl/moe_rat_confirm.py)。常规 `before` 在改动常规核之前采集，AP `before` 在引入 4 warp 前采集。当前构建从 `warp4` 开始；`bytes` 需要先编译两支独立工具。

```powershell
# 源码仓库根目录，加载 VS x64 和 CUDA 13.3 后
cmake --build build -j 12 --target llama-perplexity llama-bench llama-cli llama-server
nvcc -std=c++17 -arch=sm_120a -O3 -use_fast_math -extended-lambda -Xcompiler=/MD -Iggml/include -Iggml/src '.\_ppl\moe_decode_check.cu' -o .\build\bin\moe_decode_check.exe
cl /nologo /std:c++17 /O2 /EHsc /MD /Iggml/include '.\_ppl\moe_ap_bytes.cpp' build/ggml/src/ggml-base.lib build/ggml/src/ggml-cuda/ggml-cuda.lib /Fo.\build\bin\moe_ap_bytes.obj /Fe.\build\bin\moe_ap_bytes.exe
# 工作区根目录，使用相应轮次的构建和已冻结的对照
python -X utf8 _ppl/moe_decode.py warp4 serve score
python -X utf8 _ppl/moe_ap_decode.py warp4
python -X utf8 _ppl/moe_warp_verify.py compare bytes quality spark invalid
python -X utf8 _ppl/moe_warp_grid.py screen quality hold keys time
python -X utf8 _ppl/moe_vem_strict.py screen quality hold keys time
python -X utf8 _ppl/moe_warp_long.py
```

### 12.13 等长位置对照与关键层复测

**问题**：短题与长题来自不同文本，能否把错误归因于距离？[位置实验](../_ppl/moe_position.py) 固定 6600 字符正文、10 个干扰项和密钥，在正文的 10%、50%、90% 插入目标。每题分别保持原样、在正文前加 6600 字符、在正文后加**同一段**文字；指令在首尾，目标和干扰项间距不变。这里的深度相对原正文。三份背景各用一个密钥，确保十个干扰项的首位都不同于目标。三种排列是相关观测，不能当 27 份独立语料。沿用 §12.11 的 c8192 全 GPU 协议，`n_probs=32`，取采样前概率。

| 题集（输入 tokens） | 配置 | 原样 | 前加 | 后加 | 合计 |
|:--|:--|--:|--:|--:|--:|
| [SISKIN](../research/results/moe_gpu/position/results.csv)（2607–3266 → 5203–6703） | f16 | 9 | 9 | 9 | 27/27 |
| 同上 | 常规 INA | 8 | 7 | 9 | 24/27 |
| 同上 | VEM Metric2 | 9 | 7 | 9 | 25/27 |
| 同上 | VEM S14 | 5 | 6 | 9 | 20/27 |
| [GANNET](../research/results/moe_gpu/anchor/gannet/results.csv)（2489–2799 → 4901–5532） | f16、常规 RAT、RAT S10、RAT 四层 Q45 各自 | 9 | 9 | 9 | 27/27 |
| 同上 | 常规 INA | 8 | 9 | 6 | 23/27 |
| 同上 | VEM Metric2 | 7 | 9 | 8 | 24/27 |
| 同上 | VEM L18 Q45 | 9 | 7 | 9 | 25/27 |

**错误定位**：`results.csv` 的 `rank` 只按首位数字匹配；以 [SISKIN](../research/results/moe_gpu/position/prefix.csv) 和 [GANNET](../research/results/moe_gpu/anchor/gannet/prefix.csv) 的 `rank3` 为准，它按首个数字 token 完整三位匹配，空值表示前 32 未出现。SISKIN 的原 VEM 两次错答都在前加、90% 位置，分别抄了 A 和 G，正确前三位的排名为前 32 外和第 2。GANNET 同配置在前加时全对，原样和后加共三错，正确前三位排名 9、2、29。五次均在首个数字 token 已经出错。位置效应随背景变化，不能推断越长越差，也没有把首 token 排名等同于单层注意力权重。

**等字节候选**：[依据](../research/results/moe_gpu/split/layers.csv) 为历史 FINCH 分路误差；基于 Metric2 和 RAT S10 分别把 L18、L18/20 或 L18/20/25/26 的查询权重改为 10% 或 45%，其他层仍为 25%。[校准](../research/results/moe_gpu/anchor/selection.json) 14 配置 × 3 份 × 8 chunks，VEM 前两名再用旧题筛选；新题 GANNET 在选型前冻结。以下按 [A](../research/results/moe_gpu/anchor/quality-summary.csv)、[B](../research/results/moe_gpu/anchor/hold-summary.csv) 各 54 条，另有 [PLOVER 重放](../research/results/moe_gpu/anchor/plover.csv) 和 [24 个配对内核样本](../research/results/moe_gpu/anchor/paired/timing.csv)。

- VEM L18 Q45：PPL / KLD / Same top % 分别为 18.102344 / 0.227210 / 77.206 和 18.613694 / 0.229694 / 77.533。PLOVER 12→14/18，GANNET 修复三题又丢两题，两道新错均抄了干扰项。512-token 写入 5.548→5.501 ms。两组 PPL 都上升，A 组 KLD 上升，保留 Metric2。
- RAT 四层 Q45：16.224997 / 0.057498 / 87.663 和 16.598490 / 0.059256 / 87.860。两组 KLD 改善，但 A 组最差文本比常规 RAT 高 1.1166%，PLOVER 18→17/18，写入 3.247→3.322 ms。保留 S10。

复现：先 `python -X utf8 _ppl/moe_position.py`，再 `python -X utf8 _ppl/moe_anchor.py screen quality hold recheck keys time`。首次 PLOVER 最后一组加载模型超过 120 秒，重启后仅补缺失组；无未完成请求计入。`python -X utf8 _ppl/moe_handbook_audit.py` 检查 §12.11 起的证据链接及前两节关键统计。

---

### 12.14 双槽恢复和 32K 预览包验收

**本地预览**：`SeaVowLLama-b16dccc-warp4-win64-sm120a-preview.zip`，98,064,463 B，SHA-256 `cb4e2ba5cbbc37900e738fe68143a7413a22410adf2e782435eed2e2f599afe4`。解压目录在同级。按 [构建清单](../research/results/moe_gpu/preview/manifest.json) 逐项回读 ZIP 内 27 个文件并核验 SHA-256，含四个 EXE、11 个 DLL、三份配方、许可、说明及清单。无模型；需要 CUDA 13 cuBLAS、VC++ x64 及 OpenMP 运行库。[启动示例](../_ppl/preview-readme.md)。清空开发路径，仅保留 CUDA 和系统目录后四程序 `--help` 通过；以下 GPU 服务测试用独立预览目录。CLI、bench、perplexity 的帮助检查不代表端到端推理测试。

**状态恢复**：`-np 2 -c 8192 --no-kv-unified --slot-save-path <临时目录>`，两个槽各 4096，上下文不移位。逐一处理 1513、1835、2030 token 提示，槽位 0/1/0，固定 32 个生成 ID。保存、清空、另一槽执行不同请求、恢复、再次保存。每次比对状态文件完整字节、读写字节数及恢复的 token 数。再比对不经过磁盘和经过磁盘的缓存复用，两者均命中前 N−1 个输入，仅重算末 token。三档 **9/9 文件逐字节一致，复用路径 288/288 个输出 ID 相同**。[ORI](../research/results/moe_gpu/preview/roundtrip-ori.json) · [RAT](../research/results/moe_gpu/preview/roundtrip-rat.json) · [VEM](../research/results/moe_gpu/preview/roundtrip-vem.json)

首次将冷预填充与恢复结果直接比较，VEM 的 corpus04 第 6 个生成 ID 从 1207 变为 51。[加入内存对照](../_ppl/moe_session_control.py) 后，纯内存复用也复现这一差异，冷启动重复则一致。故文件恢复未引入额外差异，但 **冷预填充与缓存复用仅 8/9 整段一致**；并未证明跨批量数值完全等价。两个槽交错请求也不代表高并发压测。

**32K 服务对照**：c32768、实际输入 **32640**、固定输出 32、`cache_prompt=false`，每次预热。corpus04–06 各 3 轮，轮换配置与提示顺序。输入先经服务器 tokenizer 处理并保存同一组 ID。最初试 32704，但 corpus06 含特殊 token 只有 32656，首轮两个不完整样本排除。最终 [36 次实测](../research/results/moe_gpu/preview/ctx32768/long.csv) 检查无截断、无提示复用、各档同题三次生成 ID 完全一致；不同档的输出不要求相等。每组 9 项中位数和相同文本同轮相对 f16 的配对中位变化见 [汇总](../research/results/moe_gpu/preview/ctx32768/long-summary.csv)。

| 配置 | CUDA KV 实配 MiB | 较 f16 节省 | 预填充 tokens/s | 解码 tokens/s | 解码配对变化 |
|:--|--:|--:|--:|--:|--:|
| [f16](../research/results/moe_gpu/preview/ctx32768/long-0-f16.log.txt) | 896.00 | — | 2148.62 | 47.55 | — |
| [ORI-Pro](../research/results/moe_gpu/preview/ctx32768/long-0-ori.log.txt) | 363.01 | 59.49% | 1983.67 | 29.34 | −38.03% |
| [RAT-Pro S10](../research/results/moe_gpu/preview/ctx32768/long-0-rat.log.txt) | 251.01 | 71.99% | 2018.51 | 33.97 | −28.75% |
| [VEM-Pro](../research/results/moe_gpu/preview/ctx32768/long-0-vem.log.txt) | 189.01 | 78.91% | 1999.05 | 29.90 | −37.11% |

三档分别 **0/9** 解码胜 f16。RAT 第三轮 corpus06 的 18.24 tokens/s 离群点保留。表中节省量只针对 KV 常驻分配；HRS 多 token 预填充的 MMA 分支另有临时 f16 转换，不能按该表推算整卡峰值。§12.12 的单行写入收益不能外推到全历史读带宽。§7 的 32K 速度门槛未过，外部泛化、跨版本恢复和并发负载也未全面验证，**此包仅供本地实验**。

复现与续测：`_ppl/moe_preview.py stage` 在 warp4 原构建上执行；已有预览目录使用 `python -X utf8 _ppl/moe_preview_resume.py session`，再 `python -X utf8 _ppl/moe_preview_32k.py 0 1 2 report` 及 `python -X utf8 _ppl/moe_preview_resume.py archive`。测试驱动锁定哈希、复用完整记录，重新采样须另建证据目录。完整模型任务要求 CUDA0 空闲至少 7400 MiB、利用率至多 5%。

### 12.15 四头共享解包实验

**与 §12.14 分开**：预览 ZIP 使用原 warp4 DLL。后续 [实验构建](../research/results/moe_gpu/gqa-exact/plan.json) 仅在 `GGML_CUDA_HRS_GQA=1` 时尝试 `ggml/src/ggml-cuda/fattn-hrs-gqa.cuh`。`fattn.cu` 仍要求已编译的 HRS Vec 配对。只在 NVIDIA CC 12.0 上、单序列单查询、D128、Q32/KV2、8192–524288 行且 256 对齐、普通共享 mask、无 softcap、无 ALiBi、无 sinks、无稀疏行表或额外 bias 的情形派发。每 CTA 4 warp，为同一 KV 头的四个查询头共用解包值；保持原每 warp 32 行、FP32 累加、分区数量及合并内核，不增加常驻 KV 或整片 f16 副本。

**数值验证**：[独立后端测试](../_ppl/moe_gqa_check.cpp) 直接提交 CUDA `FLASH_ATTN_EXT`，六个 K/V 组合 × 8192、16640、32768 三种长度 × 全可见、尾部屏蔽、稀疏可见带负偏置、全屏蔽四种 mask。每次 72 × 4096 = 294,912 个 FP32 输出。初版最大差 4.77e−7，检查 sm_120a 指令后固定 K 点积首项和后续融合乘加顺序，最大差降到 5.96e−8。强制 V 首项与重缩放融合仍有 32,311 个值不同；按本机编译器的奇偶位宽收缩顺序分别处理，最终关闭开关、开启两次均与封存的 warp4 **整文件逐字节相同**。这里只能保证实测工具链及覆盖范围。

**算子计时**：[同轮记录](../research/results/moe_gpu/gqa-exact/timing.json) 取 32768 行、屏蔽尾部 97 行，连续 100 次提交加同步，三次取中位。A/B/B/A 顺序为预览包、实验开启两次、实验关闭，各取两个中位数的平均值。ORI/ORI、ORI/VER、RAT/RAT、RAT/INA、INA/INA、INA/VEM 耗时分别下降 33.07%、56.01%、15.02%、34.54%、47.83%、36.67%。当时另有服务驻留显存，小型 CUDA 算子可以完整运行，**不能据此推算整模型加速**。该实验默认关闭。

```powershell
# 源码仓库，VS x64 + CUDA 环境
cmake --build build -j 12 --target ggml-cuda
cl /nologo /std:c++17 /O2 /EHsc /MD /Iggml/include '.\_ppl\moe_gqa_check.cpp' build/ggml/src/ggml-base.lib build/ggml/src/ggml-cuda/ggml-cuda.lib /Fo.\build\bin\moe_gqa_check.obj /Fe.\build\bin\moe_gqa_check.exe
# 工作区，exact 是冻结清单名；重新构建请使用新目录名
python -X utf8 _ppl/moe_gqa.py exact op
python -X utf8 _ppl/moe_gqa.py exact 0 1 2 report
```

#### 32K 整模型结果与分档派发

复用 §12.14 的 32640 个输入 ID，三份文本各重复三次，配置和文本顺序轮换，32 个输出 ID 逐条对齐。[全四头 exact](../research/results/moe_gpu/gqa-exact/summary.csv) 和 [分档 split](../research/results/moe_gpu/gqa-split/summary.csv) 每版各 27 次请求、864 个生成 ID 均与各自的 warp4 基线相同。`split` 将 ORI、RAT 调整为每 CTA 两个查询头，INA K 仍为四头；偶数位 V 首项单独处理，保持原乘加舍入顺序，后续循环移除该判断。两个版本都通过 72 组算子字节核验。下表单位为解码 tokens/s，变化率为同文本同轮次的比值中位数；warp4 和 f16 使用 §12.14 冻结结果，非同一时段交错测速。

| 配置 | warp4 | 全四头 | 分档 | 分档对 warp4 | 更快次数 | 分档对 f16 |
|:--|--:|--:|--:|--:|--:|--:|
| ORI-Pro | 29.34 | 28.23 | 40.93 | +39.68% | 9/9 | −14.67% |
| RAT-Pro S10 | 33.97 | 28.21 | 34.10 | +0.44% | 7/9 | −28.43% |
| VEM-Pro | 29.90 | 36.18 | 37.32 | +24.57% | 9/9 | −22.04% |

**选型**：全四头对 ORI、RAT 分别回退 3.92%、16.70%，VEM 提升 20.92%。因此优先保留 [split 对照](../research/results/moe_gpu/gqa-split/plan.json)。ORI、VEM 九次均快于预览包；RAT 的改善太小，且受原版一次 18.24 tokens/s 异常低值影响，不能认定稳定提速。三档仍低于 f16 的 47.55 tokens/s。分档同时改变了头数和首项处理，这组数据不单独归因于某一处改动。

**RAT 追加筛选**：把 RAT 的 K/V 循环展开从 4 降到 2，`cuobjdump -res-usage` 显示 RAT/RAT 的栈使用量从 8 降为 0 字节，但[首轮三个提示](../research/results/moe_gpu/gqa-u2/long-0-rat.json) 只有 29.97、30.40、30.42 tokens/s，停止后续重复。另试 [16 项寄存器查表](../research/results/moe_gpu/gqa-lut/plan.json)，每个 lane 预载一个码本值，所有 lane 经 shuffle 取码。算子数值通过；运行时有另一 GPU 计算任务，计时不作为选型依据。按构建清单分别用 `python -X utf8 _ppl/moe_gqa.py split op 0 1 2 report` 或 `python -X utf8 _ppl/moe_gqa.py lut 0 1 2 report`。各清单绑定当时源码和 DLL，不能混用。

---

### 12.16 32K 真实后缀质量评测

**问题**：§12.15 的 32 个贪心生成 ID 相同只能说明选中的 token 相同。§12.11 的 c512 PPL 不会触发长上下文专用的共享解包。为检查概率分布，在同一实验 DLL 上分别设 `GGML_CUDA_HRS_GQA=0/1`，对照 ORI-Pro、RAT-Pro S10、VEM-Pro，并加入一份 f16 KV 对照。开启开关仅说明允许派发；确认实际命中的内核需另看 CUDA 轨迹。

**固定样本**：复用 §12.14 三篇原始 32640 个 token ID，通过原 `long-0-f16.json` 校验每篇的哈希。c32768、b512、ub512、单序列。先预填充 32255 个 token，之后每步只输入一个真实 token，从零起的位置 32255 预测位置 32256，直到位置 32638 预测 32639。每篇评分 384 个位置，每配置 3 篇 × 3 次，独立位置共 1152 个。`corpus04/05/06` 后缀分别有 206、25、230 种不同 ID；第二篇有大量重复，因此同时看分篇成绩和汇总，不改选样。这里评估的是接近 32K 处的条件预测，不代表全文平均，也不能与 c512 表直接比较。

**评分方法**：[CUDA 评分器](../_ppl/moe_tail.cu) 读取全词表 FP32 logits，在 GPU 上以 FP64 减最大值、归一化并归约。参考 `P` 为该篇首次 f16 KV 的输出，`Q` 为候选。逐位置保存真实 ID、`−ln Q(真实 ID)`、`KL(P‖Q)`（自然对数）和两侧最高分 ID。并列取最小 ID。汇总 `pooled_ppl = exp(mean(NLL))`、平均 KL、最高分 ID 相同比例。比较每对开关的逐位置评分 CSV，不把评分文件相同写成全词表 logits 逐字节相同。第二、三轮 f16 也复用第一轮参考，检查重复波动。

**证据与进度**：[冻结清单](../research/results/moe_gpu/tail-lut/plan.json) 绑定 LUT 实验 DLL、模型、三份配方和输入；[CUDA 自检](../research/results/moe_gpu/tail-lut/metric-check.json) 已验证非对称分布的 KL 方向、相同分布、并列取首 ID 与词表尾部处理。首次整模型启动前 CUDA0 仅余 573 MiB、利用率 95%，按门槛暂停。[断点驱动](../_ppl/moe_tail.py) 逐项校验 29/29 层、全部图分段均 CUDA0、KV 实配和参考哈希。只有 63 条完整观测才生成 `tail-lut/quality.csv` 和 `summary.csv`；开关或重复结果存在差异时报告失败并保留数据。临时参考在 C 盘 `opencode` 目录，名称为 `tail-lut-corpusXX.f32`，与既有 c512 参考隔离。

**首个配对，2026-12-20 14:50，3/63 条**：GPU 空闲后完成 `corpus04` 第 1 轮的 [f16](../research/results/moe_gpu/tail-lut/corpus04-0-f16-0.csv)、[ORI 关闭](../research/results/moe_gpu/tail-lut/corpus04-0-ori-0.csv) 和 [ORI 开启](../research/results/moe_gpu/tail-lut/corpus04-0-ori-1.csv)。f16 PPL 6.679792；ORI 两次均为 6.749577、KL 0.009878、Same top 371/384（96.615%）。ORI 对 f16 的 PPL 增幅为 1.045%，两个开关状态的评分 CSV 哈希一致。此处比较对象为 f16，不是 §12.11 的常规 ORI。随后另一进程占用 GPU，暂停于 RAT 前。上述为单篇单轮样本，不能用于三篇排名。

**正式结果，2026-12-20 16:06**：[63 条观测](../research/results/moe_gpu/tail-lut/quality.csv)全部通过 GPU、实配与文件核验。三档开关共 27 对逐位置评分 CSV 的 SHA256 分别相同；第二、三轮共 42 次重复均复现首轮。下表依据[三轮汇总](../research/results/moe_gpu/tail-lut/summary.csv)及[分篇结果](../research/results/moe_gpu/tail-lut/by-text.csv)，以真实 token 的平均负对数概率（NLL）取指数；最右列为三篇分别相对 f16 的 PPL 变化。以下[损失分解](../research/results/moe_gpu/tail-lut/first-pass-loss.csv)只统计首轮 1152 个位置，避免将重复当成新增样本；用 `python -B -X utf8 _ppl/moe_tail_loss.py` [逐项复算](../_ppl/moe_tail_loss.py)。

| 配置 | PPL | KLD | Same top | 相对 f16 | corpus04 / 05 / 06 |
|:--|--:|--:|--:|--:|:--|
| f16 | 4.682329 | 0 | 100% | — | — |
| ORI-Pro | 4.711194 | 0.007848 | 95.660% | +0.616% | +1.045% / −0.472% / +1.285% |
| RAT-Pro S10 | 4.785193 | 0.037907 | 91.927% | +2.197% | +2.405% / −0.165% / +4.402% |
| VEM-Pro | 5.098136 | 0.156806 | 84.896% | +8.880% | +15.067% / +1.628% / +10.378% |

**定位损失**：令 ΔNLL 为量化与 f16 的真实 token 负对数概率之差。最高分 ID 未变化的位置仍贡献了 RAT 的 18.5024/25.0340 和 VEM 的 68.8368/98.0115 总净 ΔNLL。f16 的最高分 ID 实际命中 795/1152；相对 f16，ORI 由对变错 8 个、由错变对 8 个，RAT 为 21/18，VEM 为 47/27。故 Same top 不能替代真实 token 的命中率或概率。

再以预测前连续 8 个 ID 是否曾在同篇更早位置出现分组（匹配键不含目标）。817 个首次出现的位置上 RAT/VEM 的 PPL 相对各自 f16 上升 3.09%/11.43%；335 个重复位置上升 0.05%/2.92%。这些是描述性分组，文本和预测难度也在变化，不能据此认定重复导致误差变小。后续筛选需留意高重复样本对平均分的影响。

**异常与续测**：`corpus05-1-rat-1` 初次验收后日志变为零字节，原始 CSV 与 JSON 尚存。[归档异常项](../_ppl/moe_tail_recover.py)后仅补测这一条，[原记录](../research/results/moe_gpu/tail-lut/missing-log/corpus05-1-rat-1.json)与[补测](../research/results/moe_gpu/tail-lut/corpus05-1-rat-1.json)的参考、词表及打分哈希均相同；补测日志通过，计入一次。[临时队列](../_ppl/moe_tail_queue.py) 每 30 秒检查显存和利用率，启动后 6 小时内允许发起或恢复任务。先完成质量及分篇报告，再调用 §12.15 的 LUT 服务测速；遇非资源错误停止。`python -B -X utf8 _ppl/moe_tail_status.py` 可[只读复核](../_ppl/moe_tail_status.py)已完成项；[queue.json](../research/results/moe_gpu/tail-lut/queue.json) 反映上一次状态切换或等待检查。下方手动续跑命令仅在队列退出后使用。

```powershell
# 源码仓库，VS x64 + CUDA 环境；重新编译后使用新标签
nvcc -std=c++17 -arch=sm_120 -O3 -Xcompiler=/MD -Iinclude -Iggml/include '.\_ppl\moe_tail.cu' build/src/llama.lib build/ggml/src/ggml.lib build/ggml/src/ggml-base.lib -o .\build\bin\moe_tail.exe
# 工作区；lut 为当前冻结标签，断点续跑从第二行开始
python -B -X utf8 _ppl/moe_tail.py lut prepare
python -B -X utf8 _ppl/moe_tail.py lut 0 1 2 report
python -B -X utf8 _ppl/moe_lut_audit.py quality
```

### 12.17 LUT 服务实测与 CUDA 跟踪

**选型**：保留 §12.15 的双头 ORI、四头 INA K 和展开 4；RAT 双头加入 16 项寄存器查表，作为下一轮实验基线。`cuobjdump -res-usage` 显示 RAT/RAT 与 RAT/INA 均为 64 个寄存器、栈 0 B。与同样消除栈使用的 `u2` 不同，LUT 在[服务测试](../research/results/moe_gpu/gqa-lut/summary.csv)中九次均快于 split 的 RAT。当前开关仍默认关闭，§12.14 的预览包不含此变更。

**32K 单槽**：每档 3 篇 × 3 轮，32640 个输入 token，固定输出 32，未复用前缀。27 次请求均通过 CUDA0 和实配审计，864 个输出 ID 与各自 warp4 及 split 完全一致。[复核脚本](../_ppl/moe_lut_audit.py)按篇和轮次匹配，`python -B -X utf8 _ppl/moe_lut_audit.py service` 生成[配对结果](../research/results/moe_gpu/gqa-lut/matched.csv)。pp/tg 为 tokens/s 中位数，变化率为配对比值中位数，括号为解码胜次。比较使用不同时间段的冻结数据。

| 配方 | KV 实配 B | pp | tg | 对 warp4 | 对 split | 对 f16 |
|:--|--:|--:|--:|--:|--:|--:|
| ORI-Pro | 380647424 | 2033.53 | 41.13 | +40.16%（9/9） | +0.94%（6/9） | −13.66%（0/9） |
| RAT-Pro S10 | 263206784 | 2064.25 | 36.79 | +8.34%（9/9） | +7.91%（9/9） | −22.27%（0/9） |
| VEM-Pro | 198188032 | 2051.13 | 37.23 | +24.29%（9/9） | +0.04%（5/9） | −21.21%（0/9） |

LUT 只改变 4 位码本读取，ORI 和 VEM 相对 split 的小幅变化不归因于查表。保留 warp4 RAT 第 3 轮 `corpus06` 的 18.24 tg 和 LUT VEM 第 1 轮同篇的 720.74 pp 异常点。三档均未达到 f16 的 47.55 tg。

**内核命中**：另用 [Nsight 驱动](../_ppl/moe_tail_trace.py) 跟踪 `corpus06`，同一模型和 DLL，[清单](../research/results/moe_gpu/tail-lut-trace3/plan.json)。`python -B -X utf8 _ppl/moe_tail_trace.py rat-1 rat-0 f16-0 ori-1 vem-1` 读取已缓存的诊断结果；重新采样应另设目录。首次按文件哈希比较失败，第二次保留了[原始跟踪评分](../research/results/moe_gpu/tail-lut-trace2/rat-1.csv)，查明重定向到文件时 LF 替代了管道的 CRLF，文件少 385 B。正式跟踪的五份输出按行比较均与 §12.16 完全相同。

取最后 256 个位置，在相邻 CUDA 评分内核之间统计模型 kernel 时间区间的并集，排除评分内核本身。每个开启项逐位置验证 28 次 `hrs_gqa_decode`，三档共 21504 次；RAT 关闭和 f16 各为 0 次。HRS 注意力组取共享解包或原 Vec、combine 和 `fwht_cuda` 的时间并集。由于依赖启动的节点重叠，RAT 开启时简单相加中位数为 61.83 ms，实际 kernel 活跃区间并集仅 26.01 ms。下列中位数仅定位热点，不代替服务计时，也不是各组的独占时间。

| 单篇诊断 | 活跃并集 ms/token | HRS 注意力组 ms/token | 组占比 | AP 写入 ms/token |
|:--|--:|--:|--:|--:|
| [ORI 开](../research/results/moe_gpu/tail-lut-trace3/ori-1.json) | 22.99 | 15.12 | 65.77% | 0.333 |
| [RAT 关](../research/results/moe_gpu/tail-lut-trace3/rat-0.json) | 27.20 | 19.44 | 71.45% | 0.227 |
| [RAT 开](../research/results/moe_gpu/tail-lut-trace3/rat-1.json) | 26.01 | 18.23 | 70.10% | 0.227 |
| [VEM 开](../research/results/moe_gpu/tail-lut-trace3/vem-1.json) | 25.68 | 17.80 | 69.31% | 0.326 |
| [f16](../research/results/moe_gpu/tail-lut-trace3/f16-0.json) | 18.35 | — | — | — |

f16 走 `flash_attn_ext_f16`，不属于 HRS 统计组。下一步应优先减少长上下文注意力读取与计算时间，而不是缩减编码搜索来节省每 token 不超过约 0.33 ms 的 AP 写入。

---

## 13. 附录

### 附录 A：源码锚点索引（上游 `a105b19`）

| 主题 | 位置 | 内容 |
|:--|:--|:--|
| KV 类型白名单 | `common/arg.cpp:281-292` | 10 种类型；`:294-309` 解析；`:311-317` 列表输出 |
| CLI 参数 | `common/arg.cpp:2433` / `:2446` / `:4173` / `:4186` | `-ctk` / `-ctv` / `--spec-draft-type-k` / `--spec-draft-type-v` |
| 其他 KV 参数 | `common/arg.cpp:1641` / `:1674` / `:1716` / `:1746` | `--kv-unified-per-slot` / `--keep` / `-kvu` / `-fa` |
| KV 张量创建 | `src/llama-kv-cache.cpp:233-234` | `ggml_new_tensor_3d(ctx, type_k/type_v, ...)` |
| Hadamard 矩阵生成 | `src/llama-kv-cache.cpp:21-23` | `ggml_gen_hadamard` |
| 旋转启用判定 | `src/llama-kv-cache.cpp:311-345` | `attn_rot_k` / `attn_rot_v` |
| per-layer scale getter | `src/llama-kv-cache.cpp:1477-1494` | `get_k_scale` / `get_v_scale` |
| KV 写入 | `src/llama-kv-cache.cpp:1497-1530` / `:1532-1586` | `cpy_k` / `cpy_v` → `ggml_set_rows` |
| K shift / RoPE 路径 | `src/llama-kv-cache.cpp:2270-2313` | 量化 K 的 cast-RoPE-回写路径 |
| state 写入 / 读取 | `src/llama-kv-cache.cpp:2553-2590` / `:2829-2881` | 含旋转元数据校验 |
| FA 注意力构建 | `src/llama-graph.cpp:3197-3360` | `build_attn_mha` |
| FA 路径 scale | `src/llama-graph.cpp:3233-3234` / `:3283-3284` | `q *= k_scale` / `out *= v_scale` |
| 非 FA 路径 scale | `src/llama-graph.cpp:3303-3312` / `:3349` | `mul_mat_ext` + unit_scale 兜底 |
| MLA 同型约束 | `src/llama-context.cpp:4538-4541` | `params.type_k != params.type_v` 报错 |
| FP8 架构黑名单 | `src/llama-context.cpp:4543-4580` | 10+ 架构禁用 FP8 cache |
| 量化 V 需 FA | `src/llama-context.cpp:4582-4591` | 自动开启或报错 |
| block size 整除约束 | `src/llama-context.cpp:4593-4613` | K / V 各自检查 |
| `ggml_needs_scale` | `ggml/src/ggml.c:1379-1389` | 仅 NVFP4 / F8_E4M3 为 true |
| 块结构定义 | `ggml/src/ggml-common.h:198-256` | `block_q4_0` / `q4_1` / `q5_0` / `q5_1` / `q8_0` |
| CPU FA 量化断言 | `ggml/src/ggml-cpu/ops.cpp:9049-9055` | `vec_dot` / `to_float` 断言 |
| CUDA FA 分派 | `ggml/src/ggml-cuda/fattn.cu:505-596` | 8×8 组合的 `FATTN_VEC_CASE` |
| CUDA F16 降级 | `ggml/src/ggml-cuda/fattn.cu:598-616` | "converting K and V to f16 instead (slow)" |
| CUDA 支持类型 | `ggml/src/ggml-cuda/fattn.cu:627-642` | `ggml_cuda_fattn_kv_type_supported` |
| CUDA FA 默认组合 | `ggml/CMakeLists.txt:206-209` | `GGML_CUDA_FA_QUANTS` 默认 5 组 |
| FA 组合展开 | `ggml/cmake/common.cmake:60-134` | `ggml_cuda_fattn_instances`；`FA_TYPES` 在 `:61` |
| Metal FA 类型判定 | `ggml/src/ggml-metal/ggml-metal-ops.cpp:3364-3367` | tensor 路径要求 F16/BF16 |
| Vulkan FA 白名单 | `ggml/src/ggml-vulkan/ggml-vulkan.cpp:17794-17815` | `fa_kv_ok` + BF16 一致性 |
| Vulkan 反量化路径 | `ggml/src/ggml-vulkan/ggml-vulkan.cpp:9512-9513`、`:9560-9577` | `k_quant`/`v_quant`、`use_dequant_kv` |
| llama-bench 参数 | `tools/llama-bench/llama-bench.cpp:434/443/444/461-468` | `-r`/`-fitt`/`-fitc`/`-p`/`-n`/`-d`/`-ub`/`-ctk`/`-ctv` |
| perplexity KLD | `tools/perplexity/perplexity.cpp:1675`、`:2066` | `--kl-divergence` / `--kl-divergence-base` |
| llama-eval 数据集 | `examples/llama-eval/llama-eval.py:2393-2394` | dataset choices |

### 附录 B：链接总表

**上游 PR（已合并）**
- #7372 https://github.com/ggml-org/llama.cpp/pull/7372
- #14120 https://github.com/ggml-org/llama.cpp/pull/14120
- #28392 https://github.com/ggml-org/llama.cpp/pull/28392
- #28498 https://github.com/ggml-org/llama.cpp/pull/28498
- #25202 https://github.com/ggml-org/llama.cpp/pull/25202
- #30541 https://github.com/ggml-org/llama.cpp/pull/30541
- #33382 https://github.com/ggml-org/llama.cpp/pull/33382
- #31073 https://github.com/ggml-org/llama.cpp/pull/31073
- #32309 https://github.com/ggml-org/llama.cpp/pull/32309
- #31802 https://github.com/ggml-org/llama.cpp/pull/31802
- #33534 https://github.com/ggml-org/llama.cpp/pull/33534
- #21551 https://github.com/ggml-org/llama.cpp/pull/21551
- #25874 https://github.com/ggml-org/llama.cpp/pull/25874
- #31125 https://github.com/ggml-org/llama.cpp/pull/31125
- #19724 https://github.com/ggml-org/llama.cpp/pull/19724
- #25530 https://github.com/ggml-org/llama.cpp/pull/25530

**上游 PR/Issue（未合并或已关闭）**
- #2969 https://github.com/ggml-org/llama.cpp/pull/2969
- #21385 https://github.com/ggml-org/llama.cpp/issues/21385
- #33243 https://github.com/ggml-org/llama.cpp/pull/33243
- #33261 https://github.com/ggml-org/llama.cpp/issues/33261
- #25352 https://github.com/ggml-org/llama.cpp/pull/25352
- #24050 https://github.com/ggml-org/llama.cpp/pull/24050
- #24049 https://github.com/ggml-org/llama.cpp/pull/24049
- #21131 https://github.com/ggml-org/llama.cpp/pull/21131
- #21192 https://github.com/ggml-org/llama.cpp/pull/21192
- #21241 https://github.com/ggml-org/llama.cpp/pull/21241
- #21307 https://github.com/ggml-org/llama.cpp/pull/21307
- #22441 https://github.com/ggml-org/llama.cpp/pull/22441
- #23501 https://github.com/ggml-org/llama.cpp/pull/23501
- #23912 https://github.com/ggml-org/llama.cpp/pull/23912
- #27583 https://github.com/ggml-org/llama.cpp/pull/27583
- #32240 https://github.com/ggml-org/llama.cpp/pull/32240
- #33636 https://github.com/ggml-org/llama.cpp/pull/33636
- #33664 https://github.com/ggml-org/llama.cpp/pull/33664
- #33682 https://github.com/ggml-org/llama.cpp/pull/33682
- #29368 https://github.com/ggml-org/llama.cpp/pull/29368
- #20977 https://github.com/ggml-org/llama.cpp/issues/20977
- #5492 https://github.com/ggml-org/llama.cpp/pull/5492
- #7916 https://github.com/ggml-org/llama.cpp/pull/7916
- #25391 https://github.com/ggml-org/llama.cpp/pull/25391

**上游 Issue（性能悬崖与 bug）**
- #28454 https://github.com/ggml-org/llama.cpp/pull/28454
- #27796 https://github.com/ggml-org/llama.cpp/pull/27796
- #28455 https://github.com/ggml-org/llama.cpp/pull/28455
- #29371 https://github.com/ggml-org/llama.cpp/pull/29371
- #26409 https://github.com/ggml-org/llama.cpp/pull/26409
- #21915 https://github.com/ggml-org/llama.cpp/pull/21915
- #23567 https://github.com/ggml-org/llama.cpp/pull/23567

**fork**
- ik_llama.cpp https://github.com/ikawrakow/ik_llama.cpp
  - PR 1033 https://github.com/ikawrakow/ik_llama.cpp/pull/1033
  - PR 1034 https://github.com/ikawrakow/ik_llama.cpp/pull/1034
  - PR 1527 https://github.com/ikawrakow/ik_llama.cpp/pull/1527
  - PR 1547 https://github.com/ikawrakow/ik_llama.cpp/pull/1547
  - PR 1556 https://github.com/ikawrakow/ik_llama.cpp/pull/1556
  - PR 208 https://github.com/ikawrakow/ik_llama.cpp/pull/208
  - PR 206 https://github.com/ikawrakow/ik_llama.cpp/pull/206
  - PR 265 https://github.com/ikawrakow/ik_llama.cpp/pull/265
  - PR 1641 https://github.com/ikawrakow/ik_llama.cpp/pull/1641
  - PR 2079 https://github.com/ikawrakow/ik_llama.cpp/pull/2079
  - PR 2887 https://github.com/ikawrakow/ik_llama.cpp/pull/2887
  - PR 1526 https://github.com/ikawrakow/ik_llama.cpp/pull/1526
  - PR 1852 https://github.com/ikawrakow/ik_llama.cpp/pull/1852
- llama-tq（TurboQuant）https://github.com/LL4nc33/llama-tq
  - 文档 `docs/turboquant.md`、基准 `docs/benchmarks/README.md`
- RotorQuant https://github.com/scrya-com/rotorquant
  - llama.cpp 分支 https://github.com/johndpope/llama-cpp-turboquant/tree/feature/planarquant-kv-cache
  - 论文 https://www.scrya.com/rotorquant.pdf
- TurboQuant-Vulkan https://github.com/tsuyu122/TurboQuant-Vulkan
- atomicmilkshake/llama-cpp-turboquant https://github.com/atomicmilkshake/llama-cpp-turboquant
- unixsysdev/llama-turboquant https://github.com/unixsysdev/llama-turboquant
- BoFan-tunning/llama.cpp-MTP-TurboQuant https://github.com/BoFan-tunning/llama.cpp-MTP-TurboQuant
- iamwavecut/llama-cpp-triattention https://github.com/iamwavecut/llama-cpp-triattention
- Aristo94/GSQHalo.cpp https://github.com/Aristo94/GSQHalo.cpp
- destroyor/llama-vulkan-dflash https://github.com/destroyor/llama-vulkan-dflash
- KaiFelixBennett/gemma4-turboquant-rdna4 https://github.com/KaiFelixBennett/gemma4-turboquant-rdna4
- AndreTelles1988/llama.cpp-daqe https://github.com/AndreTelles1988/llama.cpp-daqe
- basinkv https://github.com/zellige-ai/basinkv
- MemVanta https://github.com/sauravsingla/MemVanta

**跨栈**
- ml-explore/mlx-lm https://github.com/ml-explore/mlx-lm
  - issue 2057 https://github.com/ml-explore/mlx-lm/issues/2057
  - PR 2058 https://github.com/ml-explore/mlx-lm/pull/2058
  - PR 2008 https://github.com/ml-explore/mlx-lm/pull/2008
  - issue 1920 https://github.com/ml-explore/mlx-lm/issues/1920
  - PR 2135 https://github.com/ml-explore/mlx-lm/pull/2135
- 0xSero/turboquant https://github.com/0xSero/turboquant
- TheTom/turboquant_plus https://github.com/TheTom/turboquant_plus

**论文与官方仓库**
- KIVI https://arxiv.org/abs/2402.02750 ｜ https://github.com/jy-yuan/KIVI
- KVQuant https://arxiv.org/abs/2401.18079 ｜ https://github.com/SqueezeAILab/KVQuant
- QAQ https://arxiv.org/abs/2403.04643 ｜ https://github.com/ClubieDong/QAQ-KVCacheQuantization
- SKVQ https://arxiv.org/abs/2405.06219 ｜ https://github.com/cat538/SKVQ
- ZipCache https://arxiv.org/abs/2405.14256 ｜ https://github.com/ThisisBillhe/ZipCache
- RotateKV https://arxiv.org/abs/2501.16383 ｜ https://github.com/ZunhaiSu/RotateKV
- TurboQuant https://arxiv.org/abs/2504.19874
- MiKV https://arxiv.org/abs/2402.18096 （无官方仓库）
- KVSharer https://arxiv.org/abs/2410.18517 ｜ https://github.com/yangyifei729/KVSharer
- ShadowKV https://arxiv.org/abs/2410.21465 ｜ https://github.com/ByteDance-Seed/ShadowKV
- FlexKV https://arxiv.org/abs/2512.16148 ｜ https://github.com/taco-project/FlexKV
- QuaRot https://arxiv.org/abs/2404.00456 ｜ SpinQuant https://arxiv.org/abs/2405.16406
- H2O https://arxiv.org/abs/2309.17453 ｜ StreamingLLM https://arxiv.org/abs/2309.17453
- SnapKV https://arxiv.org/abs/2404.14469 ｜ PyramidKV https://arxiv.org/abs/2406.02069

**评测基准**
- RULER https://arxiv.org/abs/2404.06654 ｜ https://github.com/NVIDIA/RULER
- LongBench https://arxiv.org/abs/2308.14508 ｜ https://github.com/THUDM/LongBench
- LongBench v2 https://arxiv.org/abs/2412.15204
- InfiniteBench https://arxiv.org/abs/2402.13718 ｜ https://github.com/OpenBMB/InfiniteBench
- BABILong https://arxiv.org/abs/2406.10149
- MT-Bench https://arxiv.org/abs/2306.05685
- EvalPlus https://arxiv.org/abs/2305.01210 ｜ https://github.com/evalplus/evalplus
- GSM8K https://arxiv.org/abs/2110.14168
- MATH https://arxiv.org/abs/2103.03874
- BBH https://arxiv.org/abs/2210.09261

### 附录 C：术语表

| 术语 | 英文 / 缩写 | 说明 |
|:--|:--|:--|
| KV cache | Key-Value Cache | 注意力键值缓存 |
| bpw | bits per value | 每元素比特数（含量化参数） |
| FA | Flash Attention | 分块注意力，避免物化 N×N 分数矩阵 |
| GQA / MQA | Grouped / Multi-Query Attention | 多 KV head 共享 / 单 KV head |
| MLA | Multi-head Latent Attention | DeepSeek 系架构，latent 空间注意力 |
| SWA | Sliding Window Attention | 滑动窗口注意力 |
| attention sink | — | 序列开头 token 的巨幅激活，吸收注意力分布 |
| outlier | — | 分布中的极端值元素 |
| RHT | Randomized Hadamard Transform | 随机符号 + FWHT，用于分布整形 |
| FWHT / WHT | Fast / Walsh-Hadamard Transform | 正交蝶形变换，O(n log n) |
| Lloyd-Max | — | 高斯假设下的最优标量量化器 |
| trellis / Viterbi | — | 块内联合优化的向量量化，用 Viterbi 求最优码字 |
| NUQ | Non-Uniform Quantization | 逐层敏感度加权的非均匀 datatype |
| dense-and-sparse | — | 稠密量化 + 稀疏 outlier 旁路 |
| KLD | KL Divergence | 相对基线的输出分布差异 |
| NRMSE | Normalized RMSE | 归一化重建误差 |
| TTFT | Time To First Token | 首 token 延迟 |
| TBT / TPOT | Time Between / Per Output Token | token 间隔均值 |
| ITL | Inter-Token Latency | token 间隔分布（报 p50/p90/p99） |
| roofline | — | 带宽/算力瓶颈判定 |
| set_rows | — | ggml 算子，按行索引写入张量（KV 写入路径） |
| vec_dot | — | ggml 向量点积 trait，量化 FA 的核心 |
| deferred quantization | — | 延迟量化，prefill 后批量转码 |

### 附录 D：复现命令速查

```bash
# ── 0. 锁定版本（全文引用统一用这个 SHA）
git -C llama.cpp rev-parse HEAD

# ── 1. 基线：PPL
llama-perplexity -m model.gguf -f wikitext-2.txt -c 2048 -b 2048 --ppl-stride 512

# ── 2. 基线：KLD（先生成 f16 基线）
llama-perplexity -m model.gguf -f wikitext-2.txt -c 512 -b 512 --chunks 40 \
    -fa on --kl-divergence-base base.kld

# ── 3. 量化 + KLD 对比（量化配置只改 -ctk/-ctv）
llama-perplexity -m model.gguf -f wikitext-2.txt -c 512 -b 512 --chunks 40 \
    -fa on -ctk q8_0 -ctv q8_0 \
    --kl-divergence-base base.kld --kl-divergence

# ── 4. 性能：扫上下文深度（KV 量化评测的核心）
llama-bench -m model.gguf -fa 1 -p 2048 -n 128 -d 0,4096,16384,32768 \
    -ctk q8_0 -ctv q8_0 -ub 512 -r 3

# ── 5. 编译：加入自定义 K/V 组合的 CUDA FA kernel
cmake -B build -DGGML_CUDA=ON \
    -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3;svq4-svq4"
cmake --build build --config Release -j

# ── 6. 任务级评测
python examples/llama-eval/llama-eval.py \
    --model model.gguf --dataset gsm8k --n_cases 200 --seed 42 --grader-type regex
python examples/llama-eval/llama-eval.py \
    --model model.gguf --dataset humaneval --grader-type exec

# ── 7. 显存实测
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

# ── 8. Kernel 级验证：确认没有走 F16 降级路径
nsys profile -o kvq --force-overwrite true ./build/bin/llama-bench ...
ncu --set full --kernel-name-base function -k regex:fattn ./build/bin/llama-bench ...
#   重点看：dram__bytes_read 是否随位宽下降；有无 dequant/convert 相关 kernel

# ── 9. Herrscher 档位与 AP-*-Pro（本 fork 实装，2026-12-19）
llama-perplexity -m model.gguf -f corpus.txt -c 512 -b 512 --chunks 16 -t 16 \
    -ctk hrs_ori -ctv hrs_ori        # 8 档任选：bll/kia/ori/ver/rat/ina/vem/fin
llama-perplexity -m model.gguf -f corpus.txt -c 512 -b 512 --chunks 16 -t 16 \
    -ap ap_ori_pro                    # 层梯度三档：ap_ori_pro / ap_rat_pro / ap_vem_pro
#   GPU 加 -ngl 99 -fa on；KLD 协议同 ── 2/3（先 f16 生成基线，再 --kl-divergence）
```

### 附录 E：给下一位研发者的十条忠告

1. **先测 roofline，再决定是否做。** 量化只省显存不提速的场景，不要投研发资源。
2. **先读上游源码，再动手。** 上游已有 Hadamard 旋转、per-layer scale 通道、融合反量化（#31802）。重复实现等于浪费。
3. **粒度选择的收益 > 码本微调。** per-channel vs per-token 差 3×，换码本通常只有 10–30%。
4. **2-bit 的难点全在异常值，不在编码器。** 先把 outlier + sink + window 做对，再考虑 trellis。
5. **不要相信 PPL。** 2-bit 码本 K 的 PPL 看着还行，检索任务是 0/36。
6. **不要相信 KLD 单指标。** KLD 0.40 看着"只是有点差"，实际是检索完全失效。必须配长上下文任务。
7. **kernel 必须直读压缩字节。** 反量化到 F16 会让所有收益归零，甚至更慢。
8. **每次 kernel 改动先跑 NRMSE，再跑 PPL。** ik_llama.cpp 的 PPL 937 事故用 NRMSE 几分钟就能拦住。
9. **目标模型必须至少三个，覆盖不同敏感度画像。** gpt-oss 对 K 敏感、Gemma-4 对 V 敏感——单一模型的结论不可外推。
10. **发布时必须写清失效边界。** 这是对使用者的尊重，也是防止他人重复踩坑的唯一方式。

---

**手册版本 1.9。** 上游调研基准 `ggml-org/llama.cpp@a105b192467c08611c1a00aec4f322bb947275ee`（2026-12-05）。SeaVowLLama 实装以各节注明的 fork 提交、工作树源码及构建清单为准。
