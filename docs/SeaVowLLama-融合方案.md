# SeaVowLLama 融合方案 —— SVQ 自适应 KV Cache 量化

> 工作树：`.`（分支 `feature/fusion-kv-memory`）
> 上游基线：llama.cpp master `b1-0570c97`
> 目标平台：CUDA（NVIDIA RTX 5060 Laptop, sm_120）+ CPU 回退

---

## 0. 目标与设计取舍

| 优先级 | 目标 | 落地手段 |
|---|---|---|
| **P0** | 降低 KV Cache 显存/内存占用 | 新增 SVQ 2/3/4-bit KV codec（2.5 / 3.5 / 4.5 bpw），填补上游最低只能到 q4_0（4.5 bpw）的空缺 |
| **P1** | 提升速度 | SVQ 向量 kernel 在解码期少读 3.5~6.4 倍的 KV 数据；预填充提供 MMA(f16-copy) 与 VEC(memory-opt) 双策略 |
| **P2** | 保持质量 | 旋转后高斯分布建模 + Lloyd-Max 质心码本 + 块级 L2 范数补偿；逐元素 SQNR 已验证 |
| P3 | 提升质量 | （后续阶段）VBR 阶梯、KV 精度尾部、旋转策略可调 |

**核心原则**：模型权重格式不做任何改动（用户明确要求权重量化对其无意义），所有收益来自 **KV Cache 表示**。

---

## 1. SVQ Codec 设计

### 1.1 为什么是 2.5 / 3.5 / 4.5 bpw

上游 llama.cpp 的 KV Cache 量化最低只有 `q4_0`（4.5 bpw = 4 bit 数值 + fp16 块尺度）。
在长上下文场景，KV Cache 常常是显存的主要占用者（例如 36 层 / 1024 维 K / 1024 维 V 的模型，
32K 上下文时 f16 KV ≈ 1.23 GiB，q4_0 ≈ 360 MiB）。继续向下压缩需要 **非均匀码本**，
因为 2 bit 无法用均匀网格表达高斯分布。

SVQ 使用 **符号位独立存储 + Lloyd-Max 幅度码本**：

```
svq2_0 : 2 bit/元素 (1 bit 符号 + 1 bit 幅度) + fp16 块尺度  → 2.5 bpw
svq3_0 : 3 bit/元素 (1 bit 符号 + 2 bit 幅度) + fp16 块尺度  → 3.5 bpw
svq4_0 : 4 bit/元素 (1 bit 符号 + 3 bit 幅度) + fp16 块尺度  → 4.5 bpw
```

### 1.2 块结构

块大小 `QK_SVQ = 32`（能整除 64 / 96 / 128 / 256 常见 head_dim）。

```c
// ggml/src/ggml-common.h
typedef struct {
    ggml_half d;      // 块尺度（fp16）
    uint8_t qs[8];    // svq2: 每字节 4 个 [sign|mag1]；svq3: 每字节 4 个 2bit mag
} block_svq2_0;      // 10 B / 32 元素

typedef struct {
    ggml_half d;
    uint8_t qs[8];    // 每字节 4 个 2bit mag
    uint8_t qh[4];    // 每字节 8 个符号位
} block_svq3_0;      // 14 B / 32 元素

typedef struct {
    ggml_half d;
    uint8_t qs[16];   // 每字节 2 个 [sign|mag3]
} block_svq4_0;      // 18 B / 32 元素（与上游 block_q4_0 同尺寸）
```

### 1.3 量化算法（`svq_quantize_block_*`）

KV Cache 在 **Hadamard 旋转之后** 才写入（`src/llama-graph.cpp:3524-3531` → `llama_mul_mat_hadamard`），
因此进入量化器的数据近似高斯分布。

```
1. norm = ||x||₂                      (32 元素块)
2. u_j  = x_j / norm                   (单位球面分布)
3. m_j  = argmin_k |u_j| - mag_k|      (最近 Lloyd-Max 质心)
4. r_j  = sign(u_j) * mag_{m_j}
5. recon = ||r||₂
6. d    = fp16(norm / recon)           ← 范数收缩补偿
```

第 6 步是关键：Lloyd-Max 量化会系统性缩小范数，用 `d` 反向放大后，
**重建块的 L2 范数与原始块一致**（实测 norm ratio = 0.99989 @ svq2）。

### 1.4 码本（Lloyd-Max 质心）

对「32 个 iid 标准正态样本做 L2 归一化后的元素分布」跑 Lloyd 迭代，再做符号对称化：

| 深度 | 幅度码本（单位 L2 块） |
|---|---|
| 2 bit | `0.079790360, 0.263338615` |
| 3 bit | `0.042869422, 0.131805839, 0.232516915, 0.366364340` |
| 4 bit | `0.022315114, 0.067419803, 0.113936448, 0.162958037, 0.216252643, 0.276607272, 0.349909431, 0.453391348` |

与 turboquant 的 `CENTROIDS_2BIT/3BIT` 交叉验证一致。
码本在运行时以 **无分支二进制选择** 实现（`svq_mag_*_at`）——CUDA device code 里 `switch`
会编译成跳转表，在 warp 内索引发散时代价极高。

### 1.5 质量验证（standalone codec 测试）

`.\build\bin\svq_test.c`（链接 `ggml-base.lib`）：

| 类型 | SQNR | 范数保持 |
|---|---|---|
| svq2 | 9.60 dB | 0.99989 |
| svq3 | 15.00 dB | — |
| svq4 | 20.99 dB | — |
| q4_0（对照） | 21.36 dB | — |

svq4 与上游 q4_0 质量几乎相同（20.99 vs 21.36 dB），但 svq4 是 **Lloyd-Max 非均匀码本**，
在相同 bpw 下对小幅值元素更友好。

---

## 2. 代码地图

```
ggml/include/ggml.h                          + GGML_TYPE_SVQ2_0/SVQ3_0/SVQ4_0 (=44/45/46)
ggml/src/ggml-common.h                       + QK_SVQ=32 + block_svq{2,3,4}_0
ggml/src/ggml-quants.h                       + from_float / vec_dot 声明
ggml/src/ggml.c                              + type_traits 条目 + ggml_is_type_svq()
ggml/src/ggml-svq-quant.h        ★新增       共享 codec 内核（码本 / 打包 / 反量化 / 量化宏）
ggml/src/ggml-svq-quant.c        ★新增       GGML_API 参考实现
ggml/src/CMakeLists.txt                      + ggml-svq-quant.c → ggml-base
ggml/src/ggml-cpu/ggml-cpu.c                 + CPU traits（from_float / vec_dot / vec_dot_type）
ggml/src/ggml-cpu/quants.c                   + quantize_row_svqN_0 + ggml_vec_dot_svqN_0_f32
common/arg.cpp                               + kv_cache_types 注册 svq4_0/svq3_0/svq2_0
src/llama-kv-cache.cpp                       + SVQ head_size 校验（明确报错而非崩溃）

ggml/src/ggml-cuda/fattn-common.cuh          + vec_dot_fattn_vec_KQ_svqN_0 / dequantize_V_svqN_0
ggml/src/ggml-cuda/fattn-vec.cuh             + SVQ 的 Q 装载分支（fp32 Q 路径）+ extern 声明
ggml/src/ggml-cuda/fattn.cu                  + 9 组 VEC case + kernel 选择策略（VEC / MMA）
ggml/src/ggml-cuda/convert.cu                + SVQ 反量化（行 / 非连续）+ to_fp32/fp16/bf16 注册
ggml/src/ggml-cuda/cpy-utils.cuh             + device 端 SVQ 量化器
ggml/src/ggml-cuda/set-rows.cu               + SVQ set_rows
ggml/src/ggml-cuda/ggml-cuda.cu              + SET_ROWS supports_op 放行 SVQ
ggml/cmake/common.cmake                     + FA_TYPES += svq2_0/svq3_0/svq4_0
ggml/CMakeLists.txt                          + GGML_CUDA_FA_QUANTS 默认加 9 组 SVQ 组合
ggml/src/ggml-cuda/template-instances/
    generate_cu_files.py                      + TYPES_KV_PAIRS_SVQ → 重新生成 9 个实例文件
```

---

## 3. 类型系统接入

| 类型 | 枚举值 | CLI 名 | bpw | 字节/块 |
|---|---|---|---|---|
| `GGML_TYPE_SVQ2_0` | 44 | `svq2` | 2.5 | 10 |
| `GGML_TYPE_SVQ3_0` | 45 | `svq3` | 3.5 | 14 |
| `GGML_TYPE_SVQ4_0` | 46 | `svq4` | 4.5 | 18 |

`ggml_type_traits` 设置：`type_size = 块字节数`、`blck_size = 32`、
`is_quantized = true`、`to_float = dequantize_row_svqN_0`、
`from_float = quantize_row_svqN_0_ref`、`vec_dot_type = GGML_TYPE_F32`（Lloyd-Max 幅度非均匀，
无法用整数 dp4a）。

> ⚠️ **架构坑**：`ggml-base` 在 `BUILD_SHARED_LIBS=ON` 下是 **共享库**，
> `ggml-base.lib` 只是 import lib，**只有 `GGML_API` 标记的符号可见**。
> 因此 CPU 专用的 `quantize_row_svqN_0` / `ggml_vec_dot_svqN_0_f32` 必须放在
> **CPU backend 内**，不能放 ggml-base；共享部分放进 `ggml-svq-quant.h`。

---

## 4. CUDA 实现

### 4.1 kernel 路径

| 阶段 | kernel | 显存 |
|---|---|---|
| 解码（Q->ne[1]==1） | **VEC**（`flash_attn_ext_vec`） | 就地读取 SVQ，**零额外显存** |
| 预填充（Q->ne[1]>2） | **VEC** 或 **MMA_F16**（见 4.3） | VEC：零额外；MMA：整份 KV 的 f16 副本 |

VEC kernel 原本为 q4_0/q5_0/q8_0 写的是 **整数 q8_1 Q 路径**（`ggml_cuda_dp4a`）。
Lloyd-Max 幅度不是均匀网格，无法用整数点积，因此 SVQ 走 **fp32 Q 路径**（与 F8_E4M3 同款）：

```cpp
// ggml/src/ggml-cuda/fattn-vec.cuh
constexpr bool Q_q8_1 = type_K != F16 && type_K != BF16 && type_K != F8_E4M3
    && type_K != SVQ2_0 && type_K != SVQ3_0 && type_K != SVQ4_0;
```

### 4.2 关键 CUDA 坑（踩坑记录）

1. **device code 里不能引用 namespace scope `static const` 数组**
   → 报 `identifier svq_mag_2bit is undefined in device code`。
   解决：改成 inline 访问器（`svq_mag_2bit_at` 等），避免 divergent `__constant__` 查表串行化。

2. **SVQ3 符号位偏移**
   符号位在 `qh[j/8]` 的第 `j%8` 位。最初写成 `qs >> l`（漏掉 `j%8`），
   导致 svq3 输出乱码。正确写法：`qs >> ((j % 8) + l)`。
   对齐保证：`V_rows_per_thread = 4`（非 F16/BF16 时），所以 `i0 ≡ 0 (mod 4)`，
   `j%8 ∈ {0,4}`，4 连读不会跨字节 ✓。

3. **`convert.cu` 非连续反量化的 stride 单位**
   `ggml_get_to_fp16_nc_cuda` 的调用方传入 `s01 = nb11 / ggml_type_size(type)`，
   对量化类型 `ggml_type_size` 返回的是 **块字节数**，因此 `s01` 已经是 **块单位**，
   不能再除以 `QK_SVQ`。（上游 `dequantize_block_cuda` 同理。）

4. **`GGML_CUDA_FA_QUANTS` 是 CACHE 变量**
   改 CMakeLists 里的默认值不会生效，必须显式
   `cmake -DGGML_CUDA_FA_QUANTS="..."` 重新配置。

### 4.3 预填充策略（MMA_F16 vs VEC）

上游量化 KV 在 `Q->ne[1] > 2` 时走 **MMA_F16**：先把 **整份 KV Cache 转成 f16 副本**
（`ggml_cuda_flash_attn_ext_get_f16_extra_data`，`fattn-common.cuh:86-118`），
再用 Tensor Core。这对 q4_0 尚可，但对 SVQ 是致命的：

```
f16 副本 = 2 B/元素，而 SVQ 只有 0.31~0.56 B/元素
→ f16 副本是 SVQ Cache 的 3.5~6.4 倍
→ 启用 MMA 会把 SVQ 的显存优势完全抵消（甚至比 f16 还大）
```

因此 SVQ **默认强制 VEC**（零额外显存），并提供 `LLAMA_SVQ_FA_MMA` 开关：

| 值 | 行为 |
|---|---|
| `0` | 永不启用 f16 副本（**最低显存**，默认由 auto 决定） |
| `1` | 总是启用 f16 副本（**最快预填充**，显存优势被抵消） |
| 未设置 / auto | 当 f16 副本 < 空闲显存的 10% 时启用（短上下文走快路径，长上下文走省显存路径） |

决策结果会在日志中打印一次：

```
ggml_cuda_svq_fa_mma_enabled: SVQ KV cache: 363.00 MiB, f16 copy for prefill = 1291.36 MiB,
  free VRAM = 3324.00 MiB -> using the vector kernel (low memory usage)
```

> 决策必须 **在 graph 分配阶段与执行阶段一致**（否则会出现 extra buffer 未分配却被 MMA kernel 写入的越界），
> 因此按 `(device, KV cache buffer 指针)` 缓存结果。

---

## 5. 性能与显存实测

**测试环境**：RTX 5060 Laptop GPU（8150 MiB）/ Ryzen 9 9955HX / CUDA 13.3 / MSVC 19.51
**模型**：`Spark-X2.6-4B-abliterated-FIT-REFERENCE-3G-Q6_K.gguf`（36 层，K/V 头数 4，head_dim 256）
**工具**：`llama-bench -p 4096 -n 128 -r 3`（同一会话内连续测量，规避笔记本动态boost 抖动）

### 5.1 KV Cache 显存（32K 上下文，`llama-cli` memory breakdown 的 `context` 列）

| KV 类型 | KV Cache | 相对 f16 | bpw |
|---|---|---|---|
| f16 | 1261 MiB | 1.00× | 16 |
| q4_0 | 369 MiB | 0.29× | 4.5 |
| **svq4** | **363 MiB** | **0.29×** | 4.5 |
| **svq3** | **284 MiB** | **0.23×** | 3.5 |
| **svq2** | **205 MiB** | **0.16×** | 2.5 |

> svq4 与 q4_0 同为 4.5 bpw，显存基本一致（363 vs 369 MiB，差异来自对齐填充）✓
> svq2 相对 f16 节省 **6.2 倍** KV 显存。

### 5.2 吞吐（同会话测量）

| 配置 | pp4096 (t/s) | tg128 (t/s) |
|---|---|---|
| f16/f16 | 1365 | 23.18 |
| q4_0/q4_0 | 1327 | 24.14 |
| svq4/svq4（MMA，f16 副本） | 1323 | 25.81 |
| **svq4/svq4（VEC，省显存）** | **448** | **25.88** |
| svq3/svq3（MMA） | 1340 | 24.90 |
| **svq3/svq3（VEC）** | **587** | **25.01** |
| svq2/svq2（MMA） | 1363 | 24.70 |
| **svq2/svq2（VEC）** | **646** | **24.90** |

**解读**

* **解码**：SVQ 全部 ≥ f16（25.9 vs 23.2 t/s，+11%），因为读的 KV 数据少 3.5~6.4 倍。
* **预填充**：
  * MMA 模式 ≈ f16（省显存优势被抵消，只适合短上下文）。
  * VEC 模式慢 2~3 倍：VEC kernel 每 2 个 query 列就要把整份 KV 重新反量化一遍，
    预填充的冗余反量化是 O(n²)。这是 **后续阶段的主要优化点**（见 §8）。
* 笔记本 GPU 动态 boost 会让同一配置在不同会话里差 3 倍（实测 f16 tg128 在 23~84 t/s 之间波动），
  **横向对比必须在同一会话内进行**。

---

## 6. 使用方法

```bash
# 最低显存（默认 auto：上下文大时自动走 VEC）
llama-cli -m model.gguf -c 32768 -ctk svq2 -ctv svq2

# 质量优先 / 折中
llama-cli -m model.gguf -c 32768 -ctk svq4 -ctv svq4

# 混合深度：K 用高精度，V 用低精度（注意力对 V 更敏感，常见做法是 V 保持较高精度）
llama-cli -m model.gguf -c 32768 -ctk svq4 -ctv svq2

# 强制永远走省显存的 VEC 路径
set LLAMA_SVQ_FA_MMA=0

# 强制走最快预填充（MMA + f16 副本，显存优势被抵消）
set LLAMA_SVQ_FA_MMA=1
```

CLI 类型名：`svq2` / `svq3` / `svq4`（`-ctk` 与 `-ctv`）。

**支持条件**（不满足会在加载时给出明确错误，而不是运行中崩溃）：
`head_dim ∈ {64, 128, 256}`（CUDA VEC kernel 有这三个实例）、`n_embd_k_gqa % 32 == 0`、
K 与 V 的 head_dim 必须相同。

---

## 7. 构建

```bash
# 环境：VS 2026 (C:\Program Files\Microsoft Visual Studio\18\Community) + CUDA 13.3 + Ninja
cmd /c 'call ".\build\bin\vcenv.cmd" cmake -S . -B build \
  -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3;\
svq2_0-f16;svq3_0-f16;svq4_0-f16;f16-svq2_0;f16-svq3_0;f16-svq4_0;\
svq2_0-svq2_0;svq3_0-svq3_0;svq4_0-svq4_0"'

cmd /c 'call ".\build\bin\vcenv.cmd" cmake --build build --config Release -j 16 --target llama-cli llama-bench'
```

> VS18 没有 vswhere / 注册表条目，**CMake 的 "Visual Studio 18 2026" 生成器不可用**，
> 必须 Ninja + vcvarsall 环境。

---

## 8. 已知限制与后续阶段

### 当前限制

1. **预填充慢 2~3 倍**（VEC 模式）：每个 query block 重复反量化整份 KV。
   计划：把 VEC kernel 的 `cols_per_block` 从 2 提到 4/8（配合 `nthreads_KQ=16` 降低寄存器压力），
   理论上可把冗余反量化摊薄 2~4 倍。
2. **只支持 head_dim 64/128/256**：其他 head_dim（如 80、96、192）无 VEC 实例。
3. **MMA 预填充会抵消显存优势**：根治方案是给 MMA kernel 做分块 f16 转换（工作量大）。
4. **仅实例化 9 组组合**：`svqX-f16`、`f16-svqX`、`svqX-svqX`；
   混合深度（如 `svq2 K + svq4 V`）需要再生成实例。
5. **CPU 路径未做完整验证**（`quantize_row_svqN_0` / `ggml_vec_dot_svqN_0_f32` 已实现并编译通过，
   但未跑端到端 CPU 推理与 CPU 性能数据）。
6. **无量化质量评测**（PPL/KLD）：目前只有 codec 级 SQNR 与生成连贯性验证。

### 后续阶段（优先级从高到低）

| 阶段 | 内容 | 目标 |
|---|---|---|
| A | VEC kernel `cols_per_block` 提升 + `nthreads_KQ` 调优 | 预填充 2~4 倍 |
| B | 旋转策略开关（`LLAMA_ATTN_ROT_K_OVERRIDE` / `LLAMA_ATTN_ROT_V_OVERRIDE`） | 质量/精度可调，参考 turboquant 的 7 模型族实测结论（gemma-4 31B 仅 V 侧旋转 PPL -43%；gemma-4 E2B 仅 V 侧 +6.7% 变差；phi-4 V 侧旋转崩溃） |
| C | PPL / KLD 质量评测矩阵（≥3 模型 × 5 种 KV 类型） | 量化质量可量化 |
| D | 混合深度实例（svq2/3/4 任意组合） | 更灵活的显存/质量权衡 |
| E | VBR 自适应比特率阶梯（按 token 重要性分配 2/3/4 bit） | 同等显存下更高质量 |
| F | KV 精度尾部（KVarN 风格，保留少量高精度 token） | 提升长上下文召回 |
| G | CPU 端到端验证与性能 | 完整覆盖 |

---

## 9. 参考实现来源

| 来源 | 借鉴点 |
|---|---|
| `upstream-llama.cpp` | 上游基线、FA kernel 结构、量化 KV 的 MMA_F16 路径 |
| `llama-cpp-turboquant-feature-turboquant-kv-cache` | Lloyd-Max 码本、**默认关闭 Hadamard 旋转**的做法、旋转 override 开关、7 模型族 PPL/KLD 实测 |
| `beellama.cpp-main` | KVarN / KV 精度尾部（阶段 F） |
| `buun-llama-cpp-master` | VBR / TCQ / MoE 专家缓存（阶段 E） |
| `ik_llama.cpp-main` | IQK（参考） |
