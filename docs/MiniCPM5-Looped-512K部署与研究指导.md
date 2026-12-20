# MiniCPM5-Looped-512K 部署与研究指导

> 适用对象：想在本地（以 Windows/CUDA 为主）部署、验证并研究 **punal100/MiniCPM5-Looped-512K** 项目（34 层 Looped Transformer 版 MiniCPM5-15B-A2.5B）的工程师/研究者。
>
> 信息来源：项目 GitHub 仓库、Hugging Face 仓库、引擎补丁源码（`minicpm5-loop.h` / `minicpm5-wsp.h`）、训练文档（`PHASE11_TRAINING_RECIPE.md`）、实验日志（`EXPERIMENT_LOG.md`）及原始评测 JSON。整理日期：2026-12-19。
>
> **声明**：本文中的性能数字均来自作者公开的实验记录，本文的部署命令是根据源码整理的复现起点，尚未在所有硬件上逐一验证。请以本地实测为准。

---

## 目录

1. [项目概览](#1-项目概览)
2. [关键技术速览](#2-关键技术速览)
3. [文件准备与下载](#3-文件准备与下载)
4. [引擎编译（Windows）](#4-引擎编译windows)
5. [启动配置与环境变量](#5-启动配置与环境变量)
6. [部署验证清单](#6-部署验证清单)
7. [消融实验设计](#7-消融实验设计)
8. [长上下文测试方案](#8-长上下文测试方案)
9. [适配器选型指南](#9-适配器选型指南)
10. [已知问题与坑](#10-已知问题与坑)
11. [研究路线图](#11-研究路线图)
12. [附录：速查表与参考链接](#12-附录速查表与参考链接)

---

## 1. 项目概览

### 1.1 三个仓库的关系

| 仓库 | 内容 | 许可 | 用途 |
|---|---|---|---|
| [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://hf-mirror.com/punalmanalan/MiniCPM5-Looped-15B-A2.5B) | 新版适配器 `.loopbin`、FP16 Overlay `.f16ovl` | **Apache-2.0**（可商用） | 部署首选 |
| [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://hf-mirror.com/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters) | 旧版研究适配器（v1.1 等） | Apache-2.0 与 **CC-BY-NC-4.0** 混合 | 仅研究复现 |
| [punal100/MiniCPM5-Looped-512K](https://github.com/punal100/MiniCPM5-Looped-512K) | 引擎补丁、训练/评测代码、文档 | Apache-2.0（依赖 MIT 组件） | 核心仓库，必克隆 |

**注意**：HF 仓库只提供增强组件（合计约 22 MiB），完整模型权重需要另外从 OpenBMB 官方下载。这是第三方社区项目，不是 OpenBMB 官方发布。

### 1.2 技术栈总览

```text
OpenBMB 官方 Q4_K_M GGUF（不修改磁盘权重，8.49 GiB）
        │
        ├── .loopbin 适配器        5.47 MiB   34 层 Looped 核心
        ├── .f16ovl 精度覆盖       16 MiB     L20..27 共享专家恢复 FP16
        ├── Think Budget 控制器    引擎内置   思考预算 + 防空回答
        ├── 动态提前退出           引擎内置   思考外跳过 Pass-2
        └── KVQ 分层 KV 缓存       可选       NVMe 二级存储（Linux 向）
        │
        ▼
修改版 llama.cpp-omni（锁定提交 + 补丁）
        │
        ▼
34 层有效深度推理模型 → OpenAI 兼容 API（:8080）
```

### 1.3 底座模型架构（官方 config.json 实测）

| 参数 | 数值 |
|---|---:|
| 总参数 / 激活参数 | 15B / 2.5B（MoE） |
| 层数 | 28 |
| Hidden Size | 2048 |
| 注意力头 | 32 Q / 2 KV（GQA 16:1），head_dim 128 |
| 专家 | 160 路由 / 16 激活 + 1 共享，专家中间维 512 |
| 词表 | 130,560 |
| 原生上下文 | **524,288（512K）**，rope_theta 5,000,000 |
| 特殊 token | 思考开=8，思考闭=9，`<|im_end|>`=130073 |

**重要**：512K 上下文是官方底座原生能力，不是本项目的扩展；本项目的贡献是让小内存设备"装得下"KV 缓存（见第 8 节，能装下 ≠ 检索得回）。

---

## 2. 关键技术速览

### 2.1 Looped Transformer（28L → 34L）

把中间 6 个 MoE 层（L12..L17）在思考阶段执行两遍，有效深度 12 + 6×2 + 10 = 34 层：

```text
L0..L11（前置 12 层）
   ↓
L12..L17（核心 6 层）◄── 第二遍 Pass-2
   ↓  Workspace Entry（GroupedRMSNorm + 低秩门控 + CrossPass Mixer + Router Bias Delta）
   ├──────────── 回到 L12
   ↓
LoopCD Hidden（循环出口外推）
   ↓
L18..L27（后置 10 层，回答阶段可叠加 Dual-Coda LoRA）
```

- **零额外 KV 内存**：Pass-2 共享/复用最终遍的 KV 缓存。
- **新增参数约 1.43M（FP32）**，占 15B 的 ~0.0095%，全部放在 sidecar 中，基座 GGUF 一个字节都不改。
- Pass-2 会改变 MoE 路由偏置，两次循环可激活不同专家组合。
- 回答阶段（`'),('` 之外）可通过硬提前退出跳过 Pass-2，速度几乎无损。

### 2.2 Think Budget（可能是性价比最高的功能）

量化后的 MiniCPM5 在短预算下经常"过度思考"直到截断、交不出答案。引擎提供：

- **思考预算**：思考 token 达到阈值前 48 token 开始二次函数抬升 `'),('`（token 9）logit，到阈值直接 +50。
- **防空回答**：`'),('` 刚闭合时压低 `<|im_end|>`（130073）logit 30，避免空回复。

**作者实测（同一适配器/硬件，仅切换该开关）**：

| 配置 | 总分 | 编程 | 数学 | 速度 |
|---|---:|---:|---:|---:|
| 不限制思考 | 36/42 | 5/10 | 11/12 | 9.75 t/s |
| 思考预算 700 | **41/42** | **10/10** | **12/12** | 9.78 t/s |

> 复现实验时务必把 Think Budget 作为独立变量测试，不要把全部提升归因于 Looped。

### 2.3 FP16 Overlay（局部精度恢复）

从官方 BF16 权重提取 L20..L27 八层的 `ffn_down_shexp` 张量转 FP16，加载时在内存中覆盖对应 Q4 张量：

- 大小正好 8 × (2048×512×2B) = **16 MiB**。
- 作者数据（小样本）：循环率 12.5%→0%，未完成率 75%→62.5%。
- **坑**：README 写的环境变量 `LLAMA_MINICPM5_F16_OVERLAY` 是**错的**，源码实际读取 `LLAMA_WSP_F16_OVERLAY`（详见第 10 节）。

### 2.4 KVQ 分层 KV 缓存（可选，Linux/NVMe 向）

移植自 JetBrains-Hardware/llama.cpp 的 `--kvq`（MIT）：K2V1 压缩 + NVMe 二级存储 + 快照保存/恢复。**Windows 上建议不用**（依赖 O_DIRECT/io_uring），直接用 `-ctk q8_0 -ctv q8_0` 标准 Q8 KV。

---

## 3. 文件准备与下载

### 3.1 建议目录结构

```text
.\minicpm5\
├── MiniCPM5-Looped-512K\            # 核心仓库（补丁、评测脚本）
├── llama.cpp-omni\                  # 引擎（锁定提交 + 补丁后构建）
├── build-cuda\bin\llama-server.exe  # 编译产物
└── models\
    ├── MiniCPM5-15B-A2.5B-Q4_K_M.gguf
    ├── minicpm5_loop_a2_c1_s0240.loopbin
    ├── minicpm5_loop_12_18_t2_spsa_v1.loopbin
    └── ovl_set1_shexp20_27_bf16.f16ovl
```

### 3.2 下载清单（含校验值）

| 文件 | 来源 | 大小 | SHA-256 前缀 |
|---|---|---:|---|
| `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | openbmb/MiniCPM5-15B-A2.5B-GGUF | 9,115,883,936 B（8.49 GiB） | `658e7b69…` |
| `minicpm5_loop_a2_c1_s0240.loopbin`（v2，推荐默认） | punalmanalan/MiniCPM5-Looped-15B-A2.5B | 5,740,288 B（5.47 MiB） | `1b410891bcbc9c34…` |
| `minicpm5_loop_12_18_t2_spsa_v1.loopbin`（v1，超轻量对照） | 同上 | 430,656 B（421 KiB） | `534e2ef4eb1420eb…` |
| `ovl_set1_shexp20_27_bf16.f16ovl` | 同上 | 16 MiB | `4c6b081e02d1ce1d…` |
| `wsp_03_shexp65.wspbin`（可选，仅 Q8_0 用） | 同上 `deltas/` | 1.5 KB | — |
| `hot_experts_minicpm5.txt`（可选，NVMe 流式预热） | 同上 `prewarm/` | 7.1 KB | — |

> 桌面（≥16GB 内存）直接用标准 `Q4_K_M`；`Q4_K_M-LCO` 是给 8GB 级 NVMe 流式设备用的，且**必须**用 llama.cpp-omni 加载。

### 3.3 下载命令（走 hf-mirror）

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
pip install -U huggingface_hub

hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir .\minicpm5\models
hf download punalmanalan/MiniCPM5-Looped-15B-A2.5B `
  looped_adapters/minicpm5_loop_a2_c1_s0240.loopbin `
  looped_adapters/minicpm5_loop_12_18_t2_spsa_v1.loopbin `
  overlays/ovl_set1_shexp20_27_bf16.f16ovl `
  --local-dir .\minicpm5\sidecars
```

### 3.4 完整性校验

```powershell
Get-FileHash -Algorithm SHA256 .\minicpm5\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf
Get-FileHash -Algorithm SHA256 .\minicpm5\sidecars\looped_adapters\*.loopbin
Get-FileHash -Algorithm SHA256 .\minicpm5\sidecars\overlays\ovl_set1_shexp20_27_bf16.f16ovl
```

哈希应与 3.2 表中前缀一致（注意 HF 上显示的 LFS `oid/sha256` 即文件哈希）。

---

## 4. 引擎编译（Windows）

### 4.1 前置条件

- Git、CMake ≥ 3.24、Ninja（或 VS 生成器）
- Visual Studio 2022 Build Tools（C++ 桌面开发）
- CUDA Toolkit 12.x（与显卡驱动匹配）
- Python 3（评测脚本用）

### 4.2 获取引擎并打补丁

```powershell
cd .\minicpm5
git clone https://github.com/punal100/MiniCPM5-Looped-512K.git
git clone https://github.com/tc-mb/llama.cpp-omni.git

# 锁定官方 Quick Start 指定的提交（必须，否则补丁大概率打不上）
cd llama.cpp-omni
git checkout 7bee43349f06c1ba979b1e36fb2a3e914ae24ab0

# 先检查，再应用主补丁（约 1.18 MB）
git apply --check --ignore-whitespace ..\MiniCPM5-Looped-512K\engines\patches\minicpm5-jetson-full.patch
git apply --ignore-whitespace ..\MiniCPM5-Looped-512K\engines\patches\minicpm5-jetson-full.patch

# 拷贝 Looped 核心源文件
Copy-Item ..\MiniCPM5-Looped-512K\engines\patches\minicpm5-loop.h    src\models\
Copy-Item ..\MiniCPM5-Looped-512K\engines\patches\minicpm5-wsp.h     src\models\
Copy-Item ..\MiniCPM5-Looped-512K\engines\patches\minicpm5-moe.cpp   src\models\
Copy-Item ..\MiniCPM5-Looped-512K\engines\patches\llama-context.cpp  src\
```

> - 若 `git apply` 因换行符失败，尝试 `git apply --ignore-whitespace` 或 `git config core.autocrlf false` 后重新检出。
> - `engines/patches/` 下还有 `server-oai.cpp`、`001-jetson-cuda-zero-copy-les-odirect-server.patch`（Linux/Jetson 向），Windows 桌面部署一般用不到后者。
> - 补丁中含 Win32 移植处理（`_stat64`、`struct iovec`、`kvq_ctz64`、`#ifdef __linux__`），作者的 Vega 11 / Quadro P600 仓库均为 Windows x64 构建，核心功能在 Windows 可用；但 **KVQ NVMe 二级缓存为 Linux 向，Windows 上勿用**。

### 4.3 编译

```powershell
cd .\minicpm5\llama.cpp-omni
cmake -B build-cuda -G "Visual Studio 17 2022" -A x64 `
  -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --config Release --target llama-server -j
# 产物：build-cuda\bin\Release\llama-server.exe（或 build-cuda\bin\llama-server.exe，视生成器而定）
```

纯 CPU 构建去掉 `-DGGML_CUDA=ON` 即可（作者实测 Xeon 4 线程 AVX2 也能到 ~11.7 t/s）。

---

## 5. 启动配置与环境变量

### 5.1 环境变量权威参考（依据 minicpm5-loop.h / minicpm5-wsp.h 源码）

**核心三件套：**

| 环境变量 | 作用 | 推荐值 |
|---|---|---|
| `LLAMA_MINICPM5_LOOP_ADAPTER` | `.loopbin` 适配器路径 | s0240 的绝对路径 |
| `LLAMA_WSP_F16_OVERLAY` | `.f16ovl` 精度覆盖路径（**README 写错了**） | overlay 的绝对路径 |
| `LLAMA_MINICPM5_THINK_BUDGET` | 思考 token 预算（0=关闭） | `700`（max 输出 ≥1536） |

**行为控制：**

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `LLAMA_MINICPM5_ANTI_EMPTY_ANS` | 开 | 压制 `'),('` 后立刻 `<|im_end|>`，防空回答 |
| `LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY` | 关 | `1`=非思考阶段跳过 Pass-2（接近零损失提速） |
| `LLAMA_MINICPM5_LOOP_HARD_EE_COS` | 0（关） | 思考中按余弦提前退出；`0.555` 是作者甜点；`-1` 强制全跳 |
| `LLAMA_MINICPM5_REASONING_EFFORT` | 空 | `low/medium/high/max` → 预算 256/700/1100/1500 |
| `LLAMA_MINICPM5_THINK_BUDGET_RAMP` | 48 | 预算前平滑爬升窗口 |
| `LLAMA_MINICPM5_LOOP_HOT_RELOAD` | 关 | `1`=训练时 <0.3ms 热更新适配器，不重启服务 |
| `LLAMA_MINICPM5_LOOP_SKIP_LONG_PREFILL` | 0 | ≥N token 时预填充降为 28L。**作者实测会损伤召回，保持 0** |
| `LLAMA_MINICPM5_LOOP_SPEC` | — | 免训练循环模式 `start:end:passes:gs:omega[:ref[:ee_cos]]`，如 `12:18:2:0.12:0.15:prev:0.0`（与适配器互斥） |
| `LLAMA_WSP_DELTA` | — | `.wspbin` 权重微调（仅 Q8_0-LCO 上验证有效；Q4 上会回归，勿用） |

**服务端关键参数（CLI）：**

```text
-ngl 99            全层上 GPU（显存不够用 -ngl N 或 --n-cpu-moe K）
-fa on             Flash Attention
-ctk q8_0 -ctv q8_0   KV Cache 量化为 Q8（FP16 的一半）
-c 32768           上下文长度（按显存调整）
-b 512 -ub 512     批大小（长上下文预填充可提到 1024）
--min-p 0          作者评测协议使用
--jinja            启用模型自带聊天模板
```

### 5.2 分显存启动模板

**12GB+ 显存（全 GPU，推荐起步配置）：**

```powershell
cd .\minicpm5
$env:LLAMA_MINICPM5_LOOP_ADAPTER   = ".\minicpm5\models\minicpm5_loop_a2_c1_s0240.loopbin"
$env:LLAMA_WSP_F16_OVERLAY         = ".\minicpm5\models\ovl_set1_shexp20_27_bf16.f16ovl"
$env:LLAMA_MINICPM5_THINK_BUDGET   = "700"
$env:LLAMA_MINICPM5_ANTI_EMPTY_ANS = "1"
$env:LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY = "1"

.\build-cuda\bin\llama-server.exe `
  -m .\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf `
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 `
  -c 32768 -b 512 -ub 512 -np 1 `
  --min-p 0 --jinja --host 127.0.0.1 --port 8080
```

**8GB 显存（混合卸载）：**

```powershell
# -ngl 降到能塞下的层数，或用 --n-cpu-moe 12 把部分 MoE 层留在 CPU
# 参考：作者 3060 Ti 8GB 用 --n-cpu-moe 12 得到 38.9~47.6 t/s
...\llama-server.exe -m .\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf `
  --n-cpu-moe 12 -fa on -ctk q8_0 -ctv q8_0 -c 16384 ...
```

**显存档位与上下文建议**（KV 按 Q8 估算，权重 8.49 GiB）：

| 显存 | 部署方式 | 建议上下文 | KV(Q8) 占用 |
|---|---|---:|---:|
| 8 GB | Q4 + `--n-cpu-moe` 混合 | 8K~16K | 0.12~0.24 GiB |
| 12 GB | Q4 全 GPU | 16K~32K | 0.24~0.47 GiB |
| 16 GB | Q4 全 GPU | 32K~128K | 0.47~1.86 GiB |
| 24 GB | Q4 全 GPU | 128K~512K | 1.86~7.44 GiB |
| 48 GB | 可试 Q8 权重/BF16 对照 | 512K | 7.44 GiB |

> 24GB 卡若要冲 512K，建议先 `-ctk q8_0 -ctv q8_0` 实测；FP16 KV（512K 约 14 GiB）+ 权重 + 计算缓冲在 24GB 上很紧张。

### 5.3 免训练对照模式（不加载适配器）

研究"纯循环计算本身值多少"时使用：

```powershell
Remove-Item Env:LLAMA_MINICPM5_LOOP_ADAPTER -ErrorAction SilentlyContinue
$env:LLAMA_MINICPM5_LOOP_SPEC = "12:18:2:0.12:0.15:prev:0.0"
```

---

## 6. 部署验证清单

### 6.1 启动日志检查点（缺一不可）

| 日志行（示例） | 含义 | 缺失时的排查 |
|---|---|---|
| `[loop] loaded .loopbin v2 '...' (5.4xx MiB ...): core=[12,18) (6L), T=2, G=16, rank_entry=16, ..., coda=16` | 适配器加载成功 | 路径错/文件损坏（magic 应为 `MCPMLOOP`） |
| `[wsp-f16] promoted 8 resident tensors to native F16 (+16.00 MiB on CUDA0)` | FP16 Overlay 生效 | **99% 是环境变量名写错**（见 10.1） |
| `[loop] hard early-exit enabled: hard_ee_cos=0.0000, think_only=on` | 提前退出就绪 | 检查 `HARD_EE_*` 变量 |
| `[loop] controls: effort='' think_budget=700 ramp=48 anti_empty=on` | 思考预算生效 | 检查 `THINK_BUDGET` |
| `[loop-ee] total=... skipped=... (... ans=...)` | 运行中周期性输出 | 关闭 `HARD_EE_LOG` 可静音 |

### 6.2 冒烟测试

```powershell
$body = @{
  messages = @(@{ role = "user"; content = "9.11 和 9.9 谁大？给出简短推理。" })
  max_tokens = 1024
} | ConvertTo-Json -Depth 5
(Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/chat/completions" `
  -Method Post -ContentType "application/json" -Body $body).choices[0].message.content
```

同时观察：思考段是否在 ~700 token 附近收敛、回答是否非空、日志 `loop-ee` 的 `ans` 跳过比例是否上升。

### 6.3 官方 42 题回归套件

```powershell
cd .\minicpm5\MiniCPM5-Looped-512K
python benchmarks/eval_suite.py --url http://127.0.0.1:8080 `
  --model MiniCPM5-15B-A2.5B --suite full --exp-id verify --max-tokens 1024
```

> 该套件（数学/代码/幻觉/抗重复）是作者的**工程回归门禁**：作者用它反复筛选配置，分数不能等同于泛化能力。作者基线参考：原版 Q4 约 34/42，Looped+预算 700 约 40~41/42（Jetson 8GB）。

---

## 7. 消融实验设计

核心问题：**每一项技术各自贡献多少？** 以下为建议的受控实验矩阵（固定硬件、采样参数、最大输出长度）：

| 组 | Looped | Overlay | 思考预算 | 回答的问题 |
|---|---|---|---:|---|
| A | ✗ | ✗ | 关 | 纯 Q4 基线 |
| B | ✗ | ✗ | 700 | 思考预算单独值多少？ |
| C | ✗ | ✓ | 700 | Overlay 单独值多少？ |
| D | 免训练 SPEC | ✗ | 700 | 纯循环（无训练）值多少？ |
| E | spsa_v1 | ✗ | 700 | 轻量适配器值多少？ |
| F | spsa_v1 | ✓ | 700 | Overlay 对适配器有无增益？ |
| G | s0240 | ✗ | 700 | 新版适配器值多少？ |
| H | s0240 | ✓ | 700 | 推荐满配 vs F 谁强？ |
| I | s0240 | ✓ | 4096 | 长预算下优势是否消失？ |
| J | ✗（原版） | ✗ | 4096 | 长预算下原版天花板 |

**作者已有数据的关键提示**（你的实验应验证/更新这些结论）：

1. B 组预期大幅优于 A（36/42 → 41/42 级别的跳跃来自预算控制）。
2. 700 短预算下 Looped 全面占优（AIME'25 20%→36.7%，幻觉率 55%→26%）；**4096 长预算下原版总分反超（354/487 vs 353/487）**——Looped 的优势主要是"预算受限时的完成率"，不是能力上限。
3. Overlay 单独贡献小（3/8→3/8，但循环率清零）；Q4 上叠加 WSP 微调会回归，勿用。

**建议的额外评测维度**（作者公开评测的空白区）：

- 中文数学/指令遵循/长文档摘要
- 多文件代码修改、真实仓库问答
- Function Calling / JSON Schema 输出
- 多轮工具调用中的事实一致性

---

## 8. 长上下文测试方案

### 8.1 理论内存需求（每 token KV = 28 层 × 2 KV头 × 128 维 × 2(K+V) × 2B = 28 KiB @FP16）

| 上下文 | FP16 KV | Q8 KV | Q4 KV |
|---|---:|---:|---:|
| 8K | 224 MiB | 119 MiB | 63 MiB |
| 32K | 896 MiB | 476 MiB | 252 MiB |
| 64K | 1.75 GiB | 0.93 GiB | 0.49 GiB |
| 128K | 3.50 GiB | 1.86 GiB | 0.98 GiB |
| 256K | 7.00 GiB | 3.72 GiB | 1.97 GiB |
| 512K | 14.00 GiB | 7.44 GiB | 3.94 GiB |

（Q8/Q4 列含分块缩放开销的估算，未含计算缓冲与对齐。）

### 8.2 作者实测的 NIAH 结果（Jetson 8GB，KVQ + NVMe Tier-2）——必读

| 上下文 | 精确召回 | TTFT | 峰值内存 | 备注 |
|---|---:|---:|---:|---|
| 10K | **3/3**（冷恢复后另 3/3） | ~2 min | 6.7 GiB | 快照恢复 75.8ms |
| 32K | **3/3** | ~4.4 min | 6.6 GiB | |
| 128K | **0/3 精确** | ~27 min | 6.9 GiB | 核心词对（如 `ORION-4829`）找回，后缀丢失；一次 34L 测试还出现数字串扰 |
| 256K | 1/3 | ~79 min | 7.0 GiB | |
| 512K | **0/3** | **~4.2 h** | 7.3 GiB | 三个探针全部答成干扰词；快照保存 310ms/恢复 2.81s 正常 |

**结论**：512K 的"工程可承载性"（不 OOM、可快照）已验证；"有效检索能力"**未验证**。`SKIP_LONG_PREFILL`（28L 预填充）会加重召回损伤，保持 0。

### 8.3 本地复测方法

1. 参考 `benchmarks/eval_niah_512k.py` 自建 NIAH：多深度（10%/50%/90%）× 多文档 × 多干扰密度，**每档至少 5~10 个探针**（作者每档仅 3 个，置信度不足）。
2. 扫描 `8K → 16K → 32K → 64K → 128K`，每档对比 `-ctk/-ctv` ∈ {f16, q8_0, q8_0+KVQ}（KVQ 仅 Linux）。
3. 记录：精确召回率、跨段推理、相似目标区分、首 token 延迟、峰值内存、NVMe 累计读。
4. **判定有效上下文**：精确召回 ≥ 90% 的最高档位。

---

## 9. 适配器选型指南

### 9.1 三个可下载适配器对比（作者 RTX 3090 Ti 开发集）

| 适配器 | 格式/大小 | 许可 | 短预算 254 | hfval100 | hfval48 | 长预算 47 |
|---|---|---|---:|---:|---:|---:|
| v1.1 `rc1_opsd_r16_s400` | v2 / 5.46 MiB | **CC-BY-NC-4.0**（禁商用） | 181/254 | 67/100 | 33/48 | 27/47 |
| `spsa_v1`（Step-0） | v1 / 421 KiB | Apache-2.0 | 190/254 | 75/100 | 37/48 | **30/47** |
| `s0240`（Cycle-1，推荐默认） | v2 / 5.47 MiB | Apache-2.0 | 185/254 | 69/100 | **39/48** | 29/47 |

### 9.2 选型结论

| 场景 | 选择 |
|---|---|
| 新项目默认 | `s0240`（新版 + Apache-2.0 + 未见过测试集上 hfval48 最好） |
| 低成本 A/B / 免训练对照 | `spsa_v1` |
| 商用 | 只用新仓库 Apache-2.0 工件；**v1.1/jetson_stageb/rlvr_v1 均为 CC-BY-NC-4.0，禁商用** |
| 严肃对比 | s0240 与 spsa_v1 都跑——**s0240 并非全面占优**（短预算与 hfval100 上 Step-0 更高） |

> 注意：README 中"Step-0 = 190/254"指的是 `spsa_v1_loopv2`（v2 变体），而实际发布的 421 KiB 紧凑文件是 v1 格式，两者是否完全等价未声明，对比时以本地实测为准。

---

## 10. 已知问题与坑

### 10.1 README 环境变量错误（最常见）

README/模型卡写 `LLAMA_MINICPM5_F16_OVERLAY`，源码实际读：

```cpp
// engines/patches/minicpm5-wsp.h
const char * env_path = std::getenv("LLAMA_WSP_F16_OVERLAY");
```

**用错变量名 = Overlay 静默不生效**，且无报错。务必以 6.1 日志 `[wsp-f16] promoted 8 resident tensors` 为准。

### 10.2 框架兼容性

| 框架 | 能否用完整 Looped 功能 |
|---|---|
| 原版 llama.cpp / Ollama / LM Studio / vLLM / Transformers | ✗ |
| llama.cpp-omni（未打补丁） | ✗ |
| **锁定提交 + 补丁的 llama.cpp-omni** | ✓ |

`.loopbin` 是自定义二进制（magic `MCPMLOOP`，v1/v2），不能按普通 LoRA 加载；循环计算图也无法靠合并权重实现。引擎必须锁定 `7bee43349f06c1ba979b1e36fb2a3e914ae24ab0`。

### 10.3 评测口径问题

- 42 题套件是小型工程回归集（题面简单、被反复用于筛选配置与评分规则修正），41/42 ≠ 97.6% 通用能力。
- 500 题级的外部盲测（AIME/HMMT/MATH-500/HumanEval+/MBPP+/SimpleQA 等）更有参考价值，但其中部分只在 v1.1（NC 许可）上做过完整盲测，Apache-2.0 新适配器尚缺同等规模公开盲测。
- 部分对比中"原版基线"未在相同思考预算下完整公布，复现时要自己补齐 A 组。

### 10.4 512K 的真实状态

- 128K 精确召回已不稳定（后缀丢失/串扰），512K 三探针全失败。
- Jetson 上 512K 预填充 TTFT ≈ 4.2 小时，完全不实时。
- 快照恢复（2.81s）只恢复 KV 数据，不解决注意力检索失败。
- **建议把长上下文预期锚定在 32K，128K 作为待验证项，512K 当作工程极限演示。**

### 10.5 训练复现性缺口

`PHASE11_TRAINING_RECIPE.md` 描述了完整流程（RLVR 预训练 → OPSD 自蒸馏 → O-LoRA 消融），但仓库未包含文中引用的全部中间检查点（如 `v4_preopsd_r16.loopbin`）、rollout 数据与逐题盲测明细。推理实现与已发布适配器可用；**完整训练管线视为"可参考、需自行补全"**。

### 10.6 其他注意

- `wsp_03_shexp65.wspbin` 仅在 Q8_0-LCO 上有正收益（消循环），**Q4 上会回归，已作者回退**。
- `LLAMA_MINICPM5_LOOP_SKIP_LONG_PREFILL` 会造成 34L/28L KV 不一致，召回变差，保持 0。
- n-gram 投机解码（`--spec-type ngram-simple`）作者实测掉点且变慢，勿开。
- 多任务连续压测时建议 `--cache-ram 0 --ctx-checkpoints 0`（作者 Jetson 经验）。

---

## 11. 研究路线图

### 阶段一：组件贡献标定（1~2 天）

跑完第 7 节 A~J 矩阵 + 42 题套件 + 200 题级自建集，产出每个组件的独立增益表。重点回答：

1. Think Budget 单独能吃掉多少提升？
2. 免训练循环（SPEC 模式）与训练适配器差多少？
3. Overlay 在你的硬件/量化组合上是否还有正收益？
4. 长预算（4096）下 Looped 是否仍值得开？

### 阶段二：中文与 Agent 能力（3~5 天）

按 7 节"空白区"清单构建评测：中文推理、指令遵循、Function Calling、多文件代码任务。产出"该模型能否当本地编程助手"的结论（任务完成率 > 单题分数）。

### 阶段三：长上下文与有效深度（1 周）

按 8.3 扫描 KV 配置 × 上下文档位，确定有效上下文；对比 `-c` 固定时长思考（预算 700/1500/4096）下的质量-延迟曲线；尝试 `REASONING_EFFORT` 档位与任务难度的匹配策略。

### 可选进阶：技术迁移

`Think Budget`、`Anti-Empty Answer`、`FP16 局部精度恢复` 三项可低成本迁移到其他模型/引擎；Looped 核心、CrossPass Mixer、MoE 预取、NVMe KV 分层迁移成本高但研究价值大。`.loopbin` 权重不可跨模型复用，迁移需按目标网络重选循环层并重训。

---

## 12. 附录：速查表与参考链接

### 12.1 环境变量速查（Windows PowerShell）

```powershell
# 满配（推荐起点）
$env:LLAMA_MINICPM5_LOOP_ADAPTER        = "...s0240.loopbin"
$env:LLAMA_WSP_F16_OVERLAY              = "...ovl_set1_shexp20_27_bf16.f16ovl"  # 注意 WSP_ 前缀！
$env:LLAMA_MINICPM5_THINK_BUDGET        = "700"
$env:LLAMA_MINICPM5_ANTI_EMPTY_ANS      = "1"
$env:LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY = "1"
# 可选
$env:LLAMA_MINICPM5_LOOP_HARD_EE_LOG    = "1"     # 输出 loop-ee 统计
$env:LLAMA_MINICPM5_REASONING_EFFORT    = "medium" # 与 THINK_BUDGET 二选一即可
```

### 12.2 作者报告的解码速度参考（4-bit Looped，短上下文）

| 硬件 | 后端 | t/s |
|---|---|---:|
| RTX 3090 / 3090 Ti 24GB | CUDA | 155~158 |
| A100 40GB | CUDA | ~69 |
| Tesla T4 16GB | CUDA | ~53.6 |
| RTX 3060 Ti 8GB（混合） | CUDA | 38.9~47.6 |
| Xeon E5-2697A v4（4 线程） | 纯 CPU | ~11.7 |
| Quadro P600 2GB（28L 混合） | CUDA | ~10.5 |
| Jetson Orin Nano Super 8GB | CUDA+NVMe | ~9.78 |
| Ryzen 3400GE + Vega 11 | Vulkan | ~9.76 |
| iPhone 17 Pro Max 12GB | Metal | 7.5~8.1 |
| Ryzen 3400GE（8 线程） | 纯 CPU | ~7.8 |
| MacBook Air M1 8GB | Metal | 3.4~5.3 |

（后端/批处理/上下文/适配器版本不一，不可直接横向排名；Looped 比 28L 原版慢约 10~27%，但可能因减少无效思考而缩短总任务时间——测"任务完成时间"而非只看 t/s。）

### 12.3 关键链接

- 核心仓库：https://github.com/punal100/MiniCPM5-Looped-512K
- Apache-2.0 适配器：https://hf-mirror.com/punalmanalan/MiniCPM5-Looped-15B-A2.5B
- 旧版研究适配器（NC）：https://hf-mirror.com/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters
- 官方权重：https://hf-mirror.com/openbmb/MiniCPM5-15B-A2.5B-GGUF
- 引擎上游：https://github.com/tc-mb/llama.cpp-omni（锁定 `7bee433…`）
- KVQ 上游（MIT）：https://github.com/JetBrains-Hardware/llama.cpp
- 训练配方：`docs/PHASE11_TRAINING_RECIPE.md`；实验日志：`benchmarks/EXPERIMENT_LOG.md`

### 12.4 术语表

| 术语 | 含义 |
|---|---|
| LCO | 官方权重打包格式（专家重排 + 内置预测器），面向 NVMe 流式，需 llama.cpp-omni |
| KVQ / `--kvq` | 两级压缩 KV 缓存（K2V1 编码 + NVMe Tier-2），Linux 向 |
| LoopCD | 循环出口的隐藏态外推模块（RMS 匹配后按 ω 混合） |
| OPSD | On-Policy Self-Distillation，教师=冻结底座+提示，学生=rollout，对齐分布 |
| RLVR | 可验证奖励强化学习（单测/答案校验/拒答判定） |
| SPSA/MeZO | 零阶优化，两次前向估计梯度，可在 8GB 设备上训练适配器 |
| WSP | Weight-Space Programming，`.wspbin` 可逆内存内权重微调 |
| DSpark | 官方投机解码草稿模型；作者在 8GB 统一内存上实测不如加大专家缓存 |

---

*文档结束。如需在 Linux/Jetson 上复现 KVQ + NVMe 分层缓存与 512K 实验，请另参考作者硬件专属仓库（MiniCPM5-Jetson-Orin-Looped-512K 等）及其 `scripts/jetson_serve.sh`。*
