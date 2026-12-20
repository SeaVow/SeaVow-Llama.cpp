# SeaVow 研发与验证工具

从[源码根目录](../README.md)运行。推荐 Python 3.12；下列脚本仅依赖标准库。模型评测针对 Windows x64、NVIDIA CUDA0。`research/results` 是单独保存的历史数据，不是运行目录。

## 查看已有结果（不加载模型）

```powershell
python -B -X utf8 _ppl/moe_handbook_audit.py
```

此脚本核对主手册 §12.11 起的本地链接和部分配对统计，从公开表格复算 63 条 32K 质量记录的合并指标和 27 条服务记录的配对增幅、胜次。它对照的是历史评分文件的哈希记录。最新结果见 [32K 质量](../research/results/moe_gpu/tail-lut/summary.csv)、[吞吐](../research/results/moe_gpu/gqa-lut/matched.csv)、[Spark 跨语料报告](../research/results/suite10/cuda_only/RESULTS.md)。

## 构建 CUDA 探针与无模型测试

在根目录打开普通 PowerShell，使用 `-Probes` 同时构建引擎和五个探针。有现成的 Ninja 构建时也可以在 VS x64 开发环境中单独运行 `& .\_ppl\build-probes.ps1 -Build build -Arch 120`（按显卡调整架构）。

```powershell
.\SeaVow-CUDA.cmd -Probes
python -B -X utf8 _ppl/check_cuda.py
```

探针包含常规量化字节对照、AP 单行写入、GQA 直接算子、32K 评分器，以及 MiniCPM5 VEM 分路诊断 `moe_split`。直接算子对照使用两个独立进程，覆盖六组 K/V、三种长度和四种遮罩。GQA 专用路径限匹配的 CC 12.0、D128、32 个 Q 头与 2 个 KV 头等条件；其他设备可能均走回退路径。可用 Nsight Systems 核实派发。

## 自备文本复测 MiniCPM5 32K 质量

使用对应的 [MiniCPM5 权重](../profiles/README.md)和三篇各不少于 32640 token 的不同 UTF-8 文本。输出放在本机忽略目录；运行前需确保 CUDA0 至少空闲 7400 MiB，利用率不超过 5%。

```powershell
$env:SEAVOW_MINICPM5 = (Resolve-Path '.\models\MiniCPM5-15B-A2.5B-APEX-I-NanoPlus-V2.1.gguf').Path
$env:SEAVOW_INPUTS = "$PWD\build\inputs-32k"
python -B -X utf8 _ppl/seavow_inputs.py "$env:SEAVOW_INPUTS" .\build\a.txt .\build\b.txt .\build\c.txt
python -B -X utf8 _ppl/moe_tail.py local prepare
python -B -X utf8 _ppl/moe_tail.py local 0 1 2 report
```

第一步用本地 `llama-server` 完成 GPU 暖机、分词并记录输入校验值。`prepare` 绑定配方、模型、DLL、源码与输入，并在 GPU 上自检。最后一行按 3 篇 × 3 次 × 7 种设置评分，可断点续跑；结果在 `_ppl/moe_gpu/tail-local/summary.csv`。每次评分输入真实前缀，保留最后 384 个位置。换输入或二进制时更换目录和 `local` 标签。首次 f16 的全词表参考会占用约 574 MiB 临时空间。

## 其他工具

- `ap_lab.py`、`ap_fixed.py`、`ap_frontier.py`、`ap_compare5.py`：Spark 校准与固定预算搜索；`moe_lab.py`、`moe_rebalance.py`、`moe_family*.py`：MiniCPM5 批量评测、敏感度及配方筛选。
- `moe_position.py`、`moe_anchor.py`、`moe_warp_long.py`：位置、干扰项及检索；`moe_split*.py`：K/V 误差诊断；`moe_gqa.py`、`moe_tail_trace.py`：历史构建间对照及跟踪。
- `build_corpora.py` 从仓库内文档和代码生成新的 `suite10`。可另提供 `_ppl/corpus.txt`。新语料与原研究语料不同，不应预期复现相同分数。
- 默认使用 `build/bin`。`SEAVOW_BIN` 可指定引擎目录，`SEAVOW_TEMP` 指定探针与临时参考目录，`SEAVOW_SPARK` 指定 Spark 模型，`SEAVOW_NSYS` 指定 `nsys.exe`，`SEAVOW_PREVIEW` 指定独立的旧 warp4 预览目录。

历史脚本保留了不同阶段的输入哈希检查、配置名称及依赖顺序。旧版打包、队列、恢复、追踪、历史对照脚本需要原始构建、语料或中间产物，不能直接用公开汇总替代。`research/history/` 的六份 `.py.txt` 为已应用的早期源码修改与调试脚本，仅供考察演进。请勿在当前源码上重放。
