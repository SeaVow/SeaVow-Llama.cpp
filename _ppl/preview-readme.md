# SeaVowLLama · 本机 CUDA 研发预览版

2026-12-20，Windows x64，CUDA 13.3，sm_120a，Release。基于 b16dccc 和本地未提交改动，详见 manifest.json。只在 RTX 5060 Laptop GPU、Ryzen 9 9955HX 上验证；构建启用 GGML_NATIVE。需要匹配的 NVIDIA 驱动、CUDA 13 的 cublas64_13.dll 和 cublasLt64_13.dll，以及 VC++ x64 运行库（含 VCOMP140.DLL）。不含模型、CUDA Toolkit 和 VC++ 运行库。请保留所有 DLL。

## 本机启动

解压后在本目录打开 PowerShell。确认模型与 manifest.json 中的 SHA-256 一致。

```powershell
$model = '.\models\MiniCPM5-15B-A2.5B-APEX-I-NanoPlus-V2.1.gguf'
$env:Path = "$env:CUDA_PATH\bin\x64;$env:Path"
$env:GGML_CUDA_FA_WHOLE_TILES = '1'
$env:GGML_CUDA_MOE_SCHEDULE = 'adaptive'
$env:GGML_CUDA_MOE_TRACE = '0'
.\llama-server.exe -m $model -ngl 99 -fa on --device CUDA0 -fit off -ot 'token_embd.weight=CUDA0' -c 8192 -b 512 -ub 512 -np 1 --host 127.0.0.1 --port 8080 --cache-ram 0 --no-context-shift --no-webui -ap-profile .\profiles\minicpm5-rat.json
```

就绪后另开 PowerShell 执行 `Invoke-RestMethod http://127.0.0.1:8080/health`。可用 `/completion` 或 `/v1/chat/completions`。仅针对原生 28 层 MiniCPM5 NanoPlus V2.1；三份配方不可用于 Looped 或 Spark。

- `minicpm5-ori.json`：质量优先，Q25、V128、完整搜索。
- `minicpm5-rat.json`：平衡候选，Q25、V128、S10。部分语料 PPL 仍比常规 RAT 高。
- `minicpm5-vem.json`：节省显存，Metric2、Q25、15% 重构误差上限增量。检索可能抄取干扰项。

检查日志中的 `offloaded 29/29 layers to GPU`、`CUDA0 KV buffer size` 与 `AP_AUDIT`。8192 槽实配 ORI/RAT/VEM 依次为 95172608、65812352、49552384 字节。若显存不足请缩短上下文。使用文件配方时不要叠加 `-ap`。`llama-bench` 仅用于常规配置；文件配方使用 `llama-server`、`llama-cli` 或 `llama-perplexity`。只在完全相同的模型、配方和构建间复用会话。本地实验快照，未完成正式发布验收。
