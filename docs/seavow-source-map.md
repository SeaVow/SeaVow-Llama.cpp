# SeaVowLLama.cpp 源码导航

这是 2026-12-20 的独立源码快照，包含基于上游 [518320e0](https://github.com/ggml-org/llama.cpp/commit/518320e0f0eaa90701a88be585473e096d24e3b7) 的 SeaVowLLama 本地分支 `integration/upstream-518320e0`，基点 `b16dccc3bef0ed0d23aa6a81df72081239bda4e6` 以及之后的工作树修改。不能只用该基点还原此版本。当前 CUDA 内核包含 warp4 和后续的 GQA/LUT 实验。

| 功能 | 首先阅读 |
|---|---|
| SVQ / HRS 数据格式、码本与参考编解码 | [类型枚举](../ggml/include/ggml.h)、[块布局](../ggml/src/ggml-common.h)、[SVQ](../ggml/src/ggml-svq-quant.h)、[HRS](../ggml/src/ggml-herrscher.h)、同名 `.c`、[CPU 量化](../ggml/src/ggml-cpu/quants.c) |
| AP-Pro 预设、文件配方、参数 | [策略](../src/llama-ap-kv-policy.cpp)、[C API](../include/llama.h)、[CLI](../common/arg.cpp)、[配方](../profiles/README.md) |
| KV 分组、旋转、状态与审计 | [KV Cache](../src/llama-kv-cache.cpp)、[计算图](../src/llama-graph.cpp)、[MiniCPM5](../src/models/minicpm5-moe.cpp) |
| 尺度搜索、LS/CD、注意力误差与单行编码 | [set-rows.cu](../ggml/src/ggml-cuda/set-rows.cu)、[hrs-cuda.cuh](../ggml/src/ggml-cuda/hrs-cuda.cuh)、[hrs-decode.cuh](../ggml/src/ggml-cuda/hrs-decode.cuh) |
| FA、混合 K/V、解包与查表 | [派发](../ggml/src/ggml-cuda/fattn.cu)、[Vec](../ggml/src/ggml-cuda/fattn-vec.cuh)、[GQA/LUT](../ggml/src/ggml-cuda/fattn-hrs-gqa.cuh)、[实例生成器](../ggml/src/ggml-cuda/template-instances/generate_cu_files.py) |
| MoE 路由、分块与追踪 | [mmid.cu](../ggml/src/ggml-cuda/mmid.cu)、[mmq.cu](../ggml/src/ggml-cuda/mmq.cu)、[mmf.cu](../ggml/src/ggml-cuda/mmf.cu)、[调度开关](moe-cache.md#experimental-cuda-expert-scheduling) |
| 批量 KL 与质量评估 | [perplexity.cpp](../tools/perplexity/perplexity.cpp)、[Python、C++ 与 CUDA 工具](../_ppl/README.md)、[脱敏实验记录](../research/results/) |

## 研究资料

- [主手册 v1.9](kv-cache-quantization-rd-handbook.md) 是当前结果和适用范围的入口；[HRS 方案](Herrscher-KV量化方案.md)、[自适应量化](seavow-adaptive-kv-quantization.md)、[误差优化](SeaVow-误差优化技术指导书.md)、[头组](SeaVow-HRS-Head级非均匀KV量化技术指导书.md)、[配平](SeaVow-AP-Pro帕累托重配平技术指导书.md) 记录设计与历史。
- [融合方案](SeaVowLLama-融合方案.md)、[早期手册](KV上下文缓存量化研发指导手册.md)、[Hyperion](SeaVow-Hyperion-preview-技术指导书.md)、[Looped 512K](MiniCPM5-Looped-512K部署与研究指导.md) 包含研究设想和外部项目部署资料，不代表已实现全部功能。

## 来源和首次发布

上游 [LICENSE](../LICENSE)、[AUTHORS](../AUTHORS)、[licenses](../licenses/) 及 vendor 内的第三方许可随源码保留。`models/ggml-vocab-*` 是上游词表测试资产，不含本项目评测用的模型权重。上游工作流原文保存在 [.github/upstream-workflows](../.github/upstream-workflows/)，可按需选择并调整组织、密钥及平台配置后放回 `.github/workflows`。仓库没有绑定发布远端。

从 Windows 文件夹新建仓库时，原上游文件的 Unix 可执行位不会随普通复制保留。[清单](seavow-executable-files.txt)列出了全部 133 个原始可执行路径。首次暂存源码后，可在仓库根目录用 PowerShell 恢复：

```powershell
Get-Content -Encoding UTF8 docs/seavow-executable-files.txt | ForEach-Object { git update-index --chmod=+x -- "$_"; if ($LASTEXITCODE) { throw $_ } }
```
