# AP-Pro 文件配方

文件按**具体模型与结构**校准。用 `--ap-profile FILE` 加载，建议先用 `Get-FileHash -Algorithm SHA256 $model` 与 JSON 的 `model_hash` 比对。加载器会检查结构与预算，不能代替权重哈希核对。请使用 `llama-server`、`llama-cli` 或 `llama-perplexity`；`llama-bench` 仅做常规配置对照。

| 模型 | 质量优先 | 均衡 | 显存优先 |
|---|---|---|---|
| MiniCPM5-15B-A2.5B-APEX-I-NanoPlus-V2.1，28 层 | [ORI](minicpm5-ori.json) | [RAT S10](minicpm5-rat.json) | [VEM](minicpm5-vem.json) |
| Spark-X2.6-4B-abliterated-FIT-REFERENCE-3G-Q6_K，36 层 ISWA | [ORI](spark-ori.json) | [RAT](spark-rat.json) | [VEM](spark-vem.json) |

MiniCPM5 的 VEM 适用于显存紧张时，在部分检索测试中会复制干扰答案；RAT 在部分语料上的困惑度高于普通 RAT。Spark 的预算区分全注意力与滑动窗口。上述文件不能互换，也未适配 34 层 Looped 版本。

运行时查看 `AP_AUDIT` 的 `payload` 和 `allocated`，后者包含对齐开销。配方中的 `b_eff_predicted` 是载荷预测值。详见[手册 §6.10](../docs/kv-cache-quantization-rd-handbook.md#610-minicpm5-的固定预算配方)。
