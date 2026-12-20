# 实验记录公开副本

使用[研发手册](../../docs/kv-cache-quantization-rd-handbook.md)定位各实验的版本、模型、测试条件和局限。

- 这里保留配方、结果表和部分审计摘要。历史 JSON 中的绝对路径已改成示例路径，日志只保留 GPU、分配量等诊断行。历史哈希指向当时的原件，并非脱敏副本或当前工作树的文件哈希。
- 原始输入语料、检索提示、逐 token 的可逆 ID 序列、权重、全词表参考和本机二进制不随源码分发。部分表中保留随机生成的检索题号、答案标识和命中统计。
- [质量汇总](moe_gpu/tail-lut/summary.csv)与[吞吐对照](moe_gpu/gqa-lut/matched.csv)来自不同测量任务。`gqa-lut` 是当前实验配置，`preview` 是较早的 warp4 版本。
