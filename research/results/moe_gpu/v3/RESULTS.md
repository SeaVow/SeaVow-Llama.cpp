# MiniCPM5 NanoPlus：MoE 调度与 AP-Pro GPU 实测

模型为 28 层 `MiniCPM5-15B-A2.5B-APEX-I-NanoPlus-V2.1.gguf`，160 专家、top-16，RTX 5060 Laptop。不是 34 层 Looped 版本。模型、语料、运行库和评测驱动见 [inputs.json](inputs.json)，候选哈希见 [profiles.json](profiles.json)。

## 调度

`GGML_CUDA_MOE_SCHEDULE=adaptive` 启用多 warp 路由，当前 Blackwell 规则只在特定 128-token 投影改 J=32。`stock` 是默认值。计时关闭路由打印，三轮顺序为 stock/adaptive、adaptive/stock、stock/adaptive；每轮每项 3 个样本。分别列出合并 9 个样本的速度中位数和逐轮中位数之比，避免首轮温度或时钟变化主导判读。

| 负载 | stock t/s | adaptive t/s | 每轮相对变化 | 三轮变化中位数 |
|---|---:|---:|---|---:|
| pp128 | 1340.91 | 1459.32 | +19.56%、+5.53%、+4.92% | +5.53% |
| pp256 | 2013.26 | 2062.08 | +13.85%、+0.58%、+1.07% | +1.07% |
| pp512 | 2642.80 | 2726.07 | +11.05%、−0.50%、−0.42% | −0.42% |
| tg32 | 92.401 | 96.342 | +12.56%、+0.93%、−1.58% | +0.93% |

首轮四项同时偏高，tg32 短解码不触发协作扫描，不能把全部波动归因于调度。仅 pp128 有较稳定的正向信号。先前错误标注的 `scan` 以及 v2 的 pp512 异常值均排除。原始数据：[测速](bench-paired.json) · [路由](route-final.csv) · [J=32 专项](tile128.json)。

在 128/256/512 微批下，所有记录的层、token 数、行数、活跃专家数、最热专家及峰值、有效路由数和逆映射标志匹配；这是统计核对，不是每个 ID 逐一比对。128 微批 down 平均有效 tile 数 205.0 → 153.2。另用 corpus04、2 chunks、`-ub 128` 做 f16 交叉对照：两者 PPL(Q) 10.482093，KLD 0.000000，Same top 100%。

## KV 质量

`corpus04/05/06` 各 3 次，c512/b512，8 chunks，f16 stock 生成参考。每次独立上下文，29/29 层 GPU，KV 和计算图分段均 CUDA0。PPL(Q)、KLD、Same top 同次取得。常规与 AP 量化都使用 adaptive。72 条记录，重复内三项最大标准差均为 0，独立语料数仍为 3。原始数据：[quality.csv](quality.csv) · [pairs.csv](pairs.csv)。

| 配置 | PPL(Q) ↓ | KLD ↓ | Same top ↑ | 对照 PPL / KLD 变化 |
|---|---:|---:|---:|---|
| f16 stock | 15.859672 | 0.000000 | 100% | — |
| f16 adaptive | 15.859672 | 0.000000 | 100% | 按打印精度一致 |
| ORI | 15.877957 | 0.016814 | 93.562% | — |
| AP-ORI | 15.889865 | 0.016188 | 93.497% | +0.075% / −3.72% |
| RAT | 16.165729 | 0.075189 | 86.291% | — |
| AP-RAT | 16.623445 | 0.079195 | 86.438% | +2.83% / +5.33% |
| INA | 19.153256 | 0.290051 | 74.788% | — |
| AP-VEM | 20.065574 | 0.338172 | 73.693% | +4.76% / +16.59% |

AP-ORI 的 KLD 三份均胜，PPL 和 Same top 各仅胜一份。AP-RAT 和 AP-VEM 的 PPL、KLD 三份均负。INA 是近预算对照。三档均不作默认推荐，未在这些候选上验收检索或长上下文。

| 配方 | K / V（层号从 0 开始） | 载荷 B/槽 | 实分配 B/槽 | 实际 bpw / 上限 |
|---|---|---:|---:|---:|
| [ORI](ap_ori_pro.json) | ORI / ORI，L19 V 改 VER，LS | 11616 | 11644 | 6.497768 / 6.5 |
| [RAT](ap_rat_pro.json) | RAT / RAT，L19 V 改 INA，LS | 8032 | 8059.75 | 4.497628 / 4.5 |
| [VEM](ap_vem_pro.json) | INA / INA，L4、6、8、10、19、21、23 V 改 VEM，CD | 6048 | 6062 | 3.382813 / 3.388889 |

每层 2 个 KV 头、维度 128；1 bpw = 1792 B/槽。用 `allocated / 512 / 1792`，不用名义载荷代替分配。每层仅一组 K。不同上下文须重新审计。

### 为什么不继续按这轮单点分数选层

[单层筛查](v-review.json) 和 [固定预算对照](controls.csv) 使用 `corpus.txt` 前 2 chunks、stock。9 个候选中仅 L6 单独降低 V 使 KLD 下降。选 7 层后 VEM 在这份校准文本上 PPL/KLD 为 17.734269/0.247065，优于 INA 的 19.252593/0.261186，但在三份评测文本上全部反转。换 LS、传统编码器或 V128 都未进一步降低校准 KLD。RAT 换 V128 降低校准 PPL，却使 KLD 从 0.062868 增至 0.064177，移至 L6 则两项变差。下一轮需用多段校准并考察组合误差，单份短文本的最优值不足以决定发布配方。

## 复现

在工作区根目录运行。首次 `quality` 用 3 次加载完成 11 个校准任务、3 份参考和 72 次评分。`--kl-batch` 的 TSV 每行由制表符分隔：`base / 输出.kld / 语料路径` 或 `kl / 参考.kld / 类型或 @配方路径`。路径相对评测进程工作目录。`base` 生成 f16 参考；`kl` 直接使用参考内的 token。每个任务只在完整输出并通过校验后写入结果。输入一致时重跑会跳过已完成评分，换模型、二进制或脚本另建实验目录。

```powershell
python -X utf8 _ppl/moe_lab.py quality
python -X utf8 _ppl/moe_lab.py trace
python -X utf8 _ppl/moe_lab.py bench
python -X utf8 _ppl/moe_followup.py summary
python -X utf8 _ppl/moe_followup.py controls
python -X utf8 _ppl/moe_followup.py tile128
python -X utf8 _ppl/moe_followup.py spark
```

[Spark 单语料回归](spark-regression.json)：corpus01 的 LS ORI 与 CD VEM 在 8 chunks 下均复现历史 [5×5 分语料结果](../../compare5_cuda/batches.csv) 的 PPL(Q)、KLD 和 Same top。
