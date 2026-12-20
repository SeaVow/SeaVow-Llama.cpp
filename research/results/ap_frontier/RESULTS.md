# AP-Pro · 预算与编码器配对小测

Spark-X2.6-4B，c512/b512，固定 CUDA whole tiles。先用 corpus.txt 的 8 chunks 选候选，再对 corpus01–03 每份独立运行 3 次；PPL(Q) 和 KLD 都取同一轮 8 chunks。三份均为既有语料切片，非独立外部验证。
uniform = 均匀 ORI/RAT/INA；fixed = 上轮 ap_fixed；new = 校准选出；control = 看到小测后补的探索对照（ORI 全层同型 + LS，RAT/VEM 仅改离散码字）。均匀档按块大小计算，其余按分配器含对齐字节。

|档位|版本|全注意力 bpw|全 KV bpw|PPL(Q)|KLD|Same top p|
|---|---|---:|---:|---:|---:|---:|
|ori|uniform|6.50000|6.50000|20.558856|0.006068|96.846%|
|ori|fixed|6.18099|6.42025|20.816518|0.006679|96.879%|
|ori|new-ls|6.50000|6.50000|20.912450|0.007246|96.895%|
|ori|control|6.50000|6.50000|20.803319|0.005904|97.140%|
|rat|uniform|4.50000|4.50000|20.795472|0.040964|91.274%|
|rat|fixed|4.50000|4.50000|20.508987|0.038639|91.895%|
|rat|new-mix|4.50000|4.50000|20.892778|0.047809|91.470%|
|rat|control|4.50000|4.50000|20.372089|0.039257|91.193%|
|vem|uniform|3.50000|3.50000|21.420598|0.180442|83.219%|
|vem|fixed|3.38889|3.47222|21.677811|0.165863|83.480%|
|vem|new-rot|3.38889|3.47222|22.339563|0.165074|83.301%|
|vem|control|3.38889|3.47222|21.820683|0.154744|83.823%|

|新候选|对照|PPL 变化（更低份数）|KLD 变化（更低份数）|
|---|---|---:|---:|
|ori-new|fixed|+0.46% (0/3)|+8.48% (1/3)|
|ori-new|uniform|+1.72% (0/3)|+19.41% (2/3)|
|ori-control|fixed|-0.06% (2/3)|-11.61% (3/3)|
|ori-control|uniform|+1.19% (2/3)|-2.70% (2/3)|
|rat-new|fixed|+1.87% (0/3)|+23.73% (1/3)|
|rat-new|uniform|+0.47% (1/3)|+16.71% (1/3)|
|rat-control|fixed|-0.67% (2/3)|+1.60% (1/3)|
|rat-control|uniform|-2.04% (2/3)|-4.17% (2/3)|
|vem-new|fixed|+3.05% (0/3)|-0.48% (1/3)|
|vem-new|uniform|+4.29% (1/3)|-8.52% (1/3)|
|vem-control|fixed|+0.66% (1/3)|-6.70% (2/3)|
|vem-control|uniform|+1.87% (1/3)|-14.24% (2/3)|

变化率为均值之比减一。批内 PPL、KLD 最大 SD 分别为 0.00000000、0.00000000。
复现：在工作区根目录依次执行 `python _ppl/ap_frontier.py screen`、`python _ppl/ap_frontier.py small`、`python _ppl/ap_frontier.py control` 和 `python _ppl/ap_frontier.py report`。

## 试用配方（非发布验收）

在相对 fixed 平均 PPL 回退不超过 1% 的候选中，取平均 KLD 最小者；control 为事后探索，尚需独立验证。
- `ap_ori_pro.json`：control，全 KV 6.50000 bpw，PPL 20.803319，KLD 0.005904。
- `ap_rat_pro.json`：fixed，全 KV 4.50000 bpw，PPL 20.508987，KLD 0.038639。
- `ap_vem_pro.json`：control，全 KV 3.47222 bpw，PPL 21.820683，KLD 0.154744。
