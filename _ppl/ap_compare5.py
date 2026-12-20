"""AP frontier vs standard KV types, 5 corpora x 5 fresh CUDA processes per type."""
import argparse
import csv
import json
import math
import re
from statistics import mean, stdev

from ap_lab import BIN, GPU_FLAGS, MODEL, ROOT, NotCuda, digest, invoke, save, verify_cuda

OUT = ROOT / 'compare5_cuda'
PROFILES = ROOT / 'ap_frontier'
CORPORA = {i: ROOT/'suite10'/f'corpus{i:02d}.txt' for i in range(1, 6)}
REPEATS = range(1, 6)
CHUNKS = 8
BPW = {'f16':16, 'q8_0':8.5, 'q5_1':6, 'q5_0':5.5, 'q4_1':5, 'q4_0':4.5,
       'bll':8.5, 'kia':7.5, 'ori':6.5, 'ver':5.5, 'rat':4.5, 'ina':3.5, 'vem':2.5, 'fin':2.25}
AP = {f'ap_{tag}_pro': PROFILES/f'ap_{tag}_pro.json' for tag in ['ori','rat','vem']}
NAMES = list(BPW) + list(AP)
PAIRS = [('ap_ori_pro','ori'), ('ap_rat_pro','rat'), ('ap_vem_pro','ina'),
         ('ap_ori_pro','q5_1'), ('ap_rat_pro','q4_0'), ('ap_rat_pro','q4_1'),
         ('ap_vem_pro','q4_0'), ('bll','q8_0'), ('ver','q5_0'), ('rat','q4_0')]


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def freeze():
    inputs = [MODEL, *CORPORA.values(), *AP.values(), PROFILES/'candidates.json',
              *(BIN/f for f in ['llama-perplexity.exe','llama-perplexity-impl.dll','llama.dll',
                                'llama-common.dll','ggml-cuda.dll','ggml-base.dll','ggml.dll'])]
    hashes = {str(p): digest(p) for p in inputs}
    selected = load(PROFILES/'candidates.json')
    for name,path in AP.items():
        if hashes[str(path)] != selected[name.split('_')[1]]['sha'] or load(path)['model_hash'] != hashes[str(MODEL)]:
            raise ValueError(f'profile/model mismatch: {name}')
    if len({hashes[str(p)] for p in CORPORA.values()}) != 5:
        raise ValueError('duplicate corpus')
    spec = dict(hashes=hashes, flags=GPU_FLAGS, ctx=512, batch=512, chunks=CHUNKS, repeats=len(REPEATS),
                whole_tiles=True, configs=NAMES, skipped={'iq4_nl':'not supported by CUDA FlashAttention'})
    manifest = OUT/'inputs.json'
    if manifest.exists() and load(manifest) != spec:
        raise ValueError('inputs changed; choose a new experiment directory')
    save(manifest,spec)


def trial(i,name,r):
    return OUT/f'{i:02d}-{name}-{r}.json'


def audit(path,i,name,r):
    row = load(path)
    if (row['corpus'],row['name'],row['repeat']) != (i,name,r): raise ValueError(path)
    text = path.with_suffix('.log').read_text(encoding='utf8')
    verify_cuda(text)
    if 'over 8 chunks, n_ctx=512, batch_size=512, n_seq=1' not in text: raise ValueError(path)
    for m,pat in [('ppl',r'Mean PPL\(Q\)\s*:\s*'),('kld',r'Mean\s+KLD:\s*'),('top',r'Same top p:\s*')]:
        if not math.isfinite(row[m]) or row[m]!=float(re.search(pat+r'([0-9.eE+-]+)',text)[1]):
            raise ValueError(f'{path}: invalid {m}')
    if name=='f16' and abs(row['kld'])>1e-4: raise ValueError('f16 base mismatch')
    if name in AP:
        cfg=load(AP[name])
        if f"encoder={cfg['encoder']}" not in text: raise ValueError('wrong encoder')
        if row['full']['bytes'] != cfg['audit']['b_per_token_predicted']: raise ValueError('wrong payload')
        if row['full']['slots'] != 512 or row['swa']['slots'] != 512: raise ValueError('unexpected cache size')
        bpw = sum(row[part]['allocated'] for part in ['full','swa'])/(512*9216)
    else:
        bpw = BPW[name]
    return dict(corpus=i,config=name,repeat=r,backend='CUDA0',bpw=bpw,
                **{m:row[m] for m in ['ppl','kld','top','seconds']},converted='converting K and V' in text)


def run(start,end):
    freeze()
    for i in range(start,end+1):
        base=OUT/'reference.kld'
        jobs=[]
        for r in REPEATS:
            # Balance order across rounds while preserving identical input tokens.
            shift=((r-1)*3+i-1)%len(NAMES)
            for n in NAMES[shift:]+NAMES[:shift]:
                dest=trial(i,n,r)
                if not dest.exists() or not dest.with_suffix('.log').exists(): jobs.append((n,r,dest))
        if not jobs: continue
        tmp=OUT/f'base-{i}.tmp'
        invoke('f16',CHUNKS,'base',text=CORPORA[i],base=tmp,log=OUT/f'base-{i}.log',strict=True)
        tmp.replace(base)
        base_hash=digest(base)
        ref=OUT/f'base-{i}.json'
        if ref.exists() and load(ref)['sha']!=base_hash: raise ValueError('different f16 reference on resume')
        save(ref,dict(sha=base_hash,corpus=i))
        for j,(name,r,dest) in enumerate(jobs,1):
            try:
                result=invoke(AP.get(name,name),CHUNKS,'kl',text=CORPORA[i],base=base,
                              log=dest.with_suffix('.log'),strict=True,paired=True)
            except NotCuda as exc:
                raise RuntimeError(f'{name} not scored: {exc}') from exc
            if dest.exists() and any(load(dest)[k]!=result[k] for k in ['ppl','kld','top']):
                raise ValueError(f'replay mismatch: {dest}')
            save(dest,dict(corpus=i,name=name,repeat=r,reference=base_hash,**result))
            audit(dest,i,name,r)
            if j%len(NAMES)==0 or j==len(jobs): print(f'corpus {i}, {j}/{len(jobs)}',flush=True)


def write_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def report():
    raw=[]
    batches={}
    for i in CORPORA:
        verify_cuda((OUT/f'base-{i}.log').read_text(encoding='utf8'))
        sha=load(OUT/f'base-{i}.json')['sha']
        for name in NAMES:
            runs=[]
            for r in REPEATS:
                path=trial(i,name,r)
                if load(path)['reference']!=sha: raise ValueError(f'wrong f16 file: {path}')
                runs.append(audit(path,i,name,r))
            raw.extend(runs)
            batch=dict(config=name,corpus=i,bpw=runs[0]['bpw'])
            for m in ('ppl','kld','top'):
                batch[m]=mean(t[m] for t in runs)
                batch[m+'_sd']=stdev(t[m] for t in runs)
            batches[name,i]=batch
    write_csv('runs.csv',raw)
    write_csv('batches.csv',list(batches.values()))
    def col(name,m): return [batches[name,i][m] for i in CORPORA]
    summary=[]
    for name in NAMES:
        if len({r['bpw'] for r in raw if r['config']==name})!=1: raise ValueError(name)
        row=dict(config=name,bpw=batches[name,1]['bpw'],n=len(CORPORA)*len(REPEATS))
        for m in ['ppl','kld','top']:
            row[m]=mean(col(name,m))
            row[m+'_between_sd']=stdev(col(name,m))
            row[m+'_max_repeat_sd']=max(col(name,m+'_sd'))
        row['ppl_vs_f16_pct']=100*(row['ppl']/mean(col('f16','ppl'))-1)
        summary.append(row)
    write_csv('summary.csv',summary)
    pairs=[]
    for name,ref in PAIRS:
        row=dict(candidate=name,reference=ref)
        for m in ['ppl','kld']:
            x,y=col(name,m),col(ref,m)
            row[m+'_pct']=100*(mean(x)/mean(y)-1)
            row[m+'_wins']=sum(a<b for a,b in zip(x,y))
        row['top_pp']=mean(col(name,'top'))-mean(col(ref,'top'))
        pairs.append(row)
    write_csv('pairs.csv',pairs)
    lines=['# Spark-X2.6-4B · AP-Pro 与常规 KV 量化 · 5 × 5 GPU 配对测试','',
           f'共 {len(raw)} 条独立进程记录，{len(NAMES)} 档 × 5 份语料 × 每份 5 遍。每份另生成一份 f16 参照。',
           '使用 ap_frontier 最终导出的三份 profile，均匀档 K/V 同型。RTX 5060 Laptop，CUDA0，FA on，whole tiles，c512/b512，8 chunks，每次同时读 Mean PPL(Q)、Mean KLD、Same top p。逐次核验 37/37 层、KV 和调度分段。IQ4_NL 在本构建缺少 CUDA FA，按要求跳过。',
           'PPL/KLD 为 25 次等权算术平均；先算 5 个批均值，再算跨批样本标准差。相对变化为均值之比减一。全 KV bpw 计入 9 个全注意力层与 27 个滑窗层；AP 取分配器字节，常规档按块格式计算。只比较质量，不推断速度。',
           '语料为 suite10/corpus01–05，前三份参与过候选选择。重复运行用于检查稳定性，不能当成 25 份独立语料。', '',
           '|配置|全 KV bpw|PPL ↓|相对 f16|跨批 SD|KLD ↓|Same top ↑|','|:--|--:|--:|--:|--:|--:|--:|']
    for s in summary:
        lines.append('|{config}|{bpw:.5f}|{ppl:.6f}|{ppl_vs_f16_pct:+.3f}%|{ppl_between_sd:.4f}|{kld:.6f}|{top:.3f}%|'.format(**s))
    lines+=['','## 按语料配对','', '括号为候选更低的语料数。位宽不同的比较反映取舍。','',
            '|候选|对照|PPL 变化|KLD 变化|Same top 差 (pp)|','|:--|:--|--:|--:|--:|']
    for p in pairs:
        lines.append('|{candidate}|{reference}|{ppl_pct:+.2f}% ({ppl_wins}/5)|{kld_pct:+.2f}% ({kld_wins}/5)|{top_pp:+.3f}|'.format(**p))
    lines+=['','## AP 逐份相对常规档','',
            '04、05 未参与上一轮 3×3 候选选择，但同属原语料池，不是独立外部测试。正数表示对应指标升高。','',
            '|语料|候选|对照|PPL 变化|KLD 变化|','|:--|:--|:--|--:|--:|']
    for n,ref in PAIRS[:3]:
        for label,indices in [(f'{i:02d}',[i]) for i in CORPORA]+[('04–05',[4,5])]:
            def avg(cfg,m): return mean(batches[cfg,i][m] for i in indices)
            dp,dk=[100*(avg(n,m)/avg(ref,m)-1) for m in ('ppl','kld')]
            lines.append(f'|{label}|{n}|{ref}|{dp:+.2f}%|{dk:+.2f}%|')
    lines+=['','## 重复性与复现','',
            '最大批内标准差：PPL %.8f，KLD %.8f。'%(max(s['ppl_max_repeat_sd'] for s in summary),max(s['kld_max_repeat_sd'] for s in summary)),
            '日志中报告 GPU 内临时转换至 f16 的配置：'+(', '.join(sorted({r['config'] for r in raw if r['converted']})) or '无')+'。',
            '原始记录 `runs.csv`，分批统计 `batches.csv`，汇总 `summary.csv`，配对 `pairs.csv`，输入摘要 `inputs.json`。',
            '从工作区根目录执行 `python _ppl/ap_compare5.py run` 续跑，`python _ppl/ap_compare5.py report` 校验和汇总。']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cmd',choices=['run','report'])
    parser.add_argument('--start',type=int,choices=CORPORA,default=1)
    parser.add_argument('--end',type=int,choices=CORPORA,default=5)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.cmd=='run': run(args.start,args.end)
    else: report()
