"""Ten paired batches. Resume only when binaries, corpus, model and profiles match."""
import csv, json, statistics as st, sys, time
from ap_lab import BIN, MODEL, ROOT, OUT, digest, invoke, save, NotCuda, GPU_FLAGS, verify_cuda, test_key

SUITE = ROOT/'suite10'
DATA = SUITE/'cuda_only'
NAMES = ['f16','q8_0','q5_1','q5_0','q4_1','q4_0','bll','kia','ori','ver','rat','ina','vem','fin',
         'ap_ori_pro','ap_rat_pro','ap_vem_pro','ap_ori_pro_refined','ap_rat_pro_layer','ap_vem_pro_refined']
ANCHOR = {'ap_ori_pro_refined':'ori','ap_rat_pro_layer':'rat','ap_vem_pro_refined':'ina',
          'rat':'q4_0','ver':'q5_0','bll':'q8_0','ori':'q5_1'}
SKIP=DATA/'skipped.json'
def skipped():
    return json.loads(SKIP.read_text(encoding='utf8')) if SKIP.exists() else {'iq4_nl':'当前 CUDA FA 类型白名单不支持'}
FIELDS = ['corpus','config','mode','repeat','backend','ppl','kld','top','seconds','full_B','swa_B']
CSV = DATA/'runs.csv'

def read_rows():
    rows = {}
    if CSV.exists():
        with CSV.open(encoding='utf8',newline='') as f:
            for r in csv.DictReader(f):
                k = (int(r['corpus']), r['config'], r['mode'], int(r['repeat']))
                if k in rows or not r[r['mode']] or r['backend']!='CUDA0': raise ValueError(k)
                rows[k] = r
    return rows

def run(lo,hi):
    DATA.mkdir(exist_ok=True)
    profiles={n:OUT/(n+'.json') for n in NAMES if n.endswith(('_refined','_layer'))}
    texts={i:SUITE/f'corpus{i:02d}.txt' for i in range(1,11)}
    paths=[MODEL,*texts.values(),*profiles.values(),*(BIN/f for f in ['llama-perplexity.exe','llama-perplexity-impl.dll','llama.dll','ggml-cuda.dll','ggml-cpu.dll','llama-common.dll'])]
    hashes={str(p):digest(p) for p in paths}
    hashes['protocol']=[GPU_FLAGS,'whole-tiles','c512-b512','ppl16x5','kl8']
    for path in profiles.values():
        if json.loads(path.read_text())['model_hash']!=hashes[str(MODEL)]: raise ValueError(path)
    manifest=DATA/'inputs.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != hashes: raise ValueError('inputs changed; use a new output directory')
    else: save(manifest,hashes)
    done=read_rows()
    skip=skipped()
    save(SKIP,skip)
    fresh=not CSV.exists()
    with CSV.open('a',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if fresh: w.writeheader()
        for i in range(lo,hi+1):
            base=DATA/'base-gpu.kld'
            if not (DATA/f'base-{i}-gpu.log').exists() or any((i,n,'kld',1) not in done or not (DATA/f'{i:02d}-{n}-kld-1.log').exists() for n in NAMES if n not in skip):
                invoke('f16',8,'base',False,texts[i],base,DATA/f'base-{i}-gpu.log',strict=True)
            for n in NAMES:
                if n in skip: continue
                try:
                    cfg=profiles.get(n,n)
                    for mode,count in [('ppl',5),('kld',1)]:
                        for r in range(1,count+1):
                            k=(i,n,mode,r)
                            log=DATA/f'{i:02d}-{n}-{mode}-{r}.log'
                            if k in done and log.exists(): continue
                            result=invoke(cfg,16 if mode=='ppl' else 8,'ppl' if mode=='ppl' else 'kl',False,texts[i],base,log,strict=True)
                            if k in done:
                                if float(done[k][mode])!=result[mode]:
                                    log.rename(log.with_suffix('.mismatch'))
                                    raise ValueError(('replay mismatch',k))
                                print('verified replay',k,flush=True)
                                continue
                            for kind in ['full','swa']:
                                if kind in result:
                                    audit=result.pop(kind)
                                    result[kind+'_B']=audit['allocated']/audit['slots']
                            if mode=='kld' and n=='f16' and abs(result['kld'])>1e-4: raise ValueError(result)
                            row=dict(corpus=i,config=n,mode=mode,repeat=r,backend='CUDA0',**result)
                            w.writerow(row)
                            f.flush()
                            done[k]=row
                except NotCuda as exc:
                    if n=='f16': raise
                    skip[n]=str(exc)
                    save(SKIP,skip)
                    print('skip',n,exc,flush=True)
            print('batch',i,'done; total',len(done),flush=True)

def report():
    skip=skipped()
    ALL=[n for n in NAMES if n not in skip]
    rows={k:r for k,r in read_rows().items() if k[1] in ALL}
    if len(rows)!=10*len(ALL)*6: raise ValueError(f'incomplete: {len(rows)}')
    conversions=set()
    for i,n,mode,r in rows:
        log=(DATA/f'{i:02d}-{n}-{mode}-{r}.log').read_text(encoding='utf8')
        verify_cuda(log)
        if 'converting K and V to f16' in log: conversions.add(n)
    for i in range(1,11): verify_cuda((DATA/f'base-{i}-gpu.log').read_text(encoding='utf8'))
    def val(i,n,mode,r=1): return float(rows[i,n,mode,r][mode])
    batches={}
    summary=[]
    for n in ALL:
        for i in range(1,11):
            p=[val(i,n,'ppl',r) for r in range(1,6)]
            batches[i,n] = dict(config=n,corpus=i,ppl=st.mean(p),repeat_sd=st.stdev(p),kld=val(i,n,'kld'),top=float(rows[i,n,'kld',1]['top']))
    def col(n,metric): return [batches[i,n][metric] for i in range(1,11)]
    def pct(n,ref): return [100*(x/y-1) for x,y in zip(col(n,'ppl'),col(ref,'ppl'))]
    for n in ALL:
        p=col(n,'ppl'); kl=col(n,'kld'); ref='f16'
        rel=pct(n,ref)
        summary.append(dict(config=n,ppl=st.mean(p),corpus_sd=st.stdev(p),max_repeat_sd=max(col(n,'repeat_sd')),
                            vs_f16_pct=st.mean(rel),paired_sd=st.stdev(rel),kld=st.mean(kl),kld_sd=st.stdev(kl),top=st.mean(col(n,'top'))))
    for name,items in [('batches',list(batches.values())),('summary',summary)]:
        with (DATA/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=items[0]); w.writeheader(); w.writerows(items)
    lines=['# Spark-X2.6-4B · 十语料配对评测','',
           'c512 / b512，FA on，固定 CUDA whole tiles。每档 10 份语料，每份 PPL 16 chunks 独立运行 5 次，KLD 8 chunks 对同后端 f16 每份 1 次。每次检查 37/37 层、KV 缓存、计算图分段均在 CUDA0。',
           '跳过：'+'；'.join(f'`{n}`（{why}）' for n,why in skip.items()),
           'PPL 为 50 次等权算术均值，SD 按 10 个批均值计算；相对变化先在每份语料上除以同后端 f16，再平均。重复次数不等于独立样本数。语料由本地文档、代码及旧语料混合，可能与校准语料重叠，不能视作独立外部验证。',
           f'带 `_refined` 或 `_layer` 后缀的是新 profile，其余 AP 名称为旧 `-ap` 回退配方。共 {len(ALL)} 档：{50*len(ALL)} 次 PPL、{10*len(ALL)} 次 KLD。', '',
           '|档位|PPL ↓|跨批 SD|最大批内 SD|相对 f16|Mean KLD ↓|Same top p ↑|','|:--|--:|--:|--:|--:|--:|--:|']
    for x in summary:
        lines.append('|{config}|{ppl:.5f}|{corpus_sd:.4f}|{max_repeat_sd:.6f}|{vs_f16_pct:+.3f}%|{kld:.6f}|{top:.3f}%|'.format(**x))
    lines+=['','## 配对比较','', '负数表示左侧更低。胜出批数只计严格较低的批次，不代表显著性；不同位宽、不同后端的数据仅供参考。', '',
            '|候选|对照|PPL 相对变化|PPL 更低批数|KLD 差|KLD 更低批数|','|:--|:--|--:|--:|--:|--:|']
    for n,ref in list(ANCHOR.items())+[(n,n.rsplit('_',1)[0]) for n in NAMES[-3:]]:
        if n not in ALL or ref not in ALL: continue
        d=pct(n,ref); k=[x-y for x,y in zip(col(n,'kld'),col(ref,'kld'))]
        lines.append(f'|{n}|{ref}|{st.mean(d):+.3f}%|{sum(x<0 for x in d)}/10|{st.mean(k):+.6f}|{sum(x<0 for x in k)}/10|')
    lines+=['','## CUDA 缓存审计','',
            '以下配置的日志报告向量内核缺少混合类型组合、在 GPU 上临时转为 f16：'+', '.join(sorted(conversions))+'。该表只能用于质量对比，不能证明压缩态直读或吞吐提升。',
            '按分配器实际字节除以槽数，含对齐。仅计 KV buffer，不含权重和计算工作区。c512 时两套缓存槽数相同，长上下文下需按各自槽数分别计算。', '',
            '|配置|全注意力 B/token|滑窗 B/token|合计 B/token|相对同档均匀 KV|','|:--|--:|--:|--:|--:|']
    for n,anchor_bytes in zip(NAMES[-3:],[14976,10368,8064]):
        if n not in ALL: continue
        footprints={(float(v['full_B']),float(v['swa_B'])) for k,v in rows.items() if k[1]==n}
        if len(footprints)!=1: raise ValueError(footprints)
        full,swa=footprints.pop()
        lines.append(f'|{n}|{full:g}|{swa:g}|{full+swa:g}|{100*((full+swa)/(4*anchor_bytes)-1):+.2f}%|')
    lines+=['','## 复现','', '从工作区根目录运行；输入文件和二进制 SHA-256 见 `inputs.json`，按配置、语料、重复序号续跑。',
            '```powershell','python _ppl/compare_ap.py 1 10','python _ppl/compare_ap.py report','```']
    (DATA/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))

def checks():
    path=DATA/'retrieval.json'
    keys=json.loads(path.read_text()) if path.exists() else {}
    for n in NAMES[-3:]:
        for name in [ANCHOR[n],n]:
            cfg=OUT/f'{name}.json' if n==name else name
            entries=keys.setdefault(name,[])
            try:
                for key in [42831,50279,31685,75304,89142]:
                    for d in [5,50]:
                        if any(k['key']==key and k['depth']==d for k in entries): continue
                        entries.append(test_key(cfg,key,d,strict=True))
                        save(path,keys)
            except NotCuda as exc: print('skip',name,exc,flush=True)
            print(name,sum(k['hit'] for k in entries),len(entries),flush=True)

def stress():
    for n in NAMES[-3:]:
        start=time.monotonic()
        runs=[]
        while time.monotonic()-start<1800:
            text=SUITE/f'corpus{len(runs)%10+1:02d}.txt'
            try:
                row=invoke(OUT/f'{n}.json',16,text=text,strict=True,slots=2,log=DATA/f'{n}-two-slots.log')
            except NotCuda as exc:
                print('skip',n,exc,flush=True)
                break
            runs.append(dict(corpus=text.name,**row))
            save(DATA/f'{n}-two-slots.json',dict(elapsed=time.monotonic()-start,runs=runs))
        print(n,'2 slots',len(runs),'runs',round(time.monotonic()-start,1),'s',flush=True)

if __name__=='__main__':
    if sys.argv[1:] == ['report']: report()
    elif sys.argv[1:] == ['keys']: checks()
    elif sys.argv[1:] == ['stress']: stress()
    else: run(*map(int,sys.argv[1:]))
