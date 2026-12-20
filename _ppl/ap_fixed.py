"""Fixed-payload AP search and three-corpus paired CUDA checks (Spark 4B)."""
import csv
import itertools
import json
import statistics as st
import sys

from ap_lab import BIN, LAYERS, MODEL, OUT, ROOT, SPECS, TEXT, TIERS, digest, invoke, profile_layers, save, verify_cuda

LAB = ROOT / 'ap_fixed'
SUITE = ROOT / 'suite10'
PREVIOUS = {'ori':'ap_ori_pro_refined', 'rat':'ap_rat_pro_layer', 'vem':'ap_vem_pro_refined'}
CORPORA = (1, 2, 3)
REPS = 3


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def solve(tag, old):
    """Multiple-choice knapsack over complete legal layer states, in units of 32 B."""
    anchor, kmin, vmin, hi, _, _ = SPECS[tag]
    data = load(OUT / f'sens_{tag}.json')
    for key in ['model_hash','calib_hash']:
        if data['meta'][key] != old[key]:
            raise ValueError(f'{tag}: incompatible sensitivity matrix')
    runs = data['runs']
    target = old['audit']['b_per_token_predicted']
    if target % 32: raise ValueError('payload is not representable')
    # Do not turn a negative two-chunk delta into a reward for discarding precision.
    # Shrink noisy per-unit ranks toward the common rate-distortion curve.
    def loss(il, unit, q):
        if q == hi: return 0.
        # For VEM the decision is INA -> VEM, not RAT -> VEM. A cheap first
        # step can otherwise hide a very expensive second step on the same layer.
        def penalty(j):
            cost = runs[f'{j}:{unit}:{q}']['dkld']
            if q == 0: cost -= runs[f'{j}:{unit}:1']['dkld']
            return cost
        samples = [penalty(j) for j in LAYERS]
        delta = penalty(il)
        rank = sum(x < delta for x in samples)/(len(samples)-1)
        return (0.75 + 0.5*rank)*(4.0**(anchor-q)-4.0**(anchor-hi))

    # RAT already uses its entire budget; splitting a layer adds alignment bytes.
    max_groups = 1 if old['audit']['b_per_token_measured'] == target else 2
    dp = {0: (0., 0, ())}
    for il in LAYERS:
        choices = {}
        for v in range(vmin,hi+1):
            for ks in itertools.product(range(max(kmin,v),min(hi,v+1)+1),repeat=4):
                groups = 1+sum(a!=b for a,b in zip(ks,ks[1:]))
                if groups > max_groups: continue
                units = 20 + sum(ks) + 4*v
                k_loss = sum(loss(il,h,k) for h,k in enumerate(ks))
                if groups == 1: k_loss = .5*k_loss + 2*loss(il,5,ks[0])
                score = k_loss + 4*loss(il,4,v) + .05*(groups-1)
                item = (score,groups,ks+(v,))
                if units not in choices or item < choices[units]: choices[units] = item
        nxt = {}
        for used,(score,groups,rows) in dp.items():
            for cost,(s,g,row) in choices.items():
                total = used+cost
                if total > target//32: continue
                item = (score+s,groups+g,rows+(row,))
                if total not in nxt or item < nxt[total]: nxt[total] = item
        dp = nxt
    score, groups, rows = dp[target//32]
    layers = profile_layers(dict(zip(LAYERS,rows)))
    for il, row in zip(LAYERS,rows):
        if row[-1] == 0:
            delta = runs[f'{il}:4:0']['dkld']
            layers[str(il)].update(v_reviewed=True,v_delta_kld=delta,v_step_kld=delta-runs[f'{il}:4:1']['dkld'])
    return dict(old, layers=layers, encoder='cuda_ls_v1', granularity=dict(k='head_group' if groups>9 else 'layer',v='layer'),
                audit=dict(b_per_token_predicted=target,b_eff_predicted=target/2304,proxy_score=score,groups=groups))


def generate():
    model_hash,calib_hash = digest(MODEL),digest(TEXT)
    for tag,name in PREVIOUS.items():
        old = load(OUT / (name+'.json'))
        if old['model_hash'] != model_hash or old['calib_hash'] != calib_hash: raise ValueError('data changed')
        candidate = solve(tag,old)
        output = LAB/f'{tag}.json'
        if (LAB/'inputs.json').exists() and output.exists() and load(output) != candidate:
            raise ValueError('experiment frozen: use a fresh LAB directory for different candidates')
        save(output,candidate)
        print(tag,candidate['audit'],[(i,[g['type'] for g in l['k_groups']],l['v_type']) for i,l in candidate['layers'].items()])


def small():
    paths = [MODEL, *(BIN/name for name in ['llama.dll','ggml-cuda.dll','llama-perplexity.exe','llama-perplexity-impl.dll','llama-common.dll']),
             *(SUITE/f'corpus{i:02}.txt' for i in CORPORA), *(LAB/f'{t}.json' for t in PREVIOUS),
             *(OUT/(n+'.json') for n in PREVIOUS.values())]
    inputs = {str(path):digest(path) for path in paths}
    manifest = LAB/'inputs.json'
    if manifest.exists() and load(manifest)!=inputs: raise ValueError('inputs changed: select a new experiment directory')
    save(manifest,inputs)
    for i in CORPORA:
        text = SUITE/f'corpus{i:02}.txt'
        base = LAB/f'base-{i}.kld'
        jobs = []
        for tag,name in PREVIOUS.items():
            anchor=TIERS[SPECS[tag][0]]
            for role,cfg in [('uniform',anchor),('previous',OUT/(name+'.json')),('fixed',LAB/f'{tag}.json')]:
                for rep in range(1,REPS+1):
                    path=LAB/f'{i}-{tag}-{role}-{rep}.json'
                    if not path.exists(): jobs.append((tag,role,cfg,rep,path))
        if not jobs: continue
        invoke('f16',8,'base',text=text,base=base,strict=True,log=LAB/f'base-{i}.log')
        for tag,role,cfg,rep,path in jobs:
            # Read PPL(Q) and KL on the very same scored tokens in one pass.
            row=invoke(cfg,8,'kl',text=text,base=base,strict=True,log=path.with_suffix('.log'),paired=True)
            if role=='fixed':
                spec=load(cfg)
                old=load(OUT/(PREVIOUS[tag]+'.json'))['audit']
                assert row['full']['bytes']==old['b_per_token_predicted']
                assert row['full']['allocated']/row['full']['slots'] <= old['b_per_token_measured']
                assert row['full']['groups']==spec['audit']['groups']
                assert row['swa']['bytes']==old['probe']['swa']['bytes']
                assert 'encoder=cuda_ls_v1' in path.with_suffix('.log').read_text(encoding='utf8')
            save(path,dict(row,tag=tag,role=role,corpus=i,rep=rep))
            if rep==REPS: print(i,tag,role,row['ppl'],row['kld'],flush=True)


def report():
    rows=[]
    for tag in PREVIOUS:
        for role in ('uniform','previous','fixed'):
            for i in CORPORA:
                runs=[]
                for r in range(1,REPS+1):
                    path=LAB/f'{i}-{tag}-{role}-{r}.json'
                    verify_cuda(path.with_suffix('.log').read_text(encoding='utf8'))
                    run=load(path)
                    assert (run['tag'],run['corpus'],run['rep'],run['role'])==(tag,i,r,role)
                    runs.append(run)
                row=dict(tag=tag,role=role,corpus=i)
                for m in ('ppl','kld','top'):
                    row[m]=st.mean(r[m] for r in runs)
                    row[m+'_sd']=st.stdev(r[m] for r in runs)
                if role!='uniform':
                    for key in ['full','swa']:
                        row[key]=st.mean(r[key]['allocated']/r[key]['slots'] for r in runs)
                rows.append(row)
    with (LAB/'paired.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[-1]); w.writeheader(); w.writerows(rows)
    lines=['# AP-Pro 同字节 GPU 小测','',
           'Spark-X2.6-4B，CUDA0，`GGML_CUDA_FA_WHOLE_TILES=1`。固定 corpus01–03，c512/b512，每份 3 次，8 chunks，PPL(Q) 和 Mean KLD 由同一轮对 f16 的比较输出。不要与 16 chunks 的 PPL 排名混用。',
           '均匀档为 ORI、RAT、INA。previous 按上轮十语料入选配方，fixed 为本轮试验。均匀档字节为块格式计算值，profile 为分配器实值（含对齐）。', '',
           '|系列|版本|平均 PPL(Q)|平均 KLD|Same top p|全注意力 B/token|滑窗 B/token|','|---|---|---:|---:|---:|---:|---:|']
    comparisons=[]
    for tag in PREVIOUS:
        by_role={}
        for role in ('uniform','previous','fixed'):
            a=[r for r in rows if r['tag']==tag and r['role']==role]
            by_role[role]=a
            full=(SPECS[tag][0]+2.5)*2304
            lines.append(f"|{tag}|{role}|{st.mean(r['ppl'] for r in a):.6f}|{st.mean(r['kld'] for r in a):.6f}|{st.mean(r['top'] for r in a):.3f}%|{a[0].get('full',full):g}|{a[0].get('swa',3*full):g}|")
        for ref in ['previous','uniform']:
            changes=[]
            for m in ['ppl','kld']:
                x=[r[m] for r in by_role['fixed']]
                y=[r[m] for r in by_role[ref]]
                changes.append(f'{100*(st.mean(x)/st.mean(y)-1):+.2f}% ({sum(a<b for a,b in zip(x,y))}/3)')
            comparisons.append(f'|{tag}|{ref}|'+ '|'.join(changes)+'|')
    lines+=['','相对变化按两组算术均值之比计算；括号内为新方案更低的语料数。', '',
            '|系列|对照|PPL 变化|KLD 变化|','|---|---|---:|---:|',*comparisons]
    lines+=['','批内 PPL 最大 SD：%.8f；KLD 最大 SD：%.8f。三份语料来自既有十批，非独立外部验证。'%(max(r['ppl_sd'] for r in rows),max(r['kld_sd'] for r in rows)),
            '复现：在工作区根目录依次运行 `python _ppl/ap_fixed.py generate`、`python _ppl/ap_fixed.py small`、`python _ppl/ap_fixed.py report`。原始记录与调度日志按语料、档位、版本、重复序号存放。']
    (LAB/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))


if __name__=='__main__':
    LAB.mkdir(exist_ok=True)
    {'generate':generate,'small':small,'report':report}[sys.argv[1]]()
