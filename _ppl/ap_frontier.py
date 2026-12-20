"""Small, CUDA-only AP-Pro search. Calibration may not read the evaluation scores."""
import csv
import math
import random
import statistics as st
import sys

from ap_lab import BIN, LAYERS, MODEL, OUT, ROOT, TEXT, TIERS, digest, invoke, save, verify_cuda
from ap_fixed import CORPORA, LAB as OLD, REPS, SUITE, load

LAB = ROOT/'ap_frontier'
# Full-attention bytes/slot, SWA bytes/slot, uniform reference.
LIMITS = {'ori': (14976,44928,'ori'), 'rat': (10368,31104,'rat'), 'vem': (7808,24192,'ina')}


def relax(states, target):
    """Soft assignment with tangent projection and a cost-axis retraction, then exact DP.

    The loss is a sensitivity proxy, not a differentiable transformer forward pass.
    Costs are 32-byte steps relative to ORI/ORI. One state is chosen per layer.
    """
    rng = random.Random(20261219)
    costs = [s[0] for layer in states for s in layer]
    losses = [s[1] for layer in states for s in layer]
    groups = []
    start = 0
    for layer in states:
        groups.append(range(start, start+len(layer)))
        start += len(layer)
    z = [0.]*start

    def probs(logits, shift, temp):
        p = [0.]*start
        for group in groups:
            a = [(logits[j]+shift*costs[j])/temp for j in group]
            top = max(a)
            exp = [math.exp(x-top) for x in a]
            total = sum(exp)
            for j,e in zip(group,exp): p[j] = e/total
        return p

    def project(logits,temp):
        lo,hi = -64.,64.
        for _ in range(50):
            mid = (lo+hi)/2
            p = probs(logits,mid,temp)
            if sum(c*x for c,x in zip(costs,p)) < target: lo = mid
            else: hi = mid
        return [x+mid*c for x,c in zip(logits,costs)]

    def gradient(p,values,temp):
        g = [0.]*start
        for group in groups:
            mean = sum(p[j]*values[j] for j in group)
            for j in group: g[j] = p[j]*(values[j]-mean)/temp
        return g

    residuals = []
    for step in range(40):
        temp = 1.2*(0.25/1.2)**(step/39)
        z = project(z,temp)
        p = probs(z,0,temp)
        residuals.append(abs(sum(c*x for c,x in zip(costs,p))-target))
        noisy = [x-.25*temp*math.log(-math.log(max(1e-12,rng.random()))) for x in z]
        g = gradient(probs(noisy,0,temp),losses,temp)
        normal = gradient(p,costs,temp)
        coeff = sum(x*y for x,y in zip(g,normal))/max(1e-15,sum(x*x for x in normal))
        z = project([x-.18*(y-coeff*n) for x,y,n in zip(z,g,normal)],temp)
    if max(residuals)>1e-6: raise ValueError('expected cost drift')
    # Log probability is not additive in bytes; project onto an exactly feasible hard recipe.
    best = {0:(0.,())}
    for group in groups:
        nxt = {}
        for used,(score,plan) in best.items():
            for j in group:
                cost = used+costs[j]
                choice = (score+z[j],plan+(j-group.start,))
                if cost not in nxt or choice>nxt[cost]: nxt[cost]=choice
        best=nxt
    return best[target][1], max(residuals)


def ori_plan():
    # Enumerate only native CUDA pairs. 4 heads per layer, no extra alignment bytes.
    runs=load(OUT/'sens_ori.json')['runs']
    def rank(i,u,t):
        a=[runs[f'{j}:{u}:{t}']['dkld'] for j in LAYERS]
        return sum(x<runs[f'{i}:{u}:{t}']['dkld'] for x in a)/8
    states=[]
    for il in LAYERS:
        # Start with ORI/VER. Spend the slack first on V, then on sensitive K.
        k=rank(il,5,4)
        v=rank(il,4,3)
        states.append([(-4, .35+v, 'ori','ver'),(0,0.,'ori','ori'),(4,-.85*k,'kia','ori')])
    plan,residual=relax(states,0)
    layers={}
    for il,options,index in zip(LAYERS,states,plan):
        _,_,k,v=options[index]
        layers[str(il)]={'k_groups':[dict(heads=list(range(4)),type=k)],'v_type':v}
    return layers,residual


def make(tag, variant):
    cap,swa,_=LIMITS[tag]
    doc=load(OLD/f'{tag}.json')
    doc['budget']=dict(b_eff_max=cap/2304,b_per_token_max=cap)
    doc['encoder']='cuda_ls_v1' if variant in ('ls','rot') else 'cuda_cd_v2'
    doc['v_rotation']=256 if variant in ('mix','rot') else 64
    if tag=='ori':
        doc['layers'],residual=ori_plan()
        doc['solver']=dict(seed=20261219,max_expected_cost_error=residual)
        doc['granularity']['k']='layer'
    used=0
    for layer in doc['layers'].values():
        v=TIERS.index(layer['v_type'])
        for g in layer['k_groups']:
            k=TIERS.index(g['type'])
            if k-v not in (0,1): raise ValueError('non-native pair')
            used+=32*len(g['heads'])*(5+k+v)
    if used!=cap: raise ValueError((tag,used,cap))
    doc['audit']=dict(b_per_token_predicted=used,b_eff_predicted=used/2304,swa_per_token=swa)
    return doc


def measure(cfg,text,base,log,tag):
    row=invoke(cfg,8,'kl',text=text,base=base,strict=True,log=log,paired=True)
    if isinstance(cfg,str): return row
    doc=load(cfg)
    s=log.read_text(encoding='utf8')
    if f"encoder={doc['encoder']}" not in s or 'converting K and V' in s:
        raise ValueError('unexpected encoder or vector fallback')
    cap,swa,_=LIMITS[tag]
    for part,limit in [('full',cap),('swa',swa)]:
        actual=row[part]['allocated']/row[part]['slots']
        if actual>limit or row[part]['bytes']!=(doc['audit']['b_per_token_predicted'] if part=='full' else swa):
            raise ValueError((cfg,part,actual,limit))
    return row


def freeze():
    paths=[MODEL,TEXT, *[BIN/n for n in ('llama.dll','ggml-cuda.dll','llama-perplexity.exe','llama-perplexity-impl.dll','llama-common.dll')],
           OUT/'sens_ori.json',*[OLD/f'{t}.json' for t in LIMITS],*[SUITE/f'corpus{i:02}.txt' for i in CORPORA]]
    hashes={str(p):digest(p) for p in paths}
    for t in LIMITS:
        d=load(OLD/f'{t}.json')
        if (d['model_hash'],d['calib_hash'])!=(hashes[str(MODEL)],hashes[str(TEXT)]): raise ValueError('wrong model/corpus')
    manifest=LAB/'inputs.json'
    if manifest.exists() and load(manifest)!=hashes: raise ValueError('inputs changed; use a fresh directory')
    save(manifest,hashes)


def screen():
    freeze()
    base=LAB/'screen.kld'
    saved=LAB/'screen.json'
    prior=load(saved) if saved.exists() else {}
    if not base.exists() or not prior:
        invoke('f16',8,'base',text=TEXT,base=base,strict=True,log=LAB/'screen-base.log')
    record={}
    for tag in LIMITS:
        options={}
        for variant in ['ls','cd','mix','rot']:
            name=f'{tag}-{variant}'
            path=LAB/f'{name}.json'
            doc=make(tag,variant)
            if variant in prior.get(tag,{}).get('options',{}) and path.exists() and load(path)==doc:
                verify_cuda((LAB/f'{name}.log').read_text(encoding='utf8'))
                options[variant]=prior[tag]['options'][variant]
                continue
            if (LAB/'1-ori-new-1.json').exists(): raise ValueError('screen frozen; choose a fresh directory')
            save(path,doc)
            row=measure(path,TEXT,base,LAB/f'{name}.log',tag)
            options[variant]=row
            print(name,row['ppl'],row['kld'],row['top'],flush=True)
        # Screen before looking at the three paired evaluation slices.
        floor=min(x['ppl'] for x in options.values())
        winner=min((k for k,v in options.items() if v['ppl']<=1.01*floor),key=lambda k: options[k]['kld'])
        path=LAB/f'{tag}-{winner}.json'
        record[tag]=dict(winner=winner,sha=digest(path),options=options)
        print('selected',tag,winner,flush=True)
    save(saved,record)


def control(tag):
    # Remove the mixed layers for ORI. At the other two rates keep the
    # allocation fixed and isolate code refinement from the V transform.
    if tag!='ori': return make(tag,'cd')
    doc=make(tag,'ls')
    doc.pop('solver')
    doc['layers']={str(il):dict(k_groups=[dict(heads=list(range(4)),type='ori')],v_type='ori') for il in LAYERS}
    return doc


def small(controls=False):
    freeze()
    record=load(LAB/'screen.json')
    for i in CORPORA:
        text=SUITE/f'corpus{i:02}.txt'
        base=LAB/f'base-{i}.kld'
        tasks=[]
        for tag,(_,_,anchor) in LIMITS.items():
            selected=LAB/f"{tag}-{record[tag]['winner']}.json"
            if digest(selected)!=record[tag]['sha']: raise ValueError('recipe changed')
            roles=[('uniform',anchor),('fixed',OLD/f'{tag}.json')]
            if load(selected)!=dict(load(OLD/f'{tag}.json'),v_rotation=64):
                roles.append(('new',selected))
            if controls:
                path=LAB/f'{tag}-control.json'
                doc=control(tag)
                if path.exists() and load(path)!=doc: raise ValueError('control changed')
                save(path,doc)
                roles=[('control',path)]
            for role,cfg in roles:
                for r in range(1,REPS+1):
                    dest=LAB/f'{i}-{tag}-{role}-{r}.json'
                    if not dest.exists(): tasks.append((tag,role,cfg,r,dest))
        if not tasks: continue
        if not controls or not base.exists():
            invoke('f16',8,'base',text=text,base=base,strict=True,log=LAB/f'base-{i}.log')
        verify_cuda((LAB/f'base-{i}.log').read_text(encoding='utf8'))
        for tag,role,cfg,r,path in tasks:
            row=measure(cfg,text,base,path.with_suffix('.log'),tag)
            save(path,dict(tag=tag,role=role,corpus=i,rep=r,**row))
            if r==REPS: print(i,tag,role,row['ppl'],row['kld'],flush=True)


def report():
    record=load(LAB/'screen.json')
    rows=[]
    picks={}
    lines=['# AP-Pro · 预算与编码器配对小测','',
           'Spark-X2.6-4B，c512/b512，固定 CUDA whole tiles。先用 corpus.txt 的 8 chunks 选候选，再对 corpus01–03 每份独立运行 3 次；PPL(Q) 和 KLD 都取同一轮 8 chunks。三份均为既有语料切片，非独立外部验证。',
            'uniform = 均匀 ORI/RAT/INA；fixed = 上轮 ap_fixed；new = 校准选出；control = 看到小测后补的探索对照（ORI 全层同型 + LS，RAT/VEM 仅改离散码字）。均匀档按块大小计算，其余按分配器含对齐字节。', '',
           '|档位|版本|全注意力 bpw|全 KV bpw|PPL(Q)|KLD|Same top p|','|---|---|---:|---:|---:|---:|---:|']
    comparisons=[]
    for tag,(_,_,anchor) in LIMITS.items():
        vals={}
        roles=['uniform','fixed','new']
        if (LAB/f'{tag}-control.json').exists(): roles.append('control')
        for role in roles:
            selected=LAB/f"{tag}-{record[tag]['winner']}.json"
            if role=='new' and load(selected)==dict(load(OLD/f'{tag}.json'),v_rotation=64):
                vals[role]=vals['fixed']
                lines.append(f'|{tag}|沿用 fixed（配方相同，未另跑）|—|—|—|—|—|')
                continue
            a=[]
            for i in CORPORA:
                runs=[]
                for r in range(1,REPS+1):
                    path=LAB/f'{i}-{tag}-{role}-{r}.json'
                    verify_cuda(path.with_suffix('.log').read_text(encoding='utf8'))
                    run=load(path)
                    if (run['tag'],run['role'],run['corpus'],run['rep'])!=(tag,role,i,r):
                        raise ValueError(f'wrong trial identity: {path}')
                    runs.append(run)
                b=dict(tag=tag,role=role,corpus=i)
                for metric in ['ppl','kld','top']:
                    b[metric]=st.mean(x[metric] for x in runs)
                    b[metric+'_sd']=st.stdev(x[metric] for x in runs)
                if role=='uniform': full=swa=2.5+TIERS.index(anchor)
                else:
                    full,swa=[runs[0][part]['allocated']/runs[0][part]['slots']/n for part,n in [('full',2304),('swa',6912)]]
                b.update(full_bpw=full,total_bpw=(full+3*swa)/4)
                a.append(b); rows.append(b)
            vals[role]=a
            ppl,kl,top=[st.mean(x[k] for x in a) for k in ['ppl','kld','top']]
            label=role if role!='new' else 'new-'+record[tag]['winner']
            lines.append(f'|{tag}|{label}|{full:.5f}|{b["total_bpw"]:.5f}|{ppl:.6f}|{kl:.6f}|{top:.3f}%|')
        for candidate in roles[2:]:
            for ref in ['fixed','uniform']:
                if vals[candidate] is vals[ref]: continue
                cells=[]
                for m in ['ppl','kld']:
                    x=[r[m] for r in vals[candidate]]; y=[r[m] for r in vals[ref]]
                    cells.append(f'{100*(st.mean(x)/st.mean(y)-1):+.2f}% ({sum(a<b for a,b in zip(x,y))}/3)')
                comparisons.append(f'|{tag}-{candidate}|{ref}|'+ '|'.join(cells)+'|')
        # Only prefer a candidate over the incumbent within the 1% PPL tolerance.
        def avg(role,metric): return st.mean(x[metric] for x in vals[role])
        feasible=[role for role in roles[1:] if avg(role,'ppl') <= 1.01*avg('fixed','ppl')]
        pick=min(feasible,key=lambda r:avg(r,'kld'))
        src={'fixed':OLD/f'{tag}.json','new':selected,'control':LAB/f'{tag}-control.json'}[pick]
        if pick=='fixed' and digest(src)!=load(LAB/'inputs.json')[str(src)]: raise ValueError('incumbent changed')
        if pick=='new' and digest(src)!=record[tag]['sha']: raise ValueError('candidate changed')
        if pick=='control' and load(src)!=control(tag): raise ValueError('control changed')
        out=LAB/f'ap_{tag}_pro.json'
        save(out,load(src))
        if digest(out)!=digest(src): raise ValueError('export changed the measured recipe')
        picks[tag]=dict(role=pick,profile=out.name,sha=digest(out),ppl=avg(pick,'ppl'),kld=avg(pick,'kld'),
                        full_bpw=vals[pick][0]['full_bpw'],total_bpw=vals[pick][0]['total_bpw'])
    save(LAB/'candidates.json',picks)
    lines+=['','|新候选|对照|PPL 变化（更低份数）|KLD 变化（更低份数）|','|---|---|---:|---:|',*comparisons,
            '', '变化率为均值之比减一。批内 PPL、KLD 最大 SD 分别为 %.8f、%.8f。'%(max(r['ppl_sd'] for r in rows),max(r['kld_sd'] for r in rows)),
            '复现：在工作区根目录依次执行 `python _ppl/ap_frontier.py screen`、`python _ppl/ap_frontier.py small`、`python _ppl/ap_frontier.py control` 和 `python _ppl/ap_frontier.py report`。']
    lines+=['','## 试用配方（非发布验收）','',
            '在相对 fixed 平均 PPL 回退不超过 1% 的候选中，取平均 KLD 最小者；control 为事后探索，尚需独立验证。',
            *[f"- `{v['profile']}`：{v['role']}，全 KV {v['total_bpw']:.5f} bpw，PPL {v['ppl']:.6f}，KLD {v['kld']:.6f}。" for v in picks.values()]]
    with (LAB/'paired.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    (LAB/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))


if __name__=='__main__':
    LAB.mkdir(exist_ok=True)
    {'screen':screen,'small':small,'control':lambda:small(True),'report':report}[sys.argv[1]]()
