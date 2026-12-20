"""Spark AP-Pro calibration, allocation and paired measurements. Python 3.12, no dependencies."""
from pathlib import Path
import hashlib, itertools, json, math, os, re, subprocess, sys, time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'ap_v2'
BIN = Path(os.environ.get('SEAVOW_BIN', ROOT.parent/'build/bin')).resolve()
MODEL = Path(os.environ.get('SEAVOW_SPARK', ROOT.parent/'models'/'Spark-X2.6-4B-abliterated-FIT-REFERENCE-3G-Q6_K.gguf')).resolve()
TEXT = ROOT / 'corpus.txt'
LAYERS = range(3, 36, 4)
TIERS = ['vem','ina','rat','ver','ori','kia']
# anchor, K floor, V floor, pool top, budget, acceptance KLD
SPECS = {'ori': (4,4,3,5,6.2,.00580), 'rat': (2,1,1,4,4.5,.025), 'vem': (1,1,0,2,3.4,.14696)}

def digest(path):
    with path.open('rb') as f:
        return 'sha256:' + hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf8')
    tmp.replace(path)

def table(tier, split=False):
    groups = [[0],[1,2,3]] if split else [[0,1,2,3]]
    return {str(i): {'k_groups':[{'heads':h,'type':TIERS[tier]} for h in groups], 'v_type': TIERS[tier]} for i in LAYERS}

def probe(tag, layers):
    path = OUT / 'probe.json'
    save(path,dict(schema='hrs_profile_v2',preset=f'ap_{tag}_pro',calibration=True,layers=layers))
    return path

class NotCuda(RuntimeError): pass

GPU_FLAGS=['--device','CUDA0','-fit','off','-ot','token_embd.weight=CUDA0','-v']

def verify_cuda(s):
    devices=set(re.findall(r'## SPLIT #\d+: (\S+)',s))
    if devices != {'CUDA0'} or 'offloaded 37/37 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s:
        raise NotCuda(f'CUDA0 full offload not confirmed; splits={sorted(devices)}')

def invoke(cfg, chunks, mode='ppl', cpu=False, text=TEXT, base=None, log=None, *, strict=False, slots=1, paired=False):
    args = [BIN/'llama-perplexity.exe','-m',MODEL,'-f',text,'-c','512','-b',str(512*slots),'-t','16','-ngl', '0' if cpu else '99','-fa','on','--chunks',str(chunks)]
    if isinstance(cfg, Path): args += ['-ap-profile',cfg]
    elif cfg.startswith('ap_'): args += ['-ap',cfg]
    else: args += ['-ctk',cfg,'-ctv',cfg]
    if cpu: args += ['--no-op-offload']
    if mode != 'ppl':
        base = base or OUT / f'base{chunks}.kld'
        args += ['--kl-divergence-base',base]
        if mode == 'kl': args += ['--kl-divergence']
    start = time.monotonic()
    env = dict(os.environ,GGML_CUDA_FA_WHOLE_TILES='1')
    if strict:
        if cpu: raise NotCuda('CPU requested in GPU-only run')
        args += GPU_FLAGS
        env['GGML_SCHED_DEBUG']='1'
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600,env=env)
    s = p.stdout.decode('utf8','replace')
    if log:
        if strict:
            log.write_text('\n'.join(line for line in s.splitlines() if re.search(
                r'AP_AUDIT|offloaded |KV buffer size|## SPLIT #|Final estimate|over \d+ chunks|Mean PPL\(Q\)|Mean\s+KLD|Same top p|warning|error|failed|falling back|converting K',line,re.I)),encoding='utf8')
        else: log.write_bytes(p.stdout)
    def check(ok):
        if not ok:
            (OUT/'error.log').write_bytes(p.stdout)
            raise RuntimeError(f'{cfg}: rc={p.returncode}\n{s[-1800:]}')
    check(p.returncode == 0)
    if strict: verify_cuda(s)
    row = {'seconds':round(time.monotonic()-start,3)}
    if isinstance(cfg, Path):
        for kind,n,g,cells,payload,buf in re.findall(r'AP_AUDIT cache=(\w+) layers=(\d+) groups=(\d+) slots=(\d+) payload=(\d+) allocated=(\d+)',s):
            row[kind] = dict(layers=int(n),groups=int(g),slots=int(cells),payload=int(payload),allocated=int(buf),bytes=int(payload)//int(cells))
        check(row.get('full',{}).get('layers') == 9 and row.get('swa',{}).get('layers') == 27)
    if mode == 'base':
        check(base.stat().st_size > 1000000 and f'over {chunks} chunks' in s)
    else:
        metrics = {'ppl': r'Final estimate: PPL = '} if mode == 'ppl' else {'kld': r'Mean\s+KLD:\s*','top':r'Same top p:\s*'}
        if paired and mode=='kl': metrics['ppl']=r'Mean PPL\(Q\)\s*:\s*'
        for metric,pattern in metrics.items():
            m = re.search(pattern + r'([\d.eE+-]+)',s)
            check(m and math.isfinite(float(m[1])))
            row[metric] = float(m[1])
        check(f'over {chunks} chunks' in s and f'n_seq={slots}' in s)
    return row

def smoke():
    for cpu in [False,True]:
        for split in [False,True]:
            cfg = probe('rat',table(2,split))
            res = invoke(cfg,2,cpu=cpu,log=OUT/f'smoke-{cpu}-{split}.log')
            print(cpu,split,res,flush=True)
            if not split: ref = res
            assert abs(res['ppl']/ref['ppl']-1) < .001 and res['full']['bytes']==10368
    ls = table(2,True)
    for l in ls.values():
        l['k_groups'][0]['type']='ver'
        l['v_type']='ina'
    print('mixed',invoke(probe('rat',ls),2))

def profile_layers(values):
    layers = {}
    for i, row in values.items():
        groups = [{'heads':list(ids), 'type':TIERS[k]} for k,ids in itertools.groupby(range(4),row.__getitem__)]
        layers[str(i)] = dict(k_groups=groups,v_type=TIERS[row[4]])
    return layers

def matrix(tag):
    path = OUT / f'sens_{tag}.json'
    anchor,kmin,vmin,hi,_,_ = SPECS[tag]
    info = dict(model_hash=digest(MODEL),calib_hash=digest(TEXT),base_hash=digest(OUT/'base2.kld'),
                preset=f'ap_{tag}_pro',swa=TIERS[anchor],chunks=2,whole_tiles=True)
    data = json.loads(path.read_text()) if path.exists() else dict(meta=info,runs={})
    if data['meta'] != info: raise ValueError('mismatched sensitivity inputs')
    runs = data['runs']
    def measure(key, values):
        if key in runs: return
        row = invoke(probe(tag,profile_layers(values)),2,'kl')
        ref = runs.get('base',row)
        row['dkld'] = row['kld'] - ref['kld']
        row['saved'] = ref['full']['bytes'] - row['full']['bytes']
        if key!='base' and row['saved'] <= 0: raise ValueError(key)
        runs[key] = row
        save(path,data)
        if len(runs)%25==0: print(tag,len(runs),'probes',flush=True)
    values = {i:[hi]*5 for i in LAYERS}
    measure('base',values)
    for i in LAYERS:
        for unit in range(6): # heads 0..3, whole V, whole K (A)
            for q in range(hi-1,(vmin if unit==4 else kmin)-1,-1):
                if unit==5: values[i][:4]=[q]*4
                else: values[i][unit]=q
                measure(f'{i}:{unit}:{q}',values)
                values[i]=[hi]*5
    print(tag,len(runs),'complete; base KLD',runs['base']['kld'],flush=True)

def pack(tag,mode):
    anchor,kmin,vmin,hi,cap,goal = SPECS[tag]
    data=json.loads((OUT/f'sens_{tag}.json').read_text())
    runs=data['runs']
    base=runs['base']
    def point(i,u,q): return base if q==hi else runs[f'{i}:{u}:{q}']
    def valid(row): return min(row[:4]) >= row[4] and max(row[:4])-min(row[:4]) <= 2
    values={i:[hi]*5 for i in LAYERS}
    units=[5,4] if mode=='layer' else [0,1,2,3,4]
    def moves(i, row):
        for u in units:
            old=row[u%5]
            if old <= (vmin if u==4 else kmin): continue
            new = row.copy()
            if u==5: new[:4]=[old-1]*4
            else: new[u]=old-1
            if not valid(new): continue
            a,b=point(i,u,old),point(i,u,old-1)
            # saved(q_next) - saved(q) is positive, unlike the reversed sign in guide 4.1.
            delta=b['saved']-a['saved']
            if delta<=0: raise ValueError('invalid allocator delta')
            yield ((b['dkld']-a['dkld'])*1024/delta,-delta,i,u,new)
    budget=math.floor(cap*2304)
    size=base['full']['bytes']
    history=[]
    while size>budget:
        step=min((m for i,row in values.items() for m in moves(i,row)),default=None)
        if not step: raise ValueError('budget infeasible')
        cost,neg,i,u,new=step
        values[i]=new
        size+=neg
        history.append(dict(layer=i,unit=u,cost_per_KiB=cost,bytes=size,saved=-neg))
    # Account for backend alignment too, including the extra buffers of split layers.
    while True:
        allocation=invoke(probe(tag,profile_layers(values)),2,'kl')['full']
        if allocation['allocated'] <= budget*allocation['slots']: break
        cost,neg,i,u,new=min(m for i,row in values.items() for m in moves(i,row))
        values[i]=new
        size+=neg
        history.append(dict(layer=i,unit=u,cost_per_KiB=cost,bytes=size,saved=-neg))
    layers=profile_layers(values)
    for i,row in values.items():
        if row[4]==0:
            layers[str(i)].update(v_reviewed=True,v_delta_kld=point(i,4,0)['dkld'],
                                  v_step_kld=point(i,4,0)['dkld']-point(i,4,1)['dkld'])
    assert size==sum(32*(sum(row[:4])+4*row[4]+20) for row in values.values())
    p=dict(schema='hrs_profile_v2',preset=f'ap_{tag}_pro',model_hash=data['meta']['model_hash'],calib_hash=data['meta']['calib_hash'],
           pool=dict(k=TIERS[kmin:hi+1],v=TIERS[vmin:hi+1]),budget=dict(b_eff_max=cap,b_per_token_max=budget),
           locks=dict(k_ge_v=True,k_floor=TIERS[kmin],v_floor=TIERS[vmin],banned=['bll','vem_as_k','fin'],span_max=2),
           granularity=dict(k=mode,v='layer'),layers=layers,swa_type=TIERS[anchor],
           audit=dict(b_eff_predicted=size/2304,b_per_token_predicted=size,linear_delta_kld=sum(m['cost_per_KiB']*m['saved']/1024 for m in history)))
    path=OUT/f'ap_{tag}_pro_{mode}.json'
    save(path,p)
    save(path.with_suffix('.steps.json'),history)
    row=invoke(path,2,'kl')
    p['audit'].update(b_per_token_measured=row['full']['allocated']/row['full']['slots'],probe=row)
    save(path,p)
    print(path.name,size,round(size/2304,4),'screened',row['kld'],'target',goal,flush=True)
    return path

def calibrate():
    for n in [2,8]:
        base=OUT/f'base{n}.kld'
        if not base.exists():
            tmp=base.with_suffix('.tmp')
            invoke('f16',n,'base',base=tmp)
            tmp.replace(base)
    for tag in SPECS:
        matrix(tag)
        for mode in ['layer','head_group']: pack(tag,mode)

def test_key(cfg, key, depth, strict=False):
    filler = ('The archive contains no other relevant information. ' * 390).split()
    offset = len(filler)*depth//100
    prompt = ' '.join(filler[:offset]+[f'The secret passkey is {key}. Remember it.']+filler[offset:])
    prompt += '\nWhat is the secret passkey? Reply with the five digits only.'
    prompt_path = OUT/'passkey.txt'
    prompt_path.write_text(prompt,encoding='utf8')
    args = [BIN/'llama-cli.exe','-m',MODEL,'-f',prompt_path,'-c','4096','-b','512','-ngl','99','-fa','on',
            '-st','--no-display-prompt','--simple-io','--reasoning','off','--temp','0','--seed','42','-n','16','--no-warmup']
    if isinstance(cfg,Path): args += ['-ap-profile',cfg]
    else: args += ['-ctk',cfg,'-ctv',cfg]
    env=dict(os.environ,GGML_CUDA_FA_WHOLE_TILES='1')
    if strict:
        args+=GPU_FLAGS
        env['GGML_SCHED_DEBUG']='1'
    p=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=180)
    out=p.stdout.decode('utf8','replace')
    err=p.stderr.decode('utf8','replace')
    if strict: verify_cuda(err)
    if p.returncode or 'The secret passkey is' in out or (isinstance(cfg,Path) and 'AP_AUDIT' not in err):
        raise RuntimeError((p.returncode,err[-800:],out[-600:]))
    return dict(key=key,depth=depth,hit=re.findall(r'(?<!\d)\d{5}(?!\d)',out)==[str(key)],output=out[-600:])

def refine():
    # Exchange one layer-side or one head at a time. Only use screening data here.
    import random
    for tag,(_,kl,vl,hi,cap,goal) in SPECS.items():
        rng=random.Random(20261219)
        runs=json.loads((OUT/f'sens_{tag}.json').read_text())['runs']
        def unpack(p):
            return {int(i): [TIERS.index(g['type']) for g in l['k_groups'] for h in g['heads']]+[TIERS.index(l['v_type'])] for i,l in p['layers'].items()}
        start=min([json.loads((OUT/f'ap_{tag}_pro_{m}.json').read_text()) for m in ('layer','head_group')],key=lambda p:p['audit']['probe']['kld'])
        values=unpack(start)
        best=start['audit']['probe']
        def cost(i,h,q):
            return 0 if q==hi else runs[f'{i}:{h}:{q}']['dkld']
        def candidates():
            for h1,h2 in itertools.product(range(6),repeat=2):
                if (h1>=4)!=(h2>=4): continue
                for i,j in itertools.product(LAYERS,repeat=2):
                    if i==j and (h1==h2 or 5 in (h1,h2)): continue
                    trial={k:r.copy() for k,r in values.items()}
                    gain=0
                    for layer,h,d in [(i,h1,1),(j,h2,-1)]:
                        r=trial[layer]
                        if h==5 and len(set(r[:4]))!=1: break
                        q=r[h%5]
                        if not (vl if h==4 else kl)<=q+d<=hi: break
                        gain+=cost(layer,h,q+d)-cost(layer,h,q)
                        if h==5: r[:4]=[q+d]*4
                        else: r[h]+=d
                    else:
                        if all(min(r[:4])>=r[4] and max(r[:4])-min(r[:4])<=2 for r in trial.values()):
                            yield gain,trial
        tried=set()
        log=[]
        for round_id in range(3):
            pool=sorted(candidates(),key=lambda x:x[0])
            pool=[item for item in pool if str(item[1]) not in tried]
            selection=pool[:5]+rng.sample(pool[5:],min(7,len(pool[5:])))
            for _,trial in selection:
                sig=str(trial)
                if sig in tried: continue
                tried.add(sig)
                layers=profile_layers(trial)
                row=invoke(probe(tag,layers),2,'kl')
                log.append(dict(round=round_id,values=trial,row=row))
                if row['kld'] < best['kld'] and row['full']['allocated'] <= cap*2304*row['full']['slots']:
                    best,values=row,trial
            print(tag,round_id,best['kld'],flush=True)
        save(OUT/f'{tag}_refinement.json',log)
        layers=profile_layers(values)
        for i,r in values.items():
            if r[4]==0:
                layers[str(i)].update(v_reviewed=True,v_delta_kld=cost(i,4,0),v_step_kld=cost(i,4,0)-cost(i,4,1))
        start['layers']=layers
        start['granularity']['k']='head_group' if best['full']['groups']>9 else 'layer'
        start['audit']=dict(b_eff_predicted=best['full']['bytes']/2304,b_per_token_predicted=best['full']['bytes'],
                            b_per_token_measured=best['full']['allocated']/best['full']['slots'],probe=best)
        save(OUT/f'ap_{tag}_pro_refined.json',start)

def validate():
    results={}
    prior=OUT/'acceptance.json'
    if prior.exists(): results=json.loads(prior.read_text())
    for tag,(anchor,_,_,_,cap,target) in SPECS.items():
        cfgs=[TIERS[anchor]]+[OUT/f'ap_{tag}_pro_{mode}.json' for mode in ['layer','head_group','refined']]
        for cfg in cfgs:
            name=cfg.stem if isinstance(cfg,Path) else cfg
            if name in results and not name.endswith('_refined'):
                if not isinstance(cfg,Path): ref=results[name]
                continue
            row=invoke(cfg,8,'kl',log=OUT/f'{name}-kl8.log')
            row['gpu']=invoke(cfg,16,log=OUT/f'{name}-gpu.log')['ppl']
            row['cpu']=invoke(cfg,16,cpu=True,log=OUT/f'{name}-cpu.log')['ppl']
            if isinstance(cfg,Path):
                row['bpt']=row['full']['allocated']/row['full']['slots']
                row['eligible']=row['bpt']<=cap*2304 and row['kld']<min(target,ref['kld']) and all(row[d] <= 1.01*ref[d] for d in ['cpu','gpu'])
            else: ref=row
            results[name]=row
            print(name,row,flush=True)
            save(OUT/'acceptance.json',results)

def keys():
    results=json.loads((OUT/'acceptance.json').read_text())
    path=OUT/'passkeys.json'
    keys=json.loads(path.read_text()) if path.exists() else {}
    for tag,(anchor,*_) in SPECS.items():
        winner=min((k for k in results if k.startswith('ap_'+tag+'_pro_')),key=lambda k:(not results[k]['eligible'],results[k]['kld']))
        for name in [TIERS[anchor],winner]:
            cfg=OUT/(name+'.json') if name==winner else name
            entries=keys.setdefault(name,[])
            for key in [42831,50279,31685,75304,89142]:
                for d in [5,50]:
                    if any(k['key']==key and k['depth']==d for k in entries): continue
                    entries.append(test_key(cfg,key,d))
                    save(path,keys)
            print(name,sum(k['hit'] for k in keys[name]),flush=True)

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    {'smoke':smoke,'calibrate':calibrate,'validate':validate,'keys':keys,'refine':refine}[sys.argv[1]]()
