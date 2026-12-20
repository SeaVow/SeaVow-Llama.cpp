"""MiniCPM5 three-tier AP experiment. Freeze calibration before using evaluation data."""
import csv
import os
from pathlib import Path
import random
import statistics as st
import sys

import moe_lab as lab
import moe_family_time as timing
from moe_family_time import ALLOC, ORIGINAL, PRIOR, ROOT, SOURCE, audit
from moe_rebalance import CAL, REF, V3, freeze, loss, read, risk

OUT=ROOT/'profiles'
V4=ROOT.parent/'v4'
REFS={'ori':'ori',**REF}
TRIALS={'ori':['old','q25','q25-v128','q25-cd'],
        'rat':['old','l4','l4-v64','cd'],
        'vem':['old','l12','l16']}


def cases():
    for i,text in enumerate(lab.CORPORA):
        rng=random.Random(261221+i)
        filler=text.read_text(encoding='utf8')[71100:75500]
        nums=rng.sample(range(10000,100000),13)
        if len(filler)!=4400 or any(str(n) in filler for n in nums): raise ValueError(text)
        for j,d in enumerate((10,50,90)):
            parts=[filler[a:a+220] for a in range(0,4400,220)]
            codes=nums[:10]
            rng.shuffle(codes)
            for k,num in enumerate(codes): parts[2*k]+=f'\nArchive {chr(65+k)}: passkey {num}.\n'
            target=str(nums[10+j])
            parts.insert(d//5,f'\nArchive IBIS: passkey {target}.\n')
            prompt=('Find the five-digit passkey of archive IBIS in the notes.\n'+'\n'.join(parts)
                    +'\nCopy only the five digits for IBIS.\nArchive IBIS: passkey')
            yield dict(text=text.stem,depth=d,key=target,prompt=prompt)


def setup():
    lab.LAB=OUT
    OUT.mkdir(parents=True,exist_ok=True)
    lab.check_inputs()
    checks=read(PRIOR/'inputs.json')|read(PRIOR/'plan.json')|read(V3/'profiles.json')|read(PRIOR.parent/'metric2/guard-inputs.json')
    for p,h in read(OUT/'inputs.json').items():
        if Path(p).name!='ggml-cuda.dll' and checks[p]!=h: raise ValueError(p)
    for p in [*CAL,*ORIGINAL.values()]:
        if lab.digest(p)!=checks[str(p)]: raise ValueError(p)
    profiles={}
    for tag,trials in TRIALS.items():
        for trial in trials:
            cfg=read(ORIGINAL[tag]); ls=cfg['layers']
            if tag=='ori' and trial!='old':
                cfg['attention_error']=dict(query_pct=25,gate_pct=0)
                if trial.endswith('v128'): cfg['v_rotation']=128
            if tag=='rat' and trial.startswith('l4'):
                ls['12']['v_type']='rat'; ls['4']['v_type']='ina'
                if trial.endswith('v64'): cfg['v_rotation']=64
            if trial.endswith('cd'): cfg['encoder']='cuda_cd_v2'
            if tag=='vem' and trial!='old':
                new=trial[1:]
                ls['25']={'k_groups':ls['25']['k_groups'],'v_type':'ina'}
                ls[new].update(v_type='vem',v_reviewed=True,v_delta_kld=read(V4/'selection.json')['deltas'][new])
            if cfg.get('calibration') or cfg['model_hash']!=checks[str(lab.MODEL)]: raise ValueError(tag)
            name=f'{tag}-{trial}'
            profiles[name]=freeze(OUT/f'{name}.json',cfg)
    plan=freeze(OUT/'ibis.json',list(cases()))
    files=[Path(__file__),Path(timing.__file__),SOURCE,lab.ROOT/'moe_rebalance.py',lab.COMMON[0],OUT/'inputs.json',
           V4/'selection.json',plan,*CAL,*profiles.values(),V3/'quality.csv',PRIOR.parent/'metric2/quality.csv']
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    return profiles


def measure(label,policies):
    screen=label=='screen'
    texts,source,chunks,reps=(CAL,V4,2,1) if screen else (lab.CORPORA,V3,8,3)
    if label=='controls': reps=1
    jobs=[(t,n,i,p) for i in range(reps) for t in texts for n,p in policies.items()]
    links=[]
    try:
        for t in texts:
            src=source/f'{t.stem}.kld'; dst=OUT/src.name
            if src.stat().st_size!=read(source/f'{t.stem}-ref-0.json')['size']: raise ValueError(src)
            if not dst.exists(): os.link(src,dst)
            if not dst.samefile(src): raise ValueError(dst)
            links.append((src,dst))
        lab.batch(label,'adaptive',jobs,chunks)
    finally:
        for src,dst in links:
            if dst.exists() and dst.samefile(src): dst.unlink()
    rows=[]
    for t,n,i,p in jobs:
        path=OUT/f'{t.stem}-{n}-{i}.json'
        row=read(path)
        if isinstance(p,Path):
            audit(p,path.with_suffix('.log').read_text(encoding='utf8'))
            if row['bpw']!=ALLOC[n.split('-')[0]]/512/1792: raise ValueError(row)
        rows.append(row)
    lab.write(label+'.csv',rows)
    return rows


def screen(profiles):
    rows=measure('screen',profiles)
    picks={}
    for tag,trials in TRIALS.items():
        scores=[]
        for trial in trials:
            n=tag+'-'+trial
            group=[r for r in rows if r['name']==n]
            base=[r for r in rows if r['name']==tag+'-old']
            segments=[loss(r,b) for r,b in zip(group,base,strict=True)]
            scores.append(dict(name=n,score=risk(segments),segments=segments,
                               **{k:st.mean(r[k] for r in group) for k in ('ppl','kld','top')}))
        # A held-out challenger for every tier. Selection alone is not acceptance.
        chosen=min(scores[1:],key=lambda r:r['score'])['name']
        picks[tag]=dict(candidate=chosen,checksum=lab.digest(profiles[chosen]),scores=scores)
        print(tag,chosen,[(s['name'],round(s['score'],4)) for s in scores],flush=True)
    freeze(OUT/'selection.json',picks)


def selected(profiles):
    result={}
    for t,s in read(OUT/'selection.json').items():
        n=s['candidate']
        if lab.digest(profiles[n])!=s['checksum']: raise ValueError(n)
        result[t+'-old']=profiles[t+'-old']
        result[n]=profiles[n]
    return result


def evaluate(profiles):
    # Fresh paired old/new GPU runs; use frozen deterministic conventional rows,
    # validated against one full rerun on each text for each reference codec.
    rows=measure('quality',profiles)
    controls=measure('controls',{n:n for n in REFS.values()})
    refs=[]
    for path in [V3/'quality.csv',PRIOR.parent/'metric2/quality.csv']:
        with path.open(encoding='utf8',newline='') as f:
            for r in csv.DictReader(f):
                rename={'ap_ori_pro':'ori-old','rat-q':'rat-old','vem-loose':'vem-old'}
                if r['name'] in rename or (path.parent==V3 and r['name'] in REFS.values()):
                    refs.append(dict(name=rename.get(r['name'],r['name']),text=r['text'],rep=int(r['rep']),
                                     **{k:float(r[k]) for k in ('ppl','kld','top')}))
    for r in rows+controls:
        if r['name'].endswith('-old') or r['name'] in REFS.values():
            prev=next(x for x in refs if all(x[k]==r[k] for k in ('name','text','rep')))
            if any(r[k]!=prev[k] for k in ('ppl','kld','top')): raise ValueError((prev,r))
    pairs=[]
    for t,s in read(OUT/'selection.json').items():
        n=s['candidate']
        for ref in (t+'-old',REFS[t]):
            pair=dict(name=n,ref=ref)
            for k in ('ppl','kld','top'):
                def vals(which):
                    dataset=refs if which in REFS.values() else rows
                    return [st.mean(r[k] for r in dataset if r['name']==which and r['text']==x.stem) for x in lab.CORPORA]
                a,b=vals(n),vals(ref)
                delta=[u-v if k=='top' else 100*(u/v-1) for u,v in zip(a,b,strict=True)]
                pair[k]=st.mean(a)
                pair[k+'_delta']=st.mean(delta) if k=='top' else 100*(st.mean(a)/st.mean(b)-1)
                pair[k+'_wins']=sum(d>0 if k=='top' else d<0 for d in delta)
                pair[k+'_worst']=min(delta) if k=='top' else max(delta)
            print(pair,flush=True); pairs.append(pair)
    lab.write('pairs.csv',pairs)


if __name__=='__main__':
    profiles=setup()
    if sys.argv[1]=='screen': screen(profiles)
    else:
        chosen=selected(profiles)
        if sys.argv[1]=='evaluate': evaluate(chosen)
        elif sys.argv[1]=='timing': timing.show(timing.trace(ROOT/'paired',chosen))
        else: raise SystemExit('screen | evaluate | timing')
