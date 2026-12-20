"""Fixed-profile MiniCPM5 K/Q and V/gate ablations; evaluation is separate from selection."""
import csv
import json
import os
from pathlib import Path
import statistics as st
import sys

import moe_lab as lab
from moe_rebalance import CAL, REF, V3, freeze, loss, read, risk

V4 = V3.parent/'v4'
OUT = V3.parent/'metric1'
VARIANTS = {'base': (0,0), 'q': (25,0), 'gate': (0,50), 'joint': (25,50)}


def setup():
    OUT.mkdir(exist_ok=True)
    lab.LAB=OUT
    model=lab.check_inputs()
    hashes=read(OUT/'inputs.json')
    for src,texts in [(V3,lab.CORPORA),(V4,CAL)]:
        previous=read(src/'inputs.json')
        for t in texts:
            if lab.digest(t)!=previous[str(t)]: raise ValueError(t)
        if src==V3 and previous[str(lab.MODEL)]!=model: raise ValueError('different model')
    files=[*CAL,Path(__file__),lab.ROOT/'moe_rebalance.py',lab.BIN/'llama-perplexity.exe',V4/'selection.json']
    freeze(OUT/'metric-inputs.json',hashes|{str(p):lab.digest(p) for p in files})
    profiles={}
    for tag,checksum in read(V4/'selection.json')['profiles'].items():
        path=V4/f'ap_{tag}_pro.json'
        if lab.digest(path)!=checksum: raise ValueError(path)
        for variant,(query,gate) in VARIANTS.items():
            cfg=read(path)
            if cfg.get('calibration') or cfg['model_hash']!=model: raise ValueError(path)
            if query or gate:
                cfg['attention_error']=dict(query_pct=query,gate_pct=gate)
            name=f'{tag}-{variant}'
            profiles[name]=freeze(OUT/f'{name}.json',cfg)
    return profiles


def measure(label,policies,texts,chunks,reps,source):
    jobs=[(t,n,r,p) for r in range(reps) for t in texts for n,p in policies.items()]
    links=[]
    try:
        for t in texts:
            src=source/f'{t.stem}.kld'
            if src.stat().st_size!=read(source/f'{t.stem}-ref-0.json')['size']: raise ValueError(src)
            dst=OUT/src.name
            if not dst.exists(): os.link(src,dst)
            if not src.samefile(dst): raise ValueError(dst)
            links.append((src,dst))
        lab.batch(label,'adaptive',jobs,chunks)
    finally:
        for src,dst in links:
            if dst.exists() and dst.samefile(src): dst.unlink()
    rows=[]
    for text,name,rep,policy in jobs:
        path=OUT/f'{text.stem}-{name}-{rep}.json'
        row=read(path)
        if isinstance(policy,Path):
            a=read(policy).get('attention_error',{})
            marker=f"query_pct={a.get('query_pct',0)} gate_pct={a.get('gate_pct',0)}"
            if marker not in path.with_suffix('.log').read_text(encoding='utf8'): raise ValueError(path)
            tag=name.split('-')[0]
            if row['bpw']!=read(V4/f'corpus04-ap_{tag}_pro-0.json')['bpw']: raise ValueError('allocated bytes changed')
        rows.append(row)
    lab.write(label+'.csv',rows)
    return rows


def screen(profiles):
    rows=measure('screen',profiles,CAL,2,1,V4)
    ranking={}
    for tag in REF:
        base=[r for r in rows if r['name']==tag+'-base']
        trials=[]
        for variant in VARIANTS:
            name=f'{tag}-{variant}'
            sample=[r for r in rows if r['name']==name]
            losses=[loss(a,b) for a,b in zip(sample,base,strict=True)]
            trials.append(dict(name=name,risk=risk(losses),segments=losses,
                               **{k:st.mean(r[k] for r in sample) for k in ('ppl','kld','top')}))
        trials.sort(key=lambda t:t['risk'])
        # Always test the strongest new candidate against the unmodified encoder.
        best=next(r for r in trials if r['name']!=tag+'-base')
        ranking[tag]=dict(candidate=best['name'],ranking=trials,checksum=lab.digest(profiles[best['name']]))
        print(tag,ranking[tag],flush=True)
    freeze(OUT/'selection.json',ranking)


def evaluate(profiles):
    selection=read(OUT/'selection.json')
    policies={}
    for tag,ref in REF.items():
        name=selection[tag]['candidate']
        if lab.digest(profiles[name])!=selection[tag]['checksum']: raise ValueError(name)
        policies.update({ref:ref,tag+'-base':profiles[tag+'-base'],name:profiles[name]})
    rows=measure('quality',policies,lab.CORPORA,8,3,V3)
    with (V4/'quality.csv').open(encoding='utf-8-sig',newline='') as f:
        previous={(r['text'],r['name'],int(r['rep'])):r for r in csv.DictReader(f)}
    for r in rows:
        if r['name'].endswith('-base'):
            ref=previous[r['text'],'ap_'+r['name'].split('-')[0]+'_pro',r['rep']]
            if any(abs(float(ref[k])-r[k])>1e-6 for k in ('ppl','kld','top')): raise ValueError(('base regression',ref,r))
    pairs=[]
    for tag,ref in REF.items():
        name=selection[tag]['candidate']
        for control in [tag+'-base',ref]:
            pair=dict(name=name,control=control)
            for key in ('ppl','kld','top'):
                def means(n):
                    return [st.mean(r[key] for r in rows if r['text']==t.stem and r['name']==n) for t in lab.CORPORA]
                a,b=means(name),means(control)
                pair[key]=st.mean(a)
                pair[key+'_delta']=st.mean(a)-st.mean(b) if key=='top' else 100*(st.mean(a)/st.mean(b)-1)
                pair[key+'_wins']=sum(x>y if key=='top' else x<y for x,y in zip(a,b))
            print(pair)
            pairs.append(pair)
    lab.write('pairs.csv',pairs)


if __name__=='__main__':
    {'screen':screen,'evaluate':evaluate}[sys.argv[1]](setup())
