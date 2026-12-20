"""Re-evaluate the frozen v4 profiles and controls after rebuilding CUDA, in a separate directory."""
import csv
import json
import os
from pathlib import Path
import statistics as st

import moe_lab as lab

V3=lab.LAB
V4=V3.parent/'v4'
OUT=V3.parent/'tile128'/'quality'


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lab.LAB=OUT
    model_hash=lab.check_inputs()
    old=load(V3/'inputs.json')
    for p in (lab.MODEL,*lab.CORPORA):
        if old[str(p)]!=load(OUT/'inputs.json')[str(p)]: raise ValueError(p)
    policies={'rat':'rat','ina':'ina'}
    for tag,checksum in load(V4/'selection.json')['profiles'].items():
        path=V4/f'ap_{tag}_pro.json'
        cfg=load(path)
        if lab.digest(path)!=checksum or cfg['model_hash']!=model_hash or cfg.get('calibration'):
            raise ValueError(path)
        target=OUT/path.name
        if target.exists() and load(target)!=cfg: raise ValueError(target)
        lab.save(target,cfg)
        policies[target.stem]=target
    runs=[(t,n,r,p) for r in range(lab.REPS) for t in lab.CORPORA for n,p in policies.items()]
    # Reference files remain in the frozen experiment. Only KL reads are scheduled here.
    links=[]
    try:
        for text in lab.CORPORA:
            src=V3/f'{text.stem}.kld'
            if src.stat().st_size!=load(V3/f'{text.stem}-ref-0.json')['size']: raise ValueError(src)
            dst=OUT/src.name
            if not dst.exists(): os.link(src,dst)
            if not src.samefile(dst): raise ValueError(dst)
            links.append((src,dst))
        lab.batch('rebuilt','adaptive',runs,lab.CHUNKS)
    finally:
        for src,dst in links:
            if dst.exists() and dst.samefile(src): dst.unlink()
    data=[load(OUT/f'{t.stem}-{n}-{r}.json') for t,n,r,_ in runs]
    lab.write('quality.csv',data)
    previous={}
    for root in (V3,V4):
        with (root/'quality.csv').open(encoding='utf-8-sig',newline='') as f:
            for x in csv.DictReader(f): previous[x['text'],x['name'],int(x['rep'])]=x
    for n in policies:
        rows=[r for r in data if r['name']==n]
        print(n,{k:st.mean(x[k] for x in rows) for k in ('ppl','kld','top')})
    for row in data:
        ref=previous[row['text'],row['name'],row['rep']]
        for k in ('ppl','kld','top','bpw'):
            if row[k] is not None and abs(float(ref[k])-row[k])>1e-6: raise ValueError((k,ref,row))
    print(len(data),'matched rows')


if __name__=='__main__': main()
