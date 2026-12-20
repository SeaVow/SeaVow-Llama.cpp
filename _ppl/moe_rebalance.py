"""MiniCPM5: freeze multi-text calibration before reading the v3 evaluation results."""
import csv
import itertools
import json
import math
import os
from pathlib import Path
import re
import statistics as st
import sys

import moe_lab as lab

V3 = lab.LAB
OUT = V3.parent/'v4'
CAL = [lab.ROOT/'suite10'/f'corpus{i:02}.txt' for i in (7,8,9)]
V_LAYERS = (3,4,6,8,10,12,14,16,19,21,23,25)
R_LAYERS = (4,12,19,25)
REF = {'rat':'rat', 'vem':'ina'}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def freeze(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f'changed input: {path}; use a new experiment directory')
    else:
        lab.save(path, data)
    return path


def inputs():
    lab.check_inputs()  # verifies DLL, model, evaluation texts and the v3 runner
    for path, checksum in read(V3/'profiles.json').items():
        if lab.digest(Path(path)) != checksum: raise ValueError(path)
    OUT.mkdir(exist_ok=True)
    files = [*CAL, V3/'inputs.json', V3/'profiles.json', Path(__file__),lab.BIN/'llama-perplexity.exe']
    hashes = {str(p):lab.digest(p) for p in files}
    freeze(OUT/'inputs.json', hashes)
    lab.LAB = OUT


def config(tag, layers, rotation=64, review=None):
    cfg = read(V3/f'ap_{tag}_pro.json')
    layers = set(layers)
    cfg['v_rotation'] = rotation
    for key, layer in cfg['layers'].items():
        il = int(key)
        layer.pop('v_delta_kld',None)
        layer.pop('v_reviewed',None)
        layer['v_type'] = REF[tag]
        if il in layers:
            layer['v_type'] = 'ina' if tag=='rat' else 'vem'
            if tag=='vem' and review is not None:
                layer.update(v_reviewed=True,v_delta_kld=review[il])
    total = (8064 if tag=='rat' else 6272) - 32*len(layers)
    cfg['audit'] = dict(b_per_token_predicted=total,b_eff_predicted=total/1792)
    if tag=='vem' and review is None:
        cfg['calibration'] = True
    elif len(layers) != (1 if tag=='rat' else 7):
        raise ValueError('fixed-budget layer count mismatch')
    return cfg


def results(name, texts=CAL, rep=0):
    return [read(OUT/f'{t.stem}-{name}-{rep}.json') for t in texts]


def loss(row, base):
    # Dimensionless log ratios. Penalize PPL regressions past the engineering tolerance.
    p = math.log(row['ppl']/base['ppl'])
    k = math.log(row['kld']/base['kld'])
    return k + p + 2*max(0,p-math.log(1.01)) + (base['top']-row['top'])/100


def risk(values):
    return 0.65*st.mean(values) + 0.35*max(values)


def compare(name, baseline):
    rows, refs = results(name),results(baseline)
    scores = [loss(a,b) for a,b in zip(rows,refs)]
    return dict(name=name,score=risk(scores),segments=scores,
                **{k:st.mean(r[k] for r in rows) for k in ('ppl','kld','top')})


def calibrate():
    jobs = [(t,'ref',0,None) for t in CAL]
    probes = {'rat':'rat','ina':'ina'}
    for il in (None,*V_LAYERS):
        name = f'v{il}'
        probes[name] = freeze(OUT/f'{name}.json',config('vem', [] if il is None else [il]))
    for il in R_LAYERS:
        for rot in (64,128):
            name = f'r{il}v{rot}'
            probes[name] = freeze(OUT/f'{name}.json',config('rat',[il],rot))
    jobs.extend((t,n,0,p) for n,p in probes.items() for t in CAL)
    lab.batch('screen','adaptive',jobs,2)

    # Evaluate whole sets: single-layer deltas are only a shortlist heuristic.
    v0 = results('vNone')
    deltas = {i:st.mean(a['kld']-b['kld'] for a,b in zip(results(f'v{i}'),v0)) for i in V_LAYERS}
    singles = {i:compare(f'v{i}','vNone') for i in V_LAYERS}
    def vector(layers):
        return [sum(singles[i]['segments'][j] for i in layers) for j in range(len(CAL))]
    sets = list(itertools.combinations(V_LAYERS,7))
    robust = min(sets,key=lambda s:risk(vector(s)))
    # Include a distinct spatially distributed alternative and the exact v3 assignment.
    spread = min((s for s in sets if len(set(s)-set(robust))>=2 and
                  all(1<=sum(i//7==q for i in s)<=2 for q in range(4))),key=lambda s:risk(vector(s)))
    old = tuple(int(i) for i,l in read(V3/'ap_vem_pro.json')['layers'].items() if l['v_type']=='vem')
    choices = list(dict.fromkeys([old,robust,spread,min(sets,key=lambda s:max(vector(s)))]))
    combos = {f'vset{idx}':freeze(OUT/f'vset{idx}.json',config('vem',s,review=deltas)) for idx,s in enumerate(choices)}
    lab.batch('combinations','adaptive',[(t,n,0,p) for n,p in combos.items() for t in CAL],2)
    lab.write('screen.csv',[r for n in [*probes,*combos] for r in results(n)])
    ranking = {'vem':[compare(n,'ina') for n in combos],
               'rat':[compare(n,'rat') for n in probes if re.fullmatch(r'r\d+v\d+',n)]}
    for tag,rows in ranking.items():
        rows.sort(key=lambda r:r['score'])
        best = rows[0]['name']
        freeze(OUT/f'ap_{tag}_pro.json',read(OUT/f'{best}.json'))
        print(tag,best,rows[0],flush=True)
    freeze(OUT/'selection.json',dict(ranking=ranking,sets=[list(x) for x in choices],
        singles={str(i):r for i,r in singles.items()},deltas={str(i):d for i,d in deltas.items()},
        profiles={t:lab.digest(OUT/f'ap_{t}_pro.json') for t in REF}))


def evaluate():
    selection=read(OUT/'selection.json')
    policies={}
    for tag,checksum in selection['profiles'].items():
        path=OUT/f'ap_{tag}_pro.json'
        if lab.digest(path)!=checksum: raise ValueError(path)
        policies[path.stem]=path
    # Share the v3 references only while the read-only KL jobs run.
    links=[]
    for t in lab.CORPORA:
        src=V3/f'{t.stem}.kld'
        dest=OUT/src.name
        if src.stat().st_size!=read(V3/f'{t.stem}-ref-0.json')['size']: raise ValueError(src)
        links.append((src,dest))
    runs=[(t,n,r,p) for r in range(lab.REPS) for t in lab.CORPORA for n,p in policies.items()]
    try:
        for src,dest in links:
            if not dest.exists(): os.link(src,dest)
            if not dest.samefile(src): raise ValueError(dest)
        lab.batch('validation','adaptive',runs,lab.CHUNKS)
    finally:
        for src,dest in links:
            if dest.exists() and dest.samefile(src): dest.unlink()
    new=[read(OUT/f'{t.stem}-{n}-{r}.json') for t,n,r,_ in runs]
    lab.write('quality.csv',new)
    with (V3/'quality.csv').open(newline='',encoding='utf-8-sig') as f:
        old={(r['text'],r['name'],int(r['rep'])):r for r in csv.DictReader(f)}
    pairs=[]
    for tag,ref in REF.items():
        name=f'ap_{tag}_pro'
        rows=[x for x in new if x['name']==name]
        for base in (ref,name):
            baseline=[old[x['text'],base,x['rep']] for x in rows]
            out=dict(name=name,baseline=base,bpw=st.mean(x['bpw'] for x in rows))
            for k in ('ppl','kld','top'):
                a=st.mean(x[k] for x in rows)
                b=st.mean(float(x[k]) for x in baseline)
                out[k]=a
                out[k+'_delta']=a-b if k=='top' else 100*(a/b-1)
            print(out)
            pairs.append(out)
    lab.write('pairs.csv',pairs)


if __name__=='__main__':
    inputs()
    {'calibrate':calibrate,'evaluate':evaluate}[sys.argv[1]]()
