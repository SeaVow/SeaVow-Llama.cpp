"""RAT follow-up: keep L12/V128 fixed; use calibration only to adjust K weighting."""
from pathlib import Path
import statistics as st
import sys

import moe_family as family
from moe_family import OUT, ROOT, lab, read, freeze, timing, loss, risk

RAT=ROOT/'rat2'


def setup():
    originals=family.setup()
    family.selected(originals)
    RAT.mkdir(exist_ok=True)
    cfg=read(originals['rat-old'])
    profiles={}
    for pct in (25,15,35,50):
        cfg['attention_error']['query_pct']=pct
        name='rat-old' if pct==25 else f'rat-q{pct}'
        profiles[name]=freeze(RAT/f'{name}.json',cfg)
    files=[Path(__file__),OUT/'plan.json',OUT/'selection.json',OUT/'ibis.json',*profiles.values()]
    freeze(RAT/'plan.json',{str(p):lab.digest(p) for p in files})
    family.OUT=lab.LAB=RAT
    return profiles


def screen(profiles):
    rows=family.measure('screen',profiles)
    def sample(n): return [r for r in rows if r['name']==n]
    base=sample('rat-old')
    scores=[]
    for n in profiles:
        trial=sample(n)
        changes=[loss(a,b) for a,b in zip(trial,base,strict=True)]
        # A PPL-sensitive tie-break: retain KLD risk and add worst positive PPL regression.
        worst=max(a['ppl']/b['ppl']-1 for a,b in zip(trial,base,strict=True))
        scores.append(dict(name=n,score=risk(changes)+max(0,worst),worst=worst,
                           **{k:st.mean(x[k] for x in trial) for k in ('ppl','kld','top')}))
    best=min(scores[1:],key=lambda s:s['score'])['name']
    freeze(RAT/'selection.json',{'rat':dict(candidate=best,checksum=lab.digest(profiles[best]),scores=scores)})
    print(best,scores,flush=True)


def selected(profiles):
    pick=read(RAT/'selection.json')['rat']
    n=pick['candidate']
    if lab.digest(profiles[n])!=pick['checksum']: raise ValueError(n)
    return {'rat-old':profiles['rat-old'],n:profiles[n]}


def evaluate(chosen):
    rows=family.measure('quality',chosen)
    for row in rows:
        if row['name']=='rat-old' and row!=read(OUT/f"{row['text']}-rat-old-{row['rep']}.json"): raise ValueError(row)
    candidate=next(n for n in chosen if n!='rat-old')
    for name in ('rat-old',candidate):
        print(name,{k:st.mean(r[k] for r in rows if r['name']==name) for k in ('ppl','kld','top')})


if __name__=='__main__':
    profiles=setup()
    for action in sys.argv[1:]:
        if action=='screen': screen(profiles)
        elif action=='evaluate': evaluate(selected(profiles))
        elif action=='timing': timing.show(timing.trace(RAT/'paired',selected(profiles)))
        else: raise SystemExit(action)
