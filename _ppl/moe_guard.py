"""Fixed-byte, per-block K distortion guard for MiniCPM5. Keep metric1 immutable."""
import csv
from pathlib import Path
import statistics as st
import sys

import moe_lab as lab
import moe_metric as metric
from moe_rebalance import CAL, REF, V3, freeze, loss, read, risk

OLD=V3.parent/'metric1'
OUT=V3.parent/'metric2'
TRIALS={'q':(25,None),'iso':(0,5),'tight':(25,5),'loose':(25,15)}


def setup():
    lab.LAB=metric.OUT=OUT
    OUT.mkdir(exist_ok=True)
    model=lab.check_inputs()
    previous=read(OLD/'metric-inputs.json')
    if previous[str(lab.MODEL)]!=model: raise ValueError('changed model')
    for t in [*lab.CORPORA,*CAL]:
        if previous[str(t)]!=lab.digest(t): raise ValueError(t)
    files=[Path(__file__),Path(metric.__file__),lab.ROOT/'moe_rebalance.py',OUT/'inputs.json',
           OLD/'selection.json',OLD/'quality.csv',OLD/'screen.csv',lab.BIN/'llama-perplexity.exe',*CAL]
    profiles={}
    for tag,desc in read(OLD/'selection.json').items():
        source=OLD/f"{desc['candidate']}.json"
        if lab.digest(source)!=desc['checksum']: raise ValueError(source)
        for trial,(pct,slack) in TRIALS.items():
            cfg=read(source)
            cfg['attention_error']=dict(query_pct=pct,gate_pct=0)
            if slack is not None: cfg['attention_error']['key_mse_slack_pct']=slack
            name=f'{tag}-{trial}'
            profiles[name]=freeze(OUT/f'{name}.json',cfg)
    freeze(OUT/'guard-inputs.json',{str(p):lab.digest(p) for p in [*files,*profiles.values()]})
    return profiles


def measure(label,policies):
    screen=label=='screen'
    rows=metric.measure(label,policies,CAL if screen else lab.CORPORA,2 if screen else 8,
                        1 if screen else lab.REPS,metric.V4 if screen else V3)
    with (OLD/f'{label}.csv').open(encoding='utf-8-sig',newline='') as f:
        prev={(x['name'],x['text'],int(x['rep'])):x for x in csv.DictReader(f)}
    for row in rows:
        n,t,r=row['name'],row['text'],row['rep']
        if isinstance(policies[n],Path):
            slack=read(policies[n])['attention_error'].get('key_mse_slack_pct',-1)
            log=(OUT/f'{t}-{n}-{r}.log').read_text(encoding='utf8')
            if f'key_mse_slack_pct={slack}\n' not in log: raise ValueError((t,n,r))
        if n.endswith('-q') or n in REF.values():
            original=prev[n,t,r]
            if any(abs(row[k]-float(original[k]))>1e-6 for k in ('ppl','kld','top')):
                raise ValueError(('baseline mismatch',row,original))
    return rows


def screen(profiles):
    rows=measure('screen',profiles)
    selection={}
    for tag in REF:
        base=[r for r in rows if r['name']==tag+'-q']
        scores=[]
        for trial in TRIALS:
            name=f'{tag}-{trial}'
            sample=[r for r in rows if r['name']==name]
            scores.append(dict(name=name,score=risk([loss(a,b) for a,b in zip(sample,base,strict=True)]),
                               **{k:st.mean(x[k] for x in sample) for k in ('ppl','kld','top')}))
        best=min((r for r in scores if r['name'].endswith(('-tight','-loose'))),key=lambda r:r['score'])
        selection[tag]=dict(candidate=best['name'],checksum=lab.digest(profiles[best['name']]),scores=scores)
        print(tag,selection[tag])
    freeze(OUT/'selection.json',selection)


def chosen(profiles):
    policies={}
    for tag,desc in read(OUT/'selection.json').items():
        name=desc['candidate']
        if lab.digest(profiles[name])!=desc['checksum']: raise ValueError(name)
        policies.update({REF[tag]:REF[tag],tag+'-q':profiles[tag+'-q'],name:profiles[name]})
    return policies


def evaluate(profiles):
    rows=measure('quality',chosen(profiles))
    pairs=[]
    for tag,desc in read(OUT/'selection.json').items():
        name=desc['candidate']
        for control in (tag+'-q',REF[tag]):
            pair=dict(name=name,control=control)
            for k in ('ppl','kld','top'):
                def by_text(n):
                    return [st.mean(x[k] for x in rows if x['name']==n and x['text']==t.stem) for t in lab.CORPORA]
                a,b=by_text(name),by_text(control)
                pair[k]=st.mean(a)
                pair[k+'_delta']=st.mean(a)-st.mean(b) if k=='top' else 100*(st.mean(a)/st.mean(b)-1)
                pair[k+'_wins']=sum(x>y if k=='top' else x<y for x,y in zip(a,b))
            pairs.append(pair)
            print(pair)
    lab.write('pairs.csv',pairs)


if __name__=='__main__':
    {'screen':screen,'evaluate':evaluate}[sys.argv[1]](setup())
