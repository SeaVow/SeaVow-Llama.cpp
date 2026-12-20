"""Check the predicted trade-off on the original diagnostic prompts, separately from HERON."""
import csv
from pathlib import Path
import moe_split as probe
from moe_split_report import summarize
from moe_split_swap import ALT, BASE, RUN, OLD, OUT, lab, read, freeze


def main():
    audit=RUN/'probe'
    audit.mkdir(exist_ok=True)
    original=read(OUT/'inputs.json')
    swap=read(RUN/'plan.json')
    files=[probe.EXE,Path(probe.__file__),lab.BIN/'ggml-cuda.dll',lab.BIN/'llama.dll',lab.MODEL,OLD/'cases.json',RUN/f'{ALT}.json']
    for f in files:
        if lab.digest(f)!=(original|swap)[str(f)]: raise ValueError(f)
    freeze(audit/'inputs.json',{str(f):lab.digest(f) for f in [Path(__file__),OUT/'inputs.json',RUN/'plan.json',
                                 RUN/f'finch/{ALT}.json',OUT/f'{BASE}-heads.csv',lab.ROOT/'moe_split_report.py']})
    probe.OLD=RUN
    probe.OUT=lab.LAB=audit
    if not (audit/f'{ALT}.log').exists(): probe.collect(ALT,read(OLD/'cases.json'),False)
    rows=[]
    for name,path in [(BASE,OUT),(ALT,audit)]:
        with (path/f'{name}-heads.csv').open(encoding='utf8',newline='') as f:
            data=[r for r in csv.DictReader(f) if r['step']=='1']
        for r in data:
            for key in probe.FIELDS: r[key]=float(r[key])
        for il in ['all',*map(str,range(28))]:
            group=[r for r in data if il=='all' or r['layer']==il]
            s=summarize(group)
            rows.append(dict(name=name,layer=il,**s))
            if il in ('all','8','25'):
                print(name,il,'K/V/KV %',*[round(s[k]*100,3) for k in ('k_rel','v_rel','both_rel')],
                      'lost / gained',s['lost'],s['gained'],'V2',round(s['v2'],2))
    lab.write('comparison.csv',rows)


if __name__=='__main__': main()
