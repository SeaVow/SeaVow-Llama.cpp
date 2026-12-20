"""Read-only audit of the family1 report, including resumed measurements."""
import csv
from pathlib import Path
import re
import statistics as st

from moe_family_time import ROOT, V3, audit, lab, read


def rows(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def indexed(data, keys):
    result = {tuple(r[k] for k in keys):r for r in data}
    if len(result)!=len(data): raise ValueError(f'duplicate {keys}')
    return result


def main():
    handbook = lab.ROOT.parent/'docs/kv-cache-quantization-rd-handbook.md'
    doc = handbook.read_text(encoding='utf8')
    links = set(re.findall(r'\]\((\.\./_ppl/[^)]+)\)',doc))
    for link in links:
        if ('family1/' in link or 'moe_family' in link) and not (handbook.parent/link).exists():
            raise ValueError(link)
    profiles = ROOT/'profiles'
    texts = {p.stem for p in lab.CORPORA}
    cases = {(c['text'],str(c['depth'])):c for c in read(profiles/'ibis.json')}
    if len(cases)!=9 or any(c['prompt'].count(c['key'])!=1 for c in cases.values()): raise ValueError('cases')
    configs = {'ori','rat','ina','f16'}
    for directory,count in [(profiles,6),(ROOT/'rat2',2)]:
        data = rows(directory/'quality.csv')
        table = indexed(data,('name','text','rep'))
        names = {r['name'] for r in data}
        if len(names)!=count or len(data)!=count*9: raise ValueError(directory)
        configs.update(names)
        for name in sorted(names):
            profile = directory/f'{name}.json'
            for text in texts:
                repeated = set()
                for rep in ('0','1','2'):
                    r = table[name,text,rep]
                    path = directory/f'{text}-{name}-{rep}'
                    if r!={k:str(v) for k,v in read(path.with_suffix('.json')).items()}: raise ValueError(path)
                    audit(profile,path.with_suffix('.log').read_text(encoding='utf8'))
                    repeated.add(tuple(r[k] for k in ('bpw','ppl','kld','top')))
                if len(repeated)!=1: raise ValueError((text,name))
            audit(profile,(ROOT/f'ibis/{name}.log').read_text(encoding='utf8'),4096)
            ppl,kld,top = [st.mean(float(r[k]) for r in data if r['name']==name) for k in ('ppl','kld','top')]
            if f'| {ppl:.6f} | {kld:.6f} | {top:.3f}% |' not in doc: raise ValueError((name,ppl,kld,top))
    conventional = indexed(rows(V3/'quality.csv'),('name','text','rep'))
    controls = indexed(rows(profiles/'controls.csv'),('name','text'))
    for name in ('ori','rat','ina'):
        for text in texts:
            for rep in ('0','1','2'):
                if any(conventional[name,text,rep][k]!=controls[name,text][k] for k in ('ppl','kld','top')):
                    raise ValueError((name,text,rep))
    results = indexed(rows(ROOT/'ibis/retrieval.csv'),('name','text','depth'))
    if len(results)!=99 or len(configs)!=11: raise ValueError('IBIS size')
    for name in sorted(configs):
        hits = 0
        for (text,depth),case in cases.items():
            r = results[name,text,depth]
            hit = re.findall(r'(?<!\d)\d{5}(?!\d)',r['answer'])==[case['key']]
            if r['hit']!=str(hit) or r['tokens']!=results['f16',text,depth]['tokens']: raise ValueError(r)
            hits += hit
        print(name,hits,'/9')
    for folder,count in [('before',3),('after',3),('paired',6),('rat2/paired',2)]:
        samples = rows(ROOT/f'{folder}/timing.csv')
        names = {s['name'] for s in samples}
        if len(names)!=count or any(sum(s['name']==n for s in samples)!=6 for n in names): raise ValueError(folder)
    speed = indexed(rows(ROOT/'ori-speed/samples.csv'),('name','text','rep'))
    if len(speed)!=27: raise ValueError('server timing')
    for (name,text,rep),r in speed.items():
        if r['tokens']!=results[name,text,'50']['tokens'] or abs(float(r['tg_ts'])*float(r['tg_ms'])-31000)>1:
            raise ValueError(r)
    print('Verified: 72 AP quality rows, 27 conventional references, 99 IBIS answers, 84 kernel samples, 27 server measurements and family1 links.')


if __name__=='__main__': main()
