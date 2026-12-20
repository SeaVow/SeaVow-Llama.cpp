"""Recheck 32K GPU evidence independently of the queue and compare matched requests."""
import csv
import math
import statistics as st
import sys

from moe_tail import ROOT, BASE, TEMP, TEXTS, PROFILES_OUT, CASES, TOTAL, START, audit, lab, read, observe

TAIL = ROOT/'tail-lut'
LUT = ROOT/'gqa-lut'


def table(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def check_log(path,tag):
    log = path.read_text(encoding='utf8',errors='replace')
    audit(log,tag,32768)
    if 'truncated = 1' in log or 'failed line ' in log: raise ValueError(path)


def recovery():
    name = 'corpus05-1-rat-1'
    prior = TAIL/'missing-log'
    before,after = (read(p/(name+'.json')) for p in (prior,TAIL))
    for field in ('csv','reference','vocab'):
        if before[field]!=after[field]: raise ValueError((name,field))
    if lab.digest(prior/(name+'.csv'))!=before['csv']: raise ValueError(name)
    check_log(TAIL/(name+'.log'),'rat')
    current = observe(TAIL,read(BASE/'corpus05-ids.json'),1,'corpus05','rat',1,False)
    print('Re-run verified:',current)


def quality():
    recovery()
    plan = read(TAIL/'plan.json')
    summary = table(TAIL/'summary.csv')
    first = {r['tag']:r for r in table(TAIL/'first-pass-loss.csv') if r['axis']=='all'}
    groups = {case:[] for case in CASES}
    for text in TEXTS:
        ids = read(BASE/f'{text}-ids.json')
        if lab.digest(BASE/f'{text}-ids.json')!=plan['inputs'][text]: raise ValueError(text)
        ref = read(TAIL/f'{text}-0-f16-0.json')
        data = TEMP/f'tail-lut-{text}.f32'
        if data.exists() and (data.stat().st_size!=4*(TOTAL-START)*ref['vocab'] or lab.digest(data)!=ref['reference']):
            raise ValueError(data)
        hashes = {}
        for rep in range(3):
            for tag,mode in CASES:
                check_log(TAIL/f'{text}-{rep}-{tag}-{mode}.log',tag)
                row = observe(TAIL,ids,rep,text,tag,mode,False)
                if hashes.setdefault(tag,row['csv'])!=row['csv']: raise ValueError(row)
                groups[tag,mode].append(row)
    for (tag,mode),group in groups.items():
        row, = [r for r in summary if (r['tag'],int(r['gqa']))==(tag,mode)]
        values = dict(pooled_ppl=math.exp(st.mean(r['nll'] for r in group)),
                      kld=st.mean(r['kld'] for r in group),top=st.mean(r['top'] for r in group))
        for k,x in values.items():
            if abs(x-float(row[k]))>1e-9: raise ValueError(row)
            if mode and abs(x-float(first[tag][{'pooled_ppl':'ppl','top':'same_top','kld':'kld'}[k]]))>1e-9:
                raise ValueError((tag,k))
        print(tag,mode,len(group),values)
    print('63 GPU runs, 27 matched on/off score pairs, 42 matched repeats')


def requests(folder,tag):
    result = {}
    for rep in range(3):
        label = folder/f'long-{rep}-{tag}'
        check_log(label.with_suffix('.log'),tag)
        for text,row in zip(TEXTS[rep:]+TEXTS[:rep],read(label.with_suffix('.json')),strict=True):
            if (row['text']!=text or row['tag']!=tag or row['rep']!=rep or row['cached'] or
                    row['tokens']!=TOTAL or len(row['ids'])!=32 or row['checksum']!=lab.digest(BASE/f'{text}-ids.json') or
                    not all(0<row[k]<math.inf for k in ('tg','pp'))): raise ValueError((label,row))
            result[rep,text]=row
    return result


def service():
    output = []
    baseline = requests(BASE,'f16')
    for tag in PROFILES_OUT:
        old = requests(BASE,tag)
        split = requests(ROOT/'gqa-split',tag)
        lut = requests(LUT,tag)
        if any(lut[k]['ids']!=old[k]['ids'] or split[k]['ids']!=old[k]['ids'] for k in lut):
            raise ValueError(tag)
        row = dict(tag=tag,pp=st.median(r['pp'] for r in lut.values()),tg=st.median(r['tg'] for r in lut.values()))
        for name,ref in [('warp4',old),('split',split),('f16',baseline)]:
            changes = [100*(r['tg']/ref[k]['tg']-1) for k,r in lut.items()]
            row[name+'_pct'] = st.median(changes)
            row[name+'_wins'] = sum(x>0 for x in changes)
        print(row)
        output.append(row)
    lab.LAB=LUT
    lab.write('matched.csv',output)
    print('27 requests, 864 generated IDs match warp4 and split')


if __name__=='__main__':
    for task in sys.argv[1:]: {'recovery':recovery,'quality':quality,'service':service}[task]()
