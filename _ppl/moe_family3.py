"""Longer calibration, frozen holdout and paired 3x3 verification for AP-Pro."""
import csv
from pathlib import Path
import random
import statistics as st
import sys
from tempfile import TemporaryDirectory

import moe_family2 as f
from moe_family2 import lab, read, freeze, timing, family, keys, CAL, REF, FIELDS

FIRST = f.OUT
OUT = FIRST.parent/'family3'
HOLD = [lab.ROOT/'suite10'/f'corpus0{i}.txt' for i in (1,2,3)]


def params():
    for tag in REF:
        def variant(label,base='prev',steps=0,norm=0,weight=None,restore=None,v128=False):
            cfg = read(FIRST/f'{tag}-{base}.json')
            metric = cfg['attention_error']
            if steps: cfg['search_steps'] = steps
            if norm: metric['v_norm_pct'] = norm
            if weight: metric['layer_query_pct'] = [weight[0] if i<17 else weight[1] for i in range(28)]
            if restore:
                a,b = map(str,restore)
                ls = cfg['layers']
                ls[a] = dict(k_groups=ls[a]['k_groups'],v_type='ina')
                ls[b].update(v_type='vem',v_reviewed=True,v_delta_kld=read(family.V4/'selection.json')['deltas'][b])
            if v128: cfg['v_rotation'] = 128
            return tag+'-'+label,cfg
        yield variant('prev')
        if tag=='ori':
            yield variant('s10',steps=10)
            yield variant('s14',steps=14)
            yield variant('focus',steps=12,weight=(20,30))
        elif tag=='rat':
            yield variant('early','early')
            yield variant('s10',steps=10)
            yield variant('s12',steps=12)
            yield variant('mild',steps=8,weight=(30,20))
            yield variant('soft',weight=(30,20))
            yield variant('offset',steps=10,norm=25)
        else:
            yield variant('v128',v128=True)
            yield variant('s16',steps=16)
            yield variant('mild',norm=20)
            yield variant('late',weight=(20,30))
            yield variant('l8',restore=(25,8),norm=20)
            yield variant('l16',restore=(25,16),norm=20)
            yield variant('l23',restore=(23,8))


def hold_cases():
    for i,t in enumerate(HOLD):
        rng = random.Random(270103+i)
        text = t.read_text(encoding='utf8')[38000:42400]
        if len(text)!=4400: raise ValueError(t)
        for j,d in enumerate((10,50,90)):
            nums = rng.sample(range(10000,100000),11)
            while any(str(n) in text for n in nums): nums = rng.sample(range(10000,100000),11)
            for swap in (False,True):
                vals = nums[:10]
                if swap: vals.reverse()
                parts = [text[a:a+220] for a in range(0,4400,220)]
                for k,n in enumerate(vals): parts[2*k]+=f'\nArchive {chr(65+k)}: passkey {n}.\n'
                parts.insert(d//5,f'\nArchive SWIFT: passkey {nums[-1]}.\n')
                prompt = ('Find the five-digit passkey of archive SWIFT in the notes.\n'+'\n'.join(parts)
                          +'\nCopy only the five digits for SWIFT.\nArchive SWIFT: passkey')
                yield dict(text=t.stem,depth=d,swap=swap,key=str(nums[-1]),prompt=prompt)


def setup():
    f.setup()
    f.OUT = family.OUT = lab.LAB = OUT
    OUT.mkdir(exist_ok=True)
    profiles = {n:freeze(OUT/f'{n}.json',p) for n,p in params()}
    prompts = freeze(OUT/'swift.json',list(hold_cases()))
    replay = freeze(OUT/'replay.json',read(FIRST/'replay.json'))
    files = [Path(__file__),FIRST/'plan.json',FIRST/'selection.json',*profiles.values(),prompts,replay,*HOLD]
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    return profiles


def fresh(label,profiles,texts,chunks,reps):
    # A new GPU f16 reference per text, never a base write through a shared link.
    lab.LAB = OUT
    rows = []
    for text in texts:
        jobs = [(text,n,i,p) for i in range(reps) for n,p in profiles.items()]
        def path(n,i): return OUT/f'{text.stem}-{n}-{i}.json'
        if any(not path(n,i).exists() for _,n,i,_ in jobs):
            ref = OUT/f'{text.stem}.kld'
            if ref.exists(): raise ValueError(f'unexpected shared file: {ref}')
            try:
                lab.batch(label+'-'+text.stem+'-base','stock',[(text,'f16ref',0,None)],chunks)
                lab.batch(label+'-'+text.stem,'adaptive',jobs,chunks)
            finally:
                ref.unlink(missing_ok=True)
        for _,n,i,p in jobs:
            target = path(n,i)
            if isinstance(p,Path): f.audit(p,target.with_suffix('.log').read_text(encoding='utf8'))
            rows.append(read(target))
    lab.write(label+'.csv',rows)
    return rows


def select(profiles):
    rows = fresh('cal',profiles,CAL,6,1)
    picks = {}
    for tag in REF:
        def group(name): return [r for r in rows if r['name']==name]
        baseline = group(tag+'-prev')
        ranks = []
        for name in profiles:
            if not name.startswith(tag+'-'): continue
            sample = group(name)
            pairs = list(zip(sample,baseline,strict=True))
            errors = [f.loss(a,b) for a,b in pairs]
            worst = max(a['ppl']/b['ppl']-1 for a,b in pairs)
            score = f.risk(errors)+max(0,worst-.01)
            if tag=='rat': score += 3*st.mean(a['ppl']/b['ppl']-1 for a,b in pairs)
            ranks.append(dict(name=name,score=score,worst=worst,**{k:st.mean(a[k] for a in sample) for k in FIELDS}))
        pool = sorted(ranks[1:],key=lambda r:r['score'])
        if tag=='vem':
            pool = pool[:3]
            hits = f.retrieve('replay',{s['name']:profiles[s['name']] for s in [ranks[0],*pool]})
            for s in [ranks[0],*pool]:
                s['hits'] = hits[s['name']]
                s['score'] += .025*(hits['vem-prev']-s['hits'])
        winner = min(pool,key=lambda r:r['score'])['name']
        picks[tag] = dict(candidate=winner,checksum=lab.digest(profiles[winner]),scores=ranks)
        print(tag,winner,[(r['name'],round(r['score'],4)) for r in ranks],flush=True)
    freeze(OUT/'selection.json',picks)


def report(rows,label):
    summary = []
    for n in dict.fromkeys(r['name'] for r in rows):
        group = [r for r in rows if r['name']==n]
        if len(group)!=9 or len({(r['text'],r['rep']) for r in group})!=9: raise ValueError(n)
        if any(len({tuple(r[k] for k in FIELDS) for r in group if r['text']==t})!=1 for t in {r['text'] for r in group}):
            raise ValueError('non-deterministic '+n)
        ref = REF[n[:3]] if '-' in n else n
        other = {(r['text'],r['rep']):r for r in rows if r['name']==ref}
        worst = max(100*(r['ppl']/other[r['text'],r['rep']]['ppl']-1) for r in group)
        s = dict(name=n,**{k:round(st.mean(r[k] for r in group),7) for k in FIELDS},worst=round(worst,4))
        print(label,s,flush=True)
        summary.append(s)
    lab.write(label+'-summary.csv',summary)


def spark():
    from ap_lab import invoke
    with (lab.ROOT/'compare5_cuda/batches.csv').open(encoding='utf-8-sig',newline='') as fp:
        expected = {r['config']:r for r in csv.DictReader(fp) if r['corpus']=='1'}
    text = HOLD[0]
    records = []
    with TemporaryDirectory(dir=timing.TEMP) as tmp:
        base = Path(tmp)/'spark.kld'
        invoke('f16',8,'base',text=text,base=base,strict=True,log=OUT/'spark-base.log')
        for t in REF:
            name = f'ap_{t}_pro'
            profile = lab.ROOT/'ap_frontier'/f'{name}.json'
            r = invoke(profile,8,'kl',text=text,base=base,strict=True,paired=True,log=OUT/f'spark-{t}.log')
            if any(abs(r[k]-float(expected[name][k]))>1e-6 for k in FIELDS): raise ValueError((name,r,expected[name]))
            print('Spark',name,*(r[k] for k in FIELDS))
            records.append(dict(name=name,profile=lab.digest(profile),**r))
    lab.save(OUT/'spark.json',records)


if __name__=='__main__':
    profiles = setup()
    for action in sys.argv[1:]:
        lab.LAB = OUT
        if action=='screen': select(profiles)
        elif action=='spark': spark()
        else:
            chosen = f.chosen(profiles)
            group = dict(ori='ori',rat='rat',ina='ina',**chosen)
            if action=='quality': report(family.measure('quality',group),'quality')
            elif action=='hold': report(fresh('hold',group,HOLD,8,3),'hold')
            elif action=='keys': f.retrieve('swift',dict(f16='f16',**group))
            elif action=='time': timing.show(timing.trace(OUT/'paired',chosen))
            else: raise SystemExit(action)
