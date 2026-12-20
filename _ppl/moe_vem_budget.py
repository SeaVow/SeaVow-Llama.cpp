"""Reassign one V bit to one K layer, checking both actual allocations and retrieval."""
from pathlib import Path
import random
import statistics as st
import sys
import moe_warp_verify as verify
from moe_warp_verify import ROOT, exp, family, lab, f, read, freeze, PROFILES, FIELDS

OUT = ROOT/'vem-budget'


def cases():
    for i,text in enumerate(exp.HOLD):
        filler = text.read_text(encoding='utf8')[50100:56700]
        if len(filler)!=6600: raise ValueError(text)
        rng = random.Random(270311+i)
        for d in (10,50,90):
            nums = rng.sample(range(10000,100000),11)
            while any(str(n) in filler for n in nums): nums = rng.sample(range(10000,100000),11)
            for swap in (False,True):
                vals = nums[:10]
                if swap: vals.reverse()
                parts = [filler[j:j+330] for j in range(0,6600,330)]
                for j,n in enumerate(vals): parts[2*j]+=f'\nArchive {chr(65+j)}: passkey {n}.\n'
                parts.insert(d//5,f'\nArchive TERN: passkey {nums[-1]}.\n')
                p = ('Find the five-digit passkey of archive TERN in the notes.\n'+'\n'.join(parts)
                     +'\nCopy only the five digits for TERN.\nArchive TERN: passkey')
                yield dict(text=text.stem,depth=d,swap=swap,key=str(nums[-1]),prompt=p)


def setup():
    verify.setup()
    OUT.mkdir(exist_ok=True)
    lab.LAB = exp.OUT = f.OUT = family.OUT = OUT
    f.timing.audit = f.keys.audit = f.audit
    profiles = {'vem-prev':freeze(OUT/'vem-prev.json',read(PROFILES['vem']))}
    deltas = read(family.V4/'selection.json')['deltas']
    for key in (18,20,26):
        for value in (8,16):
            cfg = read(PROFILES['vem'])
            cfg['layers'][str(key)]['k_groups'][0]['type'] = 'rat'
            cfg['layers'][str(value)].update(v_type='vem',v_reviewed=True,v_delta_kld=deltas[str(value)])
            name = f'vem-k{key}v{value}'
            profiles[name] = freeze(OUT/f'{name}.json',cfg)
    test = freeze(OUT/'tern.json',list(cases()))
    replay = freeze(OUT/'replay.json',read(ROOT/'family2/replay.json'))
    files = [Path(__file__),Path(verify.__file__),Path(f.__file__),Path(exp.__file__),verify.OUT/'plan.json',
             test,replay,*profiles.values(),*exp.CAL,*exp.HOLD,family.V4/'selection.json']
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    return profiles


def select(profiles):
    rows = exp.fresh('cal',profiles,exp.CAL,8,1)
    baseline = [r for r in rows if r['name']=='vem-prev']
    ranks = []
    for name in profiles:
        group = [r for r in rows if r['name']==name]
        pairs = list(zip(group,baseline,strict=True))
        score = f.risk([f.loss(a,b) for a,b in pairs])
        ranks.append(dict(name=name,score=score,**{k:st.mean(r[k] for r in group) for k in FIELDS}))
    pool = sorted(ranks[1:],key=lambda r:r['score'])[:3]
    hits = f.retrieve('replay',{r['name']:profiles[r['name']] for r in [ranks[0],*pool]})
    for r in pool:
        r['hits'] = hits[r['name']]
        r['combined'] = r['score']+.025*(hits['vem-prev']-r['hits'])
    winner = min(pool,key=lambda r:r['combined'])['name']
    print(winner,ranks,flush=True)
    freeze(OUT/'selection.json',dict(vem=dict(candidate=winner,checksum=lab.digest(profiles[winner]),scores=ranks)))


if __name__=='__main__':
    profiles = setup()
    for task in sys.argv[1:]:
        lab.LAB = OUT
        if task=='screen':
            select(profiles)
            continue
        chosen = f.chosen(profiles)
        group = dict(ina='ina',**chosen)
        if task=='quality': exp.report(family.measure('quality',group),'quality')
        elif task=='hold': exp.report(exp.fresh('hold',group,exp.HOLD,8,3),'hold')
        elif task=='keys':
            f.retrieve('tern',dict(f16='f16',**group))
            freeze(OUT/'plover.json',read(ROOT/'warp-grid/plover.json'))
            f.retrieve('plover',group)
        elif task=='time': f.timing.show(f.timing.trace(OUT/'paired',chosen))
        else: raise SystemExit(task)
