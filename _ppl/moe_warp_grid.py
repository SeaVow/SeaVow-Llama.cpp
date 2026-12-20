"""One final fixed-grid study; hold out new passkeys, and never tune on them."""
from pathlib import Path
import statistics as st
import sys
import random
import moe_warp_verify as verify
from moe_warp_verify import FIELDS, ROOT, exp, family, lab, f, read, freeze, PROFILES

OUT = ROOT/'warp-grid'


def questions():
    for i,text in enumerate(lab.CORPORA):
        rng = random.Random(270128+i)
        raw = text.read_text(encoding='utf8')[23600:30200]
        if len(raw)!=6600: raise ValueError(text)
        for depth in (10,50,90):
            nums = rng.sample(range(10000,100000),11)
            while any(str(n) in raw for n in nums): nums = rng.sample(range(10000,100000),11)
            for swap in (False,True):
                parts = [raw[a:a+330] for a in range(0,6600,330)]
                vals = nums[:10]
                if swap: vals.reverse()
                for j,n in enumerate(vals): parts[2*j]+=f'\nArchive {chr(65+j)}: passkey {n}.\n'
                parts.insert(depth//5,f'\nArchive PLOVER: passkey {nums[-1]}.\n')
                prompt = ('Find the five-digit passkey of archive PLOVER in the notes.\n'+'\n'.join(parts)
                          +'\nCopy only the five digits for PLOVER.\nArchive PLOVER: passkey')
                yield dict(text=text.stem,depth=depth,swap=swap,key=str(nums[-1]),prompt=prompt)


def setup():
    verify.setup()
    OUT.mkdir(exist_ok=True)
    lab.LAB = exp.OUT = f.OUT = family.OUT = OUT
    f.timing.audit = f.keys.audit = f.audit
    configs = {}
    for tag,steps in [('ori',[9,11,13,15]),('rat',[9,11,13,15]),('vem',[10,12,14,16])]:
        for n in [0,*steps]:
            cfg = read(PROFILES[tag])
            if n: cfg['search_steps'] = n
            name = tag+('-s'+str(n) if n else '-prev')
            configs[name] = freeze(OUT/f'{name}.json',cfg)
    questions_file = freeze(OUT/'plover.json',list(questions()))
    old = freeze(OUT/'replay.json',read(ROOT/'family2/replay.json'))
    files = [Path(__file__),Path(verify.__file__),Path(f.__file__),Path(exp.__file__),verify.OUT/'plan.json',
             questions_file,old,*configs.values(),*exp.CAL,*exp.HOLD]
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    return configs


def select(configs):
    rows = exp.fresh('cal',configs,exp.CAL,8,1)
    picks = {}
    for t in PROFILES:
        names = [n for n in configs if n.startswith(t+'-')]
        base = [r for r in rows if r['name']==names[0]]
        scores = []
        hits = f.retrieve('replay',{n:configs[n] for n in names}) if t=='vem' else {}
        for n in names:
            sample = [r for r in rows if r['name']==n]
            pairs = list(zip(sample,base,strict=True))
            worst = max(a['ppl']/b['ppl']-1 for a,b in pairs)
            score = f.risk([f.loss(a,b) for a,b in pairs])+max(0,worst-.01)
            if t=='rat': score += 4*st.mean(a['ppl']/b['ppl']-1 for a,b in pairs)
            if hits: score += .02*(hits[names[0]]-hits[n])
            scores.append(dict(name=n,score=score,worst=worst,hits=hits.get(n),**{k:st.mean(r[k] for r in sample) for k in FIELDS}))
        best = min(scores[1:],key=lambda s:s['score'])['name']
        picks[t] = dict(candidate=best,checksum=lab.digest(configs[best]),scores=scores)
        print(t,best,[(r['name'],round(r['score'],4)) for r in scores],flush=True)
    freeze(OUT/'selection.json',picks)


if __name__=='__main__':
    configs = setup()
    for task in sys.argv[1:]:
        lab.LAB = OUT
        if task=='screen':
            select(configs)
            continue
        chosen = f.chosen(configs)
        group = dict(ori='ori',rat='rat',ina='ina',**chosen)
        if task=='quality': exp.report(family.measure('quality',group),'quality')
        elif task=='hold': exp.report(exp.fresh('hold',group,exp.HOLD,8,3),'hold')
        elif task=='keys': f.retrieve('plover',dict(f16='f16',**group))
        elif task=='time': f.timing.show(f.timing.trace(OUT/'paired',chosen))
        else: raise SystemExit(task)
