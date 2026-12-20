"""Sparse query changes chosen on calibration only; matched prompt and quality checks."""
import sys
import statistics as st
from pathlib import Path
import moe_position as pos
from moe_position import lab, verify, ROOT, PROFILES, f, read, freeze
from moe_warp_verify import exp, family

OUT = ROOT/'anchor'


def setup():
    verify.setup()
    OUT.mkdir(exist_ok=True)
    lab.LAB = family.OUT = exp.OUT = f.OUT = OUT
    f.keys.audit = f.timing.audit = f.audit
    configs = {}
    for tag in ('vem','rat'):
        configs[tag+'-prev'] = freeze(OUT/f'{tag}-prev.json',read(PROFILES[tag]))
        for group,layers in [('k18',[18]),('pair',[18,20]),('late',[18,20,25,26])]:
            for weight in (10,45):
                cfg = read(PROFILES[tag])
                cfg['attention_error']['layer_query_pct'] = [weight if i in layers else 25 for i in range(28)]
                name = f'{tag}-{group}-{weight}'
                configs[name] = freeze(OUT/f'{name}.json',cfg)
    replay = freeze(OUT/'replay.json',read(ROOT/'family2/replay.json'))
    hold = freeze(OUT/'gannet.json',list(pos.questions(exp.HOLD,270617,'GANNET')))
    plover = freeze(OUT/'plover.json',read(ROOT/'warp-grid/plover.json'))
    files = [Path(__file__),Path(pos.__file__),Path(f.__file__),Path(exp.__file__),*configs.values(),hold,plover,replay,
             *exp.CAL,*exp.HOLD,verify.OUT/'plan.json',pos.OUT/'plan.json',pos.SERVER,lab.BIN/'llama-server-impl.dll']
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    return configs


def select(configs):
    rows = exp.fresh('cal',configs,exp.CAL,8,1)
    picks = {}
    for tag in ('vem','rat'):
        def group(n): return [r for r in rows if r['name']==n]
        base = tag+'-prev'
        scores = []
        for name in configs:
            if not name.startswith(tag+'-'): continue
            pairs = list(zip(group(name),group(base),strict=True))
            worst = max(a['ppl']/b['ppl']-1 for a,b in pairs)
            score = f.risk([f.loss(a,b) for a,b in pairs])+2*max(0,worst-.01)
            if tag=='rat': score+=3*st.mean(a['ppl']/b['ppl']-1 for a,b in pairs)
            scores.append(dict(name=name,score=score,worst=worst,**{k:st.mean(r[k] for r in group(name)) for k in verify.FIELDS}))
        pool = sorted(scores[1:],key=lambda s:s['score'])[:2]
        if tag=='vem':
            evidence = [scores[0],*pool]
            hits = f.retrieve('replay',{s['name']:configs[s['name']] for s in evidence})
            for s in evidence:
                s['hits'] = hits[s['name']]
                s['score'] += .02*(hits[base]-hits[s['name']])
        winner = min(pool,key=lambda r:r['score'])['name']
        picks[tag] = dict(candidate=winner,checksum=lab.digest(configs[winner]),scores=scores)
        print(tag,winner,[(s['name'],round(s['score'],5),round(s['kld'],6)) for s in scores],flush=True)
    freeze(OUT/'selection.json',picks)


def ranks(directory):
    lab.LAB = directory
    results = []
    for name in dict.fromkeys(r['name'] for r in verify.rows(directory/'results.csv')):
        group = read(directory/f'{name}.json')
        for r in group:
            prefix = r['key'][:3]
            rank = next((i+1 for i,(token,_) in enumerate(r['top']) if token.strip()==prefix),None)
            if r['hit'] and (r['first_token'].strip()!=prefix or rank!=1): raise ValueError(r)
            results.append(dict(name=name,text=r['text'],depth=r['depth'],mode=r['mode'],key=r['key'],hit=r['hit'],
                                prefix=prefix,output=r['first_token'],rank3=rank,copy=r['copy']))
        print(directory.name,name,'correct prefixes',sum(r['first_token'].strip()==r['key'][:3] for r in group),
              'wrong ranks',[r['rank3'] for r in results if r['name']==name and not r['hit']])
    lab.write('prefix.csv',results)


if __name__=='__main__':
    configs = setup()
    for task in sys.argv[1:]:
        lab.LAB = OUT
        if task=='screen':
            select(configs)
            continue
        chosen = f.chosen(configs)
        group = dict(ina='ina',rat='rat',**chosen)
        if task=='quality': exp.report(family.measure('quality',group),'quality')
        elif task=='hold': exp.report(exp.fresh('hold',group,exp.HOLD,8,3),'hold')
        elif task=='recheck':
            f.retrieve('plover',chosen)
            ranks(pos.OUT)
        elif task=='keys':
            out = OUT/'gannet'
            out.mkdir(exist_ok=True)
            pos.compare(out,dict(f16='f16',**group),read(OUT/'gannet.json'))
            ranks(out)
        elif task=='time': f.timing.show(f.timing.trace(OUT/'paired',chosen))
        else: raise SystemExit(task)
