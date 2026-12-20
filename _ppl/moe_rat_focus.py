"""RAT depth study: vary only the late layers with the largest K error / retrieval mass."""
from pathlib import Path
import statistics as st
import sys

import moe_family3 as exp
from moe_family3 import f, family, lab, freeze, read, timing, FIELDS

OUT = exp.OUT.parent/'rat-focus'


def setup():
    exp.setup()
    family.OUT = lab.LAB = OUT
    OUT.mkdir(exist_ok=True)
    profiles = {}
    for base in ('prev','s10'):
        for suffix,pct in [('base',25),('protect',10),('boost',40),('iso',0)]:
            cfg = read(exp.OUT/f'rat-{base}.json')
            if pct!=25:
                cfg['attention_error']['layer_query_pct'] = [pct if i in (17,18,20,21,24,26,27) else 25 for i in range(28)]
            name = 'rat-'+base+'-'+suffix
            profiles[name] = freeze(OUT/f'{name}.json',cfg)
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in [Path(__file__),exp.OUT/'plan.json',*profiles.values()]})
    exp.OUT = f.OUT = OUT
    return profiles


def select(profiles):
    rows = exp.fresh('cal',profiles,exp.CAL,8,1)
    def sample(name): return [x for x in rows if x['name']==name]
    ranks = []
    for name in profiles:
        if name.endswith('base'): continue
        group = sample(name)
        pairs = list(zip(group,sample('rat-prev-base'),strict=True))
        p = [a['ppl']/b['ppl']-1 for a,b in pairs]
        score = f.risk([f.loss(a,b) for a,b in pairs])+3*st.mean(p)+2*max(0,max(p)-.01)
        ranks.append(dict(name=name,score=score,**{k:st.mean(x[k] for x in group) for k in FIELDS}))
    n = min(ranks,key=lambda x:x['score'])['name']
    freeze(OUT/'selection.json',dict(candidate=n,checksum=lab.digest(profiles[n]),scores=ranks))
    print(n,ranks,flush=True)


if __name__=='__main__':
    profiles = setup()
    for action in sys.argv[1:]:
        lab.LAB = OUT
        if action=='screen':
            select(profiles)
            continue
        pick = read(OUT/'selection.json')
        n = pick['candidate']
        if lab.digest(profiles[n])!=pick['checksum']: raise ValueError(n)
        group = {'rat':'rat',n:profiles[n]}
        if action=='quality': exp.report(family.measure('quality',group),'quality')
        elif action=='hold': exp.report(exp.fresh('hold',group,exp.HOLD,8,3),'hold')
        elif action=='keys':
            for suite,root in [('eider',exp.FIRST),('swift',OUT.parent/'family3')]:
                freeze(OUT/f'{suite}.json',read(root/f'{suite}.json'))
                f.retrieve(suite,group)
        elif action=='time': timing.show(timing.trace(OUT/'paired',{'rat-prev':profiles['rat-prev-base'],n:profiles[n]}))
        else: raise SystemExit(action)
