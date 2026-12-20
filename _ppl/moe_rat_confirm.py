"""RAT follow-up: predeclare a two-way Pareto comparison and reserve fresh text slices."""
from pathlib import Path
import statistics as st
import sys
import moe_rat_focus as focus
from moe_rat_focus import exp, f, lab, family, freeze, read, timing, FIELDS

OUT = focus.OUT.parent/'rat-confirm'


def setup():
    candidates = focus.setup()
    OUT.mkdir(exist_ok=True)
    family.OUT = lab.LAB = exp.OUT = f.OUT = OUT
    policies = {'rat':'rat'}
    for name,src in [('rat-s10-protect',candidates['rat-s10-protect']),('rat-early',exp.FIRST/'rat-early.json')]:
        policies[name] = freeze(OUT/f'{name}.json',read(src))
    texts = []
    for i in range(1,4):
        original = lab.ROOT/'suite10'/f'corpus0{i}.txt'
        path = OUT/f'reserve{i}.txt'
        data = original.read_text(encoding='utf8')[17000:37000]
        if path.exists() and path.read_text(encoding='utf8')!=data: raise ValueError(path)
        if not path.exists(): path.write_text(data,encoding='utf8',newline='')
        texts.append(path)
    files = [Path(__file__),focus.OUT/'plan.json',*texts,*list(policies.values())[1:]]
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    return policies,texts


def select(policies):
    rows = family.measure('quality',policies)
    exp.report(rows,'quality')
    def sample(n): return [r for r in rows if r['name']==n]
    def key(n):
        g = sample(n)
        diffs = [a['ppl']/b['ppl']-1 for a,b in zip(g,sample('rat'),strict=True)]
        return (max(diffs)>.01,st.mean(r['ppl'] for r in g),st.mean(r['kld'] for r in g))
    best = min(list(policies)[1:],key=key)
    freeze(OUT/'selection.json',dict(name=best,checksum=lab.digest(policies[best])))


if __name__=='__main__':
    policies,texts = setup()
    for action in sys.argv[1:]:
        lab.LAB = OUT
        if action=='select':
            select(policies)
            continue
        pick = read(OUT/'selection.json')
        n = pick['name']
        if lab.digest(policies[n])!=pick['checksum']: raise ValueError(n)
        group = {'rat':'rat',n:policies[n]}
        if action=='reserve': exp.report(exp.fresh('reserve',group,texts,8,3),'reserve')
        elif action=='hold': exp.report(exp.fresh('hold',group,exp.HOLD,8,3),'hold')
        elif action=='keys':
            for suite,root in [('eider',exp.FIRST),('swift',OUT.parent/'family3')]:
                freeze(OUT/f'{suite}.json',read(root/f'{suite}.json'))
                f.retrieve(suite,group)
        elif action=='time': timing.show(timing.trace(OUT/'paired',{'rat-prev':exp.FIRST/'rat-prev.json',n:policies[n]}))
        else: raise SystemExit(action)
