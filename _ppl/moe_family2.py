"""Fixed-budget AP experiments on the native 28-layer MiniCPM5. GPU only."""
import csv
from pathlib import Path
import random
import statistics as st
import sys

import moe_family as family
import moe_family_keys as keys
import moe_family_time as timing
from moe_rebalance import CAL, V3, freeze, lab, read, loss, risk

OLD = timing.ROOT/'profiles'
OUT = OLD.parents[1]/'family2'
BASE = {'ori':'ori-q25-v128','rat':'rat-old','vem':'vem-old'}
REF = {'ori':'ori','rat':'rat','vem':'ina'}
SENSITIVE = {17,18,19,20,21,22,23,24,25,26,27}
FIELDS = ('ppl','kld','top')
ORIGINAL_PARSE = lab.parse_score
ORIGINAL_AUDIT = timing.audit


def audit(profile,log,slots=512):
    cfg = read(profile)
    metric = cfg['attention_error']
    suffix = ''
    if 'search_steps' in cfg: suffix += f" search_steps={cfg['search_steps']}"
    if 'v_norm_pct' in metric: suffix += f" v_norm_pct={metric['v_norm_pct']}"
    if 'layer_query_pct' in metric: suffix += ' layer_query_pct='+','.join(map(str,metric['layer_query_pct']))
    lines = [s for s in log.splitlines() if 'AP_AUDIT cache=full' in s]
    if not lines or not all(s.endswith(suffix) for s in lines): raise ValueError((profile,lines,suffix))
    clean = '\n'.join(s.removesuffix(suffix) for s in lines)
    return ORIGINAL_AUDIT(profile,clean,slots)+suffix


def parse(log,policy,path,chunks):
    row = ORIGINAL_PARSE(log,policy,path,chunks)
    if isinstance(policy,Path):
        line = audit(policy,log)
        with path.open('w',encoding='utf8') as f:
            f.write(line+'\n')
            for s in log.splitlines():
                if any(k in s for k in ('CUDA0 KV buffer size','## SPLIT','Mean PPL','Mean    KLD','Same top p','over ')):
                    f.write(s[:180]+'\n')
    return row


def prompts():
    for i,t in enumerate(lab.CORPORA):
        rng = random.Random(261231+i)
        text = t.read_text(encoding='utf8')[46300:50700]
        if len(text)!=4400: raise ValueError(t)
        nums = rng.sample(range(10000,100000),11)
        while any(str(n) in text for n in nums): nums = rng.sample(range(10000,100000),11)
        for depth in (10,50,90):
            for swap in (False,True):
                values = nums[:10]
                if swap: values[0],values[-1] = values[-1],values[0]
                parts = [text[j:j+220] for j in range(0,4400,220)]
                for j,n in enumerate(values): parts[2*j]+=f'\nArchive {chr(65+j)}: passkey {n}.\n'
                parts.insert(depth//5,f'\nArchive EIDER: passkey {nums[10]}.\n')
                prompt = ('Find the five-digit passkey of archive EIDER in the notes.\n'+'\n'.join(parts)
                          +'\nCopy only the five digits for EIDER.\nArchive EIDER: passkey')
                yield dict(text=t.stem,depth=depth,swap=swap,key=str(nums[10]),prompt=prompt)


def candidates():
    for tag,name in BASE.items():
        def make(label,steps=0,norm=0,early=25,late=25,swap=None):
            cfg = read(OLD/f'{name}.json')
            if steps: cfg['search_steps'] = steps
            metric = cfg['attention_error']
            if norm: metric['v_norm_pct'] = norm
            if early!=late: metric['layer_query_pct'] = [late if i in SENSITIVE else early for i in range(28)]
            if swap is not None:
                layers = cfg['layers']
                layers['25'] = dict(k_groups=layers['25']['k_groups'],v_type='ina')
                layers[str(swap)].update(v_type='vem',v_reviewed=True,
                    v_delta_kld=read(family.V4/'selection.json')['deltas'][str(swap)])
            return tag+'-'+label,cfg
        yield make('prev')
        if tag=='ori':
            for n in (4,8,12,16): yield make('s'+str(n),steps=n)
        elif tag=='rat':
            yield make('early',early=35,late=15)
            yield make('late',early=15,late=35)
            yield make('norm',norm=75)
            yield make('s8',steps=8)
            yield make('balanced',steps=8,norm=50,early=30,late=20)
        else:
            yield make('half',norm=50)
            yield make('norm',norm=100)
            yield make('early',early=35,late=10)
            yield make('late',early=10,late=35)
            yield make('s12',steps=12,norm=75)
            yield make('protect',norm=75,early=30,late=15,swap=8)
            yield make('protect16',steps=12,norm=75,early=30,late=15,swap=16)


def setup():
    OUT.mkdir(exist_ok=True)
    lab.LAB = family.OUT = OUT
    lab.parse_score = parse
    family.audit = timing.audit = keys.audit = audit
    model = lab.check_inputs()
    expected = read(OLD/'inputs.json') | read(OLD/'plan.json')
    if model!=expected[str(lab.MODEL)]: raise ValueError('model')
    for f in [*lab.CORPORA,*CAL,*[OLD/f'{n}.json' for n in BASE.values()]]:
        if lab.digest(f)!=expected[str(f)]: raise ValueError(f)
    profiles = {n:freeze(OUT/f'{n}.json',cfg) for n,cfg in candidates()}
    new = freeze(OUT/'eider.json',list(prompts()))
    # Reuse prior diagnostic questions only for VEM selection. No EIDER answers before freeze.
    old = freeze(OUT/'replay.json',read(OLD/'ibis.json')+[c for c in read(OUT.parent/'metric3/cases.json') if not c['swap']])
    repo = lab.ROOT.parent
    files = [Path(__file__),Path(family.__file__),Path(keys.__file__),Path(timing.__file__),lab.ROOT/'moe_rebalance.py',
             timing.SOURCE,repo/'src/llama-ap-kv-policy.cpp',repo/'src/llama-ap-kv-policy.h',repo/'src/llama-kv-cache.cpp',
             lab.COMMON[0],keys.SERVER,lab.BIN/'llama-server-impl.dll',OUT/'inputs.json',OLD/'quality.csv',OLD/'controls.csv',
             *CAL,*profiles.values(),new,old]
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    return profiles


def retrieve(suite,profiles):
    out = OUT/suite
    out.mkdir(exist_ok=True)
    cases = read(OUT/f'{suite}.json')
    totals,rows = {},[]
    for n,p in profiles.items():
        group = keys.run(out,n,p,cases)
        if len(group)!=len(cases): raise ValueError(n)
        for i,(r,c) in enumerate(zip(group,cases,strict=True)):
            if any(r[k]!=c[k] for k in ('text','depth','key')) or (i<len(rows) and rows[i]['tokens']!=r['tokens']):
                raise ValueError(r)
            rows.append(dict(index=i,**r))
        totals[n] = sum(r['hit'] for r in group)
        print(suite,n,totals[n],'/18',flush=True)
    lab.LAB = OUT
    lab.write(suite+'.csv',rows)
    return totals


def select(profiles):
    rows = family.measure('screen',profiles)
    picks = {}
    for tag in BASE:
        scores = []
        def group(n): return [r for r in rows if r['name']==n]
        for n,p in profiles.items():
            if not n.startswith(tag+'-'): continue
            sample = group(n)
            pairs = list(zip(sample,group(tag+'-prev'),strict=True))
            worst = max(a['ppl']/b['ppl']-1 for a,b in pairs)
            score = risk([loss(a,b) for a,b in pairs])
            if tag=='rat': score += 2*max(worst,0)+st.mean(a['ppl']/b['ppl']-1 for a,b in pairs)
            scores.append(dict(name=n,score=score,worst=worst,**{k:st.mean(r[k] for r in sample) for k in FIELDS}))
        if tag=='vem':
            hits = retrieve('replay',{s['name']:profiles[s['name']] for s in scores})
            for s in scores:
                s['replay'] = hits[s['name']]
                s['score'] += .05*(hits['vem-prev']-hits[s['name']])
        best = min(scores[1:],key=lambda r:r['score'])['name']
        picks[tag] = dict(candidate=best,checksum=lab.digest(profiles[best]),scores=scores)
        print(tag,best,[(s['name'],round(s['score'],4)) for s in scores],flush=True)
    freeze(OUT/'selection.json',picks)


def evaluate(chosen):
    rows = family.measure('quality',dict(ori='ori',rat='rat',ina='ina',**chosen))
    previous = {}
    for file in ('quality','controls'):
        with (OLD/f'{file}.csv').open(encoding='utf8') as f:
            for r in csv.DictReader(f): previous[r['text'],r['name']] = r
    summary = []
    for n in dict.fromkeys(r['name'] for r in rows):
        g = [r for r in rows if r['name']==n]
        if len({(r['text'],r['rep']) for r in g})!=9: raise ValueError(n)
        for r in g:
            if n.endswith('-prev') or n in REF.values():
                prev = previous[r['text'],BASE[n[:3]] if n.endswith('-prev') else n]
                if any(r[k]!=float(prev[k]) for k in FIELDS): raise ValueError((prev,r))
        row = dict(name=n,**{k:st.mean(r[k] for r in g) for k in FIELDS})
        if n in chosen:
            for label,ref in [('stock',REF[n[:3]]),('prev',n[:3]+'-prev')]:
                b = [r for r in rows if r['name']==ref]
                row[label] = max(100*(a['ppl']/x['ppl']-1) for a,x in zip(g,b,strict=True))
        else: row.update(stock='',prev='')
        print(row,flush=True)
        summary.append(row)
    lab.write('summary.csv',summary)


def chosen(profiles):
    result = {}
    for t,s in read(OUT/'selection.json').items():
        n = s['candidate']
        if lab.digest(profiles[n])!=s['checksum']: raise ValueError(n)
        result[t+'-prev'] = profiles[t+'-prev']
        result[n] = profiles[n]
    return result


if __name__=='__main__':
    profiles = setup()
    for action in sys.argv[1:]:
        lab.LAB = OUT
        if action=='screen': select(profiles)
        elif action=='quality': evaluate(chosen(profiles))
        elif action=='keys': retrieve('eider',dict(f16='f16',ori='ori',rat='rat',ina='ina',**chosen(profiles)))
        elif action=='time': timing.show(timing.trace(OUT/'paired',chosen(profiles)))
        else: raise SystemExit(action)
