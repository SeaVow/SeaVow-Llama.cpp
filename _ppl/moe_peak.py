"""Metric3: one frozen worst-head direction per K block. MiniCPM5 GPU only."""
import csv
from pathlib import Path
import random
import re
import statistics as st
import sys

import moe_lab as lab
import moe_metric as metric
import moe_metric_keys as keys
import moe_lookup_timing as timing
from moe_rebalance import CAL, V3, freeze, loss, read, risk

OLD = timing.OLD
OUT = OLD.parent/'metric3'
BASE = 'vem-loose'
PROBES = {BASE:0, 'vem-peak25':25, 'vem-peak100':100}


def cases():
    # Same background, target and distractor values across all six cells per text.
    for i, text in enumerate(lab.CORPORA):
        rng = random.Random(260420+i)
        nums = rng.sample(range(10000,100000),11)
        filler = text.read_text(encoding='utf8')[34000:38400]
        if len(filler)!=4400 or any(str(n) in filler for n in nums): raise ValueError(text)
        for depth in (10,50,90):
            for swap in (False,True):
                values = nums[:10]
                if swap: values[0],values[9] = values[9],values[0]
                parts = [filler[j:j+220] for j in range(0,len(filler),220)]
                for j,n in enumerate(values):
                    parts[2*j] += f'\nArchive {chr(65+j)}: passkey {n}.\n'
                parts.insert(depth//5, f'\nArchive FINCH: passkey {nums[10]}.\n')
                prompt = ('Find the five-digit passkey of archive FINCH in the notes.\n'+'\n'.join(parts)
                          +'\nCopy only the five digits for FINCH.\nArchive FINCH: passkey')
                yield dict(text=text.stem, depth=depth, swap=swap, key=str(nums[10]), prompt=prompt)


def setup():
    lab.LAB = metric.OUT = OUT
    OUT.mkdir(exist_ok=True)
    model = lab.check_inputs()
    baseline = read(OLD/'inputs.json') | read(metric.V4/'inputs.json')
    if model!=baseline[str(lab.MODEL)]: raise ValueError(lab.MODEL)
    for p in [*lab.CORPORA,*CAL]:
        if lab.digest(p)!=baseline[str(p)]: raise ValueError(p)
    src = OLD/f'{BASE}.json'
    if lab.digest(src)!=read(OLD/'selection.json')['vem']['checksum']: raise ValueError(src)
    profiles = {}
    for name, pct in PROBES.items():
        cfg = read(src)
        if pct: cfg['attention_error']['query_peak_pct'] = pct
        profiles[name] = freeze(OUT/f'{name}.json',cfg)
    plan = freeze(OUT/'cases.json',list(cases()))
    repo = lab.ROOT.parent
    files = [Path(__file__),Path(metric.__file__),Path(keys.__file__),Path(timing.__file__),lab.ROOT/'moe_rebalance.py',
             timing.SOURCE, repo/'src/llama-ap-kv-policy.cpp',repo/'src/llama-ap-kv-policy.h',repo/'src/llama-kv-cache.cpp',
             OUT/'inputs.json',lab.COMMON[0],keys.SERVER,lab.BIN/'llama-server-impl.dll',*CAL,*profiles.values(),plan,
             OLD/'quality.csv',OLD/'screen.csv',OLD/'keys/cases.json',OLD/f'keys/{BASE}.json']
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    return profiles


def audit(path, name, slots=512):
    log = path.read_text(encoding='utf8')
    line = next(x for x in log.splitlines() if 'AP_AUDIT cache=full' in x)
    marker = f'slots={slots} payload={slots*6048} allocated={slots*6048+7168} encoder=cuda_cd_v2 query_pct=25 gate_pct=0 key_mse_slack_pct=15'
    pct = PROBES[name]
    if not line.rstrip().endswith(marker+(f' query_peak_pct={pct}' if pct else '')): raise ValueError(path)


def measure(profiles, screen=False):
    label = 'screen' if screen else 'quality'
    data = (CAL,2,1,metric.V4) if screen else (lab.CORPORA,8,3,V3)
    rows = metric.measure(label,profiles,*data)
    with (OLD/f'{label}.csv').open(encoding='utf8',newline='') as f:
        ref = {(r['text'],int(r['rep']),r['name']):r for r in csv.DictReader(f) if r['name'] in profiles}
    for r in rows:
        t,i,n = r['text'],r['rep'],r['name']
        if n!='ina': audit(OUT/f'{t}-{n}-{i}.log',n)
        if n in (BASE,'ina'):
            prev = ref.pop((t,i,n))
            if any(r[k]!=float(prev[k]) for k in ('ppl','kld','top')): raise ValueError((r,prev))
    if ref: raise ValueError(ref)
    return rows


def screen(profiles):
    rows = measure(profiles,True)
    scores = []
    for n in profiles:
        def group(name): return [r for r in rows if r['name']==name]
        sample = group(n)
        scores.append(dict(name=n,risk=risk([loss(a,b) for a,b in zip(sample,group(BASE),strict=True)]),
                           **{k:st.mean(x[k] for x in sample) for k in ('ppl','kld','top')}))
    # Even a losing probe is evaluated to test the retrieval hypothesis, never auto-promoted.
    chosen = min((s for s in scores if s['name']!=BASE),key=lambda s:s['risk'])['name']
    freeze(OUT/'selection.json',dict(candidate=chosen,checksum=lab.digest(profiles[chosen]),scores=scores))
    print(scores, 'frozen probe',chosen,flush=True)


def evaluate(profiles):
    rows = measure({'ina':'ina',**profiles})
    pairs = []
    candidate = next(n for n in profiles if n!=BASE)
    for ref in (BASE,'ina'):
        pair = dict(name=candidate,ref=ref)
        for k in ('ppl','kld','top'):
            def values(n): return [st.mean(r[k] for r in rows if r['name']==n and r['text']==t.stem) for t in lab.CORPORA]
            a,b = values(candidate),values(ref)
            pair[k] = st.mean(a)
            pair[k+'_delta'] = st.mean(a)-st.mean(b) if k=='top' else 100*(st.mean(a)/st.mean(b)-1)
            pair[k+'_wins'] = sum(x>y if k=='top' else x<y for x,y in zip(a,b,strict=True))
        pairs.append(pair)
        print(pair,flush=True)
    lab.write('pairs.csv',pairs)


def retrieval(profiles):
    rows = []
    for suite,path in [('finch',OUT/'cases.json'),('replay',OLD/'keys/cases.json')]:
        keys.OUT = OUT/suite
        keys.OUT.mkdir(exist_ok=True)
        prompts = read(path)
        configs = {'f16':'f16','ina':'ina',**profiles} if suite=='finch' else profiles
        tokens = None
        for name,p in configs.items():
            group = keys.run(name,p,prompts)
            if name in profiles: audit(keys.OUT/f'{name}.log',name,4096)
            if suite=='replay' and name==BASE and group!=read(OLD/f'keys/{name}.json'): raise ValueError('changed replay')
            lengths = [r['tokens'] for r in group]
            if tokens is not None and tokens!=lengths: raise ValueError('token mismatch')
            if suite=='finch' and lengths[::2]!=lengths[1::2]: raise ValueError('unequal pair')
            tokens = lengths
            for r,c in zip(group,prompts,strict=True):
                if r['key']!=c['key']: raise ValueError(r)
                labels = {v:k for k,v in re.findall(r'Archive ([A-J]): passkey (\d{5})\.',c['prompt'])}
                if len(labels)!=10: raise ValueError(c['text'])
                digits = re.findall(r'(?<!\d)\d{5}(?!\d)',r['answer'])
                kind = 'hit' if r['hit'] else labels.get(digits[0],'other') if len(digits)==1 else 'other'
                rows.append(dict(suite=suite,swap=c.get('swap',''),result=kind,**r))
            print(suite,name,'hits',sum(r['hit'] for r in group),'depth',
                  [sum(r['hit'] for r in group if r['depth']==d) for d in (10,50,90)],
                  'misses',[(r['text'],r['depth'],r['swap'],r['result']) for r in rows if r['suite']==suite and r['name']==name and not r['hit']],flush=True)
    lab.write('retrieval.csv',rows)


def profile_time(profiles):
    order = list(profiles)+list(reversed(profiles))
    data = timing.collect(profiles,order,3)
    if len(data)!=672: raise ValueError(len(data))
    layers = read(profiles[BASE])['layers']
    rows = []
    for i,name in enumerate(order):
        audit(OUT/f'trace-{i+1}.log',name)
        for j in range(3):
            start = (i*3+j)*56
            group = data[start:start+56]
            for k,(_,kernel) in enumerate(group):
                typ = layers[str(k//2)]['v_type'] if k%2 else 'ina'
                if 'hrs_'+typ not in kernel.lower(): raise ValueError(kernel)
            rows.append(dict(name=name,job=i,chunk=j,k_us=sum(t for t,_ in group[::2])/1000,
                             v_us=sum(t for t,_ in group[1::2])/1000,total_us=sum(t for t,_ in group)/1000))
    freeze(OUT/'timing.json',rows)
    lab.write('timing.csv',rows)
    for name in profiles:
        print(name, {k:st.median(r[k] for r in rows if r['name']==name) for k in ('k_us','v_us','total_us')})


if __name__=='__main__':
    configs = setup()
    if sys.argv[1]=='screen': screen(configs)
    else:
        pick = read(OUT/'selection.json')
        n = pick['candidate']
        if lab.digest(configs[n])!=pick['checksum']: raise ValueError(n)
        selected = {BASE:configs[BASE],n:configs[n]}
        for step in sys.argv[1:]:
            {'evaluate':evaluate,'keys':retrieval,'timing':profile_time}[step](selected)
