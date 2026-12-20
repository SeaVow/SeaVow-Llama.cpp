"""Compare current AP profiles before/after low-latency CUDA decode specialization."""
import json
from pathlib import Path
import statistics as st
import sys
import time

import moe_decode as regular
from moe_decode import lab, read, freeze, speed, SOURCE
from moe_family2 import audit

ROOT = regular.ROOT.parent/'ap-decode'
PROFILES = {k:regular.ROOT.parent/d for k,d in {
    'ori':'family2/ori-prev.json','rat':'family3/rat-s10.json','vem':'family2/vem-prev.json'}.items()}


def measure(out,rep,name,cases):
    path = out/f'{rep}-{name}.json'
    if path.exists(): return read(path)
    profile = PROFILES[name]
    return speed.run(rep,name,profile,cases)


def request(url,prompt):
    params = dict(prompt=prompt,temperature=0,seed=42,cache_prompt=False,n_predict=32,
                  ignore_eos=True,stream=False,return_tokens=True)
    req = speed.Request(url+'/completion',json.dumps(params).encode(),{'Content-Type':'application/json'})
    start = time.perf_counter()
    with speed.HTTP.open(req,timeout=90) as resp: r = json.load(resp)
    wall = 1000*(time.perf_counter()-start)
    t = r['timings']
    if (r['truncated'] or t['cache_n'] or t['prompt_n']!=r['tokens_evaluated'] or
            t['predicted_n']!=32 or len(r['tokens'])!=32): raise ValueError(t)
    return dict(tokens=t['prompt_n'],pp_ts=t['prompt_per_second'],tg_ts=t['predicted_per_second'],wall_ms=wall,ids=r['tokens'])


def main():
    out = ROOT/sys.argv[1]
    out.mkdir(parents=True,exist_ok=True)
    lab.LAB = speed.OUT = out
    speed.audit = audit
    speed.request = request
    lab.check_inputs()
    inputs = regular.ROOT/'cases.json'
    files = [Path(__file__),Path(speed.__file__),SOURCE,SOURCE.with_name('hrs-decode.cuh'),lab.ROOT/'moe_family2.py',
             out/'inputs.json',inputs,speed.SERVER,lab.BIN/'llama-server-impl.dll',*PROFILES.values()]
    freeze(out/'plan.json',{str(p):lab.digest(p) for p in files})
    cases = [r for r in read(inputs) if r['depth']==50]
    names = list(PROFILES)
    rows = []
    for i in range(3):
        for name in names[i:]+names[:i]:
            group = measure(out,i,name,cases[i:]+cases[:i])
            rows.extend(group)
            print(i,name,round(st.median(x['tg_ts'] for x in group),2),flush=True)
    lab.write('server.csv',rows)
    for name in names:
        print(name,{k:round(st.median(r[k] for r in rows if r['name']==name),3) for k in ('pp_ts','tg_ts','wall_ms')})
    if out.name!='before':
        for r in rows:
            prev = next(x for x in read(ROOT/'before'/f"{r['rep']}-{r['name']}.json") if x['text']==r['text'])
            if prev['ids']!=r['ids'] or prev['tokens']!=r['tokens']: raise ValueError((prev,r))
        print('Exact continuation agreement: 27 x 32 tokens')


if __name__=='__main__': main()
