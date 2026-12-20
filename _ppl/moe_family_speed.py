"""MiniCPM5 ORI: paired warm-server prefill, generation and local request latency."""
import json
from pathlib import Path
import re
import socket
import statistics as st
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request

import moe_family as family
from moe_family_time import ROOT, audit
from moe_metric_keys import HTTP, SERVER
from moe_rebalance import freeze, lab, read

OUT = ROOT/'ori-speed'


def request(url, prompt):
    params = dict(prompt=prompt, temperature=0, seed=42, cache_prompt=False,
                  n_predict=32, ignore_eos=True, stream=False)
    req = Request(url+'/completion',json.dumps(params).encode(),{'Content-Type':'application/json'})
    start = time.perf_counter()
    with HTTP.open(req,timeout=90) as resp:
        result = json.load(resp)
    elapsed = 1000*(time.perf_counter()-start)
    t = result['timings']
    if (result['truncated'] or t['cache_n'] or t['prompt_n']!=result['tokens_evaluated'] or
            t['predicted_n']!=32 or result['tokens_predicted']!=32):
        raise ValueError(t)
    return dict(tokens=t['prompt_n'],pp_ms=t['prompt_ms'],tg_ms=t['predicted_ms'],
                pp_ts=t['prompt_per_second'],tg_ts=t['predicted_per_second'],wall_ms=elapsed)


def run(rep,name,profile,prompts):
    target = OUT/f'{rep}-{name}.json'
    if target.exists(): return read(target)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    log = target.with_suffix('.log')
    args = [SERVER,*lab.BASE,*lab.GPU_FLAGS,'-np','1','-c','4096','-b','512','-ub','512',
            '--host','127.0.0.1','--port',str(port),'--cache-ram','0','--no-webui','--no-context-shift']
    args += ['-ap-profile',profile] if profile else ['-ctk','ori','-ctv','ori']
    with log.open('wb') as stream:
        proc = subprocess.Popen(args,cwd=OUT,env=lab.env('adaptive'),stdin=subprocess.DEVNULL,
                                stdout=stream,stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+120
            while proc.poll() is None and time.monotonic()<deadline:
                try:
                    with HTTP.open(url+'/health',timeout=2) as resp:
                        if json.load(resp)['status']=='ok': break
                except (URLError,TimeoutError): pass
                time.sleep(.25)
            else: raise RuntimeError(log)
            request(url,prompts[-1]['prompt'])
            rows = [dict(rep=rep,name=name,text=c['text'],**request(url,c['prompt'])) for c in prompts]
        finally:
            if proc.poll() is None: proc.terminate()
            proc.wait(timeout=15)
    s = log.read_text(encoding='utf8',errors='replace')
    if ('offloaded 29/29 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s or 'MOE_ROUTE ' in s or
            set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'}): raise ValueError(log)
    if profile: audit(profile,s,4096)
    log.write_text('\n'.join(x[:250] for x in s.splitlines() if re.search(
        r'offloaded |## SPLIT|AP_AUDIT|KV buffer size|eval time',x)),encoding='utf8')
    freeze(target,rows)
    return rows


def main():
    chosen = family.selected(family.setup())
    configs = {'ori':None,**{n:p for n,p in chosen.items() if n.startswith('ori-')}}
    inputs = family.OUT/'ibis.json'
    cases = [c for c in read(inputs) if c['depth']==50]
    if len(cases)!=3: raise ValueError(inputs)
    OUT.mkdir(exist_ok=True)
    files = [Path(__file__),inputs,SERVER,lab.BIN/'llama-server-impl.dll',family.OUT/'plan.json',
             family.OUT/'selection.json',*[p for p in configs.values() if p]]
    freeze(OUT/'inputs.json',{str(p):lab.digest(p) for p in files})
    names = list(configs)
    rows = []
    for rep in range(3):
        for name in names[rep:]+names[:rep]:
            group = run(rep,name,configs[name],cases[rep:]+cases[:rep])
            print(rep,name,[round(r['wall_ms']) for r in group],flush=True)
            rows.extend(group)
    index = {(r['name'],r['rep'],r['text']):r for r in rows}
    if len(index)!=27: raise ValueError('incomplete pairs')
    lab.LAB = OUT
    lab.write('samples.csv',rows)
    for name in names:
        print(name,{k:round(st.median(r[k] for r in rows if r['name']==name),2)
                    for k in ('pp_ts','tg_ts','wall_ms')})
    for base in names[:2]:
        pairs = [(r,index[base,r['rep'],r['text']]) for r in rows if r['name']==names[2]]
        if any(a['tokens']!=b['tokens'] for a,b in pairs): raise ValueError('different prompt lengths')
        for key in ('pp_ts','tg_ts','wall_ms'):
            delta = [100*(a[key]/b[key]-1) for a,b in pairs]
            print(base,key,'paired delta %',round(st.median(delta),3),'wins',
                  sum(d<0 if key=='wall_ms' else d>0 for d in delta))


if __name__=='__main__': main()
