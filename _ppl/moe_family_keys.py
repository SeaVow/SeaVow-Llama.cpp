"""Run all AP tiers on the same frozen prompts, including the pre-query ORI profile."""
import json
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request

import moe_family as family
import moe_family_rat as rat
from moe_family_time import ROOT, audit
from moe_metric_keys import HTTP, SERVER
from moe_rebalance import freeze, lab, read


def run(out,name,policy,cases):
    target=out/f'{name}.json'
    if target.exists(): return read(target)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    origin=f'http://127.0.0.1:{port}'
    args=[SERVER,*lab.BASE,*lab.GPU_FLAGS,'-np','1','-c','4096','-b','512','-ub','512',
          '--host','127.0.0.1','--port',str(port),'--cache-ram','0','--no-webui','--no-context-shift']
    args+=['-ap-profile',policy] if isinstance(policy,Path) else ['-ctk',policy,'-ctv',policy]
    log=target.with_suffix('.log')
    rows=[]
    with log.open('wb') as stream:
        p=subprocess.Popen(args,cwd=out,env=lab.env('adaptive'),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+120
            while p.poll() is None and time.monotonic()<deadline:
                try:
                    with HTTP.open(origin+'/health',timeout=2) as resp:
                        if json.load(resp)['status']=='ok': break
                except (URLError,TimeoutError): pass
                time.sleep(.25)
            else: raise RuntimeError(log)
            for c in cases:
                data=dict(prompt=c['prompt'],temperature=0,seed=42,cache_prompt=False,n_predict=12,stop=['\n'],stream=False)
                req=Request(origin+'/completion',json.dumps(data).encode(),{'Content-Type':'application/json'})
                with HTTP.open(req,timeout=70) as resp: r=json.load(resp)
                if r['truncated'] or r['timings']['cache_n'] or r['timings']['prompt_n']!=r['tokens_evaluated']: raise ValueError(name)
                ans=r['content'].strip()
                rows.append(dict(name=name,text=c['text'],depth=c['depth'],key=c['key'],answer=ans,
                                 hit=re.findall(r'(?<!\d)\d{5}(?!\d)',ans)==[c['key']],tokens=r['tokens_evaluated'],generated=r['tokens_predicted']))
        finally:
            if p.poll() is None: p.terminate()
            p.wait(timeout=15)
    s=log.read_text(encoding='utf8',errors='replace')
    if ('offloaded 29/29 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s or
            set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'}): raise ValueError(log)
    if isinstance(policy,Path): audit(policy,s,4096)
    log.write_text('\n'.join(line[:250] for line in s.splitlines() if re.search('offloaded |## SPLIT|AP_AUDIT|KV buffer size',line)),encoding='utf8')
    lab.save(target,rows)
    return rows


def main():
    out=ROOT/'ibis'
    out.mkdir(exist_ok=True)
    configs=family.selected(family.setup())
    follow=rat.selected(rat.setup())
    configs.update(follow)
    inputs=ROOT/'profiles/ibis.json'
    files=[Path(__file__),SERVER,lab.BIN/'llama-server-impl.dll',inputs,ROOT/'profiles/plan.json',ROOT/'rat2/plan.json',
           ROOT/'profiles/selection.json',ROOT/'rat2/selection.json',*configs.values()]
    freeze(out/'inputs.json',{str(p):lab.digest(p) for p in files})
    cases=read(inputs)
    lab.LAB=out
    all_rows=[]
    for name,policy in {**{k:k for k in ['f16','ori','rat','ina']},**configs}.items():
        rows=run(out,name,policy,cases)
        if len(rows)!=9 or (all_rows and [r['tokens'] for r in rows]!=[r['tokens'] for r in all_rows[:9]]): raise ValueError(name)
        print(name,sum(r['hit'] for r in rows),[(r['text'],r['depth'],r['answer']) for r in rows if not r['hit']],flush=True)
        all_rows.extend(rows)
    lab.write('retrieval.csv',all_rows)


if __name__=='__main__': main()
