"""Benchmark plain HRS decode and KL batch scoring on the same local CUDA setup."""
import json
from pathlib import Path
import re
import socket
import statistics as st
import sys
import subprocess
import time
from urllib.error import URLError

import moe_family_speed as speed
from moe_family_time import V3, SOURCE, lab, freeze, read

ROOT = V3.parent/'decode1'
POLICIES = ('ori','ver','rat')


def run(out,rep,name,prompts,request):
    target = out/f'{rep}-{name}.json'
    if target.exists(): return read(target)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    args = [speed.SERVER,*lab.BASE,*lab.GPU_FLAGS,'-np','1','-c','4096','-b','512','-ub','512',
            '--host','127.0.0.1','--port',str(port),'--cache-ram','0','--no-webui','--no-context-shift',
            '-ctk',name,'-ctv',name]
    log = target.with_suffix('.log')
    with log.open('wb') as stream:
        proc = subprocess.Popen(args,cwd=out,env=lab.env('adaptive'),stdin=subprocess.DEVNULL,
                                stdout=stream,stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+120
            while proc.poll() is None and time.monotonic()<deadline:
                try:
                    with speed.HTTP.open(url+'/health',timeout=2) as resp:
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
    log.write_text('\n'.join(x[:220] for x in s.splitlines() if re.search(
        r'offloaded |## SPLIT|KV buffer size|eval time',x)),encoding='utf8')
    freeze(target,rows)
    return rows


def serve(out):
    prompts = [c for c in read(ROOT/'cases.json') if c['depth']==50]
    rows = []
    def request(url,prompt):
        # Store the complete greedy continuation, not just a five-digit answer.
        data = dict(prompt=prompt,temperature=0,seed=42,cache_prompt=False,n_predict=32,
                    ignore_eos=True,stream=False,return_tokens=True)
        req = speed.Request(url+'/completion',json.dumps(data).encode(),{'Content-Type':'application/json'})
        start = time.perf_counter()
        with speed.HTTP.open(req,timeout=90) as resp: r = json.load(resp)
        wall = 1000*(time.perf_counter()-start)
        t = r['timings']
        if (r['truncated'] or t['cache_n'] or t['prompt_n']!=r['tokens_evaluated'] or
                t['predicted_n']!=32 or len(r['tokens'])!=32): raise ValueError((t,r.keys()))
        return dict(tokens=t['prompt_n'],pp_ts=t['prompt_per_second'],tg_ts=t['predicted_per_second'],
                    wall_ms=wall,ids=r['tokens'])
    for rep in range(3):
        for name in POLICIES[rep:]+POLICIES[:rep]:
            group = run(out,rep,name,prompts[rep:]+prompts[:rep],request)
            rows.extend(group)
            print(rep,name,round(st.median(x['tg_ts'] for x in group),2),flush=True)
    lab.LAB = out
    lab.write('server.csv',rows)
    for name in POLICIES:
        print(name,{k:round(st.median(r[k] for r in rows if r['name']==name),3) for k in ('pp_ts','tg_ts','wall_ms')})
    if out.name!='before':
        for r in rows:
            old = read(ROOT/'before'/f"{r['rep']}-{r['name']}.json")
            prev = next(x for x in old if x['text']==r['text'])
            if prev['ids']!=r['ids'] or prev['tokens']!=r['tokens']: raise ValueError((prev,r))
        print('Exact continuation agreement: 27 x 32 tokens')


def score(out):
    plan = out/'jobs.tsv'
    plan.write_text(''.join(f'kl\t../../v3/corpus04.kld\t{n}\n' for n in POLICIES*3),encoding='ascii')
    for batch in (512,256):
        target = out/f'kl{batch}.json'
        if target.exists(): continue
        args = [*lab.COMMON,'--chunks','4','--kl-batch',plan.name]
        args[args.index('-b')+1] = str(batch)
        start = time.perf_counter()
        result = subprocess.run(args,cwd=out,env=lab.env('adaptive'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=220)
        elapsed = time.perf_counter()-start
        s = result.stdout.decode('utf8','replace')
        if (result.returncode or 'offloaded 29/29 layers to GPU' not in s or
                set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'}): raise RuntimeError(s[-900:])
        stats = []
        for i,name in enumerate(POLICIES*3):
            part = s.split(f'KL_JOB {i} begin')[1].split(f'KL_JOB {i} done')
            if len(part)!=2 or 'CUDA0 KV buffer size' not in part[0]: raise ValueError(i)
            stats.append([float(re.search(p+r'\s*([-0-9.eE+]+)',part[0])[1]) for p in
                          (r'Mean PPL\(Q\)\s*:',r'Mean\s+KLD:',r'Same top p:',r'99.0%\s+KLD:')])
        print(batch,round(elapsed,3),stats[:3],flush=True)
        if out.name!='before' and stats!=read(ROOT/'before'/target.name)['scores']: raise ValueError(stats)
        freeze(target,dict(seconds=elapsed,scores=stats))


if __name__=='__main__':
    out = ROOT/sys.argv[1]
    out.mkdir(parents=True,exist_ok=True)
    lab.LAB = out
    lab.check_inputs()
    cases = freeze(ROOT/'cases.json',read(V3.parent/'family1/profiles/ibis.json'))
    files = [Path(__file__),Path(speed.__file__),SOURCE,lab.ROOT.parent/'tools/perplexity/perplexity.cpp',
             out/'inputs.json',cases,speed.SERVER,lab.BIN/'llama-server-impl.dll']
    freeze(out/'plan.json',{str(p):lab.digest(p) for p in files})
    for task in sys.argv[2:]: {'serve':serve,'score':score}[task](out)
