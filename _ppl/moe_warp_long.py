"""Longer-context, no-truncation GPU-only retrieval. Fixed passages and randomized keys."""
from pathlib import Path
import random
import json
import re
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request

import moe_warp_verify as verify
from moe_warp_verify import ROOT, lab, read, freeze, PROFILES, f
from moe_metric_keys import SERVER, HTTP

OUT = ROOT/'warp-long'
SLOTS = 8192


def prompts():
    for i,t in enumerate(lab.CORPORA):
        rng = random.Random(270415+i)
        text = t.read_text(encoding='utf8')[10900:24100]
        if len(text)!=13200: raise ValueError(t)
        for d in (10,50,90):
            nums = rng.sample(range(10000,100000),11)
            while any(str(n) in text for n in nums): nums = rng.sample(range(10000,100000),11)
            parts = [text[j:j+660] for j in range(0,13200,660)]
            for j,n in enumerate(nums[:10]): parts[2*j]+=f'\nArchive {chr(65+j)}: passkey {n}.\n'
            parts.insert(d//5,f'\nArchive KESTREL: passkey {nums[-1]}.\n')
            prompt = ('Find the five-digit passkey of archive KESTREL in the notes.\n'+'\n'.join(parts)
                      +'\nCopy only the five digits for KESTREL.\nArchive KESTREL: passkey')
            yield dict(text=t.stem,depth=d,key=str(nums[-1]),prompt=prompt)


def run(name,profile,cases):
    file = OUT/f'{name}.json'
    if file.exists(): return read(file)
    log = file.with_suffix('.log')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    origin = f'http://127.0.0.1:{port}'
    args = [SERVER,*lab.BASE,*lab.GPU_FLAGS,'-np','1','-c',str(SLOTS),'-b','512','-ub','512',
            '--host','127.0.0.1','--port',str(port),'--cache-ram','0','--no-webui','--no-context-shift']
    args += ['-ap-profile',profile] if isinstance(profile,Path) else ['-ctk',profile,'-ctv',profile]
    results = []
    with log.open('wb') as stream:
        proc = subprocess.Popen(args,cwd=OUT,env=lab.env('adaptive'),stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic()+120
            while proc.poll() is None and time.monotonic()<deadline:
                try:
                    with HTTP.open(origin+'/health',timeout=2) as resp:
                        if json.load(resp)['status']=='ok': break
                except (URLError,TimeoutError): pass
                time.sleep(.25)
            else: raise RuntimeError(log)
            for c in cases:
                data = dict(prompt=c['prompt'],temperature=0,seed=42,cache_prompt=False,n_predict=12,stop=['\n'],stream=False)
                req = Request(origin+'/completion',json.dumps(data).encode(),{'Content-Type':'application/json'})
                with HTTP.open(req,timeout=100) as resp: r = json.load(resp)
                t = r['timings']
                if r['truncated'] or t['cache_n'] or t['prompt_n']!=r['tokens_evaluated'] or t['prompt_n']<=4096:
                    raise ValueError((name,c['text'],t))
                ans = r['content'].strip()
                results.append(dict(name=name,text=c['text'],depth=c['depth'],key=c['key'],answer=ans,
                                    hit=re.findall(r'(?<!\d)\d{5}(?!\d)',ans)==[c['key']],tokens=t['prompt_n']))
        finally:
            if proc.poll() is None: proc.terminate()
            proc.wait(timeout=15)
    s = log.read_text(encoding='utf8',errors='replace')
    if ('offloaded 29/29 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s or
            set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'} or 'converting K and V to f16 instead' in s): raise ValueError(log)
    if isinstance(profile,Path): f.audit(profile,s,SLOTS)
    log.write_text('\n'.join(line[:320] for line in s.splitlines() if re.search('offloaded |## SPLIT|AP_AUDIT|KV buffer size|eval time',line)),encoding='utf8')
    freeze(file,results)
    return results


def main():
    verify.setup()
    OUT.mkdir(exist_ok=True)
    lab.LAB = OUT
    cases = freeze(OUT/'cases.json',list(prompts()))
    files = [Path(__file__),cases,verify.OUT/'plan.json',SERVER,lab.BIN/'llama-server-impl.dll',*PROFILES.values()]
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    configs = {n:n for n in ('f16','ori','rat','ina')}
    configs.update({'ap-'+n:p for n,p in PROFILES.items()})
    rows = []
    for name,p in configs.items():
        group = run(name,p,read(cases))
        if len(group)!=9 or (rows and [r['tokens'] for r in group]!=[r['tokens'] for r in rows[:9]]): raise ValueError(name)
        print(name,sum(r['hit'] for r in group),'/9',min(r['tokens'] for r in group),max(r['tokens'] for r in group),
              [(r['text'],r['depth'],r['answer']) for r in group if not r['hit']],flush=True)
        rows.extend(group)
    lab.write('retrieval.csv',rows)


if __name__=='__main__': main()
