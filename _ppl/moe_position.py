"""Paired placement probe. Same target, distractors and padding at each depth."""
import json
import random
import re
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request

import moe_warp_verify as verify
from moe_warp_verify import ROOT, lab, f, freeze, read, PROFILES
from moe_metric_keys import HTTP, SERVER

OUT = ROOT/'position'


def questions(texts,seed,label):
    for i,text in enumerate(texts):
        data = text.read_text(encoding='utf8')
        core,pad = data[30200:36800],data[39200:45800]
        assert len(core)==len(pad)==6600
        rng = random.Random(seed+i)
        while True:
            nums = rng.sample(range(10000,100000),11)
            if not any(str(n) in core+pad or n//10000==nums[-1]//10000 for n in nums[:-1]) and str(nums[-1]) not in core+pad: break
        for d in (10,50,90):
            parts = [core[x:x+330] for x in range(0,6600,330)]
            for j,n in enumerate(nums[:-1]): parts[2*j]+=f'\nArchive {chr(65+j)}: passkey {n}.\n'
            parts.insert(d//5,f'\nArchive {label}: passkey {nums[-1]}.\n')
            for mode in ('base','before','after'):
                body = ([pad] if mode=='before' else []) + parts + ([pad] if mode=='after' else [])
                prompt = (f'Find the five-digit passkey of archive {label} in the notes.\n'+'\n'.join(body)
                          +f'\nCopy only the five digits for {label}.\nArchive {label}: passkey')
                yield dict(text=text.stem,depth=d,mode=mode,key=str(nums[-1]),prompt=prompt)


def request(origin,c):
    data = dict(prompt=c['prompt'],temperature=0,seed=42,cache_prompt=False,n_predict=12,stop=['\n'],
                n_probs=32,post_sampling_probs=False,stream=False)
    req = Request(origin+'/completion',json.dumps(data).encode(),{'Content-Type':'application/json'})
    with HTTP.open(req,timeout=120) as resp: r = json.load(resp)
    t = r['timings']
    if r['truncated'] or t['cache_n'] or t['prompt_n']!=r['tokens_evaluated']: raise ValueError(t)
    ans = r['content'].strip()
    nums = re.findall(r'(?<!\d)\d{5}(?!\d)',ans)
    distractors = dict(re.findall(r'Archive ([A-J]): passkey (\d{5})\.',c['prompt']))
    assert len(distractors)==10
    copy = next((k for k,v in distractors.items() if nums==[v]),'')
    first = next((x for x in r['completion_probabilities'] if re.search('[0-9]',x['token'])),None)
    candidates = [(x['token'],x['logprob']) for x in first['top_logprobs']] if first else []
    rank = next((i+1 for i,(token,_) in enumerate(candidates) if token.strip().startswith(c['key'][0])),None)
    return dict(answer=ans,tokens=t['prompt_n'],hit=nums==[c['key']],copy=copy,
                first_ok=bool(first and first['token'].strip().startswith(c['key'][0])),rank=rank,
                first_token=first['token'] if first else '',top=candidates)


def run(out,name,profile,cases):
    target = out/f'{name}.json'
    if target.exists(): return read(target)
    log = target.with_suffix('.log')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    origin = f'http://127.0.0.1:{port}'
    args = [SERVER,*lab.BASE,*lab.GPU_FLAGS,'-np','1','-c','8192','-b','512','-ub','512',
            '--host','127.0.0.1','--port',str(port),'--cache-ram','0','--no-webui','--no-context-shift']
    args += ['-ap-profile',profile] if isinstance(profile,Path) else ['-ctk',profile,'-ctv',profile]
    results = []
    with log.open('wb') as stream:
        proc = subprocess.Popen(args,cwd=out,env=lab.env('adaptive'),stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic()+120
            while proc.poll() is None and time.monotonic()<deadline:
                try:
                    with HTTP.open(origin+'/health',timeout=2) as resp:
                        if json.load(resp)['status']=='ok': break
                except (URLError,TimeoutError): pass
                time.sleep(.25)
            else: raise RuntimeError(log)
            for i,c in enumerate(cases):
                result = request(origin,c)
                if not i: print(name,result['answer'],result['top'][:4],flush=True)
                results.append(dict(name=name,**{k:v for k,v in c.items() if k!='prompt'},**result))
        finally:
            if proc.poll() is None: proc.terminate()
            proc.wait(timeout=15)
    s = log.read_text(encoding='utf8',errors='replace')
    if ('offloaded 29/29 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s or
            set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'} or 'converting K and V to f16 instead' in s): raise ValueError(log)
    if isinstance(profile,Path): f.audit(profile,s,8192)
    log.write_text('\n'.join(line[:400] for line in s.splitlines() if re.search('offloaded |## SPLIT|AP_AUDIT|KV buffer size|eval time',line)),encoding='utf8')
    freeze(target,results)
    return results


def compare(out,configs,cases):
    lab.LAB = out
    rows = []
    for n,profile in configs.items():
        group = run(out,n,profile,cases)
        for i,(r,c) in enumerate(zip(group,cases,strict=True)):
            if any(r[k]!=c[k] for k in ('text','mode','key','depth')) or (i<len(rows) and r['tokens']!=rows[i]['tokens']): raise ValueError(r)
            rows.append({k:v for k,v in r.items() if k!='top'})
        for mode in ('base','before','after'):
            sub = [r for r in group if r['mode']==mode]
            print(n,mode,sum(r['hit'] for r in sub),'/',len(sub),'tokens',min(r['tokens'] for r in sub),max(r['tokens'] for r in sub),
                  'errors',[(r['text'],r['depth'],r['rank'],r['copy'] or r['answer']) for r in sub if not r['hit']],flush=True)
    lab.write('results.csv',rows)


if __name__=='__main__':
    verify.setup()
    OUT.mkdir(exist_ok=True)
    configs = {'f16':'f16','ina':'ina','vem':PROFILES['vem'],'vem-s14':ROOT/'warp-grid/vem-s14.json'}
    cases = freeze(OUT/'cases.json',list(questions(lab.CORPORA,270529,'SISKIN')))
    files = [Path(__file__),SERVER,lab.BIN/'llama-server-impl.dll',verify.OUT/'plan.json',cases,configs['vem-s14']]
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    compare(OUT,configs,read(cases))
