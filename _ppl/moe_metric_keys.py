"""Short, paired retrieval check for the frozen MiniCPM5 attention-error profiles."""
import json
import random
import re
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request

import moe_lab as lab
from moe_rebalance import freeze, read

METRIC = lab.LAB.parent/'metric1'
OUT = METRIC/'keys'
SERVER = lab.BIN/'llama-server.exe'
HTTP = build_opener(ProxyHandler({}))


def prompts():
    for index, text in enumerate(lab.CORPORA):
        rng = random.Random(260120 + index)
        codes = rng.sample(range(10000,100000), 13)
        blocks = [s.strip() for s in text.read_text(encoding='utf8').split('\n\n') if s.strip()]
        filler = '\n'.join(blocks)[:4400]
        entries = [filler[i:i+220] for i in range(0,len(filler),220)]
        for i in range(0,20,2):
            entries[i] += f'\nArchive {chr(65+i//2)}: passkey {codes[i//2]}.\n'
        for j, depth in enumerate((10,50,90)):
            key = str(codes[10+j])
            parts = entries.copy()
            parts.insert(depth//5, f'\nArchive LARK: passkey {key}.\n')
            prompt = ('Find the five-digit passkey of archive LARK in the notes.\n' + '\n'.join(parts)
                      + '\nCopy only the five digits for LARK.\nArchive LARK: passkey')
            if prompt.count(key)!=1: raise ValueError('ambiguous key')
            yield dict(text=text.stem,depth=depth,key=key,prompt=prompt)


def run(name, policy, cases):
    target = OUT/f'{name}.json'
    if target.exists(): return read(target)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    origin = f'http://127.0.0.1:{port}'
    args = [SERVER,*lab.BASE,*lab.GPU_FLAGS,'-np','1','-c','4096','-b','512','-ub','512',
            '--host','127.0.0.1','--port',str(port),'--cache-ram','0','--no-webui','--no-context-shift']
    args += ['-ap-profile',policy] if isinstance(policy,Path) else ['-ctk',policy,'-ctv',policy]
    log = target.with_suffix('.log')
    rows = []
    with log.open('wb') as stream:
        proc = subprocess.Popen(args,env=lab.env('adaptive'),stdout=stream,stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,cwd=OUT)
        try:
            deadline = time.monotonic()+120
            while time.monotonic()<deadline:
                if proc.poll() is not None: raise RuntimeError(log.read_bytes()[-900:])
                try:
                    with HTTP.open(origin+'/health',timeout=2) as response:
                        if json.load(response)['status']=='ok': break
                except (URLError,TimeoutError): pass
                time.sleep(.25)
            else: raise TimeoutError(name)
            for case in cases:
                data = dict(prompt=case['prompt'],temperature=0,seed=42,cache_prompt=False,
                            n_predict=12,stop=['\n'],stream=False)
                req = Request(origin+'/completion',json.dumps(data).encode(),{'Content-Type':'application/json'})
                with HTTP.open(req,timeout=70) as response: result=json.load(response)
                if (result['truncated'] or result['timings']['cache_n'] or
                        result['timings']['prompt_n']!=result['tokens_evaluated']):
                    raise ValueError((name,case['text'],result['timings']))
                answer = result['content'].strip()
                hit = re.findall(r'(?<!\d)\d{5}(?!\d)',answer)==[case['key']]
                rows.append(dict(name=name,text=case['text'],depth=case['depth'],key=case['key'],answer=answer,
                                 hit=hit,tokens=result['tokens_evaluated'],generated=result['tokens_predicted']))
        finally:
            if proc.poll() is None: proc.terminate()
            proc.wait(timeout=15)
    s = log.read_text(encoding='utf8',errors='replace')
    if (not any(r['generated']>1 for r in rows) or 'offloaded 29/29 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s or
            set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'}): raise ValueError(log)
    if isinstance(policy,Path):
        match = re.search(r'AP_AUDIT cache=full layers=28 groups=28 slots=4096 payload=(\d+) allocated=(\d+) encoder=\w+ query_pct=25 gate_pct=0',s)
        if not match or int(match[2])>4096*read(policy)['budget']['b_per_token_max']: raise ValueError(log)
    log.write_text('\n'.join(line[:200] for line in s.splitlines() if re.search(
        r'offloaded |## SPLIT|AP_AUDIT|KV buffer size|eval time',line)),encoding='utf8')
    lab.save(target,rows)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    lab.LAB=METRIC
    lab.check_inputs()
    cases=list(prompts())
    freeze(OUT/'cases.json',cases)
    policies={'f16':'f16','ina':'ina','vem-q':METRIC/'vem-q.json','rat':'rat','rat-q':METRIC/'rat-q.json'}
    for tag,desc in read(METRIC/'selection.json').items():
        if lab.digest(policies[desc['candidate']])!=desc['checksum']: raise ValueError(tag)
    freeze(OUT/'inputs.json',{str(p):lab.digest(p) for p in [SERVER,lab.BIN/'llama-server-impl.dll',
           METRIC/'selection.json',METRIC/'inputs.json',OUT/'cases.json',Path(__file__)]})
    rows=[]
    for name,policy in policies.items():
        group=run(name,policy,cases)
        if len(group)!=9 or (rows and [x['tokens'] for x in group]!=[x['tokens'] for x in rows[:9]]):
            raise ValueError(name)
        rows.extend(group)
        print(name,sum(x['hit'] for x in group),'/9',[(x['text'],x['depth'],x['answer']) for x in group if not x['hit']],flush=True)
    lab.LAB=OUT
    lab.write('retrieval.csv',rows)
    print('prompt tokens',min(r['tokens'] for r in rows),max(r['tokens'] for r in rows))


if __name__=='__main__': main()
