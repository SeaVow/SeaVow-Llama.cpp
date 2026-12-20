"""Measure VEM v4 before query weighting on both frozen retrieval sets."""
import csv
import json
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request

import moe_guard as guard
from moe_metric_keys import HTTP, SERVER
from moe_rebalance import freeze, read


def main():
    guard.setup()
    out=guard.OUT/'keys'
    base=guard.OLD/'vem-base.json'
    profile=read(base)
    q=read(guard.OUT/'vem-q.json')
    del q['attention_error']
    if q!=profile: raise ValueError('control differs beyond query weighting')
    for path,digest in read(out/'inputs.json').items():
        if guard.lab.digest(Path(path))!=digest: raise ValueError(path)
    cases=read(out/'cases.json')
    with (out/'retrieval.csv').open(encoding='utf8',newline='') as f:
        ref=[r for r in csv.DictReader(f) if r['name']=='vem-q']
    freeze(out/'control-inputs.json',{str(p):guard.lab.digest(p) for p in [base,Path(__file__),out/'inputs.json',out/'retrieval.csv']})
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    origin=f'http://127.0.0.1:{port}'
    args=[SERVER,*guard.lab.BASE,*guard.lab.GPU_FLAGS,'-np','1','-c','4096','-b','512','-ub','512',
          '--host','127.0.0.1','--port',str(port),'--cache-ram','0','--no-webui','--no-context-shift','-ap-profile',base]
    rows=[]
    log=out/'vem-base.log'
    with log.open('wb') as stream:
        proc=subprocess.Popen(args,env=guard.lab.env('adaptive'),cwd=out,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        try:
            deadline=time.monotonic()+120
            while proc.poll() is None and time.monotonic()<deadline:
                try:
                    with HTTP.open(origin+'/health',timeout=2) as res:
                        if json.load(res)['status']=='ok': break
                except (URLError,TimeoutError): pass
                time.sleep(.25)
            else: raise RuntimeError(log)
            for case,prev in zip(cases,ref,strict=True):
                data=dict(prompt=case['prompt'],temperature=0,seed=42,cache_prompt=False,n_predict=12,stop=['\n'],stream=False)
                req=Request(origin+'/completion',json.dumps(data).encode(),{'Content-Type':'application/json'})
                with HTTP.open(req,timeout=70) as response: result=json.load(response)
                if (result['truncated'] or result['timings']['cache_n'] or result['tokens_evaluated']!=int(prev['tokens']) or
                        result['timings']['prompt_n']!=result['tokens_evaluated'] or prev['key']!=case['key']):
                    raise ValueError(prev)
                answer=result['content'].strip()
                hit=re.findall(r'(?<!\d)\d{5}(?!\d)',answer)==[case['key']]
                rows.append(dict(prev,name='vem-base',answer=answer,hit=hit,generated=result['tokens_predicted']))
        finally:
            if proc.poll() is None: proc.terminate()
            proc.wait(timeout=15)
    s=log.read_text(encoding='utf8',errors='replace')
    if ('offloaded 29/29 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s or
            'slots=4096 payload=24772608 allocated=24779776 encoder=cuda_cd_v2 query_pct=0 gate_pct=0 key_mse_slack_pct=-1' not in s or
            set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'}): raise ValueError(log)
    log.write_text('\n'.join(x[:200] for x in s.splitlines() if re.search('offloaded |## SPLIT|AP_AUDIT|KV buffer size|eval time',x)),encoding='utf8')
    guard.lab.LAB=out
    guard.lab.write('control.csv',rows)
    print('VEM v4 replay/fresh:',sum(x['hit'] for x in rows[:9]),sum(x['hit'] for x in rows[9:]))
    print([r for r in rows if not r['hit']])


if __name__=='__main__': main()
