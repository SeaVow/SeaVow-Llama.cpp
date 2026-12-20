"""Isolate the PP128 routing and tile effects with explicit CUDA settings."""
import csv
import json
import math
import re
import statistics as st
import subprocess
from pathlib import Path

import moe_lab as lab

OUT = lab.LAB.parent/'v4'
CONFIGS = {'stock':('stock',None), 'route':('adaptive','0'),
           'tile':('stock','32'), 'both':('adaptive',None)}


def call(name,trace=False):
    mode,width=CONFIGS[name]
    env=lab.env(mode,trace)
    if width is not None: env['GGML_CUDA_MOE_TILE']=width
    if trace:
        args=[*lab.COMMON,'-ub','128','-f',lab.CORPORA[0],'--chunks','1']
    else:
        args=[lab.BIN/'llama-bench.exe',*lab.BASE,'-dev','CUDA0','-ot','token_embd.weight=CUDA0',
              '-p','128','-n','0','-r','7','-o','jsonl','-v']
    p=subprocess.run(args,env=env,capture_output=True,timeout=150)
    s=(p.stdout+p.stderr).decode('utf8','replace')
    if (p.returncode or 'offloaded 29/29 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s or
            set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'}):
        raise RuntimeError(s[-800:])
    if trace:
        rows=[dict(re.findall(r'(\w+)=(-?\d+)',line)) for line in s.splitlines() if 'MOE_ROUTE ' in line]
        return [r for r in rows if r['tokens']=='128']
    if 'MOE_ROUTE ' in s: raise ValueError('timed run has route tracing enabled')
    item,=[json.loads(line) for line in p.stdout.decode('utf8').splitlines() if line.startswith('{')]
    samples=item['samples_ts']
    if item['n_prompt']!=128 or item['n_gen'] or len(samples)!=7 or not all(math.isfinite(x) and x>0 for x in samples):
        raise ValueError(item)
    return dict(name=name,mode=mode,tile=width or 'auto',samples=samples,median=st.median(samples))


def verify():
    # The explicit tile override is broader than the automatic rule. Check actual projection shapes.
    with (lab.LAB/'route-final.csv').open(encoding='utf-8-sig',newline='') as f:
        baseline=[r for r in csv.DictReader(f) if r['ubatch']=='128' and r['tokens']=='128']
    def signature(rows):
        return sorted(tuple(r[k] for k in ('layer','rows','inverse','width','active','hot','peak','valid')) for r in rows)
    for name,mode,warps in [('route','stock','4'),('tile','adaptive','1')]:
        path=OUT/f'pp128-{name}.json'
        rows=json.loads(path.read_text()) if path.exists() else call(name,True)
        ref=[r for r in baseline if r['mode']==mode]
        if not rows or signature(rows)!=signature(ref) or {r['warps'] for r in rows}!={warps}:
            raise ValueError((name,len(rows),len(ref),{(r['width'],r['warps']) for r in rows}))
        lab.save(path,rows)
        print(name,len(rows),'matching routing records',flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    files=[lab.BIN/name for name in ('llama-bench.exe','llama-bench-impl.dll','ggml-cuda.dll','llama.dll')]
    manifest={str(p):lab.digest(p) for p in [*files,Path(__file__),lab.LAB/'route-final.csv']}
    manifest['model']=lab.check_inputs()
    meta=OUT/'pp128-inputs.json'
    if meta.exists() and json.loads(meta.read_text())!=manifest: raise ValueError('benchmark inputs changed')
    lab.save(meta,manifest)
    verify()
    path=OUT/'pp128.json'
    rows=json.loads(path.read_text()) if path.exists() else []
    # Two mirrored passes balance linear clock drift without a width sweep.
    order=('stock','route','both','tile')
    orders=[order,order[::-1]]
    for rnd,order in enumerate(orders):
        for name in order:
            if not any(x['round']==rnd and x['name']==name for x in rows):
                row=dict(round=rnd,**call(name))
                rows.append(row)
                lab.save(path,rows)
                print(rnd,name,row['median'],flush=True)
    m={(x['round'],x['name']):x['median'] for x in rows}
    for a,b in [('route','stock'),('tile','stock'),('both','route'),('both','tile'),('both','stock')]:
        changes=[100*(m[i,a]/m[i,b]-1) for i in range(len(orders))]
        print(a,b,[round(v,2) for v in changes],'median',round(st.median(changes),2))


if __name__=='__main__': main()
