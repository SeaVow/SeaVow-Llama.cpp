"""Validate scoped tile128 on a fresh build, independently of the v3/v4 calibration manifests."""
import json
import re
import statistics as st
import subprocess
from pathlib import Path

import moe_lab as lab

OUT=lab.LAB.parent/'tile128'
TEXT=lab.CORPORA[0]


def run(args, mode, trace=False):
    env=lab.env('stock',trace)
    env['GGML_CUDA_MOE_SCHEDULE']=mode
    p=subprocess.run(args,cwd=OUT,env=env,capture_output=True,timeout=180)
    s=(p.stdout+p.stderr).decode('utf8','replace')
    if (p.returncode or 'offloaded 29/29 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s or
            set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'}):
        raise RuntimeError(s[-1200:])
    return s


def check():
    out={}
    for ub in (128,256,512):
        ref=f'ref-{ub}.kld'
        args=[*lab.COMMON,'-ub',str(ub),'-f',TEXT,'--chunks','2','--kl-divergence-base',ref]
        lab.parse_score(run(args,'stock'),None,OUT/f'ref-{ub}.log',2)
        for mode in ('tile128','adaptive'):
            s=run([*args,'--kl-divergence'],mode,True)
            name=f'{mode}-{ub}'
            row=lab.parse_score(s,'f16',OUT/f'{name}.log',2)
            routes=[dict(re.findall(r'(\w+)=(-?\d+)',x)) for x in s.splitlines() if 'MOE_ROUTE ' in x]
            full=[x for x in routes if int(x['tokens'])==ub]
            w=1 if mode=='tile128' else (8 if ub==512 else 4)
            shape={(int(x['width']),int(x['warps'])) for x in full}
            if (shape!={(32 if ub<512 else 64,w)} or {int(x['rows']) for x in full}!={512,2048} or
                    any(int(x['valid'])!=16*ub for x in full) or abs(row['kld'])>1e-5 or row['top']<99.9):
                raise ValueError((name,row,shape))
            out[name]=dict(**row,width_warps=sorted(shape),records=len(full))
            print(name,out[name],flush=True)
            lab.save(OUT/'checks.json',out)


def bench():
    args=[lab.BIN/'llama-bench.exe',*lab.BASE,'-dev','CUDA0','-ot','token_embd.weight=CUDA0',
          '-p','128,256,512','-n','0','-r','5','-o','jsonl','-v']
    data=[]
    for rnd in range(3):
        for mode in (('stock','tile128') if rnd%2==0 else ('tile128','stock')):
            s=run(args,mode)
            if 'MOE_ROUTE ' in s: raise ValueError('trace during timing')
            items=[json.loads(x) for x in s.splitlines() if x.startswith('{')]
            if sorted(x['n_prompt'] for x in items)!=[128,256,512]: raise ValueError('incomplete timing')
            for x in items:
                data.append(dict(round=rnd,mode=mode,pp=x['n_prompt'],samples=x['samples_ts']))
            lab.save(OUT/'timings.json',data)
    for pp in (128,256,512):
        m={(x['round'],x['mode']):st.median(x['samples']) for x in data if x['pp']==pp}
        changes=[100*(m[r,'tile128']/m[r,'stock']-1) for r in range(3)]
        print(pp,[round(v,2) for v in changes],round(st.median(changes),2))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    files=[lab.MODEL,TEXT,Path(__file__),Path(lab.__file__)]+[lab.BIN/n for n in
        ('ggml-cuda.dll','llama.dll','llama-common.dll','llama-perplexity-impl.dll','llama-bench-impl.dll')]
    hashes={str(p):lab.digest(p) for p in files}
    path=OUT/'inputs.json'
    if path.exists() and json.loads(path.read_text())!=hashes: raise ValueError('changed inputs')
    lab.save(path,hashes)
    check()
    bench()
