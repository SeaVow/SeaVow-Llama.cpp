"""Validate a read-only CUDA replay against frozen FINCH answers and FA outputs."""
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import moe_lab as lab
from moe_rebalance import freeze, read
from moe_lookup_timing import TEMP

OLD = lab.ROOT/'moe_gpu/metric3'
OUT = OLD.parent/'split'
EXE = TEMP/'moe_split.exe'
FIELDS = 'target a qt qa ref2 k2 v2 both2 fa2 diff2'.split()


def collect(name, cases, smoke):
    profile = OLD/f'{name}.json'
    ref = read(OLD/f'finch/{name}.json')
    env = lab.env('adaptive')
    env['PATH'] = str(lab.BIN)+os.pathsep+env['PATH']
    with tempfile.TemporaryDirectory(dir=TEMP) as d:
        work = Path(d)
        (work/profile.name).write_bytes(profile.read_bytes())
        prompts = []
        for i,c in enumerate(cases):
            f = work/f'{i}.txt'
            f.write_bytes(c['prompt'].encode('utf8'))
            prompts.append(f.name)
        p = subprocess.run([EXE,lab.MODEL,profile.name,*prompts],cwd=work,env=env,capture_output=True,timeout=220)
    err = p.stderr.decode('utf8','replace')
    if p.returncode: raise RuntimeError((p.returncode,err[-1100:]))
    marker = 'allocated=24779776 encoder=cuda_cd_v2 query_pct=25 gate_pct=0 key_mse_slack_pct=15'
    if name=='vem-peak100': marker+=' query_peak_pct=100'
    if ('offloaded 29/29 layers to GPU' not in err or 'CUDA0 KV buffer size' not in err or marker not in err
            or set(re.findall(r'## SPLIT #\d+: (\S+)',err))!={'CUDA0'}):
        raise ValueError([s[:180] for s in err.splitlines() if re.search(r'AP_AUDIT|offloaded|SPLIT|KV buffer',s)][:5])
    lines = p.stdout.decode('utf8','replace').splitlines()
    spans, results, rows = {}, {}, []
    for line in lines:
        parts = line.split(',')
        if parts[0]=='FIRST':
            i,n,x,y,u,v,space = map(int,parts[1:])
            if n!=ref[i]['tokens']: raise ValueError((i,n,ref[i]))
            spans[i] = dict(case=i,tokens=n,target_start=x,target_end=y,a_start=u,a_end=v,space=space)
        if parts[0]=='ANSWER': results[int(parts[1])] = parts[2].strip()
        if parts[0]!='HEAD': continue
        i,step,il,h = map(int,parts[1:5])
        if len(rows)!=((i*2+step)*28+il)*32+h: raise ValueError(line)
        values = dict(zip(FIELDS,map(float,parts[5:]),strict=True))
        if not all(math.isfinite(x) and x>=0 for x in values.values()): raise ValueError(line)
        rows.append(dict(case=i,step=step,layer=il,head=h,**values))
    if len(rows)!=len(cases)*2*28*32: raise ValueError(len(rows))
    for i in range(len(cases)):
        if results[i]!=ref[i]['answer']: raise ValueError((i,results[i],ref[i]))
        spans[i].update(answer=results[i],hit=ref[i]['hit'])
    check = math.sqrt(sum(r['diff2'] for r in rows)/sum(r['fa2'] for r in rows))
    print(name,len(rows),'FA relative L2',check,'first space',sum(r['space'] for r in spans.values()),'matched',len(results),flush=True)
    chunks = [rows[i:i+32] for i in range(0,len(rows),32)]
    worst = max(math.sqrt(sum(r['diff2'] for r in group)/sum(r['fa2'] for r in group)) for group in chunks)
    print('max per layer',worst,flush=True)
    if check>0.01 or worst>0.03: raise ValueError('FA replay discrepancy')
    if smoke: return
    lab.write(name+'-heads.csv',rows)
    lab.write(name+'-cases.csv',list(spans.values()))
    (OUT/f'{name}.log').write_text('\n'.join(s[:220] for s in err.splitlines() if re.search(r'AP_AUDIT|offloaded|SPLIT|KV buffer',s)),encoding='utf8')


def main(smoke):
    lab.LAB = OUT
    OUT.mkdir(exist_ok=True)
    names = ['vem-loose','vem-peak100']
    if not smoke:
        checks = read(OLD/'inputs.json') | read(OLD/'plan.json')
        files = [lab.MODEL,lab.BIN/'ggml-cuda.dll',lab.BIN/'llama.dll',OLD/'cases.json',*(OLD/f'{n}.json' for n in names)]
        for path in files:
            if path!=lab.MODEL and lab.digest(path)!=checks[str(path)]: raise ValueError(path)
        files += [EXE,Path(__file__),Path(__file__).with_suffix('.cu'),OLD/'quality.csv',lab.BIN/'ggml-base.dll',
                  *(OLD/f'finch/{n}.json' for n in names)]
        manifest = {str(p):lab.digest(p) for p in files}
        if manifest[str(lab.MODEL)]!=checks[str(lab.MODEL)]: raise ValueError(lab.MODEL)
        freeze(OUT/'inputs.json',manifest)
    cases = read(OLD/'cases.json')
    for name in names[:1] if smoke else names:
        if not smoke and (OUT/f'{name}.log').exists(): continue
        collect(name,cases[:1] if smoke else cases,smoke)


if __name__=='__main__': main('--smoke' in sys.argv)
