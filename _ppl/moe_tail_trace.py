"""Bound CUDA model work by consecutive GPU scoring kernels; do not time the scorer."""
from collections import Counter
from pathlib import Path
import os
import shutil
import sqlite3
import statistics as st
import subprocess
import sys
import tempfile

from moe_family_time import NSYS
from moe_tail import ROOT, TEMP, EXE, PROFILES_OUT, START, TOTAL, lab, read, freeze, audit, ready

TAIL = ROOT/'tail-lut'
OUT = ROOT/'tail-lut-trace3'
TEXT = 'corpus06'


def capture(tag,mode):
    label = f'{tag}-{mode}'
    file = OUT/f'{label}.json'
    if file.exists(): return read(file)
    expected = read(TAIL/f'{TEXT}-0-{label}.json')
    ref = TEMP/f'tail-lut-{TEXT}.f32'
    if lab.digest(ref)!=expected['reference']: raise ValueError(ref)
    ready(75)
    with tempfile.TemporaryDirectory(dir=TEMP,prefix='tail-',ignore_cleanup_errors=True) as temp:
        work = Path(temp)
        shutil.copyfile(TAIL/f'{TEXT}.ids',work/'input.ids')
        e = lab.env('adaptive')
        e['PATH'] = str(lab.BIN)+os.pathsep+e['PATH']
        e['GGML_CUDA_HRS_GQA'] = str(mode)
        wrapper = "import subprocess,sys; sys.exit(subprocess.call(sys.argv[1:],stdout=open('scores.csv','wb'),stderr=open('target.log','wb')))"
        args = [NSYS,'profile','--sample=none','--cpuctxsw=none','--trace=cuda','--cuda-graph-trace=node',
                '--export=sqlite','-o',work/'trace',sys.executable,'-c',wrapper,EXE,lab.MODEL,
                PROFILES_OUT.get(tag,'f16'),'input.ids',ref,'score']
        p = subprocess.run(args,cwd=work,env=e,capture_output=True,timeout=420)
        if (work/'target.log').exists(): shutil.copyfile(work/'target.log',OUT/f'{label}.log')
        if p.returncode: raise RuntimeError((p.returncode,(p.stdout+p.stderr)[-1200:]))
        audit((work/'target.log').read_text(encoding='utf8',errors='replace'),tag,32768)
        shutil.copyfile(work/'scores.csv',OUT/f'{label}.csv')
        observed = lab.digest(work/'scores.csv')
        original = TAIL/f'{TEXT}-0-{label}.csv'
        if (work/'scores.csv').read_bytes().splitlines()!=original.read_bytes().splitlines():
            raise ValueError(('score rows changed',label))
        db = sqlite3.connect(work/'trace.sqlite')
        try:
            names = dict(db.execute('SELECT id,value FROM StringIds'))
            data = db.execute('SELECT start,end,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start').fetchall()
        finally: db.close()
    markers = [i for i,(_,_,k) in enumerate(data) if 'metric(' in names[k]]
    if len(markers)!=TOTAL-START: raise ValueError((len(markers),[names[k][:50] for _,_,k in data[-12:]]))
    # First marker excludes prefill. Last 256 scored tokens span positions 32384..32639.
    periods = []
    kernels = Counter()
    for left,right in zip(markers[-257:-1],markers[-256:],strict=True):
        totals = Counter()
        counts = Counter()
        # PDL permits dependent nodes to overlap. Count active time and the union
        # of attention + combine + adjacent rotations rather than summing these.
        active = chain = overlap = 0
        busy_end = chain_end = 0
        for begin,end,k in data[left+1:right]:
            name = names[k]
            group = next((s for s in ('hrs_gqa_decode','flash_attn_combine','flash_attn_ext_vec',
                          'fwht_cuda','ap_set_rows_ls','mul_mat','mmq','mmv','moe','soft_max') if s in name),'other')
            active += max(0,end-max(begin,busy_end))
            busy_end = max(end,busy_end)
            if group in ('hrs_gqa_decode','flash_attn_combine','flash_attn_ext_vec','fwht_cuda'):
                unique = max(0,end-max(begin,chain_end))
                chain += unique
                overlap += end-begin-unique
                chain_end = max(end,chain_end)
            totals[group] += end-begin
            counts[group] += 1
            kernels[name] += end-begin
        if counts['hrs_gqa_decode']!=28*mode: raise ValueError((label,counts))
        periods.append(dict(sum_us=sum(totals.values())/1000,gqa_calls=counts['hrs_gqa_decode'],
                            active_us=active/1000,chain_us=chain/1000,overlap_us=overlap/1000,chain_pct=100*chain/active,
                            **{k:v/1000 for k,v in totals.items()}))
    result = dict(label=label,positions=len(periods),score=observed,expected=expected['csv'],
                  median={k:st.median(r.get(k,0) for r in periods) for k in sorted(set().union(*periods))},
                  top_mean_us=[(k,v/256000) for k,v in kernels.most_common(12)])
    freeze(file,result)
    if observed!=expected['csv']: print('byte differences, lines identical:',label)
    return result


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    plan = read(TAIL/'plan.json')['files']
    for path,digest in plan.items():
        if lab.digest(Path(path))!=digest: raise ValueError(path)
    freeze(OUT/'plan.json',dict(source=lab.digest(Path(__file__)),plan=lab.digest(TAIL/'plan.json'),text=TEXT,
                                nsys=str(NSYS),suffix=256))
    for label in sys.argv[1:]:
        tag,mode = label.split('-')
        if tag not in ('f16',*PROFILES_OUT) or mode not in ('0','1'): raise ValueError(label)
        print(label,capture(tag,int(mode))['median'],flush=True)
