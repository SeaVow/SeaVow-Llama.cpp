"""Profile only AP SET_ROWS kernel time on 512-token prefill with Nsight Systems."""
from pathlib import Path
import re
import shutil
import sqlite3
import statistics as st
import subprocess
import sys
import tempfile

import moe_guard as guard
from moe_rebalance import freeze

import os
NSYS = Path(os.environ.get('SEAVOW_NSYS', shutil.which('nsys') or 'nsys.exe'))
TEMP=Path(os.environ.get('SEAVOW_TEMP', guard.lab.BIN)).resolve()
OUT=guard.OUT
LAB=guard.lab


def main():
    profiles=guard.setup()
    tag='vem'
    selected=guard.chosen(profiles)
    base=guard.OLD/f'{tag}-base.json'
    paths={'v4':base,'q':selected['vem-q'],'guard':selected['vem-loose']}
    order=['v4','q','guard','guard','q','v4']
    # Nsight on Windows cannot serialize the non-ASCII workspace path. Keep the
    # profiler process, TSV and reference on the same ASCII-only scratch path.
    tsv=OUT/'prefill.tsv'
    tsv.write_text('base\tbase.kld\tcorpus04.txt\n'+''.join(f'kl\tbase.kld\t@{paths[k].name}\n' for k in order),encoding='utf8')
    manifest={str(p):LAB.digest(p) for p in [Path(__file__),*paths.values(),tsv,OUT/'inputs.json']}
    chunks=3
    with tempfile.TemporaryDirectory(prefix='metric2-',dir=TEMP) as tmp:
        trace=Path(tmp)/'prefill'
        for path in [tsv,LAB.CORPORA[0],*paths.values()]: shutil.copyfile(path,Path(tmp)/path.name)
        # Windows nsys can capture the target streams internally even with --show-output.
        wrapper="import subprocess,sys; f=open('target.log','wb'); sys.exit(subprocess.call(sys.argv[1:],stdout=f,stderr=f))"
        args=[NSYS,'profile','--sample=none','--cpuctxsw=none','--trace=cuda','--cuda-graph-trace=node',
              '--export=sqlite','-o',trace,sys.executable,'-c',wrapper,*LAB.COMMON,'--no-warmup','--chunks',str(chunks),'--kl-batch',tsv.name]
        run=subprocess.run(args,cwd=tmp,env=LAB.env('adaptive'),capture_output=True,timeout=200)
        log=(Path(tmp)/'target.log').read_text(encoding='utf8',errors='replace')
        if (run.returncode or set(re.findall(r'## SPLIT #\d+: (\S+)',log))!={'CUDA0'} or
                'offloaded 29/29 layers to GPU' not in log or 'CUDA0 KV buffer size' not in log or
                len(re.findall(r'KL_JOB \d+ done',log))!=len(order)+1 or not trace.with_suffix('.sqlite').exists()):
            raise RuntimeError((run.returncode,re.findall(r'KL_JOB \d+ done|offloaded .*?GPU|## SPLIT #\d+: \S+|.*failed.*|.*error.*',log)[-15:]))
        db=sqlite3.connect(trace.with_suffix('.sqlite'))
        try:
            data=db.execute('''SELECT k.start,k.end-k.start,k.gridX,s.value
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
                WHERE s.value LIKE '%ap_set_rows_ls%' ORDER BY k.start''').fetchall()
        finally:
            db.close()
    # Each layer writes K then V. Every 512-token launch has 512*8/4 thread blocks.
    data=[r for r in data if r[2]==1024]
    if len(data)!=len(order)*chunks*56: raise ValueError((len(data),data[:2]))
    rows=[]
    for i,name in enumerate(order):
        for j in range(chunks):
            offset=(i*chunks+j)*56
            times=data[offset:offset+56]
            if any('hrs_ina' not in r[3].lower() for r in times[::2]) or sum('hrs_vem' in r[3].lower() for r in times[1::2])!=7:
                raise ValueError(times[:8])
            rows.append(dict(name=name,job=i,chunk=j,k_us=sum(r[1] for r in times[::2])/1000,
                             v_us=sum(r[1] for r in times[1::2])/1000))
    freeze(OUT/'timing-final-inputs.json',manifest)
    LAB.write('timing.csv',rows)
    for name in paths:
        group=[r for r in rows if r['name']==name]
        print(name,'median microseconds per 512 tokens:',[st.median(r[k] for r in group) for k in ['k_us','v_us']],
              'combined',st.median(r['k_us']+r['v_us'] for r in group))


if __name__=='__main__': main()
