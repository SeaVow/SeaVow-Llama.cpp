"""CUDA-only ABBA timing for AP profiles with an arbitrary K/V layer table."""
from pathlib import Path
import re
import shutil
import sqlite3
import statistics as st
import subprocess
import sys
import tempfile

import moe_lab as lab
from moe_lookup_timing import NSYS, TEMP, SOURCE
from moe_rebalance import V3, freeze, read

ROOT=V3.parent/'family1'
PRIOR=V3.parent/'metric3'
ORIGINAL={'ori':V3/'ap_ori_pro.json','rat':PRIOR.parent/'metric2/rat-q.json','vem':PRIOR/'vem-loose.json'}
ALLOC={'ori':5961728,'rat':4126592,'vem':3103744}
PADDING={t:n-512*read(ORIGINAL[t])['audit']['b_per_token_predicted'] for t,n in ALLOC.items()}


def audit(profile,log,slots=512):
    cfg=read(profile)
    tag=cfg['preset'].split('_')[1]
    payload=slots*cfg['audit']['b_per_token_predicted']
    allocated=payload+PADDING[tag]
    a=cfg.get('attention_error',{})
    expected=(f'AP_AUDIT cache=full layers=28 groups=28 slots={slots} payload={payload} allocated={allocated} '
              f"encoder={cfg['encoder']} query_pct={a.get('query_pct',0)} gate_pct=0 key_mse_slack_pct={a.get('key_mse_slack_pct',-1)}")
    if not any(s.endswith(expected) for s in log.splitlines()) or allocated>slots*cfg['budget']['b_per_token_max']:
        raise ValueError((profile,expected,re.findall('AP_AUDIT .*',log)))
    return expected


def trace(out,profiles):
    order=list(profiles)+list(reversed(profiles))
    chunks=3
    files=[Path(__file__),SOURCE,lab.COMMON[0],lab.BIN/'ggml-cuda.dll',lab.BIN/'llama.dll',lab.CORPORA[0],*profiles.values()]
    manifest={str(f):lab.digest(f) for f in files}
    if (out/'timing.json').exists():
        if read(out/'trace-inputs.json')!=manifest: raise ValueError('changed trace inputs')
        return read(out/'timing.json')
    # The Nsight agent may briefly keep the empty working directory open on Windows.
    with tempfile.TemporaryDirectory(prefix='family-',dir=TEMP,ignore_cleanup_errors=True) as tmp:
        work=Path(tmp)
        shutil.copyfile(lab.CORPORA[0],work/'text.txt')
        for name,p in profiles.items(): shutil.copyfile(p,work/f'{name}.json')
        jobs=['base\tbase.kld\ttext.txt',*(f'kl\tbase.kld\t@{n}.json' for n in order)]
        (work/'jobs.tsv').write_text('\n'.join(jobs)+'\n',encoding='ascii')
        wrapper="import subprocess,sys; f=open('target.log','wb'); sys.exit(subprocess.call(sys.argv[1:],stdout=f,stderr=f))"
        args=[NSYS,'profile','--sample=none','--cpuctxsw=none','--trace=cuda','--cuda-graph-trace=node',
              '--export=sqlite','-o',work/'trace',sys.executable,'-c',wrapper,*lab.COMMON,'--no-warmup',
              '--chunks',str(chunks),'--kl-batch','jobs.tsv']
        p=subprocess.run(args,cwd=work,env=lab.env('adaptive'),capture_output=True,timeout=260)
        if p.returncode: raise RuntimeError((p.stdout+p.stderr)[-900:])
        log=(work/'target.log').read_text(encoding='utf8',errors='replace')
        if ('offloaded 29/29 layers to GPU' not in log or 'MOE_ROUTE ' in log or
                set(re.findall(r'## SPLIT #\d+: (\S+)',log))!={'CUDA0'}): raise ValueError('GPU audit')
        records=[]
        for i,name in enumerate(order,1):
            job=log.split(f'KL_JOB {i} begin')[1].split(f'KL_JOB {i} done')
            if len(job)!=2 or 'CUDA0 KV buffer size' not in job[0] or f'over {chunks} chunks, n_ctx=512' not in job[0]: raise ValueError(name)
            records.append(name+' '+audit(profiles[name],job[0]))
        db=sqlite3.connect(work/'trace.sqlite')
        try:
            data=db.execute('''SELECT k.end-k.start,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.demangledName=s.id WHERE s.value LIKE '%ap_set_rows_ls%'
                AND k.gridX=1024 ORDER BY k.start''').fetchall()
        finally: db.close()
    if len(data)!=len(order)*chunks*56: raise ValueError(len(data))
    rows=[]
    for i,name in enumerate(order):
        layers=read(profiles[name])['layers']
        for j in range(chunks):
            offset=(i*chunks+j)*56
            group=data[offset:offset+56]
            for k,(_,kernel) in enumerate(group):
                layer=layers[str(k//2)]
                typ=layer['v_type'] if k%2 else layer['k_groups'][0]['type']
                if 'hrs_'+typ not in kernel.lower(): raise ValueError((name,k,kernel))
            rows.append(dict(name=name,job=i,chunk=j,k_us=sum(t for t,_ in group[::2])/1000,
                             v_us=sum(t for t,_ in group[1::2])/1000,total_us=sum(t for t,_ in group)/1000))
    out.mkdir(parents=True,exist_ok=True)
    (out/'audit.log').write_text('\n'.join(records),encoding='utf8')
    freeze(out/'trace-inputs.json',manifest)
    lab.LAB=out
    lab.write('timing.csv',rows)
    freeze(out/'timing.json',rows)
    return rows


def show(rows):
    for name in dict.fromkeys(r['name'] for r in rows):
        group=[r for r in rows if r['name']==name]
        print(name, {k:st.median(x[k] for x in group) for k in ('k_us','v_us','total_us')},
              'range', min(x['total_us'] for x in group), max(x['total_us'] for x in group),flush=True)


if __name__=='__main__':
    before=ROOT/'before'
    if lab.digest(lab.BIN/'ggml-cuda.dll')!=read(PRIOR/'inputs.json')[str(lab.BIN/'ggml-cuda.dll')]: raise ValueError('not prior build')
    if lab.digest(lab.MODEL)!=read(PRIOR/'inputs.json')[str(lab.MODEL)]: raise ValueError('different model')
    show(trace(before, {t+'-old':p for t,p in ORIGINAL.items()}))
