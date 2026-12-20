"""Compare the CUDA attention operator and frozen service outputs against warp4."""
from pathlib import Path
import os
import sys
import subprocess
import statistics as st
import array
import time
import moe_preview_check as bench
from moe_preview import ROOT, REPO, OUT as PREVIEW, DEST, env, lab, read, freeze, PROFILES_OUT
from moe_preview_resume import ready

EXE = bench.TEMP/'moe_gqa_check.exe'
FA = REPO/'ggml/src/ggml-cuda'
BASE = PREVIEW/'ctx32768'
OUT = ROOT/('gqa-'+sys.argv[1])


def setup():
    OUT.mkdir(exist_ok=True)
    lab.LAB = bench.OUT = OUT
    files = [Path(__file__),lab.ROOT/'moe_gqa_check.cpp',EXE,FA/'fattn.cu',FA/'fattn-hrs-gqa.cuh',
             lab.BIN/'ggml-cuda.dll',DEST/'ggml-cuda.dll',lab.BIN/'llama-server.exe',lab.BIN/'llama-server-impl.dll',
             BASE/'long.csv',*PROFILES_OUT.values()]
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})


def operator():
    summary = {}
    for label,folder,mode in [('warp4',DEST,'0'),('gqa',lab.BIN,'1'),('gqa2',lab.BIN,'1'),('stock',lab.BIN,'0')]:
        target = OUT/(label+'.bin')
        e = env()
        e['PATH'] = str(folder)+os.pathsep+e['PATH']
        e['GGML_CUDA_HRS_GQA'] = mode
        proc = subprocess.run([EXE,target.name],env=e,cwd=OUT,capture_output=True,timeout=90)
        log = (proc.stdout+proc.stderr).decode('utf8','replace')
        (OUT/(label+'.log')).write_text(log,encoding='utf8')
        if proc.returncode or target.stat().st_size!=72*4096*4: raise RuntimeError((proc.returncode,log[-900:]))
        times = {}
        for line in proc.stdout.decode().splitlines():
            parts = line.split()
            if len(parts)==3 and parts[1] in ('0','1','2'): times.setdefault(parts[0],[]).append(float(parts[2]))
        assert len(times)==6
        summary[label] = {k:st.median(v) for k,v in times.items()}
        print(label,summary[label],flush=True)
    ref = array.array('f',(OUT/'warp4.bin').read_bytes())
    lab.save(OUT/'timing.json',summary)
    for label in ['stock','gqa','gqa2']:
        x = array.array('f',(OUT/(label+'.bin')).read_bytes())
        differences = [abs(a-b) for a,b in zip(x,ref,strict=True) if a!=b]
        print(label,len(differences),'max abs',max(differences,default=0),'byte exact',x.tobytes()==ref.tobytes())
        if differences:
            print('per-case',[(i,sum(a!=b for a,b in zip(x[j:j+4096],ref[j:j+4096]))) for i,j in enumerate(range(0,len(x),4096)) if x[j:j+4096]!=ref[j:j+4096]])
    if not all((OUT/(n+'.bin')).read_bytes()==ref.tobytes() for n in ['stock','gqa','gqa2']): raise ValueError('not exact')


def serve(rep):
    bench.DEST = lab.BIN
    bench.env = lambda: dict(env(),GGML_CUDA_HRS_GQA='1')
    bench.N = 32640
    for text in lab.CORPORA:
        name = text.stem+'-ids.json'
        freeze(OUT/name,read(BASE/name))
    tags = list(PROFILES_OUT)
    for tag in tags[rep:]+tags[:rep]:
        name = f'long-{rep}-{tag}.json'
        if not (OUT/name).exists(): ready(75)
        bench.long_run(rep,tag)
        for a,b in zip(read(OUT/name),read(BASE/name),strict=True):
            if any(a[k]!=b[k] for k in ['text','tokens','checksum','ids']): raise ValueError((tag,a,b))


def report():
    rows = []
    for tag in PROFILES_OUT:
        for rep in range(3):
            name = f'long-{rep}-{tag}.json'
            for a,b,c in zip(read(OUT/name),read(BASE/name),read(BASE/f'long-{rep}-f16.json'),strict=True):
                assert a['checksum']==b['checksum']==c['checksum'] and a['ids']==b['ids']
                rows.append(dict(tag=tag,rep=rep,text=a['text'],pp=a['pp'],tg=a['tg'],old=b['tg'],f16=c['tg'],
                                 gain=100*(a['tg']/b['tg']-1),relative=100*(a['tg']/c['tg']-1)))
        g = [r for r in rows if r['tag']==tag]
        print(tag,{k:round(st.median(r[k] for r in g),3) for k in ['pp','tg','old','f16','gain','relative']},sum(r['gain']>0 for r in g))
    lab.write('summary.csv',rows)


if __name__=='__main__':
    setup()
    for task in sys.argv[2:]:
        if task=='op': operator()
        elif task=='report': report()
        elif task in ('0','1','2'): serve(int(task))
        else: raise ValueError(task)
