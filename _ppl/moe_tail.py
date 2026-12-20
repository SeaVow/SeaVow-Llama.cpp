"""MiniCPM5 32K teacher-forced suffix evaluation. One model process per observation."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import statistics as st
import subprocess
import tempfile

from moe_preview import env, lab, read, freeze, OUT as PREVIEW, ROOT, PROFILES_OUT, REPO
from moe_preview_check import TEMP, audit
from moe_preview_resume import ready

EXE = TEMP/'moe_tail.exe'
BASE = Path(os.environ.get('SEAVOW_INPUTS', PREVIEW/'ctx32768')).resolve()
TEXTS = [p.stem for p in lab.CORPORA]
START, TOTAL = 32256, 32640
CASES = [('f16',0)] + [(tag,mode) for tag in PROFILES_OUT for mode in (0,1)]


def setup(out):
    out.mkdir(exist_ok=True)
    lab.LAB = out
    files = [Path(__file__), EXE, lab.ROOT/'moe_tail.cu', lab.MODEL, *PROFILES_OUT.values(),
             REPO/'ggml/src/ggml-cuda/fattn-hrs-gqa.cuh', REPO/'ggml/src/ggml-cuda/fattn.cu',
             *(lab.BIN/f'{name}.dll' for name in ('ggml','ggml-base','ggml-cuda','llama','ggml-cpu')),
             *(lab.ROOT/f'moe_{name}.py' for name in ('preview','preview_resume','preview_check','family2','family_time','lab'))]
    ids = {}
    public_inputs = 'SEAVOW_INPUTS' in os.environ
    if public_inputs:
        manifest = read(BASE/'inputs.json')
        expected = manifest['checksums']
        model_hash = manifest['model_hash']
    else:
        expected = {r['text']: r['checksum'] for r in read(BASE/'long-0-f16.json')}
        model_hash = read(PREVIEW/'manifest.json')['model_sha256']
    for text in TEXTS:
        src = BASE/f'{text}-ids.json'
        tokens = read(src)
        if lab.digest(src)!=expected[text] or len(tokens)!=TOTAL or not all(type(x) is int and x>=0 for x in tokens):
            raise ValueError(src)
        target = out/f'{text}.ids'
        data = ' '.join(map(str,tokens)).encode('ascii')
        if not target.exists(): target.write_bytes(data)
        if target.read_bytes()!=data: raise ValueError(target)
        files.extend([src,target])
        ids[text] = tokens
    hashes = {str(p):lab.digest(p) for p in files}
    if hashes[str(lab.MODEL)]!=model_hash or any(read(p)['model_hash']!=model_hash for p in PROFILES_OUT.values()):
        raise ValueError('Model or AP profile mismatch')
    freeze(out/'plan.json',dict(start=START,total=TOTAL,files=hashes,inputs=expected))
    print('Frozen:',out, 'unique suffix IDs:',{k:len(set(v[START:])) for k,v in ids.items()},flush=True)
    return ids


def runtime(mode):
    e = env()
    e['GGML_CUDA_HRS_GQA'] = str(mode)
    e['PATH'] = str(lab.BIN)+os.pathsep+e['PATH']
    return e


def parse(path,ids,vocab):
    with path.open(encoding='ascii',newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows)!=TOTAL-START: raise ValueError((path,len(rows)))
    for i,r in enumerate(rows,START):
        if (int(r['index'])!=i or int(r['truth'])!=ids[i] or
                any(not 0<=int(r[k])<vocab for k in ('ref_top','pred_top')) or
                any(not -1e-10<=float(r[k])<math.inf for k in ('nll','kl'))):
            raise ValueError((path,i,r))
    return rows


def observe(out,ids,rep,text,tag,mode,run):
    label = f'{text}-{rep}-{tag}-{mode}'
    path,log,done = [out/(label+s) for s in ('.csv','.log','.json')]
    first = f'{text}-0-f16-0'
    create = label==first
    ref = TEMP/f'{out.name}-{text}.f32'
    if not done.exists():
        if not run: raise ValueError(f'Missing result: {label}')
        if create and ref.exists(): raise FileExistsError(ref)
        ready(75)
        print('CUDA0:',label,flush=True)
        # Only publish a private reference after its full score and GPU audit pass.
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            tmp = Path(temp)/'ref.f32' if create else ref
            if not create and lab.digest(ref)!=read(out/(first+'.json'))['reference']: raise ValueError(ref)
            args = [EXE,lab.MODEL,PROFILES_OUT.get(tag,'f16'),f'{text}.ids',tmp,'create' if create else 'score']
            with log.open('wb') as stream:
                p = subprocess.run(args,cwd=out,env=runtime(mode),stdout=subprocess.PIPE,stderr=stream,timeout=480)
            if p.returncode: raise RuntimeError((label,p.returncode,log))
            evidence = log.read_text(encoding='utf8',errors='replace')
            audit(evidence,tag,32768)
            vocab = int(re.search(r'TAIL_VOCAB=(\d+)',evidence)[1])
            if tmp.stat().st_size!=(TOTAL-START)*vocab*4: raise ValueError(tmp)
            path.write_bytes(p.stdout)
            parse(path,ids,vocab)
            refhash = lab.digest(tmp)
            if create: tmp.rename(ref)
            freeze(done,dict(vocab=vocab,reference=refhash,csv=lab.digest(path),log=lab.digest(log)))
    meta = read(done)
    if (meta['reference']!=read(out/(first+'.json'))['reference'] or meta['csv']!=lab.digest(path) or
            meta['log']!=lab.digest(log)): raise ValueError(label)
    rows = parse(path,ids,meta['vocab'])
    ref_rows = parse(out/(first+'.csv'),ids,meta['vocab'])
    if any(a['ref_top']!=b['ref_top'] for a,b in zip(rows,ref_rows,strict=True)): raise ValueError(label)
    nll = st.mean(float(r['nll']) for r in rows)
    kl = st.mean(float(r['kl']) for r in rows)
    top = 100*st.mean(r['pred_top']==r['ref_top'] for r in rows)
    if create and (abs(kl)>1e-12 or top!=100): raise ValueError(label)
    return dict(text=text,rep=rep,tag=tag,gqa=mode,nll=nll,ppl=math.exp(nll),kld=kl,top=top,csv=meta['csv'])


def report(out,ids):
    rows = [observe(out,ids[text],rep,text,tag,mode,False) for rep in range(3)
            for text in TEXTS for tag,mode in CASES]
    lab.write('quality.csv',rows)
    summary = []
    for tag,mode in CASES:
        group = [r for r in rows if (r['tag'],r['gqa'])==(tag,mode)]
        off = [r for r in rows if r['tag']==tag and r['gqa']==0]
        exact = sum(a['csv']==b['csv'] for a,b in zip(group,off,strict=True)) if mode else None
        row = dict(tag=tag,gqa=mode,pooled_ppl=math.exp(st.mean(r['nll'] for r in group)),
                   kld=st.mean(r['kld'] for r in group),top=st.mean(r['top'] for r in group),
                   identical_score_files=exact,repeat_variants=len({(r['text'],r['csv']) for r in group})-3)
        summary.append(row)
        print(row)
    lab.write('summary.csv',summary)
    if any(s['identical_score_files'] not in (None,9) or s['repeat_variants'] for s in summary):
        raise ValueError('Token scores differ; inspect quality.csv before accepting the kernel')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label',type=str)
    parser.add_argument('tasks',nargs='+',choices=['prepare','0','1','2','report'])
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.label): parser.error('invalid label')
    out = ROOT/f'tail-{args.label}'
    ids = setup(out)
    for task in args.tasks:
        if task=='prepare':
            result = subprocess.check_output([EXE,'--test'],cwd=out,env=runtime(0),timeout=60)
            freeze(out/'metric-check.json',dict(message=result.decode().strip(),exe=lab.digest(EXE)))
            print(result.decode().strip())
        elif task=='report': report(out,ids)
        else:
            if read(out/'metric-check.json')['exe']!=lab.digest(EXE): raise ValueError(EXE)
            rep = int(task)
            for text in TEXTS[rep:]+TEXTS[:rep]:
                for tag,mode in CASES:
                    print(observe(out,ids[text],rep,text,tag,mode,True),flush=True)
