"""Validate warp4 build against pre-specialization AP, plain HRS and Spark records."""
import csv
from pathlib import Path
import os
import re
import statistics as st
import subprocess
import sys

import moe_family3 as exp
from moe_family3 import f, family, lab, read, freeze, FIELDS
from moe_ap_decode import PROFILES, SOURCE

ROOT = exp.OUT.parent
OUT = ROOT/'warp4-check'


def rows(path):
    with path.open(encoding='utf8',newline='') as fp: return list(csv.DictReader(fp))


def setup():
    OUT.mkdir(exist_ok=True)
    lab.LAB = family.OUT = OUT
    lab.parse_score = f.parse
    family.audit = f.audit
    lab.check_inputs()
    ref = read(ROOT/'ap-decode/warp4/plan.json')
    for p in PROFILES.values():
        if lab.digest(p)!=ref[str(p)]: raise ValueError(p)
    files = [Path(__file__),lab.ROOT/'moe_ap_bytes.cpp',lab.ROOT/'moe_decode_check.cu',SOURCE,SOURCE.with_name('hrs-decode.cuh'),
             lab.ROOT.parent/'tools/perplexity/perplexity.cpp',OUT/'inputs.json',lab.COMMON[0],*PROFILES.values(),
             ROOT/'family3/quality.csv',ROOT/'family3/spark.json',ROOT/'ap-decode/warp4/plan.json']
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})


def quality():
    configs = dict(ori='ori',rat='rat',ina='ina')
    for p in PROFILES.values(): configs[p.stem] = freeze(OUT/p.name,read(p))
    records = family.measure('quality',configs)
    expected = {(r['name'],r['text'],int(r['rep'])):r for r in rows(ROOT/'family3/quality.csv') if r['name'] in configs}
    if len(expected)!=54: raise ValueError(len(expected))
    for r in records:
        before = expected.pop((r['name'],r['text'],r['rep']))
        if any(float(before[k])!=r[k] for k in FIELDS): raise ValueError((r,before))
    if expected: raise ValueError(expected)
    print('54/54 CUDA scores match pre-specialization values',flush=True)


def invalid():
    samples = [('grid',{'search_steps':3},'search_steps requires'),('gridfloat',{'search_steps':8.5},'search_steps requires'),
               ('short',{'layer_query_pct':[25]*27},'expected one query weight'),
               ('overflow',{'layer_query_pct':[25]*27+[101]},'invalid layer query weight'),
               ('gate',{'gate_pct':10,'v_norm_pct':25},'V norm compensation requires'),
               ('peak',{'query_peak_pct':50,'layer_query_pct':[25]*28},'peak reweighting requires')]
    for name,opts,marker in samples:
        cfg = read(PROFILES['rat'])
        (cfg if 'search_steps' in opts else cfg['attention_error']).update(opts)
        p = freeze(OUT/f'invalid-{name}.json',cfg)
        args = [*lab.COMMON,'--no-warmup','--chunks','1','-ap-profile',p,'-f',lab.CORPORA[0]]
        result = subprocess.run(args,env=lab.env('adaptive'),cwd=OUT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
        s = result.stdout.decode('utf8','replace')
        if result.returncode==0 or marker not in s or 'offloaded 29/29 layers to GPU' not in s: raise ValueError(s[-850:])
        p.with_suffix('.log').write_text('\n'.join(x for x in s.splitlines() if marker in x or 'offloaded' in x),encoding='utf8')
        print('rejected',name,flush=True)


def bytes_check():
    env = lab.env('adaptive')
    env['PATH'] = str(lab.BIN)+';'+env['PATH']
    for name in ('moe_ap_bytes','moe_decode_check'):
        exe = Path(os.environ.get('SEAVOW_TEMP', lab.BIN)).resolve()/(name+'.exe')
        result = subprocess.run([exe],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True,timeout=90)
        (OUT/f'{name}.log').write_bytes(result.stdout)
        print(result.stdout.decode('utf8','replace'))


def compare():
    changes = []
    for folder in ('decode1','ap-decode'):
        def get(stage):
            records = rows(ROOT/folder/stage/'server.csv')
            result = {(r['name'],r['text'],r['rep']):r for r in records}
            if len(records)!=27 or len(result)!=27: raise ValueError(folder)
            return result
        a,b = get('before'),get('warp4')
        for k in a:
            if a[k]['ids']!=b[k]['ids'] or a[k]['tokens']!=b[k]['tokens']: raise ValueError(k)
        for name in sorted({k[0] for k in a}):
            for metric in ('pp_ts','tg_ts','wall_ms'):
                old,new = [[float(g[k][metric]) for k in a if k[0]==name] for g in (a,b)]
                d = [100*(v/u-1) for u,v in zip(old,new,strict=True)]
                changes.append(dict(folder=folder,name=name,metric=metric,before=st.median(old),after=st.median(new),
                                    delta_pct=st.median(d),wins=sum(x<0 if metric=='wall_ms' else x>0 for x in d)))
    lab.write('speed.csv',changes)
    for size in (512,256):
        a,b = [read(ROOT/'decode1'/stage/f'kl{size}.json') for stage in ('before','warp4')]
        if a['scores']!=b['scores'] or len(a['scores'])!=9: raise ValueError(size)
    print('54 matched continuations and 18 matched KL jobs')


if __name__=='__main__':
    setup()
    for task in sys.argv[1:]:
        if task=='spark':
            exp.OUT = OUT
            exp.spark()
        else: {'quality':quality,'invalid':invalid,'bytes':bytes_check,'compare':compare}[task]()
