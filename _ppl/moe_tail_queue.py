"""One bounded Windows worker for the frozen tail-lut and gqa-lut runs."""
import csv
import datetime as dt
import math
import msvcrt
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import time

from moe_tail import ROOT, lab, CASES, TEXTS
from moe_preview_resume import ready

OUT = ROOT/'tail-lut'
STATUS = OUT/'queue.json'


def status(state,job,reason=''):
    lab.save(STATUS,dict(state=state,job=job,pid=os.getpid(),updated=dt.datetime.now().isoformat(timespec='seconds'),
                         quality_done=len(list(OUT.glob('corpus??-?-*-?.json'))),reason=reason))


def by_text():
    with (OUT/'quality.csv').open(encoding='utf8',newline='') as stream:
        rows = list(csv.DictReader(stream))
    results = []
    for text in TEXTS:
        for tag,mode in CASES:
            group = [r for r in rows if (r['text'],r['tag'],int(r['gqa']))==(text,tag,mode)]
            if sorted(r['rep'] for r in group)!=['0','1','2']: raise ValueError(group)
            results.append(dict(text=text,tag=tag,gqa=mode,ppl=math.exp(st.mean(float(r['nll']) for r in group)),
                                kld=st.mean(float(r['kld']) for r in group),top=st.mean(float(r['top']) for r in group)))
    lab.LAB=OUT
    lab.write('by-text.csv',results)


def main():
    deadline=time.monotonic()+6*3600
    for job in ('moe_tail','moe_gqa'):
        while True:
            if time.monotonic()>=deadline:
                status('expired',job,'six-hour scheduling window ended')
                return
            try:
                ready(0)
            except SystemExit as exc:
                status('waiting',job,str(exc))
                time.sleep(30)
                continue
            status('running',job)
            cmd=[sys.executable,'-B','-u','-X','utf8',lab.ROOT/(job+'.py'),'lut','0','1','2','report']
            p=subprocess.run(cmd,cwd=lab.ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            with (OUT/'queue.log').open('ab') as log: log.write(p.stdout)
            if not p.returncode: break
            last=p.stdout.decode('utf8','replace').strip().splitlines()
            if last and last[-1].startswith('Paused: CUDA0 free '): continue
            raise RuntimeError((job,p.returncode,last[-3:]))
        if job=='moe_tail': by_text()
    status('completed','moe_gqa')


if __name__=='__main__':
    with (OUT/'queue.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try: main()
        except Exception as e:
            status('failed','queue',repr(e))
            raise
