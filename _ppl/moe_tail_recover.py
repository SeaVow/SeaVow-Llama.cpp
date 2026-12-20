"""Recover one missing audit log by re-running its observation after the existing queue exits."""
from pathlib import Path
import subprocess
import sys
import time

from moe_tail import ROOT, lab, read, setup, observe
from moe_tail_queue import OUT, STATUS

LABEL = 'corpus05-1-rat-1'


def archive_missing():
    saved = OUT/'missing-log'/LABEL
    saved.parent.mkdir(exist_ok=True)
    victim = OUT/LABEL
    meta = read(saved.with_suffix('.json') if saved.with_suffix('.json').exists() else victim.with_suffix('.json'))
    if meta['log']!='sha256:16752bc41bdacae9011b7c2f5c8165764c565b8668a14fecccebe15dcc74e3e5':
        raise ValueError('Unexpected observation')
    if not saved.with_suffix('.json').exists():
        if victim.with_suffix('.log').stat().st_size or lab.digest(victim.with_suffix('.csv'))!=meta['csv']:
            raise ValueError('Evidence changed')
        for ext in ('.json','.csv','.log'):
            victim.with_suffix(ext).rename(saved.with_suffix(ext))
    return meta


def recover():
    ids = setup(OUT)
    meta = archive_missing()
    for _ in range(120):
        try:
            row = observe(OUT,ids['corpus05'],1,'corpus05','rat',1,True)
            break
        except SystemExit as exc:
            if not str(exc).startswith('Paused: CUDA0 free '): raise
    else: raise TimeoutError('GPU busy')
    if row['csv']!=meta['csv']: raise ValueError('Re-run changed token scores')
    print('Recovered and compared:',row,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['archive-idle']:
        state=read(STATUS)
        if state['state']!='waiting' or state['job']!='moe_tail': raise RuntimeError(state)
        lab.save(OUT/'missing-log-queue.json',state)
        print('Archived; existing restart will fill the missing observation:', archive_missing())
        sys.exit(0)
    # Keep a single owner of the GPU; never race a live driver across a checkpoint.
    for _ in range(1440):
        state=read(STATUS)
        if state['state']=='completed': sys.exit(0)
        if state['state']=='failed': break
        time.sleep(10)
    else: raise TimeoutError('Queue still active')
    if LABEL not in state['reason']: raise RuntimeError(state)
    lab.save(OUT/'missing-log-queue.json',state)
    recover()
    subprocess.run([sys.executable,'-B','-u','-X','utf8',Path(__file__).with_name('moe_tail_queue.py')],check=True)
