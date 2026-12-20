"""Resume pending preview checks only when CUDA0 is free; package verified results."""
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import hashlib
from moe_preview import DEST, NAME, OUT, check, read, lab, PROFILES_OUT, freeze
from moe_session_control import compare
from moe_preview_check import audit, long_run, report, NAMES


def ready(timeout):
    end = time.monotonic()+timeout
    while True:
        info = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free,utilization.gpu',
                                        '--format=csv,noheader,nounits'],text=True)
        free,util = map(int,info.strip().split(','))
        if free>=7400 and util<=5: return
        if time.monotonic()>=end: raise SystemExit(f'Paused: CUDA0 free {free} MiB, utilization {util}%; require >=7400 MiB, <=5%')
        time.sleep(5)


def archive():
    expected = check()
    for tag in PROFILES_OUT:
        data = read(OUT/f'roundtrip-{tag}.json')
        if not data['verified'] or len(data['rows'])!=3: raise ValueError(tag)
        for r in data['rows']:
            if r['sha_before']!=r['sha_after'] or r['memory']['ids']!=r['disk']['ids']: raise ValueError(tag)
    path = DEST.with_suffix('.zip')
    if not path.exists():
        with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for p in sorted(expected): z.write(DEST/p,NAME+'/'+p)
    with zipfile.ZipFile(path) as z:
        if len(z.namelist())!=len(expected): raise ValueError('entry count')
        for p,h in expected.items():
            with z.open(NAME+'/'+p) as fp:
                if 'sha256:'+hashlib.file_digest(fp,'sha256').hexdigest()!=h: raise ValueError(p)
    digest = lab.digest(path).split(':')[1]
    checksum = path.with_suffix('.zip.sha256')
    line = f'{digest}  {path.name}\n'
    if not checksum.exists(): checksum.write_text(line,encoding='ascii')
    if checksum.read_text(encoding='ascii')!=line: raise ValueError(checksum)
    print(path,len(expected),path.stat().st_size,digest)


if __name__=='__main__':
    lab.LAB = OUT
    check()
    files = [Path(__file__),OUT/'test-plan.json',lab.ROOT/'moe_session_control.py',OUT/'manifest.json']
    freeze(OUT/'resume-plan.json',{str(p):lab.digest(p) for p in files})
    for p,h in read(OUT/'test-plan.json').items():
        if lab.digest(Path(p))!=h: raise ValueError(p)
    for task in sys.argv[1:]:
        if task=='session':
            audit((OUT/'session-vem.log').read_text(encoding='utf8',errors='replace'),'vem',8192)
            for tag in ('vem','ori','rat'):
                if not (OUT/f'roundtrip-{tag}.json').exists(): ready(75)
                compare(tag)
        elif task in ('0','1','2'):
            i = int(task)
            for tag in NAMES[i:]+NAMES[:i]:
                if not (OUT/f'long-{i}-{tag}.json').exists(): ready(75)
                long_run(i,tag)
        elif task=='report': report()
        elif task=='archive': archive()
        else: raise SystemExit(task)
