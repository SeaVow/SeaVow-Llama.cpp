"""Stage the verified local CUDA build. Keep binaries, evidence and model separate."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import moe_warp_verify as verify
from moe_warp_verify import ROOT, PROFILES, lab, read, freeze

REPO = lab.ROOT.parent
NAME = 'SeaVowLLama-b16dccc-warp4-win64-sm120a-preview'
DEST = Path(os.environ.get('SEAVOW_PREVIEW', REPO/'build'/NAME)).resolve()
OUT = ROOT/'preview'
APPS = ('llama-bench','llama-cli','llama-perplexity','llama-server')
FILES = [a+s for a in APPS for s in ('.exe','-impl.dll')] + [n+'.dll' for n in ('llama','llama-common','mtmd','ggml','ggml-base','ggml-cpu','ggml-cuda')]
PROFILES_OUT = {k:(DEST if (DEST/'profiles').is_dir() else REPO)/'profiles'/f'minicpm5-{k}.json' for k in PROFILES}


def env():
    e = lab.env('adaptive')
    # Never resolve any packaged file from the developer's build or tools.
    win = Path(os.environ['SystemRoot'])
    cuda = Path(os.environ['CUDA_PATH'])/'bin/x64'
    e['PATH'] = os.pathsep.join(map(str,[cuda,win/'System32',win]))
    for key in list(e):
        if key.startswith('LLAMA_ARG_') or key=='GGML_BACKEND_PATH': del e[key]
    return e


def git(*args):
    return subprocess.check_output(['git',*args],cwd=REPO,encoding='utf8').strip()


def stage():
    verify.setup()
    OUT.mkdir(exist_ok=True)
    approved = read(verify.OUT/'inputs.json')|read(verify.OUT/'plan.json')|read(ROOT/'ap-decode/warp4/plan.json')
    sources = {p:lab.BIN/p for p in FILES}
    sources.update({'profiles/'+p.name:PROFILES[k] for k,p in PROFILES_OUT.items()})
    sources['LICENSE'] = REPO/'LICENSE'
    for p in ['licenses/LICENSE-jsonhpp','vendor/cpp-httplib/LICENSE','vendor/wuffs/LICENSE','vendor/hash/sha256/LICENSE',
              'vendor/hash/xxhash/LICENSE','vendor/hash/rotate-bits/LICENSE.md']:
        sources[p] = REPO/p
    sources['README.md'] = lab.ROOT/'preview-readme.md'
    hashes = {k:lab.digest(v) for k,v in sources.items()}
    for k,v in sources.items():
        if str(v) in approved and approved[str(v)]!=hashes[k]: raise ValueError(v)
    changed = git('diff','HEAD','--name-only').splitlines()+['ggml/src/ggml-cuda/hrs-decode.cuh']
    build = dict(build=NAME,head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
                 model=lab.MODEL.name,model_sha256=approved[str(lab.MODEL)],cmake_cache=lab.digest(REPO/'build/CMakeCache.txt'),
                 modified_source={k:lab.digest(REPO/k) for k in changed},files=hashes)
    if DEST.exists() and not (OUT/'manifest.json').exists(): raise FileExistsError(DEST)
    freeze(OUT/'manifest.json',build)
    DEST.mkdir(exist_ok=True)
    for k,v in {**sources,'manifest.json':OUT/'manifest.json'}.items():
        target = DEST/k
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists(): shutil.copyfile(v,target)
    check()
    for app in APPS:
        proc = subprocess.run([DEST/(app+'.exe'),'--help'],cwd=DEST,env=env(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
        log = proc.stdout.decode('utf8','replace')
        if proc.returncode or len(log)<500 or (app!='llama-bench' and '--ap-profile' not in log):
            raise RuntimeError((app,proc.returncode,log[:500]))
        print(app,'help OK',len(log))
        (OUT/(app+'.txt')).write_text(log,encoding='utf8')


def check():
    manifest = OUT/'manifest.json'
    expected = dict(read(manifest)['files'],**{'manifest.json':lab.digest(manifest)})
    actual = {p.relative_to(DEST).as_posix():lab.digest(p) for p in DEST.rglob('*') if p.is_file()}
    if expected!=actual: raise ValueError(expected.items() ^ actual.items())
    return expected


def archive():
    expected = check()
    for tag in PROFILES:
        if not read(OUT/f'session-{tag}.json')['verified']: raise ValueError(tag)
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
    {'stage':stage,'archive':archive}[sys.argv[1]]()
