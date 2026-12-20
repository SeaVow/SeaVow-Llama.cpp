"""Exercise isolated preview binaries with two-slot state and actual 32k context."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import socket
import statistics as st
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request

from moe_preview import env, check, DEST, OUT, lab, verify, ROOT, PROFILES_OUT, freeze, read
from moe_metric_keys import HTTP

TEMP = Path(os.environ.get('SEAVOW_TEMP', lab.BIN)).resolve()
N = 32704
NAMES = ['f16',*PROFILES_OUT]


def post(origin,path,**data):
    req = Request(origin+path,json.dumps(data).encode(),{'Content-Type':'application/json'})
    with HTTP.open(req,timeout=300) as resp: return json.load(resp)


def audit(text,tag,slots):
    if ('offloaded 29/29 layers to GPU' not in text or 'CUDA0 KV buffer size' not in text or
            set(re.findall(r'## SPLIT #\d+: (\S+)',text))!={'CUDA0'} or 'converting K and V to f16 instead' in text or
            'MOE_ROUTE ' in text): raise ValueError('GPU audit failed')
    if tag!='f16': verify.f.audit(PROFILES_OUT[tag],text,slots)
    elif slots==32768 and not re.search(r'CUDA0 KV buffer size\s*=\s*896\.00 MiB',text): raise ValueError('f16 buffer')


@contextmanager
def server(label,tag,slots,parallel=1,extra=()):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    origin = f'http://127.0.0.1:{port}'
    args = [DEST/'llama-server.exe',*lab.BASE,*lab.GPU_FLAGS,'-np',str(parallel),'-c',str(slots),'-b','512','-ub','512',
            '--host','127.0.0.1','--port',str(port),'--cache-ram','0','--no-webui','--no-context-shift',*extra]
    args += ['-ap-profile',PROFILES_OUT[tag]] if tag!='f16' else ['-ctk','f16','-ctv','f16']
    log = OUT/f'{label}.log'
    with log.open('wb') as stream:
        proc = subprocess.Popen(args,cwd=DEST,env=env(),stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic()+360
            while proc.poll() is None and time.monotonic()<deadline:
                try:
                    with HTTP.open(origin+'/health',timeout=2) as resp:
                        if json.load(resp)['status']=='ok': break
                except (URLError,TimeoutError): pass
                time.sleep(.25)
            else: raise RuntimeError(log)
            yield origin
        finally:
            if proc.poll() is None: proc.terminate()
            proc.wait(timeout=20)
    text = log.read_text(encoding='utf8',errors='replace')
    audit(text,tag,slots)
    keep = 'AP_AUDIT|offloaded |KV buffer size|eval time|n_ctx_per_seq|n_ctx =|saving slot|restoring slot|## SPLIT'
    log.write_text('\n'.join(s[:320] for s in text.splitlines() if re.search(keep,s)),encoding='utf8')


def generate(url,prompt,slot=0,reuse=False,n=32):
    r = post(url,'/completion',prompt=prompt,id_slot=slot,cache_prompt=reuse,n_predict=n,seed=42,temperature=0,
             ignore_eos=True,return_tokens=True,stream=False)
    t = r['timings']
    if r['truncated'] or t['predicted_n']!=n or len(r['tokens'])!=n or (not reuse and (t['cache_n'] or t['prompt_n']!=r['tokens_evaluated'])):
        raise ValueError(t)
    return dict(tokens=t['prompt_n'],cached=t['cache_n'],ids=r['tokens'],pp=t['prompt_per_second'],tg=t['predicted_per_second'])


def session(tag):
    label = 'session-'+tag
    target = OUT/(label+'.json')
    if target.exists(): return
    prompts = [c['prompt'] for c in read(ROOT/'decode1/cases.json') if c['depth']==50]
    rows = []
    with tempfile.TemporaryDirectory(dir=TEMP) as tmp, server(label,tag,8192,2,['--no-kv-unified','--slot-save-path',tmp+os.sep]) as url:
        for i,prompt in enumerate(prompts):
            slot = i%2
            first = generate(url,prompt,slot)
            path = f'/slots/{slot}?action='
            file = f'state{i}.bin'
            saved = post(url,path+'save',filename=file)
            cleared = post(url,path+'erase')
            other = generate(url,prompts[(i+1)%3],1-slot,n=8)
            restored = post(url,path+'restore',filename=file)
            replay = generate(url,prompt,slot,True)
            valid = (saved['n_saved']==cleared['n_erased']==restored['n_restored'] and
                     saved['n_written']==restored['n_read']==(Path(tmp)/file).stat().st_size and
                     replay['cached']==first['tokens']-1 and replay['tokens']==1 and first['ids']==replay['ids'])
            print(label,slot,saved['n_saved'],restored['n_read'],replay['cached'],replay['tokens'],first['ids']==replay['ids'],flush=True)
            if not valid: raise ValueError((saved,cleared,restored,first,replay))
            rows.append(dict(slot=slot,saved=saved,cleared=cleared,restored=restored,first=first,other=other,replay=replay))
    freeze(target,dict(verified=True,rows=rows))


def long_run(rep,tag):
    label = f'long-{rep}-{tag}'
    target = OUT/(label+'.json')
    if target.exists(): return
    rows = []
    with server(label,tag,32768) as url:
        texts = lab.CORPORA[rep:]+lab.CORPORA[:rep]
        generate(url,'Write a short note about memory.',n=8)
        for text in texts:
            file = OUT/(text.stem+'-ids.json')
            if not file.exists():
                raw = text.read_text(encoding='utf8')
                tokens = post(url,'/tokenize',content=raw,add_special=True)['tokens']
                if len(tokens)<N: raise ValueError((text,len(tokens)))
                freeze(file,tokens[:N])
            prompt = read(file)
            result = generate(url,prompt)
            if len(prompt)!=result['tokens'] or len(prompt)!=N: raise ValueError(result)
            rows.append(dict(rep=rep,tag=tag,text=text.stem,checksum=lab.digest(file),**result))
            print(label,text.stem,result['tokens'],round(result['pp'],2),round(result['tg'],2),flush=True)
    freeze(target,rows)


def report():
    table = [r for i in range(3) for tag in NAMES for r in read(OUT/f'long-{i}-{tag}.json')]
    ref = {(r['text'],r['rep']):r for r in table if r['tag']=='f16'}
    if len(ref)!=9 or len(table)!=36: raise ValueError('incomplete')
    summary = []
    for tag in NAMES:
        g = [r for r in table if r['tag']==tag]
        if len({(r['text'],r['rep']) for r in g})!=9 or len({(r['text'],tuple(r['ids'])) for r in g})!=3: raise ValueError(tag)
        for r in g:
            b = ref[r['text'],r['rep']]
            if r['checksum']!=b['checksum'] or r['tokens']!=N: raise ValueError(r)
        for k in ('pp','tg'):
            changes = [100*(r[k]/ref[r['text'],r['rep']][k]-1) for r in g]
            s = dict(tag=tag,metric=k,median=st.median(r[k] for r in g),delta_pct=st.median(changes),wins=sum(x>0 for x in changes))
            summary.append(s)
            print(s)
    lab.write('long.csv',table)
    lab.write('long-summary.csv',summary)


if __name__=='__main__':
    check()
    lab.LAB = OUT
    files = [Path(__file__),lab.ROOT/'moe_preview.py',OUT/'manifest.json',ROOT/'decode1/cases.json',*lab.CORPORA,lab.MODEL]
    hashes = {str(p):lab.digest(p) for p in files}
    if hashes[str(lab.MODEL)]!=read(OUT/'manifest.json')['model_sha256']: raise ValueError(lab.MODEL)
    freeze(OUT/'test-plan.json',hashes)
    for task in sys.argv[1:]:
        if task=='session':
            for tag in PROFILES_OUT: session(tag)
        elif task=='report': report()
        elif task in ('0','1','2'):
            i = int(task)
            for tag in NAMES[i:]+NAMES[:i]: long_run(i,tag)
        else: raise SystemExit(task)
