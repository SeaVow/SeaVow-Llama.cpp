"""GPU-only MiniCPM5 scheduler ablation and 28-layer KV profile checks."""
import csv
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

from ap_lab import BIN, GPU_FLAGS, ROOT, digest, save

MODEL = Path(os.environ.get('SEAVOW_MINICPM5', ROOT.parent/'models'/'MiniCPM5-15B-A2.5B-APEX-I-NanoPlus-V2.1.gguf')).resolve()
LAB = ROOT/'moe_gpu'/'v3'
CORPORA = [ROOT/'suite10'/f'corpus{i:02}.txt' for i in (4,5,6)]
BASE = ['-m', MODEL, '-ngl','99','-fa','on']
COMMON = [BIN/'llama-perplexity.exe', *BASE, *GPU_FLAGS, '-c','512','-b','512','-t','16']
CHUNKS=8
REPS=3


def env(mode, trace=False):
    e = dict(os.environ, GGML_CUDA_MOE_SCHEDULE='stock' if mode=='stock' else 'adaptive',
             GGML_CUDA_MOE_TRACE='1' if trace else '0',GGML_CUDA_FA_WHOLE_TILES='1')
    e.pop('GGML_CUDA_MOE_TILE',None)
    e.pop('GGML_CUDA_MOE_TILE_BCAST',None)
    e.pop('GGML_CUDA_MOE_TILE_EXPANDED',None)
    e['GGML_SCHED_DEBUG']='1'
    return e


def launch(args, mode, trace=False):
    p=subprocess.run(args,env=env(mode,trace),capture_output=True,timeout=240)
    s=(p.stdout+p.stderr).decode('utf8','replace')
    if p.returncode or set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'} or 'offloaded 29/29 layers to GPU' not in s or 'CUDA0 KV buffer size' not in s:
        (LAB/'error.log').write_bytes(p.stdout+p.stderr)
        raise RuntimeError(f'CUDA execution not confirmed: {p.returncode} {s[-600:]}')
    return s


def write(name,rows):
    with (LAB/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def trace():
    records=[]
    for b in (128,256,512):
        for mode in ('stock','adaptive'):
            args=[*COMMON,'-f',CORPORA[0],'--chunks','1','-ub',str(b)]
            s=launch(args,mode,True)
            matches=re.findall(r'MOE_ROUTE layer=(-?\d+) tokens=(\d+) topk=(\d+) experts=(\d+) active=(\d+) hot=(-?\d+) peak=(\d+) valid=(\d+) tiles=(\d+)/(\d+) width=(\d+) warps=(\d+) rows=(\d+) inverse=(\d+)',s)
            if not matches: raise RuntimeError('missing device trace')
            down=[]
            for m in matches:
                row=dict(zip('layer tokens topk experts active hot peak valid live tiles width warps rows inverse'.split(),map(int,m)))
                if row['valid']!=row['tokens']*16 or row['active']>160 or not 0<=row['hot']<160 or row['peak']>row['tokens']:
                    raise ValueError(row)
                records.append(dict(ubatch=b,mode=mode,**row))
                if row['rows']==2048 and row['tokens']==b: down.append(row)
            if not down: raise RuntimeError('missing down projection')
            print(b,mode,len(down),'width/warps',set((x['width'],x['warps']) for x in down),
                  'active/peak/live',*[round(st.mean(x[key] for x in down),1) for key in ['active','peak','live']],flush=True)
    for b in (128,256,512):
        def signatures(mode):
            return sorted(tuple(row[k] for k in ('layer','tokens','rows','active','hot','peak','valid','inverse'))
                          for row in records if row['ubatch']==b and row['mode']==mode)
        if signatures('stock')!=signatures('adaptive'): raise ValueError(f'routing statistics changed at ubatch {b}')
    write('route-final.csv',records)


def bench():
    rows=[]
    configs=('stock','adaptive')
    for rnd in range(3):
        order=configs[rnd:]+configs[:rnd]
        for name in order:
            args=[BIN/'llama-bench.exe',*BASE,'-dev','CUDA0','-ot','token_embd.weight=CUDA0',
                  '-p','128,256,512','-n','32','-r','3','-o','jsonl','-v']
            s=launch(args,name)
            if 'MOE_ROUTE ' in s: raise RuntimeError('trace must be off for timing')
            items=[json.loads(line) for line in s.splitlines() if line.startswith('{')]
            if len(items)!=4: raise ValueError('incomplete bench')
            for item in items:
                case='pp'+str(item['n_prompt']) if item['n_prompt'] else 'tg32'
                rows.append(dict(mode=name,round=rnd,case=case,schedule=env(name)['GGML_CUDA_MOE_SCHEDULE'],
                                 tile=env(name).get('GGML_CUDA_MOE_TILE','auto'),samples=item['samples_ts']))
            save(LAB/'bench-paired.json',rows)
    for case in ('pp128','pp256','pp512','tg32'):
        medians={name:st.median(v for r in rows if r['mode']==name and r['case']==case for v in r['samples']) for name in configs}
        print(case,medians,{k:round(100*(v/medians['stock']-1),2) for k,v in medians.items() if k!='stock'})


def profile(tag,model_hash,review=None):
    # One V reduction saves 2*128/8=32 bytes/slot. Leave room for CUDA padding.
    cap={'ori':6.5,'rat':4.5,'vem':61/18}[tag]
    limit=math.floor(cap*1792)
    k='ina' if tag=='vem' else tag
    layers={}
    bpw={'ori':6.5,'kia':7.5,'ver':5.5,'rat':4.5,'ina':3.5,'vem':2.5}
    total=0
    for il in range(28):
        v=k
        if tag=='vem' and review and il in review: v='vem'
        elif il==19 and tag!='vem': v={'ori':'ver','rat':'ina'}[tag]
        layers[str(il)]={'k_groups':[{'heads':[0,1],'type':k}], 'v_type':v}
        if v=='vem': layers[str(il)].update(v_reviewed=True,v_delta_kld=review[il])
        total+=int(32*(bpw[k]+bpw[v]))
    return dict(schema='hrs_profile_v2',architecture='minicpm5_moe',model_hash=model_hash,
                preset=f'ap_{tag}_pro',encoder='cuda_cd_v2' if tag=='vem' else 'cuda_ls_v1',layers=layers,
                budget=dict(b_eff_max=cap,b_per_token_max=limit),
                audit=dict(b_per_token_predicted=total,b_eff_predicted=total/1792))


def parse_score(s,policy,log,chunks):
    log.write_text('\n'.join(x[:250] for x in s.splitlines() if re.search('AP_AUDIT|offloaded |## SPLIT|KV buffer size|over .* chunks|Mean PPL|Mean +KLD|Same top p|converting K|Final estimate',x)),encoding='utf8')
    if (f'over {chunks} chunks, n_ctx=512, batch_size=512, n_seq=1' not in s or
            'CUDA0 KV buffer size' not in s or set(re.findall(r'## SPLIT #\d+: (\S+)',s))!={'CUDA0'}):
        raise ValueError(log)
    if policy is None:
        if 'Final estimate' not in s: raise ValueError(log)
        return {}
    row={}
    for name,pat in [('ppl',r'Mean PPL\(Q\)\s*:'),('kld',r'Mean\s+KLD:'),('top',r'Same top p:')]:
        row[name]=float(re.search(pat+r'\s*([0-9.eE+-]+)',s)[1])
        if not math.isfinite(row[name]): raise ValueError(log)
    if isinstance(policy,Path):
        m=re.search(r'AP_AUDIT cache=full layers=28 groups=28 slots=(\d+) payload=(\d+) allocated=(\d+) encoder=(\w+)',s)
        if not m: raise ValueError(log)
        cfg=json.loads(policy.read_text())
        if (m[4]!=cfg['encoder'] or int(m[1])!=512 or int(m[2])!=512*cfg['audit']['b_per_token_predicted'] or
                (not cfg.get('calibration') and int(m[3])>512*cfg['budget']['b_per_token_max'])):
            raise ValueError(f'profile mismatch: {m[0]}')
        row['bpw']=int(m[3])/int(m[1])/1792
    return row


def batch(label,mode,jobs,chunks):
    # Stream the merged log and checkpoint only complete jobs, even if the next one fails.
    pending=[]
    lines=[]
    for text,name,rep,policy in jobs:
        path=LAB/f'{text.stem}-{name}-{rep}.json'
        base=LAB/f'{text.stem}.kld'
        if path.exists() and (policy is not None or (base.exists() and base.stat().st_size==json.loads(path.read_text())['size'])):
            continue
        value=os.path.relpath(text,LAB) if policy is None else '@'+policy.name if isinstance(policy,Path) else policy
        lines.append('\t'.join(['base' if policy is None else 'kl',base.name,value]))
        pending.append((text,name,rep,policy,path,base))
    if not pending: return
    plan=LAB/f'{label}.tsv'
    plan.write_text('\n'.join(lines)+'\n',encoding='utf8')
    args=[*COMMON,'--chunks',str(chunks),'--kl-batch',plan.name]
    print(label,len(lines),'jobs',flush=True)
    with subprocess.Popen(args,cwd=LAB,env=env(mode),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding='utf8',errors='replace') as p:
        buf=[]
        done=0
        try:
            for line in p.stdout:
                match=re.fullmatch(r'KL_JOB (\d+) (begin|done)',line.strip())
                if not match:
                    buf.append(line)
                    continue
                if int(match[1])!=done: raise ValueError(line)
                if match[2]=='begin':
                    if done==0:
                        header=''.join(buf)
                        if 'offloaded 29/29 layers to GPU' not in header: raise ValueError('not fully offloaded')
                        (LAB/f'{label}-load.log').write_text(header,encoding='utf8')
                    buf=[]
                    continue
                text,name,rep,policy,path,base=pending[done]
                result=parse_score(''.join(buf),policy,path.with_suffix('.log'),chunks)
                if policy is None:
                    result['size']=base.stat().st_size
                elif name in ('stock','adaptive') and (abs(result['kld'])>1e-5 or result['top']<99.9):
                    raise ValueError(f'scheduler mismatch: {result}')
                save(path,dict(text=text.stem,rep=rep,name=name,bpw=None) | result)
                done+=1
                buf=[]
                if rep==0 or done%7==0: print(done,path.stem,result,flush=True)
            if p.wait() or done!=len(pending): raise RuntimeError(''.join(buf)[-1500:])
        except BaseException:
            if p.poll() is None: p.kill()
            (LAB/'error.log').write_text(''.join(buf),encoding='utf8')
            raise


def screen_v(tag_hash):
    # Calibration is separate from the three evaluation files, but may share source material.
    path=LAB/'v-review.json'
    if path.exists():
        record=json.loads(path.read_text())
        if record['model']!=tag_hash: raise ValueError('V review belongs to another model')
        return {int(k):v for k,v in record['selected'].items()}
    text=ROOT/'corpus.txt'
    candidates=(4,6,8,10,11,18,19,21,23)
    jobs=[(text,'ref',0,None)]
    for il in (None,*candidates):
        cfg=profile('vem',tag_hash)
        cfg['calibration']=True
        if il is not None:
            cfg['layers'][str(il)]['v_type']='vem'
            cfg['audit']['b_per_token_predicted']-=32
            cfg['audit']['b_eff_predicted']=cfg['audit']['b_per_token_predicted']/1792
        probe=LAB/f'probe-{il}.json'
        save(probe,cfg)
        jobs.append((text,probe.stem,0,probe))
    batch('probe','stock',jobs,2)
    def kld(il): return json.loads((LAB/f'corpus-probe-{il}-0.json').read_text())['kld']
    ref=kld(None)
    deltas={il:kld(il)-ref for il in candidates}
    selected=dict(sorted(deltas.items(),key=lambda p:p[1])[:7])
    save(path,dict(model=tag_hash,baseline=ref,deltas=deltas,selected=selected))
    return selected


def check_inputs():
    files=[MODEL,ROOT/'corpus.txt',*CORPORA,BIN/'ggml-cuda.dll',BIN/'llama.dll',BIN/'llama-common.dll',BIN/'llama-perplexity-impl.dll',Path(__file__)]
    hashes={str(p):digest(p) for p in files}
    manifest=LAB/'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text())!=hashes: raise ValueError('changed inputs: use a new LAB')
    save(manifest,hashes)
    return hashes[str(MODEL)]


def quality():
    model_hash=check_inputs()
    jobs={'stock':'f16','adaptive':'f16','ori':'ori','rat':'rat','ina':'ina'}
    for tag in ['ori','rat','vem']:
        cfg=profile(tag,model_hash,screen_v(model_hash) if tag=='vem' else None)
        path=LAB/f'ap_{tag}_pro.json'
        if path.exists() and json.loads(path.read_text())!=cfg: raise ValueError('profile changed')
        save(path,cfg)
        jobs[path.stem]=path
    profiles={str(p):digest(p) for p in jobs.values() if isinstance(p,Path)}
    manifest=LAB/'profiles.json'
    if manifest.exists() and json.loads(manifest.read_text())!=profiles: raise ValueError('profiles changed')
    save(manifest,profiles)
    runs=[(t,n,r,p) for r in range(REPS) for t in CORPORA for n,p in jobs.items()]
    batch('stock','stock',[(t,'ref',0,None) for t in CORPORA]+[j for j in runs if j[1]=='stock'],CHUNKS)
    batch('adaptive','adaptive',[j for j in runs if j[1]!='stock'],CHUNKS)
    rows=[json.loads((LAB/f'{t.stem}-{n}-{r}.json').read_text()) for t,n,r,p in runs]
    write('quality.csv',rows)
    for name in jobs:
        print(name,*(f'{k}={st.mean(r[k] for r in rows if r["name"]==name):.6f}' for k in ['ppl','kld','top']))


if __name__=='__main__':
    LAB.mkdir(parents=True,exist_ok=True)
    {'trace':trace,'bench':bench,'quality':quality,'probe':lambda: print(screen_v(check_inputs()))}[sys.argv[1]]()
