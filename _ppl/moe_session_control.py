"""Separate disk state equivalence from cold prefill vs one-token cache reuse."""
import os
from pathlib import Path
import tempfile
from moe_preview_check import server, post, generate, TEMP, ROOT, OUT, check, read, freeze, lab, PROFILES_OUT, audit


def compare(tag):
    label = 'roundtrip-'+tag
    target = OUT/(label+'.json')
    if target.exists(): return read(target)
    prompts = [c['prompt'] for c in read(ROOT/'decode1/cases.json') if c['depth']==50]
    results = []
    with tempfile.TemporaryDirectory(dir=TEMP) as tmp, server(label,tag,8192,2,['--no-kv-unified','--slot-save-path',tmp+os.sep]) as url:
        for i,prompt in enumerate(prompts):
            slot = i%2
            path = f'/slots/{slot}?action='
            cold = generate(url,prompt,slot)
            memory = generate(url,prompt,slot,True)
            new_cold = generate(url,prompt,slot)
            if cold['ids']!=new_cold['ids']: raise ValueError('cold repeats disagree')
            saved = post(url,path+'save',filename='before.bin')
            erased = post(url,path+'erase')
            other = generate(url,prompts[(i+1)%3],1-slot,n=8)
            restored = post(url,path+'restore',filename='before.bin')
            second = post(url,path+'save',filename='after.bin')
            a,b = Path(tmp)/'before.bin',Path(tmp)/'after.bin'
            disk = generate(url,prompt,slot,True)
            same = a.read_bytes()==b.read_bytes()
            diff = next((j+1 for j,(x,y) in enumerate(zip(cold['ids'],memory['ids'],strict=True)) if x!=y),None)
            print(tag,i,'bytes',a.stat().st_size,same,'memory==disk',memory['ids']==disk['ids'],'cold divergence',diff,flush=True)
            if not (same and saved['n_saved']==erased['n_erased']==restored['n_restored']==second['n_saved'] and
                    saved['n_written']==restored['n_read']==second['n_written']==a.stat().st_size and
                    memory['cached']==disk['cached']==cold['tokens']-1 and memory['tokens']==disk['tokens']==1 and
                    memory['ids']==disk['ids']): raise ValueError((saved,erased,restored,second,memory,disk))
            results.append(dict(slot=slot,bytes=a.stat().st_size,sha_before=lab.digest(a),sha_after=lab.digest(b),
                                cold=cold,memory=memory,disk=disk,other=other,first_difference=diff))
    freeze(target,dict(verified=True,rows=results))
    return read(target)


if __name__=='__main__':
    check()
    files = [Path(__file__),OUT/'test-plan.json',lab.ROOT/'moe_preview_check.py',OUT/'manifest.json']
    freeze(OUT/'roundtrip-plan.json',{str(p):lab.digest(p) for p in files})
    audit((OUT/'session-vem.log').read_text(encoding='utf8',errors='replace'),'vem',8192)
    for name in ('vem','ori','rat'): compare(name)
