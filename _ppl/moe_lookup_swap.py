"""Diagnostic only: swap the first/last distractor values in every 10% case."""
from pathlib import Path
import re

import moe_lookup_timing as timing
import moe_metric_keys as keys
from moe_rebalance import freeze, read


def main():
    root, profiles = timing.setup('after')
    lab, old = timing.LAB, timing.OLD/'keys'
    lab.LAB = keys.OUT = root/'swap'
    keys.OUT.mkdir(exist_ok=True)
    names = {'f16':'f16', 'ina':'ina', 'vem-loose':profiles['vem-loose']}
    files = [Path(__file__), Path(keys.__file__), root/'build.json', keys.SERVER,lab.BIN/'llama-server-impl.dll',
             old/'cases.json', *(old/f'{n}.json' for n in names)]
    freeze(keys.OUT/'inputs.json', {str(p):lab.digest(p) for p in files})
    cases, swaps = [], []
    for i, case in enumerate(read(old/'cases.json')):
        if case['depth'] != 10: continue
        pattern = r'(Archive ([AJ]): passkey )(\d{5})\.'
        found = re.findall(pattern,case['prompt'])
        if [m[1] for m in found] != ['A','J']: raise ValueError(i)
        a, j = [m[2] for m in found]
        prompt = re.sub(pattern, lambda m:m[1]+(j if m[2]=='A' else a)+'.',case['prompt'])
        if prompt.count(case['key']) != 1 or len(prompt)!=len(case['prompt']): raise ValueError(i)
        swaps.append((i,a,j))
        cases.append(dict(case,prompt=prompt))
    if len(cases)!=6: raise ValueError('unexpected suite')
    freeze(keys.OUT/'cases.json', cases)
    rows = []
    for name, profile in names.items():
        ref = read(old/f'{name}.json')
        group = keys.run(name,profile,cases)
        for (i,a,j), r in zip(swaps, group, strict=True):
            if r['key']!=ref[i]['key'] or r['tokens']!=ref[i]['tokens']: raise ValueError(r)
            rows.append(dict(r,suite='replay' if i<9 else 'fresh',old_a=a,new_a=j,old_answer=ref[i]['answer'],
                             old_hit=ref[i]['hit'],copied_new_a=re.findall(r'\b\d{5}\b',r['answer'])==[j]))
        print(name,sum(r['hit'] for r in group),'/6',[(r['old_answer'],r['answer'],r['new_a'])
              for r in rows if r['name']==name and not (r['old_hit'] and r['hit'])],flush=True)
    lab.write('swap.csv',rows)


if __name__=='__main__': main()
