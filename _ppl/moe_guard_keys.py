"""Paired replay plus fresh cases; do not retune on retrieval outcomes."""
import csv
from pathlib import Path
import random
import re

import moe_guard as guard
import moe_metric_keys as keys
from moe_rebalance import freeze, read


def fresh():
    for index,text in enumerate(guard.lab.CORPORA):
        rng=random.Random(260321+index)
        codes=rng.sample(range(10000,100000),13)
        filler=text.read_text(encoding='utf8')[19000:23400]
        parts=[filler[i:i+220] for i in range(0,len(filler),220)]
        for i in range(10):
            parts[2*i]+=f'\nArchive {chr(65+i)}: passkey {codes[i]}.\n'
        for i,depth in enumerate((10,50,90)):
            key=str(codes[10+i])
            blocks=parts.copy()
            blocks.insert(depth//5,f'\nArchive WREN: passkey {key}.\n')
            prompt=('Find the five-digit passkey of archive WREN in the notes.\n'+'\n'.join(blocks)
                    +'\nCopy only the five digits for WREN.\nArchive WREN: passkey')
            if prompt.count(key)!=1: raise ValueError('ambiguous case')
            yield dict(text=text.stem,depth=depth,key=key,prompt=prompt)


def main():
    policies=guard.chosen(guard.setup())
    out=guard.OUT/'keys'
    out.mkdir(exist_ok=True)
    keys.OUT=out
    old=guard.OLD/'keys'/'cases.json'
    if guard.lab.digest(old)!=read(old.parent/'inputs.json')[str(old)]: raise ValueError(old)
    cases=read(old)+list(fresh())
    freeze(out/'cases.json',cases)
    files=[Path(__file__),Path(keys.__file__),keys.SERVER,guard.lab.BIN/'llama-server-impl.dll',
           guard.OUT/'guard-inputs.json',guard.OUT/'selection.json',out/'cases.json']
    freeze(out/'inputs.json',{str(p):guard.lab.digest(p) for p in files})
    all_rows=[]
    for name in ['f16','ina','vem-q','vem-loose','rat','rat-q','rat-loose']:
        policy='f16' if name=='f16' else policies[name]
        rows=keys.run(name,policy,cases)
        if len(rows)!=len(cases) or (all_rows and [x['tokens'] for x in rows]!=[x['tokens'] for x in all_rows[:len(cases)]]):
            raise ValueError(name)
        if isinstance(policy,Path):
            slack=read(policy)['attention_error'].get('key_mse_slack_pct',-1)
            if not re.search(fr'key_mse_slack_pct={slack}\b',(out/f'{name}.log').read_text(encoding='utf8')):
                raise ValueError(name)
        for i,r in enumerate(rows):
            if r['key']!=cases[i]['key']: raise ValueError(name)
            r['suite']='replay' if i<9 else 'fresh'
        all_rows.extend(rows)
        print(name,'replay/fresh',sum(x['hit'] for x in rows[:9]),sum(x['hit'] for x in rows[9:]),
              [(x['suite'],x['text'],x['depth'],x['answer']) for x in rows if not x['hit']],flush=True)
    with (out/'retrieval.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=all_rows[0]); w.writeheader(); w.writerows(all_rows)
    print('prompt tokens',min(x['tokens'] for x in all_rows),max(x['tokens'] for x in all_rows))


if __name__=='__main__': main()
