"""One predeclared fixed-byte V swap. FINCH is diagnostic; HERON is the new comparison."""
from pathlib import Path
import random
import re
import statistics as st
import sys
import moe_metric as metric
import moe_metric_keys as keys
from moe_split import lab, OLD, OUT, freeze, read
from moe_rebalance import V3

RUN=OUT/'swap'
BASE='vem-loose'
ALT='vem-25to8'


def heron():
    for i,t in enumerate(lab.CORPORA):
        nums=random.Random(261220+i).sample(range(10000,100000),11)
        text=t.read_text(encoding='utf8')[56000:60400]
        if len(text)!=4400 or any(str(n) in text for n in nums): raise ValueError(t)
        for depth in (10,50,90):
            for swap in (False,True):
                codes=nums[:10]
                if swap: codes[0], codes[9]=codes[9], codes[0]
                parts=[text[j:j+220] for j in range(0,4400,220)]
                for j,n in enumerate(codes): parts[2*j]+=f'\nArchive {chr(65+j)}: passkey {n}.\n'
                parts.insert(depth//5,f'\nArchive HERON: passkey {nums[10]}.\n')
                prompt=('Find the five-digit passkey of archive HERON in the notes.\n'+'\n'.join(parts)
                        +'\nCopy only the five digits for HERON.\nArchive HERON: passkey')
                yield dict(text=t.stem,key=str(nums[10]),prompt=prompt,swap=swap,depth=depth)


def setup():
    RUN.mkdir(exist_ok=True)
    metric.OUT=lab.LAB=RUN
    lab.check_inputs()
    if read(RUN/'inputs.json')!=read(OLD/'inputs.json'): raise ValueError('build or corpus changed')
    src=OLD/f'{BASE}.json'
    if lab.digest(src)!=read(OLD/'plan.json')[str(src)]: raise ValueError(src)
    cfg=read(src)
    base=freeze(RUN/src.name,cfg)
    review=metric.V4/'selection.json'
    if cfg['layers']['8']['v_type']!='ina' or cfg['layers']['25']['v_type']!='vem': raise ValueError(src)
    cfg['layers']['8'].update(v_type='vem',v_reviewed=True,v_delta_kld=read(review)['deltas']['8'])
    cfg['layers']['25']={'k_groups':cfg['layers']['25']['k_groups'],'v_type':'ina'}
    alt=freeze(RUN/f'{ALT}.json',cfg)
    cases=freeze(RUN/'heron.json',list(heron()))
    files=[Path(__file__),Path(keys.__file__),Path(metric.__file__),RUN/'inputs.json',keys.SERVER,
           lab.BIN/'llama-server-impl.dll', lab.COMMON[0], base,alt,cases,review,OLD/'cases.json',OLD/'quality.csv',
           OLD/'finch/vem-loose.json',OUT/'layers.csv',OUT/'summary.csv']
    freeze(RUN/'plan.json',{str(p):lab.digest(p) for p in files})
    return {BASE:base,ALT:alt}


def check(path,slots):
    marker=f'slots={slots} payload={slots*6048} allocated={slots*6048+7168} encoder=cuda_cd_v2 query_pct=25 gate_pct=0 key_mse_slack_pct=15'
    if not any(line.endswith(marker) for line in path.read_text(encoding='utf8').splitlines()): raise ValueError(path)


def quality(profiles):
    rows=metric.measure('quality',profiles,lab.CORPORA,8,3,V3)
    for r in rows:
        stem=f"{r['text']}-{r['name']}-{r['rep']}"
        check(RUN/f'{stem}.log',512)
        if r['name']==BASE and r!=read(OLD/f'{stem}.json'): raise ValueError(r)
    for name in profiles:
        print(name,{k:st.mean(r[k] for r in rows if r['name']==name) for k in ('ppl','kld','top','bpw')},flush=True)


def retrieval(profiles):
    rows=[]
    for suite,path in [('heron',RUN/'heron.json'),('finch',OLD/'cases.json')]:
        keys.OUT=RUN/suite
        keys.OUT.mkdir(exist_ok=True)
        cases=read(path)
        configs={'f16':'f16','ina':'ina',**profiles} if suite=='heron' else profiles
        lengths=None
        for name,policy in configs.items():
            if suite=='finch' and name==BASE:
                group=read(OLD/f'finch/{name}.json')
            else:
                group=keys.run(name,policy,cases)
                if name in profiles: check(keys.OUT/f'{name}.log',4096)
            sizes=[x['tokens'] for x in group]
            if (lengths and lengths!=sizes) or sizes[::2]!=sizes[1::2]: raise ValueError(name)
            lengths=sizes
            for x,c in zip(group,cases,strict=True):
                if x['key']!=c['key']: raise ValueError(name)
                labels={v:k for k,v in re.findall(r'Archive ([A-J]): passkey (\d{5})\.',c['prompt'])}
                if len(labels)!=10: raise ValueError(name)
                nums=re.findall(r'(?<!\d)\d{5}(?!\d)',x['answer'])
                result='hit' if x['hit'] else labels.get(nums[0],'other') if len(nums)==1 else 'other'
                rows.append(dict(suite=suite,swap=c['swap'],result=result,**x))
            print(suite,name,'hits',sum(x['hit'] for x in group),'by depth',
                  [sum(x['hit'] for x in group if x['depth']==d) for d in (10,50,90)],
                  'A',sum(x['result']=='A' for x in rows if x['suite']==suite and x['name']==name),flush=True)
        def pick(n): return [r for r in rows if r['name']==n and r['suite']==suite]
        print('paired changes',[(i,a['result'],b['result']) for i,(a,b) in enumerate(zip(pick(BASE),pick(ALT))) if a['hit']!=b['hit']])
    lab.write('retrieval.csv',rows)


if __name__=='__main__':
    profiles=setup()
    for step in sys.argv[1:]: {'quality':quality,'keys':retrieval}[step](profiles)
