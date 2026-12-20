"""MiniCPM5 diagnostic controls; reuse the frozen v3 inputs and reference logits."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

import moe_lab as lab

OUT = lab.LAB


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def controls():
    lab.check_inputs()
    for path, expected in load(OUT/'profiles.json').items():
        if lab.digest(Path(path)) != expected:
            raise ValueError(path)
    jobs = []
    text = lab.ROOT/'corpus.txt'
    for tag, ref in [('rat','rat'), ('vem','ina')]:
        jobs.append((text,ref,0,ref))
        for variant in ('current','default','alternate','v128',*(['layer6'] if tag=='rat' else [])):
            cfg = load(OUT/f'ap_{tag}_pro.json')
            if variant == 'default':
                cfg['encoder'] = 'default'
            elif variant == 'alternate':
                cfg['encoder'] = 'cuda_cd_v2' if tag=='rat' else 'cuda_ls_v1'
            elif variant == 'v128':
                cfg['v_rotation'] = 128
            elif variant == 'layer6':
                layers = cfg['layers']
                layers['6'], layers['19'] = layers['19'], layers['6']
            path = OUT/f'control-{tag}-{variant}.json'
            if path.exists() and load(path)!=cfg: raise ValueError(path)
            lab.save(path,cfg)
            jobs.append((text,path.stem,0,path))
    lab.batch('controls','stock',jobs,2)
    lab.write('controls.csv',[load(OUT/f'corpus-{n}-0.json') for _,n,_,_ in jobs])


def summary():
    with (OUT/'quality.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    names = ['stock','adaptive','ori','rat','ina','ap_ori_pro','ap_rat_pro','ap_vem_pro']
    groups = {(t.stem,n):[] for t in lab.CORPORA for n in names}
    for r in rows:
        groups[r['text'],r['name']].append(r)
    for group in groups.values():
        if sorted(int(x['rep']) for x in group)!=list(range(lab.REPS)): raise ValueError(group)
    print(len(rows),'rows, max within-text SD:',{k:max(st.pstdev(float(x[k]) for x in g) for g in groups.values()) for k in ('ppl','kld','top')})
    pairs=[]
    for n,ref in zip(names[5:],names[2:5]):
        def means(name,k):
            return [st.mean(float(x[k]) for x in groups[t.stem,name]) for t in lab.CORPORA]
        p=dict(name=n,reference=ref,bpw=st.mean(means(n,'bpw')))
        for k in ('ppl','kld','top'):
            a,b=means(n,k),means(ref,k)
            p[k]=st.mean(a)
            p[k+'_delta']=st.mean(a)-st.mean(b) if k=='top' else 100*(st.mean(a)/st.mean(b)-1)
            p[k+'_wins']=sum(x>y if k=='top' else x<y for x,y in zip(a,b))
        pairs.append(p)
        print(p)
    lab.write('pairs.csv',pairs)
    samples=load(OUT/'bench-paired.json')
    for case in ['pp128','pp256','pp512','tg32']:
        times={(x['round'],x['mode']):st.median(x['samples']) for x in samples if x['case']==case}
        print(case,'round deltas %',[round(100*(times[r,'adaptive']/times[r,'stock']-1),2) for r in range(3)])


def spark():
    from ap_lab import invoke
    base = OUT/'spark.kld'
    text = lab.ROOT/'suite10'/'corpus01.txt'
    with (lab.ROOT/'compare5_cuda'/'batches.csv').open(newline='',encoding='utf-8-sig') as f:
        expected={r['config']:r for r in csv.DictReader(f) if r['corpus']=='1'}
    invoke('f16',8,'base',text=text,base=base,strict=True,log=OUT/'spark-base.log')
    rows=[]
    for name in ['ap_ori_pro','ap_vem_pro']:
        cfg=lab.ROOT/'ap_frontier'/f'{name}.json'
        row=invoke(cfg,8,'kl',text=text,base=base,strict=True,paired=True,log=OUT/f'spark-{name}.log')
        print(name,row)
        rows.append(dict(name=name,**row))
        if any(abs(row[k]-float(expected[name][k]))>1e-6 for k in ('ppl','kld','top')):
            raise ValueError(f'{name} differs from historical 5x5 corpus01')
    lab.save(OUT/'spark-regression.json',rows)


def tile128():
    # Only this ubatch triggers the automatic J=32 override. Pair against stock at the same ubatch.
    lab.check_inputs()
    text=lab.CORPORA[0]
    args=[*lab.COMMON,'-ub','128','-f',text,'--chunks','2','--kl-divergence-base',OUT/'tile128.kld']
    lab.parse_score(lab.launch(args,'stock'),None,OUT/'tile128-ref.log',2)
    result={}
    for mode in ['stock','adaptive']:
        row=lab.parse_score(lab.launch([*args,'--kl-divergence'],mode),'f16',OUT/f'tile128-{mode}.log',2)
        result[mode]=row
        print(mode,row)
    lab.save(OUT/'tile128.json',result)
    if any(abs(x['kld'])>1e-5 or x['top']<99.9 for x in result.values()):
        raise ValueError('J=32 changes output beyond tolerance')


if __name__=='__main__':
    {'controls':controls,'summary':summary,'spark':spark,'tile128':tile128}[sys.argv[1]]()
