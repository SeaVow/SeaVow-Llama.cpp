"""Aggregate GPU-computed squared errors and paired digit attention masses."""
import csv
from math import sqrt
from moe_split import FIELDS, OLD, OUT, lab, read


def load(name):
    with (OUT/name).open(encoding='utf8',newline='') as f: return list(csv.DictReader(f))


def summarize(group):
    def total(k): return sum(r[k] for r in group)
    n=len(group)
    if not n: return {}
    return dict(n=n,ref2=total('ref2'),k2=total('k2'),v2=total('v2'),
                k_rel=sqrt(total('k2')/total('ref2')),v_rel=sqrt(total('v2')/total('ref2')),
                both_rel=sqrt(total('both2')/total('ref2')),fa_rel=sqrt(total('diff2')/total('fa2')),
                target=total('target')/n,a=total('a')/n,qt=total('qt')/n,qa=total('qa')/n,
                lost=sum(r['target']>r['a'] and r['qt']<r['qa'] for r in group),
                gained=sum(r['target']<r['a'] and r['qt']>r['qa'] for r in group))


def main():
    lab.LAB=OUT
    summary,layers,individual=[],[],[]
    for name in ('vem-loose','vem-peak100'):
        rows=load(name+'-heads.csv')
        cases=load(name+'-cases.csv')
        cfg=read(OLD/f'{name}.json')
        if len(rows)!=32256 or any(c['space']!='1' for c in cases): raise ValueError(name)
        for row in rows:
            for key in FIELDS: row[key]=float(row[key])
            row['hit']=cases[int(row['case'])]['hit']=='True'
            row['codec']=cfg['layers'][row['layer']]['v_type']
        for step in ('0','1'):
            group=[r for r in rows if r['step']==step]
            for i in range(28):
                batch=[r for r in group if r['layer']==str(i)]
                layers.append(dict(name=name,step=step,layer=i,codec=batch[0]['codec'],**summarize(batch)))
            for i,c in enumerate(cases):
                batch=[r for r in group if r['case']==str(i)]
                individual.append(dict(name=name,step=step,case=i,hit=c['hit'],answer=c['answer'],**summarize(batch)))
            for threshold in (0.,0.01,0.05):
                active=[r for r in group if r['target']+r['a']>=threshold]
                for part in ('all','hit','miss','vem','ina'):
                    subset=[r for r in active if part=='all' or part==r['codec'] or part==('hit' if r['hit'] else 'miss')]
                    stats=summarize(subset)
                    if not stats: continue
                    summary.append(dict(name=name,step=step,threshold=threshold,part=part,**stats))
                    if step=='1' and (threshold<0.05 or part=='all'):
                        print(name,threshold,part,stats['n'],'K/V/KV/FA %',*[round(100*stats[k],3) for k in ('k_rel','v_rel','both_rel','fa_rel')],
                              'lost/gain',stats['lost'],stats['gained'],'T/A %',*[round(100*stats[k],2) for k in ('target','a','qt','qa')])
        per_layer=[r for r in layers if r['name']==name and r['step']=='1']
        for k in ('k2','v2','k_rel','v_rel','target'):
            print(k, [(r['layer'],round(r[k],5)) for r in sorted(per_layer,key=lambda r:-r[k])[:5]])
        print('V > K by case',sum(r['v2']>r['k2'] for r in individual if r['name']==name and r['step']=='1'))
    lab.write('summary.csv',summary)
    lab.write('layers.csv',layers)
    lab.write('cases.csv',individual)


if __name__=='__main__': main()
