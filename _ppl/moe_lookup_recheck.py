"""Check whether the RAT prefill outlier repeats; retain per-launch maxima."""
from pathlib import Path
import statistics as st

import moe_lookup_timing as timing
from moe_rebalance import freeze, read


def main():
    out, profiles = timing.setup('after')
    lab = timing.LAB
    lab.LAB = out/'recheck'
    lab.LAB.mkdir(exist_ok=True)
    files = [Path(__file__), Path(timing.__file__), out/'build.json', out/'timing.json']
    freeze(lab.LAB/'inputs.json', {str(p):lab.digest(p) for p in files})
    name = 'rat-q'
    order = [name, name]
    kernels = timing.collect({name: profiles[name]}, order, 3)
    if len(kernels) != 6*56: raise ValueError(len(kernels))
    rows = []
    for i in range(6):
        batch = kernels[i*56:(i+1)*56]
        for j, (_,kernel) in enumerate(batch):
            expected = 'hrs_ina' if j==2*12+1 else 'hrs_rat'
            if expected not in kernel.lower(): raise ValueError(kernel)
        rows.append(dict(job=i//3, chunk=i%3, k_us=sum(t for t,_ in batch[::2])/1000,
                         v_us=sum(t for t,_ in batch[1::2])/1000, max_us=max(t for t,_ in batch)/1000))
    freeze(lab.LAB/'timing.json', rows)
    lab.write('timing.csv',rows)
    for label, group in [('before',read(out.parent/'before/timing.json')), ('after',read(out/'timing.json')), ('recheck',rows)]:
        totals = [r['k_us']+r['v_us'] for r in group if r.get('name',name)==name]
        print(label,'RAT us min/median/max/mean',min(totals),st.median(totals),max(totals),st.mean(totals))


if __name__ == '__main__': main()
