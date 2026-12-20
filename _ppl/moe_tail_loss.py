"""Attribute first-pass 32K suffix losses without counting repeated samples as new tokens."""
from collections import defaultdict
from math import exp, fsum
from statistics import mean

from moe_tail import BASE, ROOT, START, TOTAL, TEXTS, PROFILES_OUT, lab, observe, parse, read

OUT = ROOT/'tail-lut'


def first_pass(text, tag, ids):
    mode = int(tag != 'f16')
    obs = observe(OUT, ids, 0, text, tag, mode, False)
    if mode and obs['csv'] != observe(OUT, ids, 0, text, tag, 0, False)['csv']:
        raise ValueError(f'{text} {tag}: unequal on/off scores')
    path = OUT/f'{text}-0-{tag}-{mode}.csv'
    return parse(path, ids, read(path.with_suffix('.json'))['vocab'])


def positions(text):
    ids = read(BASE/f'{text}-ids.json')
    ref = first_pass(text, 'f16', ids)
    candidates = {tag:first_pass(text, tag, ids) for tag in PROFILES_OUT}
    # Match only the preceding eight tokens. The token being scored is never in the key.
    last = {}
    for i in range(8, TOTAL):
        key = tuple(ids[i-8:i])
        prev = last.get(key)
        last[key] = i
        if i < START: continue
        a = ref[i-START]
        hit = a['ref_top'] == a['truth']
        for tag,rows in candidates.items():
            b = rows[i-START]
            same = a['ref_top'] == b['pred_top']
            pred_hit = b['pred_top'] == b['truth']
            yield dict(text=text, tag=tag, index=i, truth=ids[i], gap=i-prev if prev else None,
                       hit=hit, same=same, lost=hit and not pred_hit, gained=pred_hit and not hit,
                       base=float(a['nll']), nll=float(b['nll']), kl=float(b['kl']))


def summarize(tag, axis, group, rows):
    delta = fsum(r['nll']-r['base'] for r in rows)
    return dict(tag=tag, axis=axis, group=group, n=len(rows),
                ref_ppl=exp(mean(r['base'] for r in rows)), ppl=exp(mean(r['nll'] for r in rows)),
                ppl_pct=100*(exp(delta/len(rows))-1), delta_nll_sum=delta,
                kld=mean(r['kl'] for r in rows), same_top=100*mean(r['same'] for r in rows),
                lost=sum(r['lost'] for r in rows), gained=sum(r['gained'] for r in rows))


def main():
    rows = [r for text in TEXTS for r in positions(text)]
    table = []
    for tag in PROFILES_OUT:
        selected = [r for r in rows if r['tag']==tag]
        all_rows = summarize(tag,'all','all',selected)
        table.append(all_rows)
        for axis,key in [('text',lambda r:r['text']), ('argmax',lambda r:'same' if r['same'] else 'different'),
                         ('ref_top',lambda r:'correct' if r['hit'] else 'wrong'),
                         ('prefix8',lambda r:'new' if r['gap'] is None else 'seen')]:
            buckets = defaultdict(list)
            for r in selected: buckets[key(r)].append(r)
            parts = [summarize(tag,axis,k,v) for k,v in buckets.items()]
            if (sum(p['n'] for p in parts)!=len(TEXTS)*(TOTAL-START) or
                    abs(fsum(p['delta_nll_sum'] for p in parts)-all_rows['delta_nll_sum'])>1e-9):
                raise ValueError((tag,axis))
            table.extend(parts)
    lab.LAB = OUT
    lab.write('first-pass-loss.csv',table)
    for row in table:
        print(*(round(x,6) if isinstance(x,float) else x for x in row.values()))


if __name__=='__main__': main()
