"""Read only validated, finished observations while a long GPU run is in progress."""
from moe_tail import ROOT, TEXTS, CASES, observe, read, BASE
import statistics as st
import math


def main():
    out = ROOT/'tail-lut'
    if (out/'queue.json').exists(): print(read(out/'queue.json'))
    rows = []
    invalid = []
    for text in TEXTS:
        ids = read(BASE/f'{text}-ids.json')
        for rep in range(3):
            for tag,mode in CASES:
                if (out/f'{text}-{rep}-{tag}-{mode}.json').exists():
                    try:
                        rows.append(observe(out,ids,rep,text,tag,mode,False))
                    except (ValueError, OSError) as exc:
                        invalid.append((text,rep,tag,mode,str(exc)))
    if invalid: print('Excluded: invalid evidence',invalid)
    print('Completed:',len(rows),'of',len(CASES)*len(TEXTS)*3)
    print('text,tag,reps,pooled_ppl,kld,same_top,paired_scores_equal')
    for text in [*TEXTS,'ALL']:
        for tag,mode in CASES:
            if not mode and tag!='f16': continue
            group = [r for r in rows if (text=='ALL' or r['text']==text) and (r['tag'],r['gqa'])==(tag,mode)]
            if not group or (text=='ALL' and len(group)!=9): continue
            off = {(r['text'],r['rep']):r['csv'] for r in rows if r['tag']==tag and not r['gqa']}
            matches = sum(off.get((r['text'],r['rep']))==r['csv'] for r in group)
            print(text,tag,len(group),round(math.exp(st.mean(r['nll'] for r in group)),6),
                  round(st.mean(r['kld'] for r in group),6),round(st.mean(r['top'] for r in group),3),
                  f'{matches}/{len(group)}' if mode else '-',sep=',')
    if invalid: raise SystemExit(1)


if __name__=='__main__': main()
