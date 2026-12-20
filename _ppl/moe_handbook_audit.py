"""Read-only cross-check of the MiniCPM5 handbook, including paired retrieval records."""
import csv
import math
import re
import statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]/'research/results/moe_gpu'


def rows(path):
    with path.open(encoding='utf8',newline='') as stream:
        return list(csv.DictReader(stream))


def audit_32k():
    # Recompute from public per-run measurements, without access to the private token files.
    samples = {(f'corpus0{i}',str(rep)) for i in (4,5,6) for rep in range(3)}
    tags = ('ori','rat','vem')
    modes = {('f16','0')} | {(t,m) for t in tags for m in ('0','1')}
    data = rows(ROOT/'tail-lut/quality.csv')
    totals = rows(ROOT/'tail-lut/summary.csv')
    assert len(totals)==len(modes) and {(r['tag'],r['gqa']) for r in totals}==modes
    assert len(data)==len(samples)*len(modes)
    scores = {}
    for s in totals:
        mode = s['tag'],s['gqa']
        group = [r for r in data if (r['tag'],r['gqa'])==mode]
        assert {(r['text'],r['rep']) for r in group}==samples
        for r in group:
            key = r['tag'],r['text']
            value = tuple(r[k] for k in ('csv','nll','ppl','kld','top'))
            assert re.fullmatch(r'sha256:[a-f0-9]{64}',r['csv']) and scores.setdefault(key,value)==value
            assert math.isclose(math.exp(float(r['nll'])),float(r['ppl']))
        assert s['repeat_variants']=='0' and s['identical_score_files']==('9' if mode[1]=='1' else '')
        assert math.isclose(math.exp(st.mean(float(r['nll']) for r in group)),float(s['pooled_ppl']))
        for field in ('kld','top'):
            assert math.isclose(st.mean(float(r[field]) for r in group),float(s[field]))
    print('32K: 63 quality records, 27 paired score hashes and pooled results OK')

    def service(folder):
        table = rows(ROOT/folder/'summary.csv')
        index = {(r['tag'],r['text'],r['rep']):r for r in table}
        assert len(index)==len(table) and set(index)=={(t,*p) for t in tags for p in samples}
        return index

    lut,split = service('gqa-lut'),service('gqa-split')
    matched = rows(ROOT/'gqa-lut/matched.csv')
    assert len(matched)==len(tags) and {r['tag'] for r in matched}==set(tags)
    for s in matched:
        keys = [(s['tag'],*p) for p in samples]
        for field in ('pp','tg'):
            assert math.isclose(st.median(float(lut[k][field]) for k in keys),float(s[field]))
        for label,source,field in [('warp4',lut,'old'),('split',split,'tg'),('f16',lut,'f16')]:
            changes = [100*(float(lut[k]['tg'])/float(source[k][field])-1) for k in keys]
            assert math.isclose(st.median(changes),float(s[label+'_pct']),abs_tol=1e-10)
            assert sum(x>0 for x in changes)==int(s[label+'_wins'])
    print('32K: 27 service records, medians and paired wins OK')


def main():
    if not __debug__: raise SystemExit('Run without -O to enable audit assertions')
    path = ROOT.parents[2]/'docs/kv-cache-quantization-rd-handbook.md'
    doc = path.read_text(encoding='utf8')
    body = doc.split('### 12.11 ',1)[1].split('## 13. 附录',1)[0]
    links = re.findall(r'\]\((\.\./[^)]+)\)',body)
    missing = [p for p in links if not (path.parent/p).exists()]
    if missing: raise ValueError(missing)
    print(len(links),'evidence links OK')
    for folder in ['family2','family3','warp-grid','vem-strict']:
        records = rows(ROOT/folder/'paired/timing.csv')
        print(folder,{n:round(st.median(float(r['total_us']) for r in records if r['name']==n)/1000,4) for n in sorted({r['name'] for r in records})})
        for label in ['quality','hold'] if folder!='family2' else ['quality']:
            table = rows(ROOT/folder/(label+'.csv'))
            for s in rows(ROOT/folder/('summary.csv' if folder=='family2' else label+'-summary.csv')):
                g = [r for r in table if r['name']==s['name']]
                assert len(g)==len({(r['text'],r['rep']) for r in g})==9
                for k in ('ppl','kld','top'):
                    assert len({(r['text'],r[k]) for r in g})==3
                    assert abs(st.mean(float(r[k]) for r in g)-float(s[k]))<1e-7
    for file in ['family2/eider','family3/swift','warp-grid/plover','vem-strict/tern','warp-long/retrieval']:
        records = rows(ROOT/(file+'.csv'))
        ref = None
        totals = {}
        for n in dict.fromkeys(r['name'] for r in records):
            group = [r for r in records if r['name']==n]
            sig = [(r['text'],r['depth'],r['key'],r['tokens']) for r in group]
            if ref is None: ref=sig
            assert ref==sig and len(group)==(9 if file.startswith('warp-long') else 18)
            totals[n] = sum(r['hit']=='True' for r in group)
        print(file,totals)
    for r in rows(ROOT/'warp4-check/speed.csv'):
        if r['metric']=='tg_ts':
            assert r['wins']=='9' and f"{float(r['before']):.2f} → {float(r['after']):.2f}" in body
    print('quality, prompts, speed OK')
    audit_32k()


if __name__=='__main__': main()
