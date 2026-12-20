"""Check both frozen AP configurations after the small-codebook CUDA change."""
import csv
from pathlib import Path
import statistics as st

import moe_lookup_timing as timing
import moe_metric as metric
import moe_metric_keys as keys
from moe_rebalance import V3, freeze, read

lab, old = timing.LAB, timing.OLD


def verify_quality(out, profiles):
    metric.OUT = out
    rows = metric.measure('quality', profiles, lab.CORPORA, lab.CHUNKS, lab.REPS, V3)
    with (old/'quality.csv').open(encoding='utf8', newline='') as f:
        previous = {(x['name'], x['text'], int(x['rep'])):x for x in csv.DictReader(f) if x['name'] in profiles}
    for row in rows:
        name, text, rep = row['name'], row['text'], row['rep']
        prev = previous.pop((name,text,rep))
        slack = read(profiles[name])['attention_error'].get('key_mse_slack_pct', -1)
        audit = (out/f'{text}-{name}-{rep}.log').read_text(encoding='utf8')
        if (f'key_mse_slack_pct={slack}\n' not in audit or
                any(row[k] != float(prev[k]) for k in ('bpw','ppl','kld','top'))):
            raise ValueError((row,prev))
    if previous: raise ValueError(previous)
    for name in profiles:
        print(name, 'matched', sum(x['name']==name for x in rows),
              {k:st.mean(r[k] for r in rows if r['name']==name) for k in ('ppl','kld','top','bpw')},flush=True)


def verify_keys(out, profiles):
    keys.OUT = out/'keys'
    keys.OUT.mkdir(exist_ok=True)
    cases = read(old/'keys/cases.json')
    rows = []
    for name, profile in profiles.items():
        group = keys.run(name, profile, cases)
        if group != read(old/f'keys/{name}.json') or len(group)!=len(cases): raise ValueError(name)
        def audit(root):
            log = (root/f'keys/{name}.log').read_text(encoding='utf8')
            return next(line.split('AP_AUDIT ')[1] for line in log.splitlines() if 'AP_AUDIT ' in line)
        if audit(out) != audit(old): raise ValueError('cache mismatch')
        print(name, 'unchanged answers',len(group),'correct',sum(r['hit'] for r in group),flush=True)
        rows.extend(dict(r,suite='replay' if i<9 else 'fresh') for i,r in enumerate(group))
    lab.write('keys/retrieval.csv', rows)


def main():
    out, profiles = timing.setup('after')
    sources = [Path(__file__), Path(timing.__file__), Path(metric.__file__), Path(keys.__file__),
               out/'build.json', old/'quality.csv', old/'keys/cases.json', keys.SERVER,
               lab.BIN/'llama-server-impl.dll', *(old/f'keys/{n}.json' for n in profiles)]
    manifest = {str(p):lab.digest(p) for p in sources}
    for path, sha in read(old/'keys/inputs.json').items():
        if path in manifest and manifest[path] != sha: raise ValueError(path)
    freeze(out/'verification.json',manifest)
    verify_quality(out, profiles)
    verify_keys(out, profiles)


if __name__ == '__main__': main()
