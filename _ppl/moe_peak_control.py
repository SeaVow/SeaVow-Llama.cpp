"""Post-selection diagnostic: replay frozen FINCH with the original VEM Q25."""
from pathlib import Path
import re

from moe_peak import OLD, OUT, freeze, keys, lab, read, setup


def main():
    setup()
    profile = OLD/'vem-q.json'
    if lab.digest(profile)!=read(OLD/'guard-inputs.json')[str(profile)]: raise ValueError(profile)
    cfg = read(OUT/'vem-loose.json')
    del cfg['attention_error']['key_mse_slack_pct']
    if cfg!=read(profile): raise ValueError('control differs beyond guard')
    files = [Path(__file__),profile,OUT/'plan.json',OUT/'selection.json',OUT/'retrieval.csv',OUT/'finch/vem-loose.json']
    freeze(OUT/'control-inputs.json',{str(p):lab.digest(p) for p in files})
    keys.OUT = OUT/'finch'
    cases = read(OUT/'cases.json')
    rows = keys.run('vem-q',profile,cases)
    audit = (keys.OUT/'vem-q.log').read_text(encoding='utf8')
    if 'slots=4096 payload=24772608 allocated=24779776 encoder=cuda_cd_v2 query_pct=25 gate_pct=0 key_mse_slack_pct=-1\n' not in audit:
        raise ValueError('audit mismatch')
    for row, case, prev in zip(rows,cases,read(keys.OUT/'vem-loose.json'),strict=True):
        if any(row[k]!=prev[k] for k in ('tokens','depth','text','key')): raise ValueError(row)
        labels = {v:k for k,v in re.findall(r'Archive ([A-J]): passkey (\d{5})\.',case['prompt'])}
        digits = re.findall(r'(?<!\d)\d{5}(?!\d)',row['answer'])
        row['swap'] = case['swap']
        row['result'] = 'hit' if row['hit'] else labels.get(digits[0],'other') if len(digits)==1 else 'other'
    lab.write('control.csv',rows)
    print('Q25',sum(r['hit'] for r in rows),'depth', [sum(r['hit'] for r in rows if r['depth']==d) for d in (10,50,90)],
          'copied A',sum(r['result']=='A' for r in rows))


if __name__=='__main__': main()
