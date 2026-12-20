# -*- coding: utf-8 -*-
"""Sweep driver: runs llama-perplexity over 10 corpora x N repeats with resume."""
import argparse, csv, io, os, re, subprocess, sys, time

from ap_lab import ROOT, BIN, MODEL
EXE = BIN/'llama-perplexity.exe'
SUITE = ROOT/'suite10'
CSV = os.path.join(SUITE, 'results.csv')

CONFIGS = {
    'f16':        dict(kind='ct', tk='f16',    tv='f16',    dev='gpu'),
    'q8_0':       dict(kind='ct', tk='q8_0',   tv='q8_0',   dev='gpu'),
    'q5_1':       dict(kind='ct', tk='q5_1',   tv='q5_1',   dev='gpu'),
    'q5_0':       dict(kind='ct', tk='q5_0',   tv='q5_0',   dev='gpu'),
    'q4_1':       dict(kind='ct', tk='q4_1',   tv='q4_1',   dev='gpu'),
    'q4_0':       dict(kind='ct', tk='q4_0',   tv='q4_0',   dev='gpu'),
    'iq4_nl':     dict(kind='ct', tk='iq4_nl', tv='iq4_nl', dev='cpu'),
    'bll':        dict(kind='ct', tk='hrs_bll', tv='hrs_bll', dev='gpu'),
    'kia':        dict(kind='ct', tk='hrs_kia', tv='hrs_kia', dev='gpu'),
    'ori':        dict(kind='ct', tk='hrs_ori', tv='hrs_ori', dev='gpu'),
    'ver':        dict(kind='ct', tk='hrs_ver', tv='hrs_ver', dev='gpu'),
    'rat':        dict(kind='ct', tk='hrs_rat', tv='hrs_rat', dev='gpu'),
    'ina':        dict(kind='ct', tk='hrs_ina', tv='hrs_ina', dev='gpu'),
    'vem':        dict(kind='ct', tk='hrs_vem', tv='hrs_vem', dev='gpu'),
    'fin':        dict(kind='ct', tk='hrs_fin', tv='hrs_fin', dev='gpu'),
    'ap_ori_pro': dict(kind='ap', preset='ap_ori_pro', dev='gpu'),
    'ap_rat_pro': dict(kind='ap', preset='ap_rat_pro', dev='gpu'),
    'ap_vem_pro': dict(kind='ap', preset='ap_vem_pro', dev='gpu'),
}

RE_PPL = re.compile(r'Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)')
RE_KLD = re.compile(r'Mean\s+KLD:\s+([0-9.]+) \+-\s+([0-9.]+)')
RE_KLD2 = re.compile(r'Mean\s+KLD:\s+([0-9.]+) \S+\s+([0-9.]+)')
RE_MPPL = re.compile(r'Mean PPL\(Q\)\s+:\s+([0-9.]+) \S+\s+([0-9.]+)')
RE_TOP = re.compile(r'Same top p: ([0-9.]+)')
RE_SEC = re.compile(r'([0-9.]+) seconds per pass')

def run_one(cfg, corpus, mode):
    d = CONFIGS[cfg]
    args = [EXE, '-m', MODEL, '-f', corpus, '-c', '512', '-b', '512']
    if d['dev'] == 'gpu':
        args += ['-ngl', '99', '-fa', 'on']
    else:
        args += ['-ngl', '0', '-fa', 'on', '-t', '16']
    if mode == 'ppl':
        args += ['--chunks', '16']
    else:
        base = os.path.join(SUITE, os.path.basename(corpus).replace('.txt', '') + ('_cpu' if d['dev'] == 'cpu' else '') + '.kld')
        args += ['--chunks', '4', '--kl-divergence-base', base, '--kl-divergence']
    if d['kind'] == 'ct':
        args += ['-ctk', d['tk'], '-ctv', d['tv']]
    else:
        args += ['-ap', d['preset']]
    t0 = time.time()
    p = subprocess.run(args, capture_output=True, timeout=900)
    dt = time.time() - t0
    out = p.stdout.decode('utf-8', 'replace') + p.stderr.decode('utf-8', 'replace')
    row = dict(ppl='', ppl_err='', kld='', kld_err='', mppl='', top='', secs='%.1f' % dt, rc=p.returncode, note='')
    if mode == 'ppl':
        m = RE_PPL.search(out)
        if m:
            row['ppl'], row['ppl_err'] = m.group(1), m.group(2)
        else:
            row['note'] = 'no-final-estimate'
    else:
        m = RE_KLD2.search(out)
        if m:
            row['kld'], row['kld_err'] = m.group(1), m.group(2)
        m2 = RE_MPPL.search(out)
        if m2:
            row['mppl'] = m2.group(1)
        m3 = RE_TOP.search(out)
        if m3:
            row['top'] = m3.group(1)
        if not m:
            row['note'] = 'no-kld'
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pass', dest='mode', choices=['ppl', 'kld'], required=True)
    ap.add_argument('--configs', required=True)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--corpora', default='1-10')
    a = ap.parse_args()
    if '-' in a.corpora:
        lo, hi = a.corpora.split('-')
        corpora = [os.path.join(SUITE, 'corpus%02d.txt' % i) for i in range(int(lo), int(hi) + 1)]
    else:
        corpora = [os.path.join(SUITE, 'corpus%02d.txt' % int(i)) for i in a.corpora.split(',')]

    done = set()
    if os.path.exists(CSV):
        with io.open(CSV, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r.get('rc') == '0' and (r.get('ppl') or r.get('kld')):
                    done.add((r['pass'], r['config'], r['corpus'], r['repeat']))
    newf = not os.path.exists(CSV)
    with io.open(CSV, 'a', newline='', encoding='utf-8') as fcsv:
        w = csv.writer(fcsv)
        if newf:
            w.writerow(['pass', 'config', 'corpus', 'repeat', 'ppl', 'ppl_err', 'kld', 'kld_err', 'mppl', 'top', 'secs', 'rc', 'note'])
        for cfg in a.configs.split(','):
            for corpus in corpora:
                for rep in range(1, a.repeats + 1):
                    key = (a.mode, cfg, corpus, str(rep))
                    if key in done:
                        continue
                    try:
                        row = run_one(cfg, corpus, a.mode)
                    except subprocess.TimeoutExpired:
                        row = dict(ppl='', ppl_err='', kld='', kld_err='', mppl='', top='', secs='900', rc=-9, note='timeout')
                    w.writerow([a.mode, cfg, corpus, rep, row['ppl'], row['ppl_err'], row['kld'], row['kld_err'], row['mppl'], row['top'], row['secs'], row['rc'], row['note']])
                    fcsv.flush()
                    status = row['ppl'] if a.mode == 'ppl' else row['kld']
                    print('%s %s c%s r%d -> %s (%ss)' % (a.mode, cfg, os.path.basename(corpus)[6:8], rep, status, row['secs']))
                    sys.stdout.flush()

if __name__ == '__main__':
    main()
