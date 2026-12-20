"""Nsight prefill comparison across two CUDA builds with identical MiniCPM5 profiles."""
from pathlib import Path
import re
import shutil
import sqlite3
import statistics as st
import subprocess
import sys
import tempfile

from moe_guard_timing import LAB, NSYS, TEMP, OUT as OLD
from moe_rebalance import freeze, read

ROOT = OLD.parent/'lookup'
NAMES = ('rat-q', 'vem-loose')
SOURCE = LAB.ROOT.parent/'ggml/src/ggml-cuda/set-rows.cu'


def setup(build):
    out = ROOT/build
    out.mkdir(parents=True, exist_ok=True)
    LAB.LAB = out
    LAB.check_inputs()
    baseline = read(OLD/'inputs.json')
    for path, sha in read(out/'inputs.json').items():
        if sha != baseline[path] and (build == 'before' or Path(path).name != 'ggml-cuda.dll'):
            raise ValueError(path)
    checks = read(OLD/'guard-inputs.json')
    profiles = {}
    for name in NAMES:
        path = OLD/f'{name}.json'
        if LAB.digest(path) != checks[str(path)]: raise ValueError(path)
        profiles[name] = freeze(out/path.name, read(path))
    files = [SOURCE, out/'inputs.json', LAB.COMMON[0], *profiles.values()]
    freeze(out/'build.json', {str(p): LAB.digest(p) for p in files})
    return out, profiles


def collect(profiles, order, chunks):
    # Use ASCII paths for the Windows profiler; create an isolated temporary reference.
    with tempfile.TemporaryDirectory(prefix='lookup-', dir=TEMP) as tmp:
        work = Path(tmp)
        for p in [LAB.CORPORA[0], *profiles.values()]: shutil.copyfile(p, work/p.name)
        jobs = ['base\tbase.kld\tcorpus04.txt', *(f'kl\tbase.kld\t@{n}.json' for n in order)]
        (work/'jobs.tsv').write_text('\n'.join(jobs)+'\n', encoding='ascii')
        wrapper = "import subprocess,sys; f=open('target.log','wb'); sys.exit(subprocess.call(sys.argv[1:],stdout=f,stderr=f))"
        args = [NSYS, 'profile', '--sample=none', '--cpuctxsw=none', '--trace=cuda', '--cuda-graph-trace=node',
                '--export=sqlite', '-o', work/'trace', sys.executable, '-c', wrapper, *LAB.COMMON, '--no-warmup',
                '--chunks', str(chunks), '--kl-batch', 'jobs.tsv']
        p = subprocess.run(args, cwd=work, env=LAB.env('adaptive'), capture_output=True, timeout=210)
        if p.returncode: raise RuntimeError((p.stdout+p.stderr)[-900:])
        log = (work/'target.log').read_text(encoding='utf8', errors='replace')
        if ('offloaded 29/29 layers to GPU' not in log or 'MOE_ROUTE ' in log or
                set(re.findall(r'## SPLIT #\d+: (\S+)', log)) != {'CUDA0'}): raise ValueError('GPU audit')
        for i, name in enumerate(order, 1):
            job = log.split(f'KL_JOB {i} begin')[1].split(f'KL_JOB {i} done')
            if len(job) != 2: raise ValueError(name)
            # Profiling needs the actual graph and byte audit. Buffered score output
            # may arrive after the job marker; quality uses the separate 8-chunk run.
            audit = re.search(r'AP_AUDIT cache=full layers=28 groups=28 slots=512 .*',job[0])
            expected = 'allocated=4126592 encoder=cuda_ls_v1 query_pct=25 gate_pct=0 key_mse_slack_pct=-1' if name=='rat-q' else 'allocated=3103744 encoder=cuda_cd_v2 query_pct=25 gate_pct=0 key_mse_slack_pct=15'
            if (not audit or expected not in audit[0] or 'CUDA0 KV buffer size' not in job[0] or
                    f'over {chunks} chunks, n_ctx=512, batch_size=512, n_seq=1' not in job[0]): raise ValueError(name)
            (LAB.LAB/f'trace-{i}.log').write_text(audit[0]+'\n', encoding='utf8')
        db = sqlite3.connect(work/'trace.sqlite')
        try:
            return db.execute('''SELECT k.end-k.start,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.demangledName=s.id WHERE s.value LIKE '%ap_set_rows_ls%'
                AND k.gridX=1024 ORDER BY k.start''').fetchall()
        finally:
            db.close()


def main(build):
    if build not in ('before','after'): raise ValueError(build)
    out, profiles = setup(build)
    order = NAMES + NAMES[::-1]
    chunks = 3
    data = collect(profiles, order, chunks)
    if len(data) != len(order)*chunks*56: raise ValueError(len(data))
    rows = []
    for i, name in enumerate(order):
        layers = read(profiles[name])['layers']
        expected = [t for il in range(28) for layer in [layers[str(il)]]
                    for t in (layer['k_groups'][0]['type'], layer['v_type'])]
        for j in range(chunks):
            start = (i*chunks+j)*56
            group = data[start:start+56]
            for (_, kernel), t in zip(group, expected, strict=True):
                if 'hrs_'+t not in kernel.lower(): raise ValueError((kernel, t))
            rows.append(dict(name=name, job=i, chunk=j, k_us=sum(t for t,_ in group[::2])/1000,
                             v_us=sum(t for t,_ in group[1::2])/1000))
    freeze(out/'timing-inputs.json', {str(p):LAB.digest(p) for p in [Path(__file__),out/'build.json']})
    freeze(out/'timing.json', rows)
    LAB.write('timing.csv',rows)
    for name in NAMES:
        def total(r): return r['k_us']+r['v_us']
        values = [r for r in rows if r['name']==name]
        print(name, 'K/V us', *(st.median(r[k] for r in values) for k in ('k_us','v_us')),
              'sum median', st.median(map(total, values)))
        if build == 'after':
            prev = [r for r in read(ROOT/'before/timing.json') if r['name']==name]
            print('paired %', [round(100*(total(a)/total(b)-1),2) for a,b in zip(values,prev,strict=True)])


if __name__ == '__main__': main(sys.argv[1])
