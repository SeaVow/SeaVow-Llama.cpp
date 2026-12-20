"""Fixed equal-length prompts: corpus06 contains 32656 tokens including BOS."""
from pathlib import Path
import sys
import moe_preview_check as bench
from moe_preview_resume import ready
from moe_preview import OUT, lab, read, check, freeze


def main():
    check()
    for plan in ('test-plan','resume-plan'):
        for file,h in read(OUT/(plan+'.json')).items():
            if lab.digest(Path(file))!=h: raise ValueError(file)
    bench.OUT = lab.LAB = OUT/'ctx32768'
    bench.OUT.mkdir(exist_ok=True)
    bench.N = 32640
    files = [Path(__file__),OUT/'test-plan.json',OUT/'resume-plan.json']
    freeze(bench.OUT/'plan.json',dict(n=bench.N,hashes={str(p):lab.digest(p) for p in files}))
    for arg in sys.argv[1:]:
        if arg=='report':
            bench.report()
            continue
        rep = int(arg)
        if rep not in range(3): raise ValueError(rep)
        for tag in bench.NAMES[rep:]+bench.NAMES[:rep]:
            if not (bench.OUT/f'long-{rep}-{tag}.json').exists(): ready(75)
            bench.long_run(rep,tag)


if __name__=='__main__': main()
