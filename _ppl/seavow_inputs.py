"""Prepare fresh local 32K test inputs without the historical preview binaries or data."""
import argparse
from pathlib import Path

import moe_preview_check as bench
from moe_tail import TEXTS, TOTAL, PROFILES_OUT, freeze, lab, read, ready


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path,help='New private input directory')
    cli.add_argument('texts',nargs=3,type=Path,help='Three UTF-8 documents, each at least 32640 tokens')
    args = cli.parse_args()
    model_hash = lab.digest(lab.MODEL)
    if any(read(p)['model_hash']!=model_hash for p in PROFILES_OUT.values()):
        raise ValueError('Set SEAVOW_MINICPM5 to the MiniCPM5 NanoPlus V2.1 model used for these profiles')
    documents = [p.read_text(encoding='utf-8-sig') for p in args.texts]
    if len(set(documents))!=3: raise ValueError('Expected three distinct texts')
    ready(75)
    bench.DEST = lab.BIN
    bench.OUT = args.directory.resolve()
    bench.OUT.mkdir(parents=True,exist_ok=False)
    checksums = {}
    with bench.server('tokenizer','f16',32768) as url:
        # Tokenization alone need not schedule a graph. Exercise the GPU before the log audit.
        bench.generate(url,'Write a short note about memory.',n=8)
        for name,doc in zip(TEXTS,documents,strict=True):
            ids = bench.post(url,'/tokenize',content=doc,add_special=True)['tokens']
            if len(ids)<TOTAL: raise ValueError((name,len(ids),'document too short'))
            p = freeze(bench.OUT/f'{name}-ids.json',ids[:TOTAL])
            checksums[name] = lab.digest(p)
    if len(set(checksums.values()))!=3: raise ValueError('Duplicate prefixes')
    freeze(bench.OUT/'inputs.json',dict(model_hash=model_hash,checksums=checksums))
    print('Ready:',bench.OUT)


if __name__=='__main__': main()
