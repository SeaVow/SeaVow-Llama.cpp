# -*- coding: utf-8 -*-
"""Build 10 disjoint evaluation corpora from the local text pool."""
import io, os, random, glob, re

from pathlib import Path
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'suite10'
os.makedirs(OUT, exist_ok=True)
if any(OUT.glob('corpus*.txt')): raise SystemExit('Existing corpus files; use a fresh working copy.')
POOL = []
def add(path, tag):
    try:
        t = io.open(path, 'rb').read().decode('utf-8', 'ignore')
        POOL.append((tag, t))
    except OSError:
        pass

# Public inputs only. Do not scan arbitrary user directories.
for f in sorted((ROOT.parent / 'docs').glob('*.md')):
    add(f, 'doc')
for f in ('README.md','src/llama-kv-cache.cpp','ggml/src/ggml-cuda/fattn-common.cuh','ggml/src/ggml-cuda/fattn-vec-quant.cuh'):
    add(ROOT.parent/f, 'source')
if (ROOT/'corpus.txt').is_file(): add(ROOT/'corpus.txt','local')

paras = []
for tag, t in POOL:
    t = t.replace('\r\n', '\n')
    for blk in re.split(r'\n\s*\n', t):
        blk = blk.strip()
        if len(blk) < 40:
            continue
        blk = re.sub(r'[ \t]+', ' ', blk)
        blk = re.sub(r'\n{3,}', '\n\n', blk)
        if len(blk) > 4000:
            # split oversized blocks on sentence-ish boundaries
            for i in range(0, len(blk), 2000):
                piece = blk[i:i+2000]
                if len(piece) >= 40:
                    paras.append((tag, piece))
        else:
            paras.append((tag, blk))

rng = random.Random(20261219)
rng.shuffle(paras)

total = sum(len(b) for _, b in paras)
per = total // 10
print('pool: %d paragraphs, %d chars, ~%d/corpus' % (len(paras), total, per))

manifest = []
idx = 0
for ci in range(1, 11):
    buf = []
    size = 0
    start = idx
    while idx < len(paras) and (size < per or ci == 10):
        tag, blk = paras[idx]
        buf.append(blk)
        size += len(blk) + 2
        idx += 1
    text = '\n\n'.join(buf)
    path = os.path.join(OUT, 'corpus%02d.txt' % ci)
    io.open(path, 'wb').write(text.encode('utf-8'))
    tags = {}
    for tag, _ in paras[start:idx]:
        tags[tag] = tags.get(tag, 0) + 1
    manifest.append('corpus%02d: %d chars, %d paras, mix=%s' % (ci, size, len(buf), tags))
    print(manifest[-1])

io.open(os.path.join(OUT, 'MANIFEST.txt'), 'w', encoding='utf-8').write('\n'.join(manifest))
print('leftover paragraphs unused:', len(paras) - idx)
