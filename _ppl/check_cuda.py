"""Check a freshly built backend without model files or private reference binaries."""
import os
from pathlib import Path
import subprocess
import tempfile

from ap_lab import BIN


def main():
    probes = Path(os.environ.get('SEAVOW_TEMP', BIN)).resolve()
    env = dict(os.environ, GGML_CUDA_FA_WHOLE_TILES='1', GGML_CUDA_HRS_GQA='0')
    env['PATH'] = str(BIN) + os.pathsep + env['PATH']
    with tempfile.TemporaryDirectory(prefix='sv-gqa-') as tmp:
        def run(name,*args):
            subprocess.run([probes/(name+'.exe'),*args],cwd=tmp,env=env,check=True,timeout=180)

        run('moe_decode_check')
        run('moe_ap_bytes')
        run('moe_tail','--test')
        run('moe_gqa_check','off.bin')
        env['GGML_CUDA_HRS_GQA'] = '1'
        run('moe_gqa_check','on.bin')
        off,on = [(Path(tmp)/name).read_bytes() for name in ('off.bin','on.bin')]
        if len(off)!=72*4096*4 or off!=on:
            raise SystemExit('Unexpected CUDA attention output length or differing bytes')
        print('72 attention cases: identical FP32 outputs with the GQA switch off/on')


if __name__=='__main__': main()
