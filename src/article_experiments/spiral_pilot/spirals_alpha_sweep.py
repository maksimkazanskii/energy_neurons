#!/usr/bin/env python3
"""E2: run five seed workers using the unchanged E1 training implementation."""
import argparse, os, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ALPHAS = ['0','0.1','0.25','0.75','1.0']
WIDTHS = '4,6,8,10'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/spirals_alpha'))
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--plots',action='store_true')
    a=p.parse_args()
    if a.workers<1: p.error('workers must be positive')
    trainer=Path(__file__).with_name('spirals_multidimensional.py')
    if not trainer.is_file(): p.error(f'Missing E1 trainer: {trainer}')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def worker(seed):
        for alpha in ALPHAS:
            out=a.root/f'alpha_{alpha}'/f'seed_{seed}'; out.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,'-u',str(trainer),'--widths',WIDTHS,'--minima','8','--seeds',str(seed),'--epochs','500','--hebb-epoch','300','--hebb-interval','25','--hebb-passes','1','--hebb-eta','0.0001','--rho','0.95','--max-basis','32','--novelty','2.0','--decay','0.0001','--max-weight','0.1','--initial-weight','0.001','--alpha',alpha,'--steps','8','--eval-every','10','--threads','1','--out',str(out)]
            if a.plots: cmd.append('--plots')
            with (out/'run.log').open('w') as log:
                with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env) as proc:
                    for line in proc.stdout:
                        log.write(line); log.flush(); print(f'[seed {seed} alpha {alpha}] {line}',end='',flush=True)
                    if proc.wait(): raise RuntimeError(f'Failed: seed {seed}, alpha {alpha}; see {out}/run.log')
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(worker,range(5)))
if __name__=='__main__': main()
