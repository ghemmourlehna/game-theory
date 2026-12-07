"""Frozen protocol. No selection on test results."""
import argparse,json
from pathlib import Path
from tuning import evaluate,key,config
from experiments import instances
FINAL=config('nash-v24-old-scale',beta_min=1,beta_max=1)
TEST=['eil76','berlin52','schwefel','levy']
TRAIN=['eil51','eil101','rastrigin','rosenbrock']
def configurations(stage):
    if stage=='sensitivity':
        return {**{f'beta-{b}':FINAL|dict(beta_min=b,beta_max=b) for b in [0,.25,.5,1,2]}, **{f'diversity-{d}':FINAL|dict(diversity=d) for d in [0,.1,.3]}, **{f'window-{w}':FINAL|dict(window=w) for w in [10,60]}}
    return {'AMA-DCG':FINAL,'GA-original':config('ga-original'),'Nash-V1':config('nash-v1'),'no-congestion':FINAL|dict(method=FINAL['method']+'-tune-zero'),'no-diversity':FINAL|dict(diversity=0),'no-floor':FINAL|dict(method=FINAL['method']+'-tune-free'),'legacy-reward':FINAL|dict(method=FINAL['method']+'-tune-legacy'),**{m:FINAL|dict(method=m+'-v23-old') for m in ['uniform','ucb','pursuit','replicator','fixed-0','fixed-1','fixed-2']}}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--stage',choices=['validation','sensitivity','training-check'],default='validation'); p.add_argument('--runs',type=int,default=30); p.add_argument('--budget',type=int,default=100000); p.add_argument('--out',default='final_out'); a=p.parse_args()
    if a.runs<1 or a.budget<50: p.error('runs >= 1, budget >= 50')
    names=TEST if a.stage=='validation' else TRAIN; start={'validation':1000,'sensitivity':2000,'training-check':3000}[a.stage]; seeds=list(range(start,start+a.runs)); cs=configurations(a.stage); out=Path(a.out)/a.stage; out.mkdir(parents=True,exist_ok=True)
    manifest=dict(stage=a.stage,instances=names,seeds=seeds,budget=a.budget,configs=cs,labels={key(c):m for m,c in cs.items()},reference=key(FINAL))
    if a.stage=='sensitivity': manifest['reference']=key(FINAL)
    path=out/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest: raise SystemExit('Different protocol: choose a new --out directory')
    path.write_text(json.dumps(manifest,indent=2)); rows=evaluate(list(cs.values()),names,seeds,a.budget,out)
    assert len(rows)==len(cs)*len(names)*len(seeds)
    print('Complete:',len(rows),'runs')
if __name__=='__main__': main()
