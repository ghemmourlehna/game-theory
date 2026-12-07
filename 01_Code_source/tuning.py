"""Sequential tuning, paired seeds, resumable per-run records, held-out validation."""
import argparse, json, csv, hashlib
from pathlib import Path
from statistics import mean
from experiments import instances, OPT
from memetic import run
from ga import run_ga
from controllers import UniformMix

TRAIN=['eil51','eil101','rastrigin','rosenbrock']
TEST=['eil76','berlin52','ackley','griewank']
BASE=dict(beta=.3,diversity=.15,beta_min=.05,beta_max=.6)
def config(method, **kw): return dict(method=method, **(BASE|kw))
def key(c): return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:16]
def phase1():
    cs=[]
    for m in ['nash-v23','nash-v23-old']:
        cs.extend(config(m,beta=b) for b in [0,.001,.01,.05,.1,.3])
    for m in ['nash-v24-scale','nash-v24-old-scale']:
        cs.extend(config(m,beta_min=b,beta_max=b) for b in [.05,.15,.3,.6,1])
    cs.extend([config('nash-v24'),config('nash-v24-old')]); return cs

def phase2(winners):
    cs=[]
    for c in winners:
        for d in [0,.1,.2,.3]:
            for m in [c['method'],c['method']+'-tune-free',c['method']+'-tune-legacy']:
                cs.append(c|dict(method=m,diversity=d))
    return cs

def evaluate(cs,names,seeds,budget,out):
    out.mkdir(parents=True,exist_ok=True); path=out/'results.jsonl'; ps=instances(); rows=[]
    def compact(r):
        return {k:r[k] for k in ('id','instance','seed','budget','best')}
    if path.exists():
        with path.open('rb+') as src:
            while True:
                pos=src.tell(); line=src.readline()
                if not line: break
                if not line.strip(): continue
                try: r=json.loads(line)
                except (ValueError, UnicodeError):
                    if src.read(1): raise ValueError(f'Invalid JSON inside {path} at byte {pos}')
                    src.seek(pos); src.truncate(); break
                rows.append(compact(r))
                if not line.endswith(b'\n'):
                    src.seek(0,2); src.write(b'\n'); break
        if rows: del r
    done={(r['id'],r['instance'],r['seed'],r['budget']) for r in rows}
    with path.open('a',encoding='utf8') as f:
        for c in cs:
            for name in names:
                for seed in seeds:
                    k=(key(c),name,seed,budget)
                    if k in done: continue
                    p=ps[name]; m=c['method']; kw={k:v for k,v in c.items() if k!='method'}
                    if m=='ga-original':
                        g=run_ga(p,UniformMix(3),seed,budget,pop_size=50); r=dict(best=g.best_f,solution=g.best_solution.tolist(),evals=g.evals,history=g.history.tolist(),allocations=[],seconds=g.total_time,controller_seconds=g.game_time)
                    else: r=run(p,m,seed,budget=budget,**kw)
                    assert r['evals']==budget
                    target=p.optimum*1.05 if name in OPT else p.optimum+.001
                    r.update(id=key(c),config=c,method=key(c),instance=name,seed=seed,budget=budget,optimum=p.optimum,family='tsp' if name in OPT else 'continuous',target=target,success=r['best']<=target,first_target=next((int(e) for e,v in r['history'] if v<=target),None))
                    f.write(json.dumps(r,allow_nan=False)+'\n'); f.flush(); rows.append(compact(r)); done.add(k); print(name,seed,m,round(r['best'],6),flush=True)
    return [r for r in rows if r['budget']==budget and r['seed'] in seeds and r['instance'] in names and r['id'] in {key(c) for c in cs}]

def rank(cs,rows,names,out):
    # Per-instance ranks of mean objective, equal weight per instance, average ties.
    from scipy.stats import rankdata
    scores={key(c):[] for c in cs}
    for name in names:
        vals=[mean(r['best'] for r in rows if r['instance']==name and r['id']==key(c)) for c in cs]
        for c,v in zip(cs,rankdata(vals)): scores[key(c)].append(float(v))
    ranked=sorted(cs,key=lambda c:(mean(scores[key(c)]),key(c)))
    (out/'ranking.json').write_text(json.dumps([dict(config=c,rank=mean(scores[key(c)]),id=key(c)) for c in ranked],indent=2))
    return ranked

def matched_controls(c):
    m=c['method']; old=('old' in m or m=='nash-v1'); revised=('v23' in m or 'v24' in m) and 'legacy' not in m
    suffix='-v23-old' if old and revised else '' if old else '-v23' if revised else '-v22'
    return [x+suffix for x in ['uniform','ucb','pursuit','replicator','fixed-0','fixed-1','fixed-2'] if not (revised and x.startswith('fixed'))]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--phase',choices=['1','2','3','final'],required=True); p.add_argument('--runs',type=int,default=None); p.add_argument('--budget',type=int,default=10000); p.add_argument('--out',default='tuning_out'); a=p.parse_args(); root=Path(a.out); out=root/a.phase; n=a.runs or (30 if a.phase=='final' else 5); seeds=range({'1':100,'2':200,'3':300,'final':1000}[a.phase],{'1':100,'2':200,'3':300,'final':1000}[a.phase]+n)
    def previous(stage): return [x['config'] for x in json.loads((root/stage/'ranking.json').read_text())]
    if a.phase=='1': cs=phase1()
    elif a.phase=='2': cs=phase2(previous('1')[:2])
    elif a.phase=='3': cs=previous('2')[:3]+previous('1')[:2]+[config('nash-v1')]
    else:
        c=previous('3')[0]; cs=[c,config('ga-original'),config('nash-v1')]+[c|dict(method=m) for m in matched_controls(c)]+[c|dict(method=c['method']+'-tune-zero')]; (root/'frozen.json').write_text(json.dumps(c,indent=2))
    cs=list({key(c):c for c in cs}.values()); names=TEST if a.phase=='final' else TRAIN
    rows=evaluate(cs,names,seeds,a.budget,out); ranked=rank(cs,rows,names,out); print('Best:',ranked[0]); print('Ranking:',out/'ranking.json')
if __name__=='__main__': main()
