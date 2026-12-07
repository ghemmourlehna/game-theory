import argparse,json,csv
from pathlib import Path
import problems as P
from memetic import run,METHODS
from ga import run_ga
from controllers import UniformMix
OPT={'eil51':426,'eil76':538,'eil101':629,'berlin52':7542,'kroA100':21282,'kroB100':22141,'lin105':14379,'st70':675}
def instances():
    out={k:P.TSP.from_tsplib(Path(__file__).parent/'data'/f'{k}.tsp',v) for k,v in OPT.items()}
    out.update({k:getattr(P,'make_'+k)() for k in ['rastrigin','rosenbrock','schwefel','levy','zakharov','alpine1','dixon_price','sum_powers','ackley','griewank']}); return out

def main():
    a=argparse.ArgumentParser(); a.add_argument('--instances',nargs='+',default=list(OPT)+['rastrigin','rosenbrock','schwefel','levy','zakharov','alpine1','dixon_price','sum_powers']); a.add_argument('--methods',nargs='+',default=METHODS+['ga-original']); a.add_argument('--runs',type=int,default=30); a.add_argument('--budget',type=int,default=100000); a.add_argument('--out',default='results_final'); a.add_argument('--beta',type=float,default=.3); a.add_argument('--diversity',type=float,default=.15); a.add_argument('--seed-start',type=int,default=0); a.add_argument('--pop-size',type=int,default=50); a.add_argument('--block',type=int,default=8); a.add_argument('--agents',type=int,default=12); a.add_argument('--window',type=int,default=30); a.add_argument('--beta-min',type=float,default=.05); a.add_argument('--beta-max',type=float,default=.60); a.add_argument('--stagnation-horizon',type=int,default=10); args=a.parse_args(); ps=instances(); out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
    with (out/'results.jsonl').open('x',encoding='utf8') as fh:
        for name in args.instances:
            p=ps[name]
            for seed in range(args.seed_start,args.seed_start+args.runs):
                for m in args.methods:
                    cfg=dict(budget=args.budget,pop_size=args.pop_size,block=args.block,agents=args.agents,beta=args.beta,diversity=args.diversity,window=args.window,beta_min=args.beta_min,beta_max=args.beta_max,stagnation_horizon=args.stagnation_horizon)
                    if m=='ga-original':
                        r=run_ga(p,UniformMix(3),seed,args.budget,pop_size=args.pop_size); r=dict(best=r.best_f,solution=r.best_solution.tolist(),evals=r.evals,history=r.history.tolist(),allocations=[],seconds=r.total_time,controller_seconds=r.game_time)
                    else: r=run(p,m,seed,**cfg)
                    effective=[b for _,b in r.get('beta_history',[]) if b is not None]
                    r['beta_effective_mean']=sum(effective)/len(effective) if effective else None
                    target=p.optimum*1.05 if name in OPT else p.optimum+.001
                    r.update(instance=name,family='tsp' if name in OPT else 'continuous',method=m,seed=seed,config=cfg,optimum=p.optimum,target=target,success=r['best']<=target,first_target=next((int(e) for e,f in r['history'] if f<=target),None)); fh.write(json.dumps(r,allow_nan=False)+'\n'); fh.flush(); print(name,seed,m,round(r['best'],6),flush=True)
if __name__=='__main__': main()
