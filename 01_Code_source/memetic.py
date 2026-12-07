"""Budgeted memetic GA: equal-cost search blocks and exact singleton congestion allocation."""
import numpy as np
import time
from game_theory import CongestionGame
from problems import TSP
from genetic_operators import inversion_mutation, swap_mutation, double_bridge, differential_trial

METHODS=['uniform','fixed-0','fixed-1','fixed-2','pursuit','ucb','replicator','nash','nash-no-congestion','nash-no-diversity','nash-v1','nash-v21','nash-v22-free','uniform-v22','fixed-0-v22','fixed-1-v22','fixed-2-v22','pursuit-v22','ucb-v22','replicator-v22','nash-v22-no-congestion','nash-v22-no-diversity']

# Explicit variants preserve every historical method and isolate reward changes.
V23_BASE = {'nash-v23':'nash', 'nash-v23-free':'nash-v22-free',
            'nash-v23-old':'nash-v21', 'nash-v23-old-free':'nash-v1',
            'uniform-v23':'uniform-v22', 'ucb-v23':'ucb-v22',
            'pursuit-v23':'pursuit-v22', 'replicator-v23':'replicator-v22',
            'nash-v23-no-diversity':'nash-v22-no-diversity',
            'nash-v23-no-congestion':'nash-v22-no-congestion',
            'nash-v23-bonus':'nash'}
V23_BASE.update({m+"-v23-old":m for m in ("uniform","ucb","pursuit","replicator","fixed-0","fixed-1","fixed-2")})
METHODS += list(V23_BASE)
V24_BASE = {'nash-v24': ('nash-v23','both'),
            'nash-v24-scale': ('nash-v23','scale'),
            'nash-v24-stagnation': ('nash-v23','stagnation'),
            'nash-v24-old': ('nash-v23-old','both'),
            'nash-v24-free': ('nash-v23-free','both')}
V24_BASE['nash-v24-old-scale']=('nash-v23-old','scale')
METHODS += list(V24_BASE)
TUNE_BASE = list(METHODS)
METHODS += [m+s for m in TUNE_BASE if m.startswith('nash') for s in ('-tune-free','-tune-legacy','-tune-zero','-tune-free-tune-zero','-tune-legacy-tune-zero')]


def adaptive_beta(q, stale, mode, beta_min=.05, beta_max=.60, horizon=10):
    spread = float(np.ptp(q))
    stagnation = min(1., max(0., stale/horizon))
    factor = beta_min + (beta_max-beta_min)*stagnation
    if mode == 'both': return spread*factor
    if mode == 'scale': return spread*(beta_min+beta_max)/2
    if mode == 'stagnation': return factor
    raise ValueError('Unknown congestion mode')


def quality_reward(initial, final, scale, evaluations, novelty, weight):
    gain = float(np.clip((initial-final)/(scale*evaluations), -1, 1))
    return (1-weight)*gain + weight*float(np.clip(novelty,0,1))*max(0.,gain)


def constrained_allocation(q, beta, n, rng):
    """Reserve one block per strategy; for a short final batch sample without replacement."""
    game = CongestionGame(1-np.asarray(q), beta, n)
    reserved = rng.choice(3, size=n, replace=False) if n<3 else np.arange(3)
    choices = list(reserved)
    loads = np.bincount(reserved, minlength=3)
    for _ in range(n-len(reserved)):
        j = int(np.argmin(game.a + beta*(loads+1)/n))
        loads[j] += 1
        choices.append(j)
    profile = np.asarray(choices, dtype=int)
    # Only unreserved agents may deviate; reserved loads enter all costs.
    for agent in range(len(reserved), n):
        costs = game.deviation_costs(profile, agent)
        if costs.min() < costs[profile[agent]]-1e-12:
            raise RuntimeError('Constrained Nash verification failed')
    return profile


def run(problem, method='nash', seed=0, budget=10000, pop_size=50, block=8, agents=12, beta=.3, diversity=.15, window=30, beta_min=.05, beta_max=.60, stagnation_horizon=10):
    if method not in METHODS or budget<pop_size or min(pop_size,block,agents,window)<1 or pop_size<3 or beta<0 or not 0<=diversity<=1: raise ValueError('Invalid configuration')
    if not 0 <= beta_min <= beta_max or stagnation_horizon <= 0: raise ValueError('Invalid adaptive congestion parameters')
    zero = method.endswith('-tune-zero')
    if zero: method=method.removesuffix('-tune-zero')
    free = method.endswith('-tune-free')
    legacy = method.endswith('-tune-legacy')
    if free: method=method.removesuffix('-tune-free')
    if legacy: method=method.removesuffix('-tune-legacy')
    method, adaptive = V24_BASE.get(method, (method, None))
    beta_history = []
    revised = method in V23_BASE
    bonus = method == 'nash-v23-bonus'
    method = V23_BASE.get(method, method)
    if legacy: revised=False
    new = method not in ('nash-v1','nash-v21') and (method=='nash' or 'v22' in method)
    method = {'nash-v21':'nash','nash-v22-free':'nash-v1','nash-v22-no-congestion':'nash-no-congestion','nash-v22-no-diversity':'nash-no-diversity'}.get(method,method[:-4] if method.endswith('-v22') else method)
    if free and method.startswith("nash"): method="nash-v1"
    rng=np.random.default_rng(seed); start=time.perf_counter(); control=0.; tsp=isinstance(problem,TSP)
    pop=np.array([problem.random_solution(rng) for _ in range(pop_size)])
    fit=np.array([problem.evaluate(x) for x in pop]); used=pop_size
    best=float(fit.min()); solution=pop[fit.argmin()].copy(); history=[[used,best]]; allocations=[]
    memory=[[] for _ in range(3)]; p=np.ones(3)/3; counts=np.zeros(3); stale=0
    sigma=np.array([.1,.035,.02]); successes=np.zeros(3); trials=np.zeros(3)
    while used<budget:
        t=time.perf_counter(); q=np.array([.8*np.mean(m)+.2*np.quantile(m,.9) if m else 0 for m in memory]); n=min(agents,(budget-used+block-1)//block)
        if bonus: q = q + .05*np.sqrt(np.log(2+counts.sum())/(1+counts))
        common_scale=max(float(np.median(np.abs(fit-np.median(fit)))),float(np.median(np.abs(fit)))*.01,1e-12)
        effective_beta = (adaptive_beta(q, stale, adaptive, beta_min, beta_max, stagnation_horizon) if adaptive else (0. if method=='nash-no-congestion' else beta)) if method.startswith('nash') else None
        if zero: effective_beta=0.
        beta_history.append([used,effective_beta])
        if method.startswith('fixed'): choices=np.full(n,int(method[-1]))
        elif method.startswith('nash') and method != 'nash-v1':
            b=effective_beta
            choices=constrained_allocation(q,b,n,rng)
        elif method=='nash-v1':
            b=effective_beta
            game=CongestionGame(1-q,b,n); loads=np.zeros(3,dtype=int); choices=[]
            # Greedy marginal potential minimization is exact for separable convex costs.
            for _ in range(n):
                j=int(np.argmin(game.a+b*(loads+1)/n)); loads[j]+=1; choices.append(j)
            assert game.is_nash(np.array(choices))
            choices=np.array(choices); mask=rng.random(n)<.06; choices[mask]=rng.integers(3,size=mask.sum())
        else:
            if method=='pursuit':
                target=np.full(3,.02); target[np.argmax(q)]=.96; p=.8*p+.2*target
            elif method=='replicator':
                p=p*np.exp(2*q); p=.94*p/p.sum()+.02
            elif method=='ucb':
                score=q+np.sqrt(2*np.log(2+counts.sum())/(1+counts)); p=np.full(3,.02); p[np.argmax(score)]=.96
            choices=rng.choice(3,n,p=p)
        rng.shuffle(choices); allocations.append([used,* (np.bincount(choices,minlength=3)/n)]); control+=time.perf_counter()-t
        old_best=best
        for j in choices:
            if used>=budget: break
            a,bidx=[int(c[np.argmin(fit[c])]) for c in rng.integers(pop_size,size=(2,3))]
            x=pop[a].copy(); f=float(fit[a]); initial=f; origin=x.copy(); scale=max(float(np.median(np.abs(fit-np.median(fit)))),abs(f)*.01,1e-12)
            ctx=problem.prepare(pop)
            kmax=min(block,budget-used)
            pairs=[]; cursor=0; coord=0; direction=1
            for k in range(kmax):
                if new and tsp:
                    if j==0 and k==0: y=double_bridge(x,rng)
                    elif j==1 and k==0: y=inversion_mutation(problem.crossover(x,pop[bidx],rng),rng)
                    elif j==2:
                        if cursor>=len(pairs):
                            pairs=[(i,l) for i in range(problem.n-1) for l in range(i+1,problem.n) if not (i==0 and l==problem.n-1)]
                            rng.shuffle(pairs); cursor=0
                        i,l=pairs[cursor]; cursor+=1; y=x.copy(); y[i:l+1]=y[i:l+1][::-1]
                    else: y=inversion_mutation(x,rng)
                elif new:
                    if j==0: y=differential_trial(pop,a,problem.low,problem.high,rng)
                    elif j==1:
                        y=problem.crossover(x,pop[bidx],rng) if k==0 else x.copy()
                        coord=int(rng.integers(problem.dim)); y[coord]+=rng.normal()*sigma[j]*(problem.high[coord]-problem.low[coord]); y=np.clip(y,problem.low,problem.high)
                    else:
                        if k%2==0: coord=int(rng.integers(problem.dim)); direction=1 if rng.random()<.5 else -1
                        y=x.copy(); y[coord]+=direction*sigma[j]*(problem.high[coord]-problem.low[coord]); y=np.clip(y,problem.low,problem.high); direction=-direction
                elif k==0 and j!=2:
                    y=problem.crossover(x,pop[bidx],rng)
                    if j==0:
                        if tsp:
                            for _ in range(3): y=swap_mutation(y,rng)
                        else: y=problem.mutations[2](y,rng)
                elif tsp: y=inversion_mutation(x,rng) if j!=0 else swap_mutation(x,rng)
                else:
                    y=x.copy(); coord=int(rng.integers(problem.dim)); step=(.12 if j==0 else .035 if j==1 else .008)*(1-used/budget)**2+1e-5
                    y[coord]=np.clip(y[coord]+rng.normal()*step*(problem.high[coord]-problem.low[coord]),problem.low[coord],problem.high[coord])
                fy=float(problem.evaluate(y)); used+=1
                improved=fy<f
                if new and not tsp and j in (1,2):
                    trials[j]+=1; successes[j]+=improved
                    if trials[j]>=20:
                        sigma[j]=np.clip(sigma[j]*(1.25 if successes[j]/trials[j]>.2 else .8),1e-6,.3)
                        trials[j]=successes[j]=0
                if improved or (k==0 and j==0):
                    x,f=y,fy
                    if new and tsp and j==2: pairs=[]; cursor=0
                if fy<best: best=fy; solution=y.copy()
                history.append([used,best])
            t=time.perf_counter(); gain=float(np.clip((initial-f)/scale,-1,1)); novelty=problem.min_distance(x,ctx); w=0 if method=='nash-no-diversity' else min(.5,diversity*(1+stale/10))
            reward=quality_reward(initial,f,common_scale,kmax,novelty,w) if revised else (1-w)*gain+w*novelty; memory[j].append(reward); memory[j]=memory[j][-window:]; counts[j]+=1; control+=time.perf_counter()-t
            # Replace worst only on improvement, or allow novel exploratory offspring without losing elite.
            worst=int(fit.argmax())
            if f<fit[worst]: pop[worst]=x; fit[worst]=f
        stale=0 if best<old_best else stale+1
    return dict(best=best,solution=solution.tolist(),evals=used,history=history,allocations=allocations,beta_history=beta_history,seconds=time.perf_counter()-start,controller_seconds=control)
