import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='results_final'); ap.add_argument('--reference',default='nash'); a=ap.parse_args(); p=Path(a.out); rows=[]
    with (p/'results.jsonl').open(encoding='utf8') as f:
        for line in f:
            if not line.strip(): continue
            r=json.loads(line)
            grid=np.linspace(r['history'][0][0],r['evals'],201)
            for field in ('history','allocations','beta_history'):
                h=r.get(field)
                if h and all(all(v is not None for v in row) for row in h):
                    arr=np.asarray(h,float); ix=np.maximum(0,np.searchsorted(arr[:,0],grid,side='right')-1)
                    r[field]=np.column_stack((grid,arr[ix,1:])).tolist()
            r.pop('solution',None); rows.append(r)
    df=pd.DataFrame(rows);
    if a.reference=='nash' and (p.parent/'frozen.json').exists() and p.name=='final':
        from tuning import key
        a.reference=key(json.loads((p.parent/'frozen.json').read_text()))
    if (p/'manifest.json').exists():
        manifest=json.loads((p/'manifest.json').read_text()); labels=manifest['labels']; a.reference=labels[manifest['reference']]; df['method']=df.method.map(labels)
    df['censored_target']=pd.to_numeric(df.first_target).fillna(df.evals); df['overhead']=df.controller_seconds/df.seconds
    df['gap']=df.best-df.optimum
    df['target_hit_evals']=pd.to_numeric(df.first_target)
    df.groupby(['family','instance','method']).agg(best=('best','min'),mean=('best','mean'),std=('best','std'),success=('success','mean'),seconds=('seconds','mean'),overhead=('overhead','mean'),target_evals_censored=('censored_target','mean'),runs=('seed','count'),median=('best','median'),mean_gap=('gap','mean'),target_evals_success=('target_hit_evals','mean')).to_csv(p/'summary.csv')
    tests=[]
    for name,g in df.groupby('instance'):
        wide=g.pivot(index='seed',columns='method',values='best');
        if a.reference in wide:
            for m in wide:
                if m==a.reference: continue
                pair=wide[[a.reference,m]].dropna(); d=pair[a.reference]-pair[m]; pv=1. if not np.any(d) else wilcoxon(d).pvalue
                tests.append(dict(instance=name,reference=a.reference,comparison=m,n=len(d),wins=int((d<0).sum()),ties=int((d==0).sum()),p=pv,median_difference=d.median()))
        fig,ax=plt.subplots(); grid=np.linspace(min(h[0][0] for h in g.history),max(g.evals),201)
        for m,gg in g.groupby('method'):
            curves=[]
            for h in gg.history:
                h=np.array(h); ix=np.maximum(0,np.searchsorted(h[:,0],grid,side='right')-1); curves.append(h[ix,1])
            ax.plot(grid,np.mean(curves,axis=0),label=m)
        ax.set(xlabel='Evaluations',ylabel='Mean best objective',title=name); ax.set_yscale('symlog',linthresh=1e-5); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(p/f'convergence_{name}.png'); plt.close(fig)
        gg=g[g.method==a.reference]; curves=[]
        for h in gg.allocations:
            if h:
                h=np.array(h); curves.append(h[np.maximum(0,np.searchsorted(h[:,0],grid,side='right')-1),1:])
        if curves:
            fig,ax=plt.subplots(); ax.plot(grid,np.mean(curves,axis=0)); ax.legend(['exploration','mixed','local']); ax.set(xlabel='Evaluations',ylabel='Actual block shares',ylim=(0,1)); fig.savefig(p/f'allocations_{name}.png'); plt.close(fig)
        beta_curves=[]
        if 'beta_history' in gg:
            for h in gg.beta_history:
                if isinstance(h,list) and h and all(b is not None for _,b in h):
                    h=np.asarray(h,float); beta_curves.append(h[np.maximum(0,np.searchsorted(h[:,0],grid,side='right')-1),1])
        if beta_curves:
            fig,ax=plt.subplots(); ax.plot(grid,np.mean(beta_curves,axis=0)); ax.set(xlabel='Evaluations',ylabel='Mean effective beta',title=name); fig.tight_layout(); fig.savefig(p/f'beta_{name}.png'); plt.close(fig)
    if tests:
        t=pd.DataFrame(tests).sort_values('p'); t['holm']=np.minimum(1,np.maximum.accumulate(t.p.to_numpy()*np.arange(len(t),0,-1))); t.to_csv(p/'wilcoxon.csv',index=False)
if __name__=='__main__': main()
