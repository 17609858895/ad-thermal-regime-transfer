"""Does the model add anything once k local labels are available? The k-shot recalibration of the locked runs is repeated with a
constant centre (mean of the k local labels) in place of the model prediction; draws follow the original designs."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd
S,G=.25,np.arange(0,70.125,.25)
def qh(s,a=.1): s=np.sort(s);return s[min(int(np.ceil((len(s)+1)*(1-a)))-1,len(s)-1)]
def iv(c,t,y):
    M=(G[None]>=(c-t)[:,None])&(G[None]<=(c+t)[:,None]);return M[np.arange(len(y)),np.clip(np.round(y/S).astype(int),0,len(G)-1)],M.sum(1)*S
def loo(y,c,m):
    n=len(y)
    if m=='Threshold only': return np.abs(y-c),0.
    if m=='Shift + threshold': d=y-c;return np.abs(d-(d.sum()-d)/(n-1)),d.mean()
    return np.abs(y-(y.sum()-y)/(n-1)),y.mean()
M=['Threshold only','Shift + threshold','Local mean only'];rows=[]
P=pd.read_csv('results/external_MiDAS5/external_digester_predictions.csv');rng=np.random.default_rng(20261209)
for r in ('V35','V4'):
    d=P[(P.region==r)&P.Temperature_range.notna()&P.Temperature.notna()];y=d.Temperature.values;c=d.point.values;z=y>45
    for k in (10,20,40):
        h=max(1,int(round(k*z.mean())))
        for i in range(200):
            q=np.r_[rng.choice(np.flatnonzero(z),h,False),rng.choice(np.flatnonzero(~z),k-h,False)];te=np.setdiff1d(np.arange(len(y)),q)
            for m in M:
                s,b=loo(y[q],c[q],m);ce=np.full(len(te),b) if m==M[2] else c[te]+b;cv,w=iv(ce,qh(s),y[te])
                rows.append(dict(setting='MiDAS '+r,k=k,method=m,draw=i,coverage=cv.mean(),coverage_thermo=cv[z[te]].mean(),coverage_meso=cv[~z[te]].mean(),width=w.mean(),MAE=np.abs(y[te]-ce).mean(),MAE_thermo=np.abs(y[te]-ce)[z[te]].mean()))
p=pd.read_csv('results/locked_v1_AGG_out-country_in-country/loso_predictions.csv')
for k in (5,10,20):
    for i in range(200):
        for m in M: rows.append(dict(setting='tmp'))or rows.pop()
        acc={m:[] for m in M}
        for co in ('China','Denmark','Germany'):
            d=p[p.unit==co]
            for s0 in d.study.unique():
                te=d[d.study==s0];po=d[d.study!=s0]
                if len(po)<k: continue
                q=po.sample(k,random_state=int(rng.integers(1<<31)));
                for m in M:
                    s,b=loo(q.y.values,q.point_sel.values,m);ce=np.full(len(te),b) if m==M[2] else te.point_sel.values+b
                    cv,w=iv(ce,qh(s),te.y.values);acc[m].append(pd.DataFrame(dict(co=co,cv=cv,w=w,e=np.abs(te.y.values-ce),t=te.y.values>45)))
        for m in M:
            a=pd.concat(acc[m]);rows.append(dict(setting='Held-out countries',k=k,method=m,draw=i,coverage=a.cv.mean(),coverage_thermo=a.cv[a.t].mean(),coverage_meso=a.cv[~a.t].mean(),width=a.w.mean(),MAE=a.e.mean(),MAE_thermo=a.e[a.t].mean()))
R=pd.DataFrame(rows);A=R.groupby(['setting','k','method']).agg(coverage=('coverage','mean'),cov_p05=('coverage',lambda x:np.percentile(x,5)),cov_p95=('coverage',lambda x:np.percentile(x,95)),coverage_thermo=('coverage_thermo','mean'),coverage_meso=('coverage_meso','mean'),width=('width','mean'),MAE=('MAE','mean'),MAE_thermo=('MAE_thermo','mean')).reset_index()
import os;O='results/kshot_constant_baseline';os.makedirs(O,exist_ok=True);A.to_csv(O+'/kshot_constant_summary.csv',index=False);pd.set_option('display.width',200);print(A.round(3).to_string())
