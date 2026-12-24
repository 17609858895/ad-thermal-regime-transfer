"""One genus instead of a ratio: share of Methanothermobacter or Methanothrix as a marker of the regime, with the cut-off taken from the
training units (metagenomes) and applied to withheld units and to the MiDAS 5 digesters. Also the accuracy within the six studies that
contain both regimes."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd
from importlib import import_module
from sklearn.metrics import roc_auc_score as auc,balanced_accuracy_score as BA
Q=import_module('20_genus_ratio_rule');z,G=Q.z,Q.G;A,B,C='Methanothermobacter','Methanothrix','Methanobacterium';lg=lambda x:np.log(x+.01)
F={'Ratio':lambda g:lg(g[A])-lg(g[B]),A+' alone':lambda g:lg(g[A]),B+' alone':lambda g:-lg(g[B]),A+' / '+C:lambda g:lg(g[A])-lg(g[C]),'Methanoculleus / '+B:lambda g:lg(g['Methanoculleus'])-lg(g[B])}   # the last two for the metagenomes only
D=pd.read_csv('results/external_MiDAS5/genus_percent_by_digester.csv').merge(pd.read_csv('results/external_MiDAS5/external_digester_predictions.csv'),on=['AD','region']);D=D[D.Temperature_range.isin(['Mesophilic','Thermophilic'])]
md=pd.read_csv('external/MiDAS5/extracted/DataS1_AD_metadata_231220.txt',sep='\t',encoding='latin1');md['AD']=md.SampleID.str.rsplit('-',n=1).str[0];D=D.drop(columns=[c for c in ['City'] if c in D]).merge(md.drop_duplicates('AD')[['AD','City']],on='AD',how='left')
rng=np.random.default_rng(1);R=[];P={}
def boot(f,u,n=2000,rng=rng):
    ix=[np.flatnonzero(u==k) for k in np.unique(u)];o=[]
    for _ in range(n):
        i=np.concatenate([ix[j] for j in rng.integers(0,len(ix),len(ix))]);v=f(i)
        if v is not None:o.append(v)
    return np.percentile(o,[2.5,97.5])
for k,f in F.items():
    s=f(G).values;al,ah=boot(lambda i:auc(z[i],s[i]) if 0<z[i].sum()<len(i) else None,Q.st,1000,np.random.default_rng(2))
    for lev,u in Q.U.items():
        c=np.zeros(len(z))
        for v in np.unique(u): i=u==v;c[i]=Q.cutfit(s[~i],z[~i])[0]
        h=(s>=c).astype(int);P[k,lev]=h;lo,hi=boot(lambda i:BA(z[i],h[i]) if 0<z[i].sum()<len(i) else None,Q.st,1000);R.append(dict(marker=k,data='Metagenomes, withheld '+lev,AUC=auc(z,s),AUC_lo=al,AUC_hi=ah,BAcc=BA(z,h),lo=lo,hi=hi,thermo=f'{h[z==1].sum()}/{z.sum()}',meso=f'{(1-h[z==0]).sum()}/{(z==0).sum()}'))
    if ' / ' in k: continue
    cut=Q.cutfit(s,z)[0]
    for r in ('V35','V4'):
        d=D[D.region==r];t=(d.Temperature_range=='Thermophilic').astype(int).values;x=f(d).values;h=(x>=cut).astype(int);P[k,r]=h
        ok=lambda i:0<t[i].sum()<len(i);u=d.City.astype(str).values;lo,hi=boot(lambda i:BA(t[i],h[i]) if ok(i) else None,u,1000);al,ah=boot(lambda i:auc(t[i],x[i]) if ok(i) else None,u,1000)
        R.append(dict(marker=k,data='MiDAS 5 '+r,AUC=auc(t,x),AUC_lo=al,AUC_hi=ah,BAcc=BA(t,h),lo=lo,hi=hi,thermo=f'{h[t==1].sum()}/{t.sum()}',meso=f'{(1-h[t==0]).sum()}/{(t==0).sum()}',cut=cut))
R=pd.DataFrame(R);R.to_csv('results/genus_ratio_rule/single_genus.csv',index=False);print(R.round(3).to_string())
# within the studies with both regimes
pr=pd.read_csv('results/genus_ratio_rule/internal_rule_predictions.csv');pr=pr[(pr.level=='study')&pr.rule.isin(['logistic_12','gate_12','gate_121'])]
b=[s for s in np.unique(Q.st) if 0<z[Q.st==s].mean()<1];i=np.isin(Q.st,b);print('mixed',b,i.sum(),z[i].sum())
W=[]
for k in list(F)[:3]: W.append(dict(marker=k,n=int(i.sum()),n_thermo=int(z[i].sum()),BAcc=BA(z[i],P[k,'study'][i]),thermo_correct=int(P[k,'study'][i&(z==1)].sum()),meso_correct=int((1-P[k,'study'][i&(z==0)]).sum())))
for r,d in pr[pr.study.isin(b)].groupby('rule'): W.append(dict(marker={'logistic_12':'Logistic regression, 12 genera','gate_12':'Boosted trees, 12 genera','gate_121':'Boosted trees, 121 features'}[r],n=len(d),n_thermo=int(d.z.sum()),BAcc=BA(d.z,d.pred),thermo_correct=int(d.pred[d.z==1].sum()),meso_correct=int((1-d.pred[d.z==0]).sum())))
pd.DataFrame(W).to_csv('results/genus_ratio_rule/mixed_studies.csv',index=False)   # script 33 adds the classifiers with balanced class weights
print(pd.DataFrame(W).round(3).to_string())
