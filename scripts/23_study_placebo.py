"""Placebo for the adjusted regime effects that keeps the study structure: whole-study regime vectors are reassigned among studies,
so samples of one study stay together (the original placebo permuted single samples and is too narrow for clustered data)."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
src=Path('scripts/05_dml_temperature.py').read_text(encoding='utf-8').split('def group_folds')[0]
ns={'__name__':'dml'};exec(compile(src,'dml','exec'),ns)
Y,T,W,g=ns['Y'].values,ns['T'],ns['W'],ns['groups'];names=list(ns['Y'].columns);n=len(T)
us=np.unique(g);ix=[np.flatnonzero(g==s) for s in us];share=np.array([T[i].mean() for i in ix])
folds=[]
rng=np.random.default_rng(0);fid=dict(zip(us,rng.permutation(np.arange(len(us))%5)));f=np.array([fid[x] for x in g])
my=np.zeros_like(Y)
for j in range(5):
    tr,te=f!=j,f==j;my[te]=RandomForestRegressor(200,min_samples_leaf=3,max_features=.5,random_state=0,n_jobs=2).fit(W[tr],Y[tr]).predict(W[te])
U=Y-my
def theta(t):
    e=np.zeros(n)
    for j in range(5):
        tr,te=f!=j,f==j
        e[te]=t[tr].mean() if t[tr].min()==t[tr].max() else RandomForestClassifier(100,min_samples_leaf=3,random_state=0,n_jobs=2).fit(W[tr],t[tr]).predict_proba(W[te])[:,1]
    v=t-np.clip(e,.02,.98);return (v[:,None]*U).sum(0)/(v*v).sum()
obs=theta(T);B=[]
for b in range(300):
    r=np.random.default_rng(5000+b);p=r.permutation(len(us));t=np.zeros(n,int)
    for i,k in zip(ix,p):
        m=int(round(share[k]*len(i)));t[r.permutation(i)[:m]]=1
    B.append(theta(t))
B=np.array(B);d=pd.read_csv('results/dml_temperature/dml_ate.csv').set_index('outcome')
R=pd.DataFrame(dict(outcome=names,effect_one_split=obs,effect_main=d.loc[names,'ATE_PLR'].values,sample_placebo_sd=d.loc[names,'placebo_sd'].values,study_placebo_mean=B.mean(0),study_placebo_sd=B.std(0),lo=np.percentile(B,2.5,0),hi=np.percentile(B,97.5,0),p_study=((np.abs(B)>=np.abs(obs)).sum(0)+1)/(len(B)+1)))
from statsmodels.stats.multitest import multipletests
R['q_study']=multipletests(R.p_study,method='fdr_bh')[1];R.to_csv('results/dml_temperature/study_level_placebo.csv',index=False);pd.set_option('display.width',200);print(R.round(3).to_string())
