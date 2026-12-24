"""Does any predictor resolve temperature inside a regime? Pearson correlation and R2 within <=25, 25-45 and >45 C for the locked
models (study bootstrap), and temperature error of simple baselines on the MiDAS 5 digesters (one fit on all Centurion samples)."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd
from importlib import import_module
from sklearn.metrics import r2_score
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
O='results/within_regime';os.makedirs(O,exist_ok=True);rows=[]
BIN=[('All',lambda y:y>-1),('<=25 C',lambda y:y<=25),('25-45 C',lambda y:(y>25)&(y<=45)),('>45 C',lambda y:y>45)]
for f,k in (('All features','locked_v1_AGG'),('12 genera','locked_v1_ARC16S')):
    d=pd.read_csv(f'results/{k}/loso_predictions.csv');rng=np.random.default_rng(0)
    for lab,fn in BIN:
        e=d[fn(d.y)];y,p=e.y.values,e.point_sel.values;cl=[np.flatnonzero(e.study==s) for s in e.study.unique()];b=[]
        for _ in range(2000):
            i=np.concatenate([cl[j] for j in rng.integers(0,len(cl),len(cl))])
            if y[i].std()>0 and p[i].std()>0: b.append(np.corrcoef(y[i],p[i])[0,1])
        w=e.groupby('study').filter(lambda g:g.y.nunique()>1)
        rows.append(dict(features=f,range=lab,n=len(e),n_studies=e.study.nunique(),r=np.corrcoef(y,p)[0,1],r_lo=np.percentile(b,2.5),r_hi=np.percentile(b,97.5),R2=r2_score(y,p),MAE=np.abs(y-p).mean(),sd_observed=y.std(),MAE_range_median=np.abs(y-np.median(y)).mean(),bias=(p-y).mean()))
A=pd.DataFrame(rows);A.to_csv(O+'/within_regime_skill.csv',index=False)
Q=import_module('20_genus_ratio_rule');y,z,G=Q.y,Q.z,Q.G
D=pd.read_csv('results/external_MiDAS5/genus_percent_by_digester.csv').merge(pd.read_csv('results/external_MiDAS5/external_digester_predictions.csv'),on=['AD','region'])
L=lambda P:(lambda l:l-l.mean(1,keepdims=True))(np.log(P+.01));rg=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-2,3,11))).fit(L(G.values),y)
rat=lambda d:(np.log(d.Methanothermobacter+.01)-np.log(d.Methanothrix+.01)).values;c=Q.cutfit(rat(G),z)[0];hi,lo=np.median(y[z==1]),np.median(y[z==0]);rows=[]
for r in ('V35','V4'):
    d=D[(D.region==r)&D.Temperature.notna()&D.Temperature_range.notna()];t=d.Temperature.values;h=t>45;m=(t>25)&~h
    E={'Boosted trees, 12 genera':d.point.values,'Boosted trees, mean bias removed':d.point.values-(d.point.values-t).mean(),'Ridge, 12 genera':rg.predict(L(d[Q.GEN].values)),'Two-genus rule, regime median':np.where(rat(d)>=c,hi,lo),'Gate, regime median':np.where(d.p_thermo>=.5,hi,lo),'Constant, training median of mesophilic samples':np.full(len(t),lo),'Constant, local median':np.full(len(t),np.median(t))}
    for k,e in E.items(): rows.append(dict(region=r,n=len(t),n_thermo=h.sum(),predictor=k,MAE=np.abs(e-t).mean(),MAE_meso=np.abs(e-t)[~h].mean(),MAE_thermo=np.abs(e-t)[h].mean(),bias=(e-t).mean(),R2=r2_score(t,e),r_25_45=np.corrcoef(t[m],e[m])[0,1] if e[m].std()>0 else np.nan))
B=pd.DataFrame(rows);B.to_csv(O+'/external_temperature_baselines.csv',index=False);print(lo,hi,c,np.exp(c))
pd.set_option('display.width',250,'display.max_columns',40);print(A.round(3).to_string());print(B.round(2).to_string())
