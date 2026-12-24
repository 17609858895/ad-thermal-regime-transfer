"""Contribution of each genus (SHAP, log-odds) to the boosted-tree probability of the 16 thermophilic MiDAS 5 digesters."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd,lightgbm as lgb
m=pd.read_csv('data_processed/meta.csv');a=pd.read_csv('data_processed/X_arc.csv');d=m.merge(a,on='sample');d=d[d.temp_C.notna()];G=[c for c in a if c.startswith('Methano')]
def f(P):
    L=np.log(P.clip(lower=0)+.01);return pd.concat([L.sub(L.mean(axis=1),axis=0).add_prefix('clr_'),np.log1p(P.clip(lower=0)).add_prefix('raw_')],axis=1)
c=lgb.LGBMClassifier(n_estimators=300,num_leaves=15,min_child_samples=8,colsample_bytree=.7,learning_rate=.03,subsample=.8,subsample_freq=1,n_jobs=1,verbose=-1,random_state=0).fit(f(d[G]),(d.temp_C>45).astype(int))
e=pd.read_csv('results/external_MiDAS5/external_digester_predictions.csv').merge(pd.read_csv('results/external_MiDAS5/genus_percent_by_digester.csv'),on=['AD','region']);e=e[(e.region=='V35')&(e.Temperature_range=='Thermophilic')].reset_index(drop=True)
X=f(e[G]);s=c.booster_.predict(X,pred_contrib=True);p=c.predict_proba(X)[:,1];assert np.corrcoef(p,e.p_thermo)[0,1]>.999 and ((p>=.5)==(e.p_thermo>=.5)).all()
S=pd.DataFrame(s[:,:-1],columns=[q[4:] for q in X.columns]).T.groupby(level=0).sum().T
o=pd.concat([e[['AD','Methanothermobacter','Methanothrix','p_thermo']],pd.Series(s[:,-1],name='intercept'),S.add_prefix('contribution_')],axis=1).sort_values('p_thermo');o.round(3).to_csv('results/genus_ratio_rule/external_contributions.csv',index=False);print(o.round(2).iloc[:9].T.to_string())
