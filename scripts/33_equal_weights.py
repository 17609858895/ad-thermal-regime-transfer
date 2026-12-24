"""Classifiers compared at equal class weights: paired differences between withheld units, the class-weighted boosted trees on the
MiDAS 5 digesters, sensitivity at the number of false positives of the genus ratio, and decisions with an undetermined class."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd,lightgbm as lgb
from sklearn.metrics import roc_auc_score as A,balanced_accuracy_score as BA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
pd.set_option('display.width',250,'display.max_columns',40);O='results/model_by_level/'
S=pd.read_csv(O+'predictions.csv.gz');t=[]
for lev in ('study','country','continent'):
    a=S[(S.level==lev)&(S.kind=='c')].pivot_table(index=['sample','study','y'],columns=['features','model'],values='score').reset_index();z=(a.y>45).astype(int).values;c=[np.flatnonzero(a['study'].values==u) for u in a['study'].unique()]
    x=a[('12 genera, CLR','Logistic')].values;r=np.random.default_rng(2);B=[np.concatenate([c[j] for j in r.integers(0,len(c),len(c))]) for _ in range(1000)];B=[i for i in B if 0<z[i].sum()<len(i)]
    for lab,k in (('Boosted trees, 121 features',('All features','Boosted trees, balanced')),('Boosted trees, 12 genera',('12 genera','Boosted trees, balanced')),('Logistic regression, 121 features',('All features','Logistic'))):
        w=a[k].values;q=[A(z[i],x[i])-A(z[i],w[i]) for i in B];q2=[BA(z[i],x[i]>=.5)-BA(z[i],w[i]>=.5) for i in B]
        t.append(dict(level=lev,comparison=lab,dAUC=A(z,x)-A(z,w),dAUC_lo=np.percentile(q,2.5),dAUC_hi=np.percentile(q,97.5),dBAcc=BA(z,x>=.5)-BA(z,w>=.5),dBAcc_lo=np.percentile(q2,2.5),dBAcc_hi=np.percentile(q2,97.5)))
T=pd.DataFrame(t);T.to_csv(O+'paired_differences_equal_weights.csv',index=False);print(T.round(3).to_string())
m=pd.read_csv('data_processed/meta.csv');a=pd.read_csv('data_processed/X_arc.csv');d=m.merge(a,on='sample');d=d[d.temp_C.notna()];G=[c for c in a if c.startswith('Methano')]
def f(P):
    L=np.log(P.clip(lower=0)+.01);return pd.concat([L.sub(L.mean(axis=1),axis=0).add_prefix('clr_'),np.log1p(P.clip(lower=0)).add_prefix('raw_')],axis=1)
tr=lambda w:lgb.LGBMClassifier(n_estimators=300,num_leaves=15,min_child_samples=8,colsample_bytree=.7,learning_rate=.03,subsample=.8,subsample_freq=1,n_jobs=1,verbose=-1,random_state=0,class_weight=w)
y=(d.temp_C>45).astype(int).values;X=f(d[G]);E=pd.read_csv('results/external_MiDAS5/external_digester_predictions.csv').merge(pd.read_csv('results/external_MiDAS5/genus_percent_by_digester.csv'),on=['AD','region']);E=E[E.Temperature_range.notna()].reset_index(drop=True)
F=f(E[G]);C=[c for c in X if c.startswith('clr_')];lg=lambda w:make_pipeline(StandardScaler(),LogisticRegression(C=.3,class_weight=w,max_iter=5000))
E['trees, balanced']=tr('balanced').fit(X,y).predict_proba(F)[:,1];E['trees, unweighted']=E.p_thermo;E['logistic, balanced']=lg('balanced').fit(X[C],y).predict_proba(F[C])[:,1];E['logistic, unweighted']=lg(None).fit(X[C],y).predict_proba(F[C])[:,1]
E['L']=np.log((E.Methanothermobacter+.01)/(E.Methanothrix+.01));cut=pd.read_csv('results/genus_ratio_rule/external_rules.csv').query("region=='V35' and rule=='ratio_fixed'").cut.iloc[0]
E['share']=E.Methanothermobacter+E.Methanothrix;rows=[]
for reg in ('V35','V4'):
    e=E[E.region==reg];z=(e.Temperature_range=='Thermophilic').values;fp=int((e.L[~z]>=cut).sum())
    for k in ('trees, balanced','trees, unweighted','logistic, balanced','logistic, unweighted'):
        s=e[k].values;v=np.sort(s[~z])[::-1];thr=v[fp];need=next(n for n in range(len(v)) if (s[z]>v[n]).sum()>=(e.L[z]>=cut).sum())
        rows.append(dict(region=reg,classifier=k,AUC=A(z,s),BAcc=BA(z,s>=.5),TP=int((s[z]>=.5).sum()),TN=int((s[~z]<.5).sum()),FP_ratio=fp,TP_at_FP_of_ratio=int((s[z]>thr).sum()),FP_at_TP_of_ratio=need))
R=pd.DataFrame(rows);R.to_csv('results/genus_ratio_rule/external_class_weights.csv',index=False);print(R.round(3).to_string())
u=[]
for reg in ('V35','V4'):
    e=E[E.region==reg]
    for w,h in (('Thermophilic',True),('Mesophilic',False)):
        q=e[e.Temperature_range==w];ok=q.share>=5;c=(q.L>=cut)==h;u.append(dict(region=reg,reported=w,n=len(q),correct=int((ok&c).sum()),wrong=int((ok&~c).sum()),undetermined=int((~ok).sum())))
p=d[G];L=np.log((p.Methanothermobacter+.01)/(p.Methanothrix+.01));ok=(p.Methanothermobacter+p.Methanothrix)>=5
for w,h in (('Thermophilic',1),('Cooler',0)):
    i=y==h;c=((L>=cut)==(h==1));u.append(dict(region='Metagenomes',reported=w,n=int(i.sum()),correct=int((ok&c)[i].sum()),wrong=int((ok&~c)[i].sum()),undetermined=int((~ok)[i].sum())))
U=pd.DataFrame(u);U.to_csv('results/genus_ratio_rule/three_way_decision.csv',index=False);print(U.to_string())
# error in degrees by regime and by the share of Methanothrix
e=E[(E.region=='V35')&E.Temperature.notna()].copy();e['error']=e.point-e.Temperature;e['share_Mtx']=pd.cut(e.Methanothrix,[-1,10,40,101],right=False,labels=['<10%','10-40%','>=40%'])
W=e.groupby(['Temperature_range','share_Mtx'],observed=True).error.agg(['size','mean','median']).reset_index();W.to_csv('results/external_MiDAS5/temperature_error_by_share.csv',index=False);print(W.round(1).to_string());print(e.groupby('Temperature_range').error.mean().round(2))
q=e[e.Temperature_range=='Mesophilic'];print('r all mesophilic',len(q),np.corrcoef(q.Temperature,q.point)[0,1],'25-45',np.corrcoef(*q.loc[q.Temperature.between(25,45),['Temperature','point']].values.T)[0,1]);h=q[q.point>45];print(len(h),h.Temperature.min(),h.Temperature.max(),((h.Methanoculleus+h.Methanosarcina)>50).sum(),h.point.min())
# the six studies with both regimes, class-weighted trees added to the table written by 29_single_genus.py
P=S[(S.level=='study')&(S.kind=='c')].copy();P['z']=(P.y>45).astype(int);s=P.groupby('study').z.mean();P=P[P.study.isin(s[(s>0)&(s<1)].index)]
W=pd.read_csv('results/genus_ratio_rule/mixed_studies.csv');W=W[~W.marker.str.contains('balanced')]
for ff,lab in (('12 genera','Boosted trees, 12 genera, balanced class weights'),('All features','Boosted trees, 121 features, balanced class weights')):
    q=P[(P.features==ff)&(P.model=='Boosted trees, balanced')];c=q.score>=.5;W.loc[len(W)+10]=[lab,len(q),int(q.z.sum()),BA(q.z,c),int(c[q.z==1].sum()),int((~c)[q.z==0].sum())]
W.to_csv('results/genus_ratio_rule/mixed_studies.csv',index=False);print(W.round(3).to_string())
I=pd.read_csv('results/genus_ratio_rule/internal_rule_predictions.csv');I=I[(I.level=='study')&(I.rule=='ratio_fixed')&I.study.isin(P.study.unique())];w=I[I.pred!=I.z];print(w.groupby(['study','z']).size(),I.groupby(['study','z']).size())
for k in ('logistic_12',):
    J=pd.read_csv('results/genus_ratio_rule/internal_rule_predictions.csv');J=J[(J.level=='study')&(J.rule==k)&J.study.isin(P.study.unique())];print(k,J[J.pred!=J.z].groupby(['study','z']).size())
