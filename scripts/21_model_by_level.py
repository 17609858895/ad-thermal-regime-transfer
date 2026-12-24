"""Which part of the pipeline limits transfer? Regime classifiers crossed with feature sets and held-out levels.
Models: L2 logistic regression, LightGBM gate of the locked protocol, the same gate with balanced class weights.
Temperature: LightGBM point model, ridge regression, and a two-value rule (called regime -> median training temperature of that regime)."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd,lightgbm as lgb,warnings;warnings.filterwarnings('ignore')
from importlib import import_module
Q=import_module('20_genus_ratio_rule');from common import concat
from sklearn.linear_model import LogisticRegression,RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,balanced_accuracy_score as BA,r2_score
from joblib import Parallel,delayed
v,ok,y,z,st,U=Q.v,Q.ok,Q.y,Q.z,Q.st,Q.U
X121=concat(v,["ARC","ARCRAW","FUN","DIV","FAM"]).values[ok].astype(float)
a=concat(v,["ARC","ARCRAW"]);a=a[[c for c in a if c.startswith(('clr_','raw_'))]];X24=a.values[ok].astype(float);clr=a[[c for c in a if c.startswith('clr_')]].values[ok]
BASE=dict(learning_rate=.03,subsample=.8,subsample_freq=1,n_jobs=1,verbose=-1,random_state=0)
gate=lambda w=None:lgb.LGBMClassifier(n_estimators=300,num_leaves=15,min_child_samples=8,colsample_bytree=.7,class_weight=w,**BASE)
logit=lambda w='balanced':make_pipeline(StandardScaler(),LogisticRegression(C=.3,class_weight=w,max_iter=5000))
C3=lambda:lgb.LGBMRegressor(n_estimators=400,num_leaves=15,min_child_samples=15,reg_lambda=2.,colsample_bytree=.5,extra_trees=True,**BASE)
ridge=lambda:make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-2,3,11)))
CL={'Logistic':logit,'Logistic, unweighted':lambda:logit(None),'Boosted trees':gate,'Boosted trees, balanced':lambda:gate('balanced')}
FX={'12 genera':X24,'All features':X121,'12 genera, CLR':clr}
def job(lev,u,fn,X,mn,mk,kind):
    te=u;o=np.zeros(len(y))
    for s in np.unique(te):
        i=te==s;m=mk().fit(X[~i],z[~i] if kind=='c' else y[~i]);o[i]=m.predict_proba(X[i])[:,1] if kind=='c' else m.predict(X[i])
    return lev,fn,mn,kind,o
J=[(l,u,fn,X,mn,mk,'c') for l,u in U.items() for fn,X in FX.items() for mn,mk in CL.items()]+[(l,u,fn,X,mn,mk,'r') for l,u in U.items() for fn,X in FX.items() for mn,mk in dict(Ridge=ridge,LightGBM=C3).items()]
R=Parallel(n_jobs=2)(delayed(job)(*j) for j in J)
sid=[np.flatnonzero(st==x) for x in np.unique(st)];rng=np.random.default_rng(0);B=[np.concatenate([sid[i] for i in rng.integers(0,len(sid),len(sid))]) for _ in range(1000)];B=[b for b in B if 0<z[b].sum()<len(b)]
ci=lambda f:np.percentile([f(b) for b in B],[2.5,97.5])
rows=[];pred=[];tv=[]
for lev,fn,mn,k,o in R:
    if k=='c':
        p=(o>=.5).astype(int);l,h=ci(lambda b:roc_auc_score(z[b],o[b]));l2,h2=ci(lambda b:BA(z[b],p[b]))
        rows.append(dict(level=lev,features=fn,model=mn,AUC=roc_auc_score(z,o),AUC_lo=l,AUC_hi=h,BAcc=BA(z,p),BAcc_lo=l2,BAcc_hi=h2,sens=p[z==1].mean(),spec=1-p[z==0].mean()))
        q=np.zeros(len(y));u=U[lev]
        for s in np.unique(u):
            i=u==s;q[i]=np.where(p[i]==1,np.median(y[~i][z[~i]==1]),np.median(y[~i][z[~i]==0]))
        o2,mn2=q,'Regime median, '+mn
    else: o2,mn2=o,mn
    l,h=ci(lambda b:r2_score(y[b],o2[b]));M=(y>25)&(y<=45);T=y>45
    tv.append(dict(level=lev,features=fn,model=mn2,R2=r2_score(y,o2),R2_lo=l,R2_hi=h,MAE=np.abs(y-o2).mean(),r_meso=np.corrcoef(y[M],o2[M])[0,1],r_thermo=np.corrcoef(y[T],o2[T])[0,1],MAE_low=np.abs(y-o2)[y<=25].mean(),MAE_meso=np.abs(y-o2)[M].mean(),MAE_thermo=np.abs(y-o2)[T].mean()))
    pred.append(pd.DataFrame(dict(level=lev,features=fn,model=mn,kind=k,sample=Q.m['sample'],study=st,y=y,score=o)))
import os;O='results/model_by_level';os.makedirs(O,exist_ok=True);pd.set_option('display.width',220)
A=pd.DataFrame(rows);A.to_csv(O+'/regime_classifiers.csv',index=False);print(A.round(3).to_string())
A=pd.DataFrame(tv);A.to_csv(O+'/temperature_predictors.csv',index=False);print(A.round(3).to_string());pd.concat(pred).to_csv(O+'/predictions.csv.gz',index=False)
# external: same models fitted once
D=pd.read_csv('results/external_MiDAS5/genus_percent_by_digester.csv').merge(pd.read_csv('results/external_MiDAS5/external_digester_predictions.csv'),on=['AD','region'])
g=Q.GEN;L=lambda P:(lambda l:l-l.mean(1,keepdims=True))(np.log(P+.01))
f=logit().fit(clr,z);f2=ridge().fit(clr,y);c,_=Q.cutfit(Q.R[:,Q.PAIR.index(('Methanobacterium','Methanothermobacter'))]*-1,z)
for r in ('V35','V4'):
    d=D[(D.region==r)&D.Temperature.notna()&D.Temperature_range.notna()];yy=d.Temperature.values;zz=yy>45;Pm=d[g].values
    s=np.log(d.Methanothermobacter+.01)-np.log(d.Methanobacterium+.01);call=(s>=c).values
    E={'LightGBM point':d.point.values,'Ridge CLR':f2.predict(L(Pm)),'Regime median, two-genus rule':np.where(call,np.median(y[z==1]),np.median(y[z==0])),'Regime median, gate':np.where(d.p_thermo>=.5,np.median(y[z==1]),np.median(y[z==0])),'Constant 37':np.full(len(yy),37.)}
    for k,e in E.items(): print(r,k,'MAE %.2f bias %.2f R2 %.2f MAE thermo %.2f'%(np.abs(yy-e).mean(),(e-yy).mean(),r2_score(yy,e),np.abs(yy-e)[zz].mean()))
