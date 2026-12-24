"""Is plant scale recognised from diversity once the largest, deeply sequenced full-scale study is left out, and how far does sequencing depth alone go?"""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd,lightgbm as lgb
from common import load
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.pipeline import make_pipeline;from sklearn.preprocessing import StandardScaler;from sklearn.linear_model import LogisticRegression;from sklearn.ensemble import RandomForestClassifier
m,V=load();print({k:v.shape for k,v in V.items()})
y=(m['scale']=='Full').astype(int).values;g=m.study.values;D=np.asarray(V['DIV'],float);A=np.asarray(V['ARC'],float);dep=np.log10(m.reads_R1.values)[:,None];big=g=='Ma_2021'
M={'Logistic':lambda:make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=2000)),'Random forest':lambda:RandomForestClassifier(100,min_samples_leaf=3,class_weight='balanced',n_jobs=1,random_state=0),'LightGBM':lambda:lgb.LGBMClassifier(n_estimators=200,num_leaves=15,learning_rate=.05,class_weight='balanced',verbose=-1,n_jobs=1,random_state=0)}
R=[]
for lab,keep in [('All studies',np.ones(len(y),bool)),('Without the largest full-scale study',~big)]:
    for fn,X in [('Diversity',D),('Sequencing depth',dep),('Diversity and depth',np.hstack([D,dep])),('Archaea',A)]:
        for mn,mk in M.items():
            p=np.zeros(len(y),int)
            for s in np.unique(g[keep]):
                te=keep&(g==s);tr=keep&~te;p[te]=mk().fit(X[tr],y[tr]).predict(X[te])
            R.append(dict(data=lab,features=fn,model=mn,n=int(keep.sum()),full=int(y[keep].sum()),BAcc=BA(y[keep],p[keep]),sens=p[keep&(y==1)].mean(),spec=1-p[keep&(y==0)].mean()))
R=pd.DataFrame(R);R.to_csv('results/00_quick_scan/scale_depth_check.csv',index=False,encoding='utf-8');print(R.round(2).to_string())
