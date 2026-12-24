"""Transferability scan with strict leave-one-study-out validation (one study per fold) for eight digester variables.
Same targets, feature sets and learners as 02_quick_scan.py; random 5-fold is reused from that run.
Usage: python 02b_scan_leave_one_study_out.py [n_jobs]"""
import os,sys
for v in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ[v]="1"
from pathlib import Path
import numpy as np,pandas as pd,warnings
from joblib import Parallel,delayed
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score,balanced_accuracy_score
warnings.filterwarnings("ignore")
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
src=(ROOT/"scripts"/"02_quick_scan.py").read_text(encoding="utf-8").split('def run_one')[0]
ns={"__file__":str(ROOT/"scripts"/"02_quick_scan.py"),"__name__":"scan"}
exec(compile(src,"02_quick_scan","exec"),ns)
meta,FS,TARGETS,models=ns["meta"],ns["FS"],ns["TARGETS"],ns["models"]
def one(t,kind,f,m):
    y=meta[t];ok=y.notna().values;yv=y[ok].values;g=meta.loc[ok,"study"].values;X=FS[f].values[ok]
    p=np.empty(len(yv),dtype=float if kind=="reg" else object)
    for tr,te in LeaveOneGroupOut().split(X,yv,g):
        p[te]=models(kind)[m].fit(X[tr],yv[tr]).predict(X[te])
    if kind=="reg":
        s=dict(R2=r2_score(yv,p),MAE=float(np.abs(yv-p).mean()))
        # baseline that a study-held-out constant reaches
    else:
        s=dict(BAcc=balanced_accuracy_score(yv.astype(str),p.astype(str)),n_class=len(set(yv)))
    return dict(target=t,n=int(ok.sum()),n_study=len(set(g)),features=f,cv="LOSO",model=m,**s),pd.DataFrame(dict(target=t,features=f,model=m,sample=meta.loc[ok,"sample"].values,study=g,y=yv.astype(str),p=p.astype(str)))
if __name__=="__main__":
    n=int(sys.argv[1]) if len(sys.argv)>1 else 3
    jobs=[(t,k,f,m) for t,k in TARGETS.items() for f in FS for m in models(k)]
    out=Parallel(n_jobs=n,verbose=5)(delayed(one)(*j) for j in jobs)
    O=ROOT/"results"/"00_quick_scan"
    pd.DataFrame([o[0] for o in out]).to_csv(O/"scan_leave_one_study_out.csv",index=False)
    pd.concat([o[1] for o in out]).to_csv(O/"scan_leave_one_study_out_predictions.csv.gz",index=False)
