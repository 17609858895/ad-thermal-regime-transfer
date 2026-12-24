"""Screening of the thermal regime with two classes (thermophilic, above 45 C, against all cooler samples), the definition used in
all later analyses. Same feature sets, learners and folds as 02_quick_scan.py and 02b_scan_leave_one_study_out.py.
Usage: python 32_two_class_screen.py [n_jobs]"""
import os,sys
for v in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ[v]="1"
from pathlib import Path
import numpy as np,pandas as pd,warnings
from joblib import Parallel,delayed
from sklearn.model_selection import LeaveOneGroupOut,StratifiedKFold,cross_val_predict
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[1]
ns={"__file__":str(ROOT/"scripts"/"02_quick_scan.py"),"__name__":"scan"}
exec(compile((ROOT/"scripts"/"02_quick_scan.py").read_text(encoding="utf-8").split("def run_one")[0],"02_quick_scan","exec"),ns)
meta,FS,models=ns["meta"],ns["FS"],ns["models"]
ok=meta.temp_regime.notna().values;y=np.where(meta.temp_regime[ok]=="Thermophilic","Thermophilic","Cooler");g=meta.loc[ok,"study"].values
def one(f,m,cv):
    X=FS[f].values[ok]
    if cv=="random": p=cross_val_predict(models("clf")[m],X,y,cv=StratifiedKFold(5,shuffle=True,random_state=0),n_jobs=1)
    else:
        p=np.empty(len(y),dtype=object)
        for tr,te in LeaveOneGroupOut().split(X,y,g): p[te]=models("clf")[m].fit(X[tr],y[tr]).predict(X[te])
    return dict(target="regime2",n=len(y),n_study=len(set(g)),features=f,cv=cv,model=m,BAcc=balanced_accuracy_score(y,p.astype(str)))
if __name__=="__main__":
    n=int(sys.argv[1]) if len(sys.argv)>1 else 3
    r=pd.DataFrame(Parallel(n_jobs=n)(delayed(one)(f,m,c) for f in FS for m in models("clf") for c in ("random","LOSO")))
    r.to_csv(ROOT/"results/00_quick_scan/two_class_regime.csv",index=False)
    print(r.n.iloc[0],r.n_study.iloc[0]);print(r.pivot_table(index="features",columns=["cv","model"],values="BAcc").round(3).to_string());print(r.groupby("cv").BAcc.agg(["max","mean"]).round(3))
