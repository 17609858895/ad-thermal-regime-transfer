"""Simple marker rules against the locked LightGBM gate.
Every pairwise log-ratio of the 12 archaeal genera (66 pairs) is a candidate. Pair, direction and cut-off are chosen on the
training units only (largest mean study-weighted balanced accuracy), then applied to the held-out study, country or continent and,
after one fit on all labelled Centurion samples, to the MiDAS 5 digesters. No MiDAS label is used for any choice."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import itertools,json
import numpy as np,pandas as pd
from common import load
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,balanced_accuracy_score as BA
EPS=.01
meta,v=load();raw=np.expm1(v['ARCRAW']);raw.columns=[c[4:] for c in raw];ok=meta.temp_C.notna().values
m=meta[ok].reset_index(drop=True);G=raw[ok].reset_index(drop=True).clip(lower=0).round(2);GEN=list(G)
y=m.temp_C.values;z=(y>45).astype(int);st=m.study.values
CONT={"China":"Asia","Japan":"Asia","Canada":"Americas","Brazil":"Americas"}
U=dict(study=st,country=m.country.values,continent=m.country.map(lambda c:CONT.get(c,"Europe")).values)
PAIR=list(itertools.combinations(GEN,2));L=np.log(G.values+EPS);ix={g:i for i,g in enumerate(GEN)}
R=np.column_stack([L[:,ix[a]]-L[:,ix[b]] for a,b in PAIR])
def cutfit(s,z):
    """Youden cut-off; midpoint of the best plateau."""
    o=np.argsort(s,kind='stable');s0,z0=s[o],z[o];P,N=z.sum(),len(z)-z.sum()
    tp=P-np.r_[0,np.cumsum(z0)];fp=N-np.r_[0,np.cumsum(1-z0)];b=(tp/P+1-fp/N)/2
    c=np.r_[s0[0]-1,(s0[:-1]+s0[1:])/2,s0[-1]+1];ok=np.r_[True,s0[1:]>s0[:-1],True];b=np.where(ok,b,-1);j=np.flatnonzero(np.isclose(b,b.max()));return float(np.median(c[j])),float(b.max())
def choose(tr):
    best=None
    for j,(a,b) in enumerate(PAIR):
        for sg in (1,-1):
            c,q=cutfit(sg*R[tr,j],z[tr])
            au=roc_auc_score(z[tr],sg*R[tr,j])
            if best is None or (round(q,6),au)>best[0]: best=((round(q,6),au),j,sg,c)
    return best
FIX=PAIR.index(('Methanothermobacter','Methanothrix'))
clr=(L-L.mean(1,keepdims=True))
lr=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.3,class_weight='balanced',max_iter=5000))
if __name__=='__main__':
    rows=[];preds=[];sel=[]
    for lev,u in U.items():
        out={k:np.zeros(len(z)) for k in ('fix_s','fix_c','sel_s','sel_c','log_s','log_c')}
        for s in np.unique(u):
            te=u==s;tr=~te
            c,_=cutfit(R[tr,FIX],z[tr]);out['fix_s'][te]=R[te,FIX];out['fix_c'][te]=c
            (_,au),j,sg,c=choose(tr);out['sel_s'][te]=sg*R[te,j];out['sel_c'][te]=c;sel.append(dict(level=lev,unit=s,pair=' / '.join(PAIR[j][::sg]),cut=c,train_auc=au))
            f=lr().fit(clr[tr],z[tr]);out['log_s'][te]=f.predict_proba(clr[te])[:,1];out['log_c'][te]=.5
        d={'study':'locked_v1_AGG','country':'locked_v1_AGG_out-country_in-study','continent':'locked_v1_AGG_out-continent_in-country'}[lev]
        g=pd.read_csv(f'results/{d}/loso_predictions.csv').set_index('sample').loc[m['sample']]
        S=dict(ratio_fixed=(out['fix_s'],out['fix_c']),ratio_selected=(out['sel_s']-out['sel_c'],np.zeros(len(z))),logistic_12=(out['log_s'],out['log_c']),gate_121=(g.p_thermo_2.values,np.full(len(z),.5)))
        if lev=='study':
            g2=pd.read_csv('results/locked_v1_ARC16S/loso_predictions.csv').set_index('sample').loc[m['sample']];S['gate_12']=(g2.p_thermo_2.values,np.full(len(z),.5))
        rng=np.random.default_rng(0);us=np.unique(u if lev!='study' else st);sid=[np.flatnonzero(st==x) for x in np.unique(st)]
        bi=[np.concatenate([sid[i] for i in rng.integers(0,len(sid),len(sid))]) for _ in range(1000)]
        for k,(s,c) in S.items():
            p=(s>=c).astype(int);a=[roc_auc_score(z[i],s[i]) for i in bi if 0<z[i].sum()<len(i)];b=[BA(z[i],p[i]) for i in bi if 0<z[i].sum()<len(i)]
            rows.append(dict(level=lev,rule=k,AUC=roc_auc_score(z,s),AUC_lo=np.percentile(a,2.5),AUC_hi=np.percentile(a,97.5),BAcc=BA(z,p),BAcc_lo=np.percentile(b,2.5),BAcc_hi=np.percentile(b,97.5),sens=p[z==1].mean(),spec=1-p[z==0].mean(),study_mean_acc=pd.Series(p==z).groupby(st).mean().mean()))
            preds.append(pd.DataFrame(dict(level=lev,rule=k,sample=m['sample'],study=st,y=y,z=z,score=s,cut=c,pred=p)))
    out=pd.DataFrame(rows);pd.set_option('display.width',220);print(out.round(3).to_string())
    print(pd.DataFrame(sel).groupby(['level','pair']).size())
    import os;O='results/genus_ratio_rule';os.makedirs(O,exist_ok=True)
    out.to_csv(O+'/internal_rules.csv',index=False);pd.concat(preds).to_csv(O+'/internal_rule_predictions.csv',index=False);pd.DataFrame(sel).to_csv(O+'/selected_pairs.csv',index=False)
    # all 66 pairs, one fit on every labelled sample, then MiDAS
    D=pd.read_csv('results/external_MiDAS5/genus_percent_by_digester.csv').merge(pd.read_csv('results/external_MiDAS5/external_digester_predictions.csv'),on=['AD','region'])
    md=pd.read_csv('external/MiDAS5/extracted/DataS1_AD_metadata_231220.txt',sep='\t',encoding='latin1');md['AD']=md.SampleID.str.rsplit('-',n=1).str[0];D=D.merge(md.drop_duplicates('AD')[['AD','City']],on='AD',how='left')
    f=lr().fit(clr,z);g2=pd.read_csv('results/locked_v1_ARC16S/loso_predictions.csv').set_index('sample').loc[m['sample']]
    gc,_=cutfit(g2.p_thermo_2.values,z);best=choose(np.arange(len(z)));print('selected on all:',PAIR[best[1]],best)
    ex=[];ap=[]
    for r in ['V35','V4']:
        d=D[(D.region==r)&D.Temperature_range.notna()].reset_index(drop=True);zz=(d.Temperature_range=='Thermophilic').astype(int).values;Le=np.log(d[GEN].values+EPS);ce=Le-Le.mean(1,keepdims=True)
        S=dict(ratio_fixed=(Le[:,ix['Methanothermobacter']]-Le[:,ix['Methanothrix']],cutfit(R[:,FIX],z)[0]),
               ratio_selected=(best[2]*(Le[:,ix[PAIR[best[1]][0]]]-Le[:,ix[PAIR[best[1]][1]]]),best[3]),
               logistic_12=(f.predict_proba(ce)[:,1],.5),gate_12=(d.p_thermo.values,.5),gate_12_internal_cut=(d.p_thermo.values,gc))
        rng=np.random.default_rng(0);cl=[np.flatnonzero(d.City==x) for x in d.City.unique()];bi=[np.concatenate([cl[i] for i in rng.integers(0,len(cl),len(cl))]) for _ in range(2000)]
        for k,(s,c) in S.items():
            p=(s>=c).astype(int);a=[roc_auc_score(zz[i],s[i]) for i in bi if 0<zz[i].sum()<len(i)];b=[BA(zz[i],p[i]) for i in bi if 0<zz[i].sum()<len(i)]
            ex.append(dict(region=r,rule=k,cut=c,n=len(zz),n_thermo=zz.sum(),n_plants=d.City.nunique(),AUC=roc_auc_score(zz,s),AUC_lo=np.percentile(a,2.5),AUC_hi=np.percentile(a,97.5),BAcc=BA(zz,p),BAcc_lo=np.percentile(b,2.5),BAcc_hi=np.percentile(b,97.5),TP=int(p[zz==1].sum()),TN=int((1-p)[zz==0].sum())))
        for j,(a,b) in enumerate(PAIR):
            au=roc_auc_score(z,R[:,j]);sg=1 if au>=.5 else -1;c,q=cutfit(sg*R[:,j],z);s=sg*(Le[:,ix[a]]-Le[:,ix[b]]);ap.append(dict(region=r,pair=' / '.join((a,b)[::sg]),internal_AUC=max(au,1-au),internal_BAcc=q,external_AUC=roc_auc_score(zz,s),external_BAcc=BA(zz,s>=c)))
    ex=pd.DataFrame(ex);print(ex.round(3).to_string());ap=pd.DataFrame(ap);print(ap[ap.region=='V35'].sort_values('internal_BAcc',ascending=False).head(12).round(3).to_string())
    ex.to_csv(O+'/external_rules.csv',index=False);ap.to_csv(O+'/all_pairs.csv',index=False)
