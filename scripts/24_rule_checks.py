"""Paired differences between the two-genus rules and the locked gate on MiDAS 5, sensitivity to the zero offset, performance of the
66 genus pairs grouped by numerator, and paired differences between classifiers at each held-out level."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd
from importlib import import_module
Q=import_module('20_genus_ratio_rule');from sklearn.metrics import roc_auc_score as A,balanced_accuracy_score as BA
from scipy.stats import spearmanr
D=pd.read_csv('results/external_MiDAS5/genus_percent_by_digester.csv').merge(pd.read_csv('results/external_MiDAS5/external_digester_predictions.csv'),on=['AD','region'])
md=pd.read_csv('external/MiDAS5/extracted/DataS1_AD_metadata_231220.txt',sep='\t',encoding='latin1');md['AD']=md.SampleID.str.rsplit('-',n=1).str[0];D=D.merge(md.drop_duplicates('AD')[['AD','City']],on='AD');D=D[D.Temperature_range.notna()]
z,G=Q.z,Q.G;O='results/genus_ratio_rule';rows=[];DEN=('Methanothrix','Methanobacterium');MTB='Methanothermobacter'
for den in DEN:
    for e in (.001,.003,.01,.03,.1):
        s=np.log((G[MTB]+e)/(G[den]+e)).values;c,b=Q.cutfit(s,z)
        for r in ('V35','V4'):
            d=D[D.region==r];zz=(d.Temperature_range=='Thermophilic').astype(int).values;x=np.log((d[MTB]+e)/(d[den]+e)).values
            rows.append(dict(pair=MTB+' / '+den,offset=e,cut=c,internal_AUC=A(z,s),internal_BAcc=b,region=r,external_AUC=A(zz,x),external_BAcc=BA(zz,x>=c)))
R=pd.DataFrame(rows);R.to_csv(O+'/offset_sensitivity.csv',index=False)
rng=np.random.default_rng(1);out=[];pred=[]
for den in DEN:
    cut=Q.cutfit(np.log((G[MTB]+.01)/(G[den]+.01)).values,z)[0]
    for r in ('V35','V4'):
        d=D[D.region==r].reset_index(drop=True);zz=(d.Temperature_range=='Thermophilic').astype(int).values
        s=np.log((d[MTB]+.01)/(d[den]+.01)).values;p=(s>=cut).astype(int);g=(d.p_thermo>=.5).astype(int).values;pg=d.p_thermo.values
        cl=[np.flatnonzero(d.City==x) for x in d.City.unique()];a=[];b=[];n=(d.Country!='Denmark').values
        for _ in range(2000):
            i=np.concatenate([cl[k] for k in rng.integers(0,len(cl),len(cl))])
            if 0<zz[i].sum()<len(i): a.append(A(zz[i],s[i])-A(zz[i],pg[i]));b.append(BA(zz[i],p[i])-BA(zz[i],g[i]))
        out.append(dict(pair=MTB+' / '+den,region=r,cut=cut,fold_cut=np.exp(cut),dAUC=A(zz,s)-A(zz,pg),dAUC_lo=np.percentile(a,2.5),dAUC_hi=np.percentile(a,97.5),dBAcc=BA(zz,p)-BA(zz,g),dBAcc_lo=np.percentile(b,2.5),dBAcc_hi=np.percentile(b,97.5),TP_rule=p[zz==1].sum(),TP_gate=g[zz==1].sum(),TN_rule=(1-p)[zz==0].sum(),TN_gate=(1-g)[zz==0].sum(),AUC_without_Denmark=A(zz[n],s[n]),BAcc_without_Denmark=BA(zz[n],p[n])))
        pred.append(pd.DataFrame(dict(AD=d.AD,region=r,pair=MTB+' / '+den,log_ratio=s,cut=cut,call=p,reported=d.Temperature_range,p_gate=pg)))
B=pd.DataFrame(out);B.to_csv(O+'/external_paired_difference.csv',index=False);pd.concat(pred).to_csv(O+'/external_rule_predictions.csv',index=False)
P=pd.read_csv(O+'/all_pairs.csv');k=[]
for r in ('V35','V4'):
    d=P[P.region==r];h=d.pair.str.startswith(MTB+' /')
    for lab,x in (('Methanothermobacter in numerator',d[h]),('Other pairs',d[~h])):
        k.append(dict(region=r,group=lab,n=len(x),**{f'{c}_{q}':x[c].agg(q) for c in ('internal_BAcc','external_AUC','external_BAcc') for q in ('min','median','max')}))
    k.append(dict(region=r,group='Spearman internal AUC vs external AUC',n=len(d),external_AUC_median=spearmanr(d.internal_AUC,d.external_AUC)[0]))
K=pd.DataFrame(k);K.to_csv(O+'/pair_groups.csv',index=False)
S=pd.read_csv('results/model_by_level/predictions.csv.gz');t=[]
for lev in ('study','country','continent'):
    a=S[(S.level==lev)&(S.kind=='c')].pivot_table(index=['sample','study','y'],columns=['features','model'],values='score').reset_index();zz=(a.y>45).astype(int).values;cl=[np.flatnonzero(a['study'].values==u) for u in a['study'].unique()]
    x=a[('12 genera, CLR','Logistic')].values;rg=np.random.default_rng(2);bi=[np.concatenate([cl[j] for j in rg.integers(0,len(cl),len(cl))]) for _ in range(1000)];bi=[i for i in bi if 0<zz[i].sum()<len(i)]
    for lab,w in (('Boosted trees, all features',a[('All features','Boosted trees')].values),('Boosted trees, 12 genera',a[('12 genera','Boosted trees')].values)):
        q=[A(zz[i],x[i])-A(zz[i],w[i]) for i in bi];q2=[BA(zz[i],x[i]>=.5)-BA(zz[i],w[i]>=.5) for i in bi]
        t.append(dict(level=lev,comparison='Logistic, 12 genera minus '+lab,dAUC=A(zz,x)-A(zz,w),dAUC_lo=np.percentile(q,2.5),dAUC_hi=np.percentile(q,97.5),dBAcc=BA(zz,x>=.5)-BA(zz,w>=.5),dBAcc_lo=np.percentile(q2,2.5),dBAcc_hi=np.percentile(q2,97.5)))
T=pd.DataFrame(t);T.to_csv('results/model_by_level/paired_differences.csv',index=False)
pd.set_option('display.width',250,'display.max_columns',40)
for x in (R,B.T,K.T,T): print(x.round(3).to_string())
