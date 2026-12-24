"""When is the Methanothermobacter / Methanothrix ratio informative? Error of the fixed cut-off split by the summed share of the two
genera, on the metagenomes (cut-off refitted without the held-out study) and on the MiDAS 5 digesters (cut-off from the metagenomes)."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd
from importlib import import_module
Q=import_module('20_genus_ratio_rule');A,B='Methanothermobacter','Methanothrix';z,G=Q.z,Q.G;s=np.log((G[A]+.01)/(G[B]+.01)).values
c=np.zeros(len(z))
for u in np.unique(Q.st): i=Q.st==u;c[i]=Q.cutfit(s[~i],z[~i])[0]
F=[pd.DataFrame(dict(region='Metagenomes',id=Q.m['sample'],z=z,call=(s>=c).astype(int),share=(G[A]+G[B]).values))]
D=pd.read_csv('results/external_MiDAS5/genus_percent_by_digester.csv').merge(pd.read_csv('results/external_MiDAS5/external_digester_predictions.csv'),on=['AD','region']);D=D[D.Temperature_range.notna()];cut=Q.cutfit(s,z)[0]
for r in ('V35','V4'):
    d=D[D.region==r];F.append(pd.DataFrame(dict(region=r,id=d.AD,z=(d.Temperature_range=='Thermophilic').astype(int),call=(np.log((d[A]+.01)/(d[B]+.01))>=cut).astype(int),share=d[A]+d[B])))
F=pd.concat(F);F['group']=np.where(F.share<1,'below 1%',np.where(F.share<5,'1-5%','5% or more'));R=[]
for (r,g),d in list(F.groupby(['region','group']))+[((r,'All'),d) for r,d in F.groupby('region')]:
    t=d.z==1;R.append(dict(region=r,share_of_two_genera=g,n=len(d),n_thermo=int(t.sum()),thermo_correct=int(d.call[t].sum()),meso_correct=int((1-d.call[~t]).sum()),errors=int((d.call!=d.z).sum())))
R=pd.DataFrame(R).sort_values(['region','share_of_two_genera']);R.to_csv('results/genus_ratio_rule/errors_by_share.csv',index=False);print(R.to_string())
