"""Regime from the Methanothermobacter / Methanothrix ratio for the 26 metagenomes without a numeric temperature (cut-off from the
samples with a reported temperature)."""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd
from importlib import import_module
Q=import_module('20_genus_ratio_rule');A,B='Methanothermobacter','Methanothrix'
cut=Q.cutfit(np.log((Q.G[A]+.01)/(Q.G[B]+.01)).values,Q.z)[0]
u=pd.read_csv('results/recovery_locked/recovered_temperatures_locked.csv');x=pd.read_csv('data_processed/X_arc.csv')
g=np.expm1(x.set_index('sample')[[c for c in x.columns if c.startswith('raw_')]]) if any(c.startswith('raw_') for c in x.columns) else x.set_index('sample')
g.columns=[c.replace('raw_','') for c in g.columns];u=u.merge(g[[A,B]].reset_index(),on='sample');r=np.log((u[A]+.01)/(u[B]+.01))
o=pd.DataFrame(dict(sample=u['sample'],reported=u.independent_label,p_trees=u.p_thermo_2,Methanothermobacter=u[A],Methanothrix=u[B],ln_ratio=r,ratio_call=np.where(r>=cut,'Thermophilic','Mesophilic'),applicable=(u[A]+u[B])>=5))
o.to_csv('results/genus_ratio_rule/unreported_metagenomes.csv',index=False);print('cut',cut);print(o.round(3).to_string())
