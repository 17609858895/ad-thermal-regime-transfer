"""Supplementary Tables S1-S14 of the paper, written from the stored results (no model is fitted).
usage: python scripts/27_supplementary_workbook.py [output.xlsx]"""
import os,sys;os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,'scripts');sys.stdout.reconfigure(encoding='utf-8')
import re,unicodedata
import numpy as np,pandas as pd
from importlib import import_module
from openpyxl import Workbook
from openpyxl.styles import Font,Alignment,Border,Side
from openpyxl.cell.rich_text import CellRichText,TextBlock
from openpyxl.cell.text import InlineFont
R=lambda f:pd.read_csv('results/'+f)
OUT=sys.argv[1] if len(sys.argv)>1 else 'tables/SI/Supplementary_Tables.xlsx'
VAR={'INT':'Interval','INT-H':'Interval, scaled','INT-rnd':'Interval, calibrated on samples','MIX2':'Two-regime','MIX2-H':'Two-regime, scaled','MIX2-rnd':'Two-regime, calibrated on samples','MIX3':'Three-regime','MIX3-H':'Three-regime, scaled','SEL':'Selected in each fold'}
CFG={'C0_default':'Default','C1_reg':'Regularised','C2_strong':'Strongly regularised','C3_extra':'Extremely randomised splits','sel':'Selected in each fold'}
FS={'ARC':'Archaea','FUN':'Functions','DIV':'Diversity','FAM':'MAG families','ARC+FUN+DIV':'Archaea, functions and diversity','ALL(+FAM)':'All four groups','ALL(+MAG)':'All four groups and individual MAGs'}
ALG={'Ridge':'Ridge regression','RF':'Random forest','ET':'Extremely randomised trees','LGBM':'LightGBM','Logit':'Logistic regression'}
TG={'temp_C':'Temperature','log_HRT':'HRT (log)','pH':'pH','NH4_gL':'Ammonium nitrogen','regime2':'Thermal regime (2 classes)','temp_regime':'Thermal regime (3 classes)','scale':'Scale (2 classes)','reactor':'Reactor configuration (3 classes)','feed6':'Feedstock (6 classes)'}
REG={'V35':'V3–V5','V4':'V4','Metagenomes':'Metagenomes'}
T=[]
add=lambda n,title,note,d:T.append((n,title,note,d))
pretty=lambda s:s.replace('_np',' (unpublished)').replace('_',' ').replace('Unpublished (unpublished)','Unpublished')
canon=lambda x:unicodedata.normalize('NFKD',str(x).strip().replace('æ','ae').replace('Æ','AE')).encode('ascii','ignore').decode().replace('.','-')

# S1 studies
m=pd.read_csv('data_processed/meta.csv');raw=pd.read_excel('source_data/40793_2023_545_MOESM1_ESM.xlsx',sheet_name='Datasets and metadata',header=None,dtype=str).iloc[2:,[1,7,24]];raw.columns=['sample','project','doi'];raw=raw[raw['sample'].notna()];raw['sample']=raw['sample'].map(canon)
m=m.merge(raw,on='sample');j=lambda v:'; '.join(dict.fromkeys(str(x).strip().replace('https://doi.org/','') for x in v.dropna() if str(x).strip() not in ('-','','np')))
rows=[]
for s,d in m.groupby('study'):
    t=d.temp_C.dropna();rows.append({'Study':pretty(s),'Country':j(d.country),'Samples':len(d),'Samples with temperature':len(t),'Lowest temperature (°C)':t.min() if len(t) else None,'Highest temperature (°C)':t.max() if len(t) else None,'Samples above 45 °C':int((t>45).sum()) if len(t) else None,
        'Reactor':j(d.reactor.replace({'BGP':'Biogas plant','CSTR':'Continuous laboratory reactor','Batch':'Batch experiment'})),'Scale':j(d['scale']),'Feedstock class':j(d.feed_class),'Sequence project':j(d.project),'Publication (DOI)':j(d.doi)})
add('S1','Studies in the metagenome archive.','Studies are named as in the compendium of Centurion et al. (2024). Empty cells were not reported.',pd.DataFrame(rows))

# S2 status of the analyses
F,A,E='Fixed before the analysis was run','Added after the nested evaluation','Exploratory round before the protocol'
add('S2','Analyses fixed in advance and analyses added later.','The protocol was a dated internal document and was not registered publicly. The exploratory round used the same studies.',pd.DataFrame([
('Accuracy for eight targets with random and study-level validation',E,'Fig. 2b and c'),('Benchmark of 25 learners and stacking',E,'Fig. 2d; Fig. S3'),('Accuracy of single features',A,'Fig. 2e; Fig. S10'),
('Adjusted effects of thermophilic operation',E,'Fig. 5; Fig. S11'),('SHAP values and thermal optima',E,'Fig. 4'),
('Nested evaluation of temperature, regime and prediction sets in withheld studies',F,'Figs. 3b and 7b, c'),('Nested evaluation in withheld countries and continents',F,'Fig. 7d'),('Sensitivity to the 395 individual MAGs',F,'Fig. S4'),
('External test of the boosted-tree classifier',F,'Fig. 6a, c and e'),('New threshold from local labels in the external survey',F,'Fig. 6g'),('Shift and threshold from local labels in the external survey',A,'Fig. 6g'),('Shift and threshold from local labels in withheld countries',F,'Fig. 7f'),
('Prediction for samples without a reported temperature',F,'Figs. S14 and S15'),('Error and correlation within temperature ranges',A,'Fig. 3c'),('Comparison of regime classifiers, class weights, genus ratios, single genera and the two-value rule',A,'Figs. 3d, e and 6b–d, f; Tables S6, S10 and S12'),('Thermal regime with two classes in the comparison of eight targets',A,'Fig. 2b and c'),('Plant scale without the largest full-scale study',A,'Table S4b'),('Minimum share of 5% for the two genera, a round value set when the errors were examined',A,'Table S10'),
('Intervals around the local mean temperature',A,'Figs. 6g and 7f'),('Placebo test with whole studies',A,'Fig. 5c')],columns=['Analysis','Status','Shown in']))

# S3 learners
import warnings;warnings.filterwarnings('ignore')
d=import_module('18_si_tables').table_s2();LN={'ET':'Extremely randomised trees','WA':'Weighted averaging','WA-Tol':'Weighted averaging with tolerance','WA-Arch':'Weighted averaging, archaea only','MAT':'Modern analogue technique','RegimeMoE':'Regime mixture','Regime gate':'Boosted-tree regime classifier','Regime expert (each regime)':'Temperature model within each regime'}
d['learner']=d.learner.replace({**CFG,**LN,**{k:v for k,v in ALG.items() if k!='Ridge'}})
d['task']=d.task.replace({'Temperature regression (25-learner benchmark)':'Temperature, benchmark','Regime classification (20-learner benchmark)':'Thermal regime, benchmark','Locked thermometer, point-model grid (inner selection)':'Temperature, nested evaluation','Locked thermometer, regime gate and experts':'Prediction sets, nested evaluation'})
d['settings']=d.settings.str.replace('gate:','classifier:').str.replace('experts:','models within regimes:').str.replace('expert:','model within regime:').str.replace(r'columns: ','features: ',regex=True)
d=d.rename(columns={'task':'Use','learner':'Learner','estimator':'Implementation','settings':'Settings that differ from the defaults'})
extra=pd.DataFrame([('Thermal regime, comparison','Logistic regression','LogisticRegression','preprocessing: StandardScaler; C=0.3; class_weight=balanced; max_iter=5000'),('Thermal regime, comparison','Genus ratio','—','cut-off with the highest balanced accuracy on the training samples')],columns=d.columns)
add('S3','Learners and settings.','Seeds and numbers of threads are omitted.',pd.concat([d,extra]))

# S4 eight targets
a=R('00_quick_scan/quick_scan.csv');b=R('00_quick_scan/scan_leave_one_study_out.csv');a=a[a.cv=='random'];r=R('00_quick_scan/two_class_regime.csv');q=pd.concat([a.assign(v='Random fivefold'),b.assign(v='Withheld studies'),r.assign(v=r.cv.map({'random':'Random fivefold','LOSO':'Withheld studies'}))])
d=pd.DataFrame({'Target':q.target.map(TG),'Samples':q.n,'Studies':q.n_study,'Feature set':q.features.map(FS),'Learner':q.model.map(ALG),'Validation':q.v,'R²':q.R2,'Balanced accuracy':q.BAcc});assert d.notna().iloc[:,:6].all().all()
add('S4a','Accuracy for eight targets by feature set and learner.','R² is given for continuous and balanced accuracy for categorical targets. The three regime classes are <20, 20–45 and >45 °C.',d)
s=R('00_quick_scan/scale_depth_check.csv');add('S4b','Prediction of plant scale with and without the largest full-scale study.','Validation on withheld studies with class weights. BA, balanced accuracy.',pd.DataFrame({'Data':s.data,'Features':s.features,'Classifier':s.model.replace({'Logistic':'Logistic regression'}),'Samples':s.n,'Full scale':s.full,'Balanced accuracy':s.BAcc,'Sensitivity':s.sens,'Specificity':s.spec}))

# S5 temperature models
l=R('reg_temp_C_AGG_tf/learner_metrics_with_gap.csv');l['learner']=l.learner.replace(LN)
d=pd.DataFrame({'Learner':l.learner,'Type':l.family.replace({'ML':'Machine learning','Mixture':'Regime mixture'}),'R² training':l.train_R2,'R² inner random validation':l.innerCV_random_R2,'R² inner study validation':l.innerCV_study_R2,'R² withheld studies':l.R2,'95% low':l.R2_lo,'95% high':l.R2_hi,'RMSE (°C)':l.RMSE,'MAE (°C)':l.MAE})
add('S5a','Accuracy of 25 learners for temperature.','121 features. RMSE, root mean square error; MAE, mean absolute error.',d)
st={'Proposed (study-OOF stack, all)':'Stack, inner study validation, all learners','Conventional (random-OOF stack, all)':'Stack, inner random validation, all learners','w/o transfer functions':'Stack without transfer functions','w/o RegimeMoE':'Stack without regime mixture','ML learners only (study-OOF)':'Stack of machine learning algorithms, inner study validation','ML learners only (random-OOF)':'Stack of machine learning algorithms, inner random validation','Transfer functions only':'Stack of transfer functions','Simple average (all)':'Average of all learners','Best single (inner study-CV)':'Learner with the best inner study validation','Best single (inner random-CV)':'Learner with the best inner random validation'}
l=R('reg_temp_C_AGG_tf/ablation_stacking.csv');add('S5b','Accuracy of stacked learners for temperature.','RMSE, root mean square error; MAE, mean absolute error.',pd.DataFrame({'Combination':l.variant.map(st),'R² withheld studies':l.R2,'95% low':l.R2_lo,'95% high':l.R2_hi,'RMSE (°C)':l.RMSE,'MAE (°C)':l.MAE}))
f=[]
for r,n,lev in [('AGG','121 features','Study'),('THERMO','121 features and 395 MAGs','Study'),('ARC16S','12 genera','Study'),('AGG_out-country_in-study','121 features','Country'),('AGG_out-continent_in-country','121 features','Continent')]:
    g=R(f'locked_v1_{r}/point_model_gap.csv');f.append(pd.DataFrame({'Withheld unit':lev,'Features':n,'Configuration':g.config.map(CFG),'R² training':g.train_R2,'R² inner validation':g.inner_study_R2,'R² withheld units':g.outer_R2,'95% low':g.R2_CI_lo,'95% high':g.R2_CI_hi,'RMSE (°C)':g.outer_RMSE,'MAE (°C)':g.outer_MAE}))
add('S5c','Accuracy of four LightGBM configurations in the nested evaluation.','Inner folds kept studies intact, or countries for withheld continents.',pd.concat(f))
w=R('within_regime/within_regime_skill.csv');add('S5d','Accuracy within temperature ranges.','r, correlation of reported and predicted temperature; SD, standard deviation; MAE, mean absolute error.',pd.DataFrame({'Features':w.features.replace({'All features':'121 features'}),'Range':w.range.replace({'All':'All samples','<=25 C':'≤25 °C','25-45 C':'25–45 °C','>45 C':'>45 °C'}),'Samples':w.n,'Studies':w.n_studies,'r':w.r,'95% low':w.r_lo,'95% high':w.r_hi,'R²':w.R2,'MAE (°C)':w.MAE,'SD of reported temperature (°C)':w.sd_observed,'MAE of the median of the range (°C)':w.MAE_range_median}))

# S6 regime classifiers
c=R('model_by_level/regime_classifiers.csv');c['features']=c.features.replace({'All features':'121 features','12 genera':'12 genera, log-ratios and percentages','12 genera, CLR':'12 genera, log-ratios'});c['weights']=np.where(c.model.str.contains('unweighted')|((c.model=='Boosted trees')),'None','Balanced');c['model']=c.model.str.replace(', unweighted','').str.replace(', balanced','').replace({'Logistic':'Logistic regression'})
i=R('genus_ratio_rule/internal_rules.csv');i=i[i.rule.isin(['ratio_fixed','ratio_selected'])].copy();i['features']='';i['weights']='—';i['model']=i.rule.map({'ratio_fixed':'Ratio of Methanothermobacter to Methanothrix','ratio_selected':'Genus ratio selected in each training set'})
c=pd.concat([c,i]);add('S6a','Accuracy of regime classifiers in withheld studies, countries and continents.','AUC, area under the receiver operating characteristic curve; intervals from resampling of studies.',pd.DataFrame({'Withheld unit':c.level.str.capitalize(),'Classifier':c.model,'Features':c.features,'Class weights':c.weights,'AUC':c.AUC,'AUC 95% low':c.AUC_lo,'AUC 95% high':c.AUC_hi,'Balanced accuracy':c.BAcc,'BA 95% low':c.BAcc_lo,'BA 95% high':c.BAcc_hi,'Sensitivity':c.sens,'Specificity':c.spec}))
p=pd.concat([R('model_by_level/paired_differences_equal_weights.csv').assign(w='Balanced'),R('model_by_level/paired_differences.csv').assign(w='None')]);p['c']=p.comparison.str.replace('Logistic, 12 genera minus ','').str.replace('all features','121 features');add('S6b','Differences between regime classifiers.','Logistic regression on the log-ratios of the 12 genera (balanced class weights) minus the classifier named. AUC, area under the receiver operating characteristic curve; BA, balanced accuracy.',pd.DataFrame({'Withheld unit':p.level.str.capitalize(),'Compared with':p.c,'Class weights of that classifier':p.w,'AUC difference':p.dAUC,'AUC 95% low':p.dAUC_lo,'AUC 95% high':p.dAUC_hi,'BA difference':p.dBAcc,'BA 95% low':p.dBAcc_lo,'BA 95% high':p.dBAcc_hi}))
t=R('model_by_level/temperature_predictors.csv');t=t[(t.model.isin(['Ridge','LightGBM']))|((t.model=='Regime median, Logistic')&(t.features=='12 genera, CLR'))]
add('S6c','Accuracy of temperature regressions and the two-value rule.','The two-value rule assigns the median training temperature of the predicted regime. MAE, mean absolute error.',pd.DataFrame({'Withheld unit':t.level.str.capitalize(),'Predictor':t.model.replace({'Regime median, Logistic':'Two-value rule','Ridge':'Ridge regression'}),'Features':t.features.replace({'All features':'121 features','12 genera':'12 genera, log-ratios and percentages','12 genera, CLR':'12 genera, log-ratios'}),'R²':t.R2,'95% low':t.R2_lo,'95% high':t.R2_hi,'MAE (°C)':t.MAE,'MAE ≤25 °C':t.MAE_low,'MAE 25–45 °C':t.MAE_meso,'MAE >45 °C':t.MAE_thermo}))

# S7 prediction sets
f=[]
for r,o,c_,n in [('AGG','Study','Study','121 features'),('THERMO','Study','Study','121 features and 395 MAGs'),('ARC16S','Study','Study','12 genera'),('AGG_out-country_in-study','Country','Study','121 features'),('AGG_out-country_in-country','Country','Country','121 features'),('AGG_out-continent_in-country','Continent','Country','121 features')]:
    g=R(f'locked_v1_{r}/coverage_size_curve.csv');f.append(pd.DataFrame({'Withheld unit':o,'Calibration unit':np.where(g.variant.str.contains('rnd'),'Sample',c_),'Features':n,'Type of set':g.variant.map(VAR).str.replace(', calibrated on samples',', constant spread').str.replace('Interval, constant spread','Interval'),'Nominal coverage':1-g.alpha,'Coverage':g.coverage,'Mean coverage of studies':g.study_mean_coverage,'Share of studies below 80%':g.frac_studies_below_80,'Mean width (°C)':g.mean_size_C,'Median width (°C)':g.median_size_C,'Share with two segments':g.two_segment,'Coverage ≤25 °C':g.coverage_y_le25,'Coverage >25 °C':g.coverage_y_gt25}))
add('S7','Coverage and width of all prediction sets.','Width is the total length of the set.',pd.concat(f))

# S8 optima
n=R('thermal_markers/thermal_niches.csv');n['taxon']=n.taxon.str.replace(r'^(fam_|raw_)','',regex=True)
add('S8','Thermal optima of genera, families and MAGs.','Optimum and tolerance are the abundance-weighted mean and standard deviation of temperature; intervals from resampling of studies.',pd.DataFrame({'Level':n.level.map({'MAG':'MAG','family':'Family','archaeal_genus':'Archaeal genus'}),'Taxon or MAG':n.taxon,'Phylum':n.phylum,'Family':n.family,'Genus':n.genus,'Species':n.species,'Optimum (°C)':n.optimum_C,'95% low':n.opt_lo,'95% high':n.opt_hi,'Tolerance (°C)':n.tolerance_C,'Studies':n.n_studies,'Prevalence':n.prevalence}).sort_values(['Level','Optimum (°C)'],ascending=[True,False]))

# S9 effects
ON={'Obligate hydrogenotroph fraction (genus)':'Obligately hydrogenotrophic genera (share)','Hydrogenotrophic module share':'Share of the module for methanogenesis from CO2 (M00567)','Acetoclastic module M00357':'Methanogenesis from acetate (M00357)','Hydrogenotrophic module M00567':'Methanogenesis from CO2 (M00567)','Wood-Ljungdahl M00377':'Wood–Ljungdahl pathway (M00377)','beta-Oxidation M00087':'β-oxidation (M00087)','Dissimilatory sulfate red. M00596':'Dissimilatory sulfate reduction (M00596)','DNRA M00530':'Dissimilatory nitrate reduction to ammonium (M00530)','Assimilatory sulfate red. M00176':'Assimilatory sulfate reduction (M00176)'}
d=R('dml_temperature/dml_ate.csv');p=R('dml_temperature/study_level_placebo.csv');d=d.merge(p[['outcome','effect_one_split','sample_placebo_sd','study_placebo_sd','lo','hi','p_study','q_study']],on='outcome')
d=d.reindex(d.ATE_PLR.abs().sort_values(ascending=False).index)
add('S9','Adjusted effects of thermophilic operation and placebo test.','Effects in standard deviations of the outcome (278 samples, 38 studies). CLR, centred log-ratio; FDR, false discovery rate.',pd.DataFrame({'Outcome':d.outcome.replace(ON),'Partially linear estimate':d.ATE_PLR,'95% low':d.CI_lo,'95% high':d.CI_hi,'P':d.p,'P adjusted (FDR)':d.q_BH,'Doubly robust estimate':d.ATE_IRM,'Standard error, doubly robust':d.SE_IRM,'Study bootstrap 95% low':d.boot_lo,'Study bootstrap 95% high':d.boot_hi,'Within-study estimate':d.within_study_FE,'Standard error, within study':d.within_study_FE_se,'Unadjusted difference':d.naive_diff,'Without Ma 2021':d.drop_Ma2021_ATE,'With random covariate':d.random_cc_ATE,'Robustness value':d.robustness_value,'Estimate from one assignment of studies to folds':d.effect_one_split,'Placebo SD, samples':d.sample_placebo_sd,'Placebo SD, studies':d.study_placebo_sd,'Placebo 95% low, studies':d.lo,'Placebo 95% high, studies':d.hi,'Placebo P, studies':d.p_study,'Placebo P adjusted (FDR), studies':d.q_study}))

# S10 pairs
a=R('genus_ratio_rule/all_pairs.csv');v=a.pivot(index='pair',columns='region',values=['external_AUC','external_BAcc']);b=a.drop_duplicates('pair').set_index('pair')
d=pd.DataFrame({'Genus pair':b.index,'AUC, metagenomes':b.internal_AUC,'Balanced accuracy, metagenomes':b.internal_BAcc,'AUC, V3–V5':v[('external_AUC','V35')].reindex(b.index),'Balanced accuracy, V3–V5':v[('external_BAcc','V35')].reindex(b.index),'AUC, V4':v[('external_AUC','V4')].reindex(b.index),'Balanced accuracy, V4':v[('external_BAcc','V4')].reindex(b.index)}).sort_values('Balanced accuracy, V3–V5',ascending=False)
add('S10a','Accuracy of the ratios of 66 genus pairs.','Cut-offs and directions were derived from the metagenomes. AUC, area under the receiver operating characteristic curve.',d)
o=R('genus_ratio_rule/offset_sensitivity.csv');add('S10b','Sensitivity of two genus ratios to the offset.','The cut-off is the natural logarithm of the ratio. AUC, area under the receiver operating characteristic curve.',pd.DataFrame({'Genus pair':o.pair,'Offset (%)':o.offset,'Cut-off':o.cut,'AUC, metagenomes':o.internal_AUC,'Balanced accuracy, metagenomes':o.internal_BAcc,'Region':o.region.map(REG),'AUC, digesters':o.external_AUC,'Balanced accuracy, digesters':o.external_BAcc}))
e=R('genus_ratio_rule/errors_by_share.csv');e['k']=e.share_of_two_genera.map({'below 1%':0,'1-5%':1,'5% or more':2,'All':3});e=e.sort_values(['region','k'])
add('S10c','Errors of the Methanothermobacter to Methanothrix ratio by abundance of the two genera.','Abundance is the summed share of the two genera among the 12 genera. Metagenomes were withheld by study.',pd.DataFrame({'Data':e.region.map(REG),'Summed share':e.share_of_two_genera.replace({'below 1%':'<1%','1-5%':'1–5%','5% or more':'≥5%'}),'Digesters or samples':e.n,'Thermophilic':e.n_thermo,'Thermophilic, correct':e.thermo_correct,'Cooler, correct':e.meso_correct,'Errors':e.errors}))

s=R('genus_ratio_rule/single_genus.csv');add('S10d','Accuracy of single genera and of three genus ratios.','Cut-offs were derived from the metagenomes used for training. The AUC of a fixed marker is the same for every withheld unit. The ratio is that of Methanothermobacter to Methanothrix; the external accuracy of the other two ratios is given in Table S10a. Intervals come from their own resamples and can differ from Tables S6a and S12a in the second decimal. AUC, area under the receiver operating characteristic curve; BA, balanced accuracy.',pd.DataFrame({'Marker':s.marker,'Data':s.data.replace({'MiDAS 5 V35':'MiDAS 5, V3–V5','MiDAS 5 V4':'MiDAS 5, V4'}),'AUC':s.AUC,'AUC 95% low':s.AUC_lo,'AUC 95% high':s.AUC_hi,'Balanced accuracy':s.BAcc,'BA 95% low':s.lo,'BA 95% high':s.hi,'Thermophilic, correct':s.thermo.str.replace('/',' of '),'Cooler, correct':s.meso.str.replace('/',' of ')}))
s=R('genus_ratio_rule/mixed_studies.csv');add('S10e','Accuracy within the six studies that contained both regimes.','Predictions for withheld studies.',pd.DataFrame({'Classifier':s.marker,'Samples':s.n,'Thermophilic':s.n_thermo,'Balanced accuracy':s.BAcc,'Thermophilic, correct':s.thermo_correct,'Cooler, correct':s.meso_correct}))
u=R('genus_ratio_rule/three_way_decision.csv');add('S10f','Decisions with the genus ratio and an undetermined class.','Samples in which the two genera made up less than 5% of the 12 genera were left undetermined. Metagenomes were withheld by study.',pd.DataFrame({'Data':u.region.map(REG),'Reported regime':u.reported,'Digesters or samples':u.n,'Correct':u.correct,'Wrong':u.wrong,'Undetermined':u.undetermined}))

# S11 external digesters
x=R('external_MiDAS5/external_digester_predictions.csv');g=R('external_MiDAS5/genus_percent_by_digester.csv');z=x.merge(g,on=['AD','region']);lr=np.log((z.Methanothermobacter+.01)/(z.Methanothrix+.01));cut=R('genus_ratio_rule/external_rules.csv').query("rule=='ratio_fixed'").cut.iloc[0];sh=z.Methanothermobacter+z.Methanothrix
add('S11','Predictions for the MiDAS 5 digesters.','Shares refer to the 12 genera. Digester codes are those of the MiDAS 5 survey (Dueholm et al., 2024).',pd.DataFrame({'Digester':z.AD,'Region':z.region.map(REG),'Country':z.Country,'Continent':z.Continent,'Reported regime':z.Temperature_range,'Reported temperature (°C)':z.Temperature,'Methanothermobacter (%)':z.Methanothermobacter,'Methanothrix (%)':z.Methanothrix,'Methanoculleus (%)':z.Methanoculleus,'Methanosarcina (%)':z.Methanosarcina,'ln ratio':lr,'Regime from the ratio':np.where(lr>=cut,'Thermophilic','Mesophilic'),'Summed share ≥5%':np.where(sh>=5,'Yes','No'),'Probability of thermophilic operation, boosted trees':z.p_thermo,'Predicted temperature (°C)':z.point}))

# S12 external accuracy
e=R('genus_ratio_rule/external_rules.csv');rn={'ratio_fixed':'Ratio of Methanothermobacter to Methanothrix','ratio_selected':'Ratio of Methanothermobacter to Methanobacterium','logistic_12':'Logistic regression, 12 genera','gate_12':'Boosted trees, 12 genera','gate_12_internal_cut':'Boosted trees, 12 genera, cut-off from the metagenomes'}
add('S12a','External accuracy of regime classifiers.','AUC, area under the receiver operating characteristic curve; BA, balanced accuracy. The cut-off is a probability or the logarithm of the ratio.',pd.DataFrame({'Region':e.region.map(REG),'Classifier':e.rule.map(rn),'Cut-off':e.cut,'Digesters':e.n,'Thermophilic':e.n_thermo,'Cities':e.n_plants,'AUC':e.AUC,'AUC 95% low':e.AUC_lo,'AUC 95% high':e.AUC_hi,'Balanced accuracy':e.BAcc,'BA 95% low':e.BAcc_lo,'BA 95% high':e.BAcc_hi,'Thermophilic, correct':e.TP,'Mesophilic, correct':e.TN}))
p=R('genus_ratio_rule/external_paired_difference.csv');add('S12b','Differences between genus ratios and boosted trees on the external digesters.','Ratio minus boosted trees with 12 genera. AUC, area under the receiver operating characteristic curve; BA, balanced accuracy.',pd.DataFrame({'Ratio':p.pair,'Region':p.region.map(REG),'AUC difference':p.dAUC,'AUC 95% low':p.dAUC_lo,'AUC 95% high':p.dAUC_hi,'BA difference':p.dBAcc,'BA 95% low':p.dBAcc_lo,'BA 95% high':p.dBAcc_hi,'AUC without Denmark':p.AUC_without_Denmark,'Balanced accuracy without Denmark':p.BAcc_without_Denmark}))
b=R('within_regime/external_temperature_baselines.csv');pn={'Boosted trees, mean bias removed':'Boosted trees, 12 genera, mean bias removed','Ridge, 12 genera':'Ridge regression, 12 genera','Two-genus rule, regime median':'Median temperature of the regime from the ratio','Gate, regime median':'Median temperature of the regime from the boosted trees','Constant, training median of mesophilic samples':'Median temperature of mesophilic metagenomes','Constant, local median':'Median temperature of the external digesters'}
add('S12c','External accuracy of temperature predictions.','Digesters with a numeric temperature. MAE, mean absolute error; r, correlation.',pd.DataFrame({'Region':b.region.map(REG),'Digesters':b.n,'Thermophilic':b.n_thermo,'Predictor':b.predictor.replace(pn),'MAE (°C)':b.MAE,'MAE mesophilic (°C)':b.MAE_meso,'MAE thermophilic (°C)':b.MAE_thermo,'Mean error (°C)':b.bias,'R²':b.R2,'r between 25 and 45 °C':b.r_25_45}))
w=R('genus_ratio_rule/external_class_weights.csv');cn=w.classifier.str.split(', ',expand=True);add('S12d','External sensitivity of fitted classifiers at the false positives of the genus ratio.','12 genera. The false positives of the Methanothermobacter to Methanothrix ratio were nine for V3–V5 and four for V4 amplicons. AUC, area under the receiver operating characteristic curve; BA, balanced accuracy.',pd.DataFrame({'Region':w.region.map(REG),'Classifier':cn[0].replace({'trees':'Boosted trees','logistic':'Logistic regression'}),'Class weights':cn[1].replace({'balanced':'Balanced','unweighted':'None'}),'AUC':w.AUC,'Balanced accuracy at 0.5':w.BAcc,'Thermophilic, correct at 0.5':w.TP,'Mesophilic, correct at 0.5':w.TN,'Thermophilic, correct at the false positives of the ratio':w.TP_at_FP_of_ratio,'False positives at the sensitivity of the ratio':w.FP_at_TP_of_ratio}))
w=R('external_MiDAS5/temperature_error_by_share.csv');add('S12e','Error of external temperature predictions by regime and share of Methanothrix.','V3–V5 amplicons, boosted trees with 12 genera. The error is predicted minus reported temperature. Within the 224 mesophilic digesters, the correlation between both was 0.18.',pd.DataFrame({'Reported regime':w.Temperature_range,'Methanothrix':w.share_Mtx.replace({'10-40%':'10–40%','>=40%':'≥40%'}),'Digesters':w['size'],'Mean error (°C)':w['mean'],'Median error (°C)':w['median']}))

# S13 recalibration
k=R('kshot_constant_baseline/kshot_constant_summary.csv');b=R('external_MiDAS5/external_sets_recalibration.csv');b=b[(b.k==0)&(b.variant=='INT')]
k=pd.concat([k,pd.DataFrame({'setting':'MiDAS '+b.region,'k':0,'method':'No local labels','coverage':b.coverage,'coverage_meso':b.coverage_meso,'coverage_thermo':b.coverage_thermo,'width':b.mean_size_C})]).sort_values(['setting','k','method'],kind='stable')
MN={'Shift + threshold':'Shift and threshold','Local mean only':'Local mean, no microbiome','Threshold only':'Threshold only','No local labels':'No local labels'}
add('S13a','Recalibration with k local labels.','200 draws. k = 0 uses intervals calibrated on the studies of the metagenomes. MAE, mean absolute error.',pd.DataFrame({'Setting':k.setting.replace({'MiDAS V35':'MiDAS 5, V3–V5','MiDAS V4':'MiDAS 5, V4'}),'k':k.k,'Method':k.method.map(MN),'Coverage':k.coverage,'5th percentile of draws':k.cov_p05,'95th percentile of draws':k.cov_p95,'Coverage, thermophilic':k.coverage_thermo,'Coverage, mesophilic':k.coverage_meso,'Width (°C)':k.width,'MAE (°C)':k.MAE,'MAE thermophilic (°C)':k.MAE_thermo}))
k=R('kshot_internal_v1_3/kshot_per_country.csv');add('S13b','Recalibration in three withheld countries.','k = 0 uses intervals calibrated on other countries. MAE, mean absolute error.',pd.DataFrame({'Country':k.country,'k':k.k,'Method':k.method.map({'R0':'Threshold only','R1':'Shift and threshold'}).fillna('No local labels'),'Samples':k.n_test.astype(int),'Coverage':k.coverage,'5th percentile of draws':k.cov_p05,'95th percentile of draws':k.cov_p95,'Width (°C)':k.width,'MAE (°C)':k.MAE}))

# S14 unreported and outside
u=R('recovery_locked/recovered_temperatures_locked.csv').merge(R('genus_ratio_rule/unreported_metagenomes.csv').drop(columns='reported'),on='sample');sm=lambda s:s.str.replace('_np','').str.replace('_',' ')
add('S14a','Predictions for metagenomes without a numeric temperature.','The set is the two-regime set with a nominal coverage of 90%.',pd.DataFrame({'Sample':sm(u['sample']),'Country':u.country,'Reported in the source':u.independent_label.replace({'none':'Not reported'}),'Probability of thermophilic operation':u.p_thermo_2,'Predicted temperature (°C)':u.point_sel,'90% set (°C)':u.set90_MIX2H.str.replace('-','–'),'Width (°C)':u.width_MIX2H,'Methanothermobacter (%)':u.Methanothermobacter,'Methanothrix (%)':u.Methanothrix,'Regime from the ratio':u.ratio_call,'Summed share ≥5%':np.where(u.applicable,'Yes','No')}))
u=R('recovery_locked/labelled_outside_MIX2H_set.csv');ds=[]
for y,s in zip(u.y,u.set_str): ds.append(min(0 if a<=y<=b else min(abs(y-a),abs(y-b)) for a,b in (map(float,q.split('-')) for q in s.split(';'))))
add('S14b','Samples with a reported temperature outside the 90% set.','The distance is measured to the nearest limit of the two-regime set in the evaluation with withheld studies.',pd.DataFrame({'Sample':sm(u['sample']),'Reported temperature (°C)':u.y,'90% set (°C)':u.set_str.str.replace('-','–'),'Width (°C)':u['size'],'Distance to the set (°C)':ds}).sort_values('Distance to the set (°C)',ascending=False))

# ------------------------------------------------ write
GEN=re.compile(r'(Methano(?:thermobacter|thrix|bacterium|brevibacter|corpusculum|culleus|follis|linea|methylovorans|regula|sarcina|spirillum))')
wb=Workbook();wb.remove(wb.active);wb.properties.creator='Chong Liu';wb.properties.title='Supplementary tables';line=Side(style='thin',color='000000')
base=dict(name='Times New Roman',size=11,color='000000')
def rich(s,bold=False):
    if not (isinstance(s,str) and GEN.search(s)): return s
    return CellRichText(*[TextBlock(InlineFont(rFont='Times New Roman',sz=11,color='000000',b=bold,i=bool(GEN.fullmatch(q))),q) for q in GEN.split(s) if q])
for n,title,note,d in T:
    ws=wb.create_sheet('Table '+n);assert len(title.split())<=14,(n,len(title.split()))
    ws['A1']=rich(f'Table {n}. {title}',True);ws['A1'].font=Font(bold=True,**base);ws['A2']='Note: '+note;ws['A2'].font=Font(**base)
    for q,c in enumerate(d.columns,1):
        h=ws.cell(4,q,rich(c,True));h.font=Font(bold=True,**base);h.alignment=Alignment(wrap_text=True,vertical='center',horizontal='left' if d[c].dtype==object else 'center');h.border=Border(top=line,bottom=line)
    for i,row in enumerate(d.itertuples(index=False),5):
        for q,v in enumerate(row,1):
            if v is None or (isinstance(v,float) and np.isnan(v)): v=None
            elif isinstance(v,(np.integer,)): v=int(v)
            elif isinstance(v,(float,np.floating)): v=float(v)
            z=ws.cell(i,q,rich(v));z.font=Font(**base);num=isinstance(v,(int,float));z.alignment=Alignment(horizontal='center' if num else 'left',vertical='top',wrap_text=isinstance(v,str) and len(v)>60)
            if isinstance(v,float) and not v.is_integer(): z.number_format='0.000' if abs(v)<10 else '0.0'
            if isinstance(v,float) and 0<abs(v)<.0005: z.number_format='0.0E+00'
    for q in range(1,d.shape[1]+1): ws.cell(4+len(d),q).border=Border(bottom=line)
    for q,c in enumerate(d.columns,1):
        w=max([len(str(x)) if not isinstance(x,float) else 7 for x in d[c].head(400)]+[max(len(p) for p in str(c).split())]);ws.column_dimensions[ws.cell(4,q).column_letter].width=min(62,max(11,w+2))
    ws.freeze_panes='A5';ws.page_setup.orientation='landscape';ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0;ws.sheet_properties.pageSetUpPr.fitToPage=True
    print(n,d.shape,title)
wb.save(OUT);print('saved',OUT)
