"""Validation-selected disagreement gating; test data are read after threshold selection."""
from pathlib import Path
import itertools
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

R=Path(__file__).resolve().parents[1];O=R/'results_disagreement_gating';(O/'figures').mkdir(exist_ok=True)
def save(name,x):pd.DataFrame(x).to_csv(O/name,index=False)
def wide(path):
 d=pd.read_csv(path,dtype={'mask':str});d['mask']=d['mask'].str.zfill(4)
 assert not d.duplicated(['seed','suite','mask_id','method','video_id']).any()
 assert np.allclose(d[['w1','w2','w3','w4']].sum(1),1)
 assert d[['probability','p1','p2','p3','p4']].apply(lambda x:x.between(0,1).all()).all()
 for k in ['p1','p2','p3','p4']:
  assert d.groupby(['seed','suite','mask_id','video_id'])[k].nunique().max()==1
 key=['seed','suite','mask_id','mask','video_id','group_id','label']
 w=d.pivot(index=key,columns='method',values='probability').reset_index()
 frame=d[d.method=='uniform'][key+['p1','p2','p3','p4']]
 w=w.merge(frame,on=key,validate='one_to_one')
 w['disagreement']=w[['p1','p2','p3','p4']].max(1)-w[['p1','p2','p3','p4']].min(1)
 return w.sort_values(key).reset_index(drop=True)
def calculate(v,col):
 y=v.label.to_numpy();p=v[col].to_numpy();pred=p>=.5;correct=pred==y
 a=v[['video_id','mask_id']].copy();a['pred']=pred;a['correct']=correct;a['p']=p
 by=a.groupby('video_id').agg(all_correct=('correct','all'),flip=('pred',lambda x:x.nunique()>1),variance=('p',lambda x:x.var(ddof=0)),range=('p',lambda x:x.max()-x.min()))
 tp=((y==1)&pred).sum();fp=((y==0)&pred).sum();fn=((y==1)&~pred).sum()
 return dict(videos=len(by),masks=v.mask_id.nunique(),events=len(v),mean_mask_accuracy=correct.mean(),worst_mask_accuracy=a.groupby('mask_id').correct.mean().min(),
  strict_worst_position_accuracy=by.all_correct.mean(),position_flip_rate=by.flip.mean(),position_flip_videos=int(by.flip.sum()),
  f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,auc=roc_auc_score(y,p),fpr=fp/(y==0).sum(),fnr=fn/(y==1).sum(),
  prediction_variance=by.variance.mean(),prediction_range=by['range'].mean())
def add_gate(w,tau):
 w=w.copy();w['selected_aggregation']=np.where(w.disagreement>tau,'learned','confidence')
 w['proposed']=np.where(w.disagreement>tau,w.learned,w.confidence)
 w['reverse']=np.where(w.disagreement>tau,w.confidence,w.learned)
 w['mixture_05']=(w.confidence+w.learned)/2
 return w

# All threshold selection and disagreement exploration are done on validation.
val=wide(O/'validation_predictions.csv')
search=[];selected=[];val_rows=[]
for seed,v in val[val.suite=='seen_blur_jpeg'].groupby('seed'):
 assert len(v)==936 and v.video_id.nunique()==78 and v.group_id.nunique()==60 and v.mask_id.nunique()==12
 candidates=[('q25',float(v.disagreement.quantile(.25))),('q50',float(v.disagreement.quantile(.50))),('q75',float(v.disagreement.quantile(.75)))]
 for rank,(name,tau) in enumerate(candidates):
  z=add_gate(v,tau);m=calculate(z,'proposed')
  search.append(dict(seed=seed,candidate=name,tie_rank=rank,threshold=tau,strict_worst_position_accuracy=m['strict_worst_position_accuracy'],mean_mask_accuracy=m['mean_mask_accuracy'],position_flip_rate=m['position_flip_rate'],clean_accuracy=np.nan,learned_selection_fraction=(z.selected_aggregation=='learned').mean()))
 for method in ('confidence','learned'):
  m=calculate(v,method)
  search.append(dict(seed=seed,candidate='always_'+method,tie_rank=np.nan,threshold=np.nan,strict_worst_position_accuracy=m['strict_worst_position_accuracy'],mean_mask_accuracy=m['mean_mask_accuracy'],position_flip_rate=m['position_flip_rate'],clean_accuracy=np.nan,learned_selection_fraction=float(method=='learned')))
 x=pd.DataFrame([r for r in search if r['seed']==seed and str(r['candidate']).startswith('q')]).sort_values(['strict_worst_position_accuracy','mean_mask_accuracy','tie_rank'],ascending=[False,False,True]).iloc[0]
 selected.append(dict(seed=seed,candidate=x.candidate,threshold=x.threshold,validation_strict_worst=x.strict_worst_position_accuracy,validation_mean_mask=x.mean_mask_accuracy,validation_learned_selection_fraction=x.learned_selection_fraction,selection_rule='max strict worst, then mean-mask, then q25/q50/q75'))
 for _,row in v.iterrows():
  val_rows.append(dict(seed=seed,video_id=row.video_id,group_id=row.group_id,label=row.label,mask_id=row.mask_id,disagreement=row.disagreement,
   uniform_correct=int(row.uniform>=.5)==row.label,confidence_correct=int(row.confidence>=.5)==row.label,learned_correct=int(row.learned>=.5)==row.label,
   learned_only=int(row.learned>=.5)==row.label and int(row.confidence>=.5)!=row.label,
   confidence_only=int(row.confidence>=.5)==row.label and int(row.learned>=.5)!=row.label))
save('validation_threshold_search.csv',search);save('selected_thresholds.csv',selected)
vr=pd.DataFrame(val_rows);bins=[]
for seed,x in vr.groupby('seed'):
 bounds=np.quantile(x.disagreement,[0,.25,.5,.75,1]);bounds[0]-=1e-9;bounds[-1]+=1e-9
 b=pd.cut(x.disagreement,np.unique(bounds),include_lowest=True,duplicates='drop')
 for interval,z in x.groupby(b,observed=True):
  bins.append(dict(seed=seed,bin=str(interval),low=interval.left,high=interval.right,events=len(z),mean_disagreement=z.disagreement.mean(),
   uniform_error_rate=1-z.uniform_correct.mean(),confidence_error_rate=1-z.confidence_correct.mean(),learned_error_rate=1-z.learned_correct.mean(),
   learned_only=z.learned_only.sum(),confidence_only=z.confidence_only.sum(),all_correct=(z.uniform_correct&z.confidence_correct&z.learned_correct).sum(),all_wrong=(~z.uniform_correct&~z.confidence_correct&~z.learned_correct).sum()))
save('disagreement_error_analysis.csv',bins)

# The test set is read only after selected_thresholds.csv has been fixed.
test=wide(R/'results_hda_controlled/controlled_predictions.csv')
sel=pd.DataFrame(selected).set_index('seed');allrows=[];mrows=[];behavior=[];position=[];rh=[];random_rows=[];checks=[]
for (seed,suite),x in test.groupby(['seed','suite']):
 assert len(x)==(78 if suite=='clean' else 936) and x.video_id.nunique()==78 and x.group_id.nunique()==52
 if suite!='clean':assert x.mask_id.nunique()==12
 tau=float(sel.loc[seed,'threshold']);z=add_gate(x,tau);z['threshold']=tau
 z['split']='test';allrows.append(z)
 for method in ('uniform','confidence','learned','proposed','reverse','mixture_05'):
  if suite=='clean':continue
  mrows.append(dict(seed=seed,suite=suite,method=method,**calculate(z,method)))
 if suite!='clean':
  behavior.append(dict(seed=seed,suite=suite,events=len(z),learned_selected=(z.selected_aggregation=='learned').sum(),confidence_selected=(z.selected_aggregation=='confidence').sum(),learned_fraction=(z.selected_aggregation=='learned').mean(),disagreement_mean=z.disagreement.mean(),disagreement_std=z.disagreement.std(ddof=0)))
  for vid,v in z.groupby('video_id'):
   row=dict(seed=seed,suite=suite,video_id=vid,group_id=v.group_id.iloc[0],label=v.label.iloc[0])
   for method in ('uniform','confidence','learned','proposed','reverse','mixture_05'):
    pred=v[method]>=.5;correct=pred==v.label
    row[method+'_status']='stable_correct' if correct.all() else ('stable_wrong' if (~correct).all() else 'unstable')
    row[method+'_flip']=pred.nunique()>1
    row[method+'_all_correct']=correct.all()
   row['selection_switches']=v.selected_aggregation.nunique()>1
   position.append(row)
  for baseline in ('uniform','confidence','learned'):
   a=z[baseline]>=.5;b=z.proposed>=.5;correct_a=a==z.label;correct_b=b==z.label
   rec=~correct_a&correct_b;harm=correct_a&~correct_b
   rh.append(dict(seed=seed,suite=suite,baseline=baseline,events=len(z),recovery=int(rec.sum()),harm=int(harm.sum()),net=int(rec.sum()-harm.sum()),
     recovery_rate=rec.sum()/(~correct_a).sum() if (~correct_a).sum() else np.nan,harm_rate=harm.sum()/correct_a.sum() if correct_a.sum() else np.nan,
     recovery_videos=z.loc[rec,'video_id'].nunique(),harm_videos=z.loc[harm,'video_id'].nunique(),recovery_real=int((rec&(z.label==0)).sum()),recovery_fake=int((rec&(z.label==1)).sum()),harm_real=int((harm&(z.label==0)).sum()),harm_fake=int((harm&(z.label==1)).sum())))
  # Fixed random seeds, probability matched to the validation proposed usage.
  fraction=float(sel.loc[seed,'validation_learned_selection_fraction'])
  for random_seed in range(100):
   generator=np.random.default_rng(100000+1000*seed+random_seed)
   r=z.copy();r['random_gate']=np.where(generator.random(len(z))<fraction,r.learned,r.confidence)
   random_rows.append(dict(seed=seed,suite=suite,random_seed=random_seed,validation_learned_fraction=fraction,**calculate(r,'random_gate')))
 if suite=='clean':
  for method in ('uniform','confidence','learned','proposed','reverse','mixture_05'):
   checks.append(dict(seed=seed,suite='clean',method=method,accuracy=((z[method]>=.5)==z.label).mean(),videos=78))
save('gating_predictions.csv',pd.concat(allrows,ignore_index=True));save('gating_metrics_per_seed.csv',mrows)
met=pd.DataFrame(mrows);met.groupby(['suite','method']).agg({k:['mean','std'] for k in met.select_dtypes('number').columns if k!='seed'}).to_csv(O/'gating_metrics_summary.csv')
save('gating_behavior.csv',behavior);save('position_stability_analysis.csv',position);save('recovery_harm_analysis.csv',rh);save('random_gating_runs.csv',random_rows)
clean=pd.DataFrame(checks);save('clean_metrics.csv',clean)
diff=[]
for (seed,suite),v in met.groupby(['seed','suite']):
 v=v.set_index('method')
 for baseline in ('uniform','confidence','learned'):
  for metric in ['mean_mask_accuracy','worst_mask_accuracy','strict_worst_position_accuracy','position_flip_rate','f1','auc','fpr','fnr','prediction_variance','prediction_range']:
   diff.append(dict(seed=seed,suite=suite,comparison='proposed-'+baseline,metric=metric,difference=v.loc['proposed',metric]-v.loc[baseline,metric]))
save('baseline_comparison.csv',diff)
ablation=met[met.method.isin(['proposed','reverse','mixture_05'])].copy();ablation['validation_selected']=ablation.method=='proposed'
random_summary=pd.DataFrame(random_rows).groupby(['seed','suite']).agg({k:['mean','std'] for k in ['mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate','worst_mask_accuracy']});random_summary.columns=['_'.join(k) for k in random_summary.columns];random_summary=random_summary.reset_index();save('random_gating_summary.csv',random_summary)
save('gating_ablation.csv',ablation)
# Paired source-group bootstrap, all seeds retained inside sampled groups.
boots=[];rng=np.random.default_rng(20261213)
events=pd.concat(allrows,ignore_index=True);events=events[events.suite!='clean'];pv=pd.DataFrame(position)
for suite,x in events.groupby('suite'):
 gids=np.sort(x.group_id.unique());assert len(gids)==52
 for baseline in ('uniform','confidence','learned'):
  for metric in ('mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate'):
   nums=[];dens=[]
   for gid,z in x.groupby('group_id'):
    if metric=='mean_mask_accuracy':
     nums.append(((z.proposed>=.5)==z.label).sum()-((z[baseline]>=.5)==z.label).sum());dens.append(len(z))
    else:
     y=pv[(pv.suite==suite)&(pv.group_id==gid)]
     col='_all_correct' if metric=='strict_worst_position_accuracy' else '_flip'
     nums.append(y['proposed'+col].sum()-y[baseline+col].sum());dens.append(len(y))
   nums=np.asarray(nums);dens=np.asarray(dens);draw=rng.integers(0,len(nums),(10000,len(nums)))
   vals=nums[draw].sum(1)/dens[draw].sum(1)
   boots.append(dict(seed='mean_of_3',suite=suite,comparison='proposed-'+baseline,metric=metric,difference=nums.sum()/dens.sum(),ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975),groups=52,resamples=10000))
   for seed in (2026,2027,2028):
    y=x[x.seed==seed];vv=pv[(pv.seed==seed)&(pv.suite==suite)];sn=[];sd=[]
    for gid in gids:
     zz=y[y.group_id==gid]
     if metric=='mean_mask_accuracy':sn.append(((zz.proposed>=.5)==zz.label).sum()-((zz[baseline]>=.5)==zz.label).sum());sd.append(len(zz))
     else:
      zz=vv[vv.group_id==gid];col='_all_correct' if metric=='strict_worst_position_accuracy' else '_flip';sn.append(zz['proposed'+col].sum()-zz[baseline+col].sum());sd.append(len(zz))
    sn=np.asarray(sn);sd=np.asarray(sd);draw=rng.integers(0,len(sn),(10000,len(sn)));vals=sn[draw].sum(1)/sd[draw].sum(1)
    boots.append(dict(seed=seed,suite=suite,comparison='proposed-'+baseline,metric=metric,difference=sn.sum()/sd.sum(),ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975),groups=52,resamples=10000))
save('bootstrap_results.csv',boots)
# Test reproducibility against prior controlled predictions.
old=pd.read_csv(R/'results_hda_controlled/controlled_metrics_per_seed.csv')
for _,row in old.iterrows():
 a=met[(met.seed==row.seed)&(met.suite==row.suite)&(met.method==row.method)]
 checks.append(dict(seed=row.seed,suite=row.suite,method=row.method,accuracy=float(a.mean_mask_accuracy.iloc[0]),videos=78,prior=float(row.mean_mask_accuracy),delta=float(a.mean_mask_accuracy.iloc[0]-row.mean_mask_accuracy)))
save('reproducibility_checks.csv',checks)
# Demo events from observed cases only.
case=[]
for typ,flag in {
 'confidence_wrong_learned_and_proposed_correct':((events.confidence>=.5)!=events.label)&((events.learned>=.5)==events.label)&((events.proposed>=.5)==events.label),
 'learned_wrong_confidence_and_proposed_correct':((events.learned>=.5)!=events.label)&((events.confidence>=.5)==events.label)&((events.proposed>=.5)==events.label),
 'both_wrong_proposed_wrong':((events.learned>=.5)!=events.label)&((events.confidence>=.5)!=events.label),
 'proposed_harms_learned':((events.learned>=.5)==events.label)&((events.proposed>=.5)!=events.label)}.items():
 a=events[flag].copy();a['case_type']=typ;a['seed_frequency']=a.groupby(['suite','video_id']).seed.transform('nunique');case.append(a.sort_values(['seed_frequency','video_id','mask_id'],ascending=[False,True,True]).drop_duplicates(['suite','video_id','seed']).head(3))
pd.concat(case,ignore_index=True).to_csv(O/'demo_case_candidates.csv',index=False)
# Figures only from computed tables.
for metric in ['mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate']:
 t=met[met.method.isin(['uniform','confidence','learned','proposed'])].groupby(['suite','method'])[metric].mean().unstack();t.plot.bar(figsize=(9,4));plt.ylabel(metric);plt.tight_layout();plt.savefig(O/'figures'/f'{metric}.png',dpi=160);plt.close()
pd.DataFrame(search).loc[lambda x:x.candidate.str.startswith('q')].pivot(index='candidate',columns='seed',values='strict_worst_position_accuracy').plot.bar(figsize=(6,4));plt.ylabel('Validation Strict Worst');plt.tight_layout();plt.savefig(O/'figures/validation_thresholds.png',dpi=160);plt.close()
print('selected',selected)
print('metrics',met[met.method.isin(['confidence','learned','proposed','mixture_05'])][['seed','suite','method','mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate']].to_string(index=False))
