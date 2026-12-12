"""Controlled HDA metrics and paired error-flip analysis from frozen predictions."""
from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

R=Path(__file__).resolve().parents[1]
C=R/'results_hda_controlled';E=R/'results_hda_errorflip'
E.mkdir(exist_ok=True);(C/'figures').mkdir(exist_ok=True);(E/'figures').mkdir(exist_ok=True)
d=pd.read_csv(C/'controlled_predictions.csv')
assert not d.duplicated(['seed','suite','mask_id','method','video_id']).any()
assert d[['probability','p1','p2','p3','p4','w1','w2','w3','w4']].apply(lambda s:s.between(0,1).all()).all()
assert np.allclose(d[['w1','w2','w3','w4']].sum(1),1)
d['correct']=d.prediction==d.label
d['mask']=d['mask'].astype(str).str.zfill(4)
q=d[d.suite!='clean'].copy()
def save(directory,name,rows):pd.DataFrame(rows).to_csv(directory/name,index=False)
def metrics(v):
 t=v.groupby('video_id').agg(all_correct=('correct','all'),flip=('prediction',lambda x:x.nunique()>1),variance=('probability',lambda x:x.var(ddof=0)),range=('probability',lambda x:x.max()-x.min()))
 y=v.label.to_numpy();pred=v.prediction.to_numpy();p=v.probability.to_numpy()
 tp=((y==1)&(pred==1)).sum();fp=((y==0)&(pred==1)).sum();fn=((y==1)&(pred==0)).sum()
 maskacc=v.groupby('mask_id').correct.mean()
 return dict(videos=len(t),masks=len(maskacc),events=len(v),mean_mask_accuracy=v.correct.mean(),worst_mask_accuracy=maskacc.min(),
  strict_worst_position_accuracy=t.all_correct.mean(),position_flip_rate=t.flip.mean(),position_flip_videos=int(t.flip.sum()),
  prediction_variance=t.variance.mean(),prediction_range=t['range'].mean(),
  f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,auc=roc_auc_score(y,p),fpr=fp/(y==0).sum(),fnr=fn/(y==1).sum())
cm=[];position=[];probability=[]
for (seed,suite,method),v in q.groupby(['seed','suite','method']):
 cm.append(dict(seed=seed,suite=suite,method=method,**metrics(v)))
 for video,x in v.groupby('video_id'):
  position.append(dict(seed=seed,suite=suite,method=method,video_id=video,label=x.label.iloc[0],group_id=x.group_id.iloc[0],
   status='stable_correct' if x.correct.all() else ('stable_wrong' if (~x.correct).all() else 'unstable'),
   flip=x.prediction.nunique()>1,all_correct=x.correct.all(),all_wrong=(~x.correct).all(),mean_probability=x.probability.mean(),
   variance=x.probability.var(ddof=0),range=x.probability.max()-x.probability.min()))
  probability.append(position[-1])
cm=pd.DataFrame(cm);save(C,'controlled_metrics_per_seed.csv',cm)
cs=cm.groupby(['suite','method']).agg({x:['mean','std'] for x in cm.select_dtypes('number').columns if x!='seed'});cs.columns=['_'.join(x) for x in cs.columns];save(C,'controlled_metrics_summary.csv',cs.reset_index())
save(E,'position_flip_per_seed.csv',cm[['seed','suite','method','videos','position_flip_videos','position_flip_rate']])
save(E,'position_flip_summary.csv',cm.groupby(['suite','method']).agg(flip_mean=('position_flip_rate','mean'),flip_std=('position_flip_rate','std'),videos_mean=('position_flip_videos','mean')).reset_index())
save(E,'worst_position_metrics.csv',cm)
save(E,'probability_stability.csv',probability)
# Historical separate training is displayed with an explicit comparison label.
hist=[]
for seed,suite,method in itertools.product((2026,2027,2028),q.suite.unique(),('uniform','confidence','learned')):
 old=json.loads((R/f'runs_hda/hda_{method}_seed{seed}/eval_{suite}.json').read_text())
 hist.append(dict(seed=seed,suite=suite,method=method,comparison='historical_separate_training',mean_mask_accuracy=old['adapter_mean_accuracy'],worst_mask_accuracy=old['adapter_worst_accuracy']))
 hist.append(dict(seed=seed,suite=suite,method=method,comparison='controlled_same_checkpoint',mean_mask_accuracy=float(cm.query('seed==@seed and suite==@suite and method==@method').mean_mask_accuracy.iloc[0]),worst_mask_accuracy=float(cm.query('seed==@seed and suite==@suite and method==@method').worst_mask_accuracy.iloc[0])))
save(C,'historical_vs_controlled.csv',hist)
diff=[]
for (seed,suite),v in cm.groupby(['seed','suite']):
 v=v.set_index('method')
 for a,b in [('learned','uniform'),('learned','confidence'),('confidence','uniform')]:
  for metric in ['mean_mask_accuracy','worst_mask_accuracy','strict_worst_position_accuracy','position_flip_rate','prediction_variance','prediction_range','clean_accuracy']:
   if metric=='clean_accuracy':
    ca=d[(d.seed==seed)&(d.suite=='clean')].set_index('method').groupby(level=0).correct.mean()
    value=ca[a]-ca[b]
   else:value=v.loc[a,metric]-v.loc[b,metric]
   diff.append(dict(seed=seed,suite=suite,comparison=f'{a}-{b}',metric=metric,difference=value))
save(C,'aggregation_differences.csv',diff)
weights=[]
for (seed,suite,method),v in q[q.method!='uniform'].groupby(['seed','suite','method']):
 w=v[['w1','w2','w3','w4']].to_numpy();p=v[['p1','p2','p3','p4']].to_numpy();types=np.array([list(map(int,m)) for m in v['mask']]);
 for typ,name in [(0,'clean'),(1,'blur'),(2,'jpeg'),(3,'resize')]:
  sel=types==typ
  if sel.sum():weights.append(dict(seed=seed,suite=suite,method=method,frame_type=name,mean_weight=w[sel].mean(),frame_correct_rate=((p>=.5)==v.label.to_numpy()[:,None])[sel].mean(),frames=sel.sum(),weight_std_per_event=w.std(1,ddof=0).mean(),max_weight_per_event=w.max(1).mean(),over_half_rate=(w.max(1)>.5).mean()))
save(C,'frame_weight_analysis.csv',weights)
# Recovery, harm and mask-level error analysis use exact matched event keys.
wide=q.pivot(index=['seed','suite','mask_id','mask','video_id','group_id','label'],columns='method',values=['probability','prediction','correct'])
wide.columns=[f'{b}_{a}' for a,b in wide.columns];wide=wide.reset_index()
transition=[];rh=[];maskrows=[];events=[]
for baseline in ('uniform','confidence'):
 for (seed,suite),v in wide.groupby(['seed','suite']):
  rec=(~v[f'{baseline}_correct'].astype(bool))&v['learned_correct'].astype(bool)
  harm=v[f'{baseline}_correct'].astype(bool)&(~v['learned_correct'].astype(bool))
  e=v.copy();e['baseline']=baseline;e['recovery']=rec;e['harm']=harm;events.append(e)
  rh.append(dict(seed=seed,suite=suite,baseline=baseline,events=len(v),recovery_events=rec.sum(),harm_events=harm.sum(),net_corrected_events=rec.sum()-harm.sum(),recovery_rate=rec.sum()/(~v[f'{baseline}_correct'].astype(bool)).sum() if (~v[f'{baseline}_correct'].astype(bool)).sum() else np.nan,harm_rate=harm.sum()/v[f'{baseline}_correct'].sum() if v[f'{baseline}_correct'].sum() else np.nan,recovery_videos=v.loc[rec,'video_id'].nunique(),harm_videos=v.loc[harm,'video_id'].nunique(),recovery_real=((v.label==0)&rec).sum(),recovery_fake=((v.label==1)&rec).sum(),harm_real=((v.label==0)&harm).sum(),harm_fake=((v.label==1)&harm).sum()))
  for (mask_id,mask),x in e.groupby(['mask_id','mask']):
   for method in (baseline,'learned'):
    y=x.label;pred=x[f'{method}_prediction'];maskrows.append(dict(seed=seed,suite=suite,baseline=baseline,mask_id=mask_id,mask=mask,method=method,accuracy=(pred==y).mean(),fpr=((pred==1)&(y==0)).sum()/(y==0).sum(),fnr=((pred==0)&(y==1)).sum()/(y==1).sum(),recovery=x.recovery.sum(),harm=x.harm.sum()))
  pp=pd.DataFrame(position);a=pp[(pp.seed==seed)&(pp.suite==suite)&(pp.method==baseline)].set_index('video_id');b=pp[(pp.seed==seed)&(pp.suite==suite)&(pp.method=='learned')].set_index('video_id')
  for video in a.index:
   transition.append(dict(seed=seed,suite=suite,baseline=baseline,video_id=video,label=a.loc[video,'label'],baseline_status=a.loc[video,'status'],learned_status=b.loc[video,'status'],baseline_flip=a.loc[video,'flip'],learned_flip=b.loc[video,'flip']))
save(E,'recovery_harm_events.csv',pd.concat(events,ignore_index=True));save(E,'recovery_harm_summary.csv',rh);save(E,'per_mask_error_analysis.csv',maskrows)
save(E,'position_stability_transitions.csv',transition)
save(E,'predictions_by_mask.csv',q)
# Paired source-group bootstrap. A sampled group carries all masks and all three seeds.
rng=np.random.default_rng(20261213);boots=[]
for suite,v in q.groupby('suite'):
 gids=np.sort(v.group_id.unique());assert len(gids)==52
 for baseline in ('uniform','confidence'):
  for metric in ('mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate'):
   gnum=[];gden=[]
   for gid in gids:
    x=v[v.group_id==gid]
    if metric=='mean_mask_accuracy':
     a=x[x.method=='learned'].correct.sum();b=x[x.method==baseline].correct.sum();n=len(x[x.method=='learned'])
    else:
     y=pd.DataFrame(position);y=y[(y.group_id==gid)&(y.suite==suite)]
     col='all_correct' if metric=='strict_worst_position_accuracy' else 'flip'
     a=y[y.method=='learned'][col].sum();b=y[y.method==baseline][col].sum();n=len(y[y.method=='learned'])
    gnum.append(a-b);gden.append(n)
   nums=np.array(gnum);dens=np.array(gden);draw=rng.integers(0,len(gids),(10000,len(gids)))
   values=nums[draw].sum(1)/dens[draw].sum(1)
   boots.append(dict(suite=suite,comparison=f'learned-{baseline}',metric=metric,difference=nums.sum()/dens.sum(),ci_low=np.quantile(values,.025),ci_high=np.quantile(values,.975),groups=52,resamples=10000,unit='source_group'))
save(C,'bootstrap_results.csv',[x for x in boots if x['metric']=='mean_mask_accuracy']);save(E,'bootstrap_results.csv',boots)
# Actual cases, ranked by cross-seed recurrence.
cases=[];pw=pd.DataFrame(position).pivot(index=['seed','suite','video_id','label'],columns='method',values='status').reset_index()
pw.columns=[str(x) for x in pw.columns]
for typ,flag in {
 'uniform_unstable_to_learned_correct':(pw['uniform']=='unstable')&(pw['learned']=='stable_correct'),
 'confidence_unstable_to_learned_correct':(pw['confidence']=='unstable')&(pw['learned']=='stable_correct'),
 'learned_stable_correct':pw['learned']=='stable_correct',
 'learned_stable_wrong':pw['learned']=='stable_wrong',
 'all_unstable':(pw['uniform']=='unstable')&(pw['confidence']=='unstable')&(pw['learned']=='unstable')}.items():
 z=pw[flag].copy();z['seed_frequency']=z.groupby(['suite','video_id']).seed.transform('nunique')
 for _,r in z.sort_values('seed_frequency',ascending=False).head(3).iterrows():cases.append(dict(type=typ,**r.to_dict()))
save(E,'demo_case_candidates.csv',cases)
save(E,'reproducibility_checks.csv',pd.read_csv(C/'reproducibility_checks.csv'))
for directory,name,table,metric in [(C,'accuracy_controlled',cm,'mean_mask_accuracy'),(E,'position_flip',cm,'position_flip_rate')]:
 t=table.groupby(['suite','method'])[metric].mean().unstack();t.plot.bar(figsize=(9,4),ylim=(0,1) if metric=='mean_mask_accuracy' else None)
 plt.ylabel(metric);plt.tight_layout();plt.savefig(directory/'figures'/f'{name}.png',dpi=160);plt.close()
print('controlled accuracy',cm.pivot(index=['seed','suite'],columns='method',values='mean_mask_accuracy').round(4).to_string())
print('bootstrap',pd.DataFrame(boots).to_string(index=False))
