"""Analyze saved Uniform Adapter per-video predictions without retraining."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1]
O=R/'results_paired_analysis';O.mkdir(exist_ok=True)
SEEDS=(2026,2027,2028)
COND={'blur':'eval_test','jpeg':'eval_test_jpeg_q30','resize':'eval_test_resize_25'}
def save(name,rows):pd.DataFrame(rows).to_csv(O/name,index=False)
parts=[]
for seed, (condition,stem) in itertools.product(SEEDS,COND.items()):
 p=R/f'runs_final/uniform_seed{seed}/{stem}.per_video.csv'
 d=pd.read_csv(p,dtype={'mask_bits':str}).rename(columns={'mask_bits':'mask'})
 d['seed']=seed;d['condition']=condition
 parts.append(d)
d=pd.concat(parts,ignore_index=True)
assert not d.duplicated(['seed','condition','video_id','mask']).any()
d['label_int']=(d.label=='fake').astype(int)
d['G_pred']=(d.base_probability>=.5).astype(int)
d['A_pred']=(d.adapter_probability>=.5).astype(int)
d['G_correct']=(d.G_pred==d.label_int)
d['A_correct']=(d.A_pred==d.label_int)
clean=d[d['mask']=='0000'][['seed','condition','video_id','base_probability','adapter_probability','G_pred','A_pred','G_correct','A_correct']].rename(columns={x:x+'_clean' for x in ('base_probability','adapter_probability','G_pred','A_pred','G_correct','A_correct')})
d=d.merge(clean,on=['seed','condition','video_id'],validate='many_to_one')
pair=d[d['mask'].str.count('1')==2].copy()
full=d[(d.condition=='blur')&(d['mask']=='1111')].copy()
assert pair.groupby(['seed','condition']).size().eq(468).all()
pair.to_csv(O/'paired_predictions.csv',index=False)
trans=[]; comb=[]; groups=[]; rh=[]; pos=[]
for (seed,condition),q in pair.groupby(['seed','condition']):
 for model in ('G','A'):
  for c0,c1 in itertools.product((False,True),repeat=2):
   s=q[(q[f'{model}_correct_clean']==c0)&(q[f'{model}_correct']==c1)]
   trans.append(dict(seed=seed,condition=condition,model=model,clean_correct=c0,degraded_correct=c1,count=len(s),fraction=len(s)/len(q),videos=s.video_id.nunique(),real=(s.label=='real').sum(),fake=(s.label=='fake').sum()))
  n=int(q[f'{model}_correct_clean'].sum());err=int((q[f'{model}_correct_clean']&~q[f'{model}_correct']).sum())
  rh.append(dict(seed=seed,condition=condition,model=model,metric='degradation_induced_error_rate',numerator=err,denominator=n,value=err/n if n else np.nan))
 for vals in itertools.product((False,True),repeat=4):
  gc,gd,ac,ad=vals
  s=q[(q.G_correct_clean==gc)&(q.G_correct==gd)&(q.A_correct_clean==ac)&(q.A_correct==ad)]
  comb.append(dict(seed=seed,condition=condition,G_clean=gc,G_deg=gd,A_clean=ac,A_deg=ad,count=len(s),videos=s.video_id.nunique(),real=(s.label=='real').sum(),fake=(s.label=='fake').sum()))
 predicates={
 'A':q.G_correct_clean&~q.G_correct&q.A_correct,
 'B':q.G_correct_clean&~q.G_correct&~q.A_correct,
 'B1':q.G_correct_clean&~q.G_correct&q.A_correct_clean&~q.A_correct,
 'B2':q.G_correct_clean&~q.G_correct&~q.A_correct_clean&~q.A_correct,
 'C':q.G_correct&~q.A_correct,
 'D':~q.G_correct_clean&~q.G_correct&~q.A_correct_clean&~q.A_correct,
 'E':q.G_correct_clean&q.G_correct&q.A_correct_clean&q.A_correct}
 for name,flag in predicates.items():
  s=q[flag];groups.append(dict(seed=seed,condition=condition,group=name,count=len(s),fraction=len(s)/len(q),videos=s.video_id.nunique(),real=(s.label=='real').sum(),fake=(s.label=='fake').sum()))
 rec=int((~q.G_correct&q.A_correct).sum()); harm=int((q.G_correct&~q.A_correct).sum())
 vals={'overall_recovery_rate':(rec,int((~q.G_correct).sum())), 'overall_harm_rate':(harm,int(q.G_correct.sum())),
       'degradation_specific_recovery_rate':(int(predicates['A'].sum()),int((predicates['A']|predicates['B']).sum())),
       'persistent_degradation_error_rate':(int(predicates['B'].sum()),int((predicates['A']|predicates['B']).sum())),
       'net_corrected_events':(rec-harm,len(q))}
 for name,(num,den) in vals.items():rh.append(dict(seed=seed,condition=condition,model='G_to_A',metric=name,numerator=num,denominator=den,value=num/den if den and name!='net_corrected_events' else (num if name=='net_corrected_events' else np.nan)))
 for video,v in q.groupby('video_id'):
  assert len(v)==6
  row=dict(seed=seed,condition=condition,video_id=video,label=v.label.iloc[0],group_id='')
  for model,col in [('G','base_probability'),('A','adapter_probability')]:
   pred=v[f'{model}_pred'];correct=v[f'{model}_correct'];p=v[col]
   row.update({f'{model}_position_flip':pred.nunique()>1,f'{model}_strict_worst_accuracy':bool(correct.all()),
     f'{model}_mean_mask_accuracy':correct.mean(),f'{model}_probability_variance':p.var(ddof=0),f'{model}_probability_range':p.max()-p.min()})
  row['stable_correction']=not v.G_correct.all() and v.A_correct.all()
  row['newly_unstable']=v.G_pred.nunique()==1 and v.A_pred.nunique()>1
  pos.append(row)
save('paired_transition_per_seed.csv',trans)
save('paired_transition_summary.csv',pd.DataFrame(trans).groupby(['condition','model','clean_correct','degraded_correct']).agg(count_mean=('count','mean'),count_std=('count','std'),fraction_mean=('fraction','mean'),fraction_std=('fraction','std')).reset_index().to_dict('records'))
save('four_state_combinations.csv',comb);save('degradation_error_groups.csv',groups);save('recovery_harm_summary.csv',rh);save('position_sensitivity.csv',pos)
st=[]
for seed,q in full.groupby('seed'):
 s=q[q.G_correct_clean&~q.G_correct&~q.A_correct]
 for _,v in s.iterrows():
  st.append(dict(seed=seed,video_id=v.video_id,label=v.label,group='B1' if v.A_correct_clean else 'B2',
   G_clean_probability=v.base_probability_clean,G_blur_probability=v.base_probability,
   A_clean_probability=v.adapter_probability_clean,A_blur_probability=v.adapter_probability,
   G_clean_prediction=v.G_pred_clean,G_blur_prediction=v.G_pred,A_clean_prediction=v.A_pred_clean,A_blur_prediction=v.A_pred))
st=pd.DataFrame(st)
if len(st):st['seed_frequency']=st.groupby('video_id').video_id.transform('size')
st.to_csv(O/'stage2_error_verification.csv',index=False)
demo=[]
rules={'recovered':pair.G_correct_clean&~pair.G_correct&pair.A_correct,
       'position_flip_fixed':pair.G_correct.ne(pair.A_correct)&pair.A_correct,
       'adapter_clean_to_wrong':pair.A_correct_clean&~pair.A_correct,
       'adapter_harm':pair.G_correct&~pair.A_correct,
       'both_correct':pair.G_correct&pair.A_correct,
       'both_wrong':~pair.G_correct&~pair.A_correct}
for typ,flag in rules.items():
 q=pair[flag].copy();q['frequency']=q.groupby('video_id').seed.transform('nunique')
 q=q.sort_values(['frequency','video_id'],ascending=[False,True]).head(3)
 for _,v in q.iterrows():demo.append(dict(type=typ,seed=v.seed,condition=v.condition,video_id=v.video_id,label=v.label,mask=v['mask'],G_probability=v.base_probability,A_probability=v.adapter_probability,G_prediction=v.G_pred,A_prediction=v.A_pred,seed_frequency=v.frequency))
save('demo_case_candidates.csv',demo)
# Source groups are read from the original manifest, with all masks and seeds held together.
manifest=pd.read_csv(R/'runs_final/uniform_seed2026/split_manifest.csv')
assert {'video_id','group_id','split'}<=set(manifest)
assert manifest[manifest.split=='test'].group_id.nunique()==52
pair=pair.merge(manifest[['video_id','group_id']],on='video_id',validate='many_to_one')
rng=np.random.default_rng(20261213); boot=[]
for condition,q in pair.groupby('condition'):
 gids=q.group_id.unique();assert len(gids)==52
 # Group-level sufficient statistics, retaining every seed and mask.
 for metric in ('accuracy_difference','degradation_error_difference'):
  tab=[]
  for g,v in q.groupby('group_id'):
   if metric=='accuracy_difference':
    tab.append((g, (v.A_correct.astype(int)-v.G_correct.astype(int)).sum(),len(v)))
   else:
    x=(v.A_correct_clean&~v.A_correct).sum();y=(v.G_correct_clean&~v.G_correct).sum()
    tab.append((g,y-x,len(v)))
  nums=np.array([x[1] for x in tab]);dens=np.array([x[2] for x in tab])
  draws=rng.integers(0,len(tab),size=(10000,len(tab)))
  vals=nums[draws].sum(1)/dens[draws].sum(1)
  boot.append(dict(condition=condition,metric=metric,estimate=nums.sum()/dens.sum(),ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975),resamples=10000,groups=52,unit='source_group'))
save('bootstrap_results.csv',boot)
corrected=[]
for (condition,group),v in pd.DataFrame(groups).groupby(['condition','group']):
 counts=v.set_index('seed').reindex(SEEDS)['count'].fillna(0)
 corrected.append(dict(condition=condition,group=group,seed_2026=counts.loc[2026],seed_2027=counts.loc[2027],seed_2028=counts.loc[2028],mean=counts.mean(),std=counts.std(ddof=1)))
save('corrected_statistics.csv',corrected)
print('paired rows',len(pair),'stage2',st.groupby(['seed','group']).size().to_dict())
