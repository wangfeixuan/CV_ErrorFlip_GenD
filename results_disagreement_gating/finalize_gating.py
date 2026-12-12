"""Audit the frozen gate and prepare supplementary tables and Chinese report."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[1];O=R/'results_disagreement_gating';(O/'figures').mkdir(exist_ok=True)
def md(df):
 cols=list(df.columns)
 def show(x):
  if pd.isna(x):return 'N/A'
  if isinstance(x,(float,np.floating)):return f'{x:.4f}'
  return str(x).replace('|','\\|')
 return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(show(z) for z in row)+' |' for row in df.itertuples(index=False,name=None)])
sel=pd.read_csv(O/'selected_thresholds.csv');vsearch=pd.read_csv(O/'validation_threshold_search.csv');dis=pd.read_csv(O/'disagreement_error_analysis.csv')
vclean=pd.read_csv(O/'validation_predictions.csv',dtype={'mask':str});vclean=vclean[vclean.suite=='clean'].pivot(index=['seed','video_id','label'],columns='method',values='probability').reset_index()
for i,row in vsearch.iterrows():
 z=vclean[vclean.seed==row.seed]
 if row.candidate=='always_confidence':probs=z.confidence
 elif row.candidate=='always_learned':probs=z.learned
 else:
  # Clean frame disagreement is recomputed below from the saved uniform rows.
  frame=pd.read_csv(O/'validation_predictions.csv',dtype={'mask':str})
  frame=frame[(frame.suite=='clean')&(frame.method=='uniform')&(frame.seed==row.seed)][['video_id','p1','p2','p3','p4']]
  w=z.merge(frame,on='video_id',validate='one_to_one');d=w[['p1','p2','p3','p4']].max(1)-w[['p1','p2','p3','p4']].min(1)
  probs=np.where(d>row.threshold,w.learned,w.confidence)
 vsearch.loc[i,'clean_accuracy']=float(((probs>=.5)==z.label.to_numpy()).mean())
vsearch.to_csv(O/'validation_threshold_search.csv',index=False)
sel=sel.merge(vsearch[['seed','candidate','clean_accuracy']],on=['seed','candidate'],validate='one_to_one');sel.to_csv(O/'selected_thresholds.csv',index=False)
events=pd.read_csv(O/'gating_predictions.csv',dtype={'mask':str});events['mask']=events['mask'].str.zfill(4)
test=events[events.suite!='clean'].copy();m=pd.read_csv(O/'gating_metrics_per_seed.csv');b=pd.read_csv(O/'bootstrap_results.csv');rh=pd.read_csv(O/'recovery_harm_analysis.csv');pos=pd.read_csv(O/'position_stability_analysis.csv');beh=pd.read_csv(O/'gating_behavior.csv');clean=pd.read_csv(O/'clean_metrics.csv')
# Explicit audit of how often a change of probability crosses the fixed 0.5 decision boundary.
audit=[]
for (seed,suite),x in test.groupby(['seed','suite']):
 changed=(x.proposed!=x.learned)
 cross=((x.proposed>=.5)!=(x.learned>=.5))
 conf=(x.selected_aggregation=='confidence')
 disagree=((x.confidence>=.5)!=(x.learned>=.5))
 audit.append(dict(seed=seed,suite=suite,events=len(x),confidence_selected=int(conf.sum()),learned_selected=int((~conf).sum()),probability_changed_vs_learned=int(changed.sum()),class_changed_vs_learned=int(cross.sum()),confidence_learned_class_disagreements=int(disagree.sum()),class_disagreements_in_confidence_region=int((disagree&conf).sum()),proposed_vs_learned_accuracy_difference=float(((x.proposed>=.5)==x.label).mean()-((x.learned>=.5)==x.label).mean())))
audit=pd.DataFrame(audit);audit.to_csv(O/'decision_boundary_audit.csv',index=False)
assert audit.class_changed_vs_learned.eq(0).all()
assert audit.class_disagreements_in_confidence_region.eq(0).all()
assert pd.read_csv(O/'reproducibility_checks.csv').dropna(subset=['delta']).delta.abs().lt(1e-12).all()
# Means and sample SD across three seeds; metric units are stated in the report.
metrics=['mean_mask_accuracy','worst_mask_accuracy','strict_worst_position_accuracy','position_flip_rate','f1','auc','fpr','fnr','prediction_variance','prediction_range']
summary=m.groupby(['suite','method'])[metrics].agg(['mean','std']);summary.columns=['_'.join(x) for x in summary.columns];summary.reset_index().to_csv(O/'gating_metrics_summary.csv',index=False)
base=pd.read_csv(O/'baseline_comparison.csv');base.groupby(['suite','comparison','metric']).difference.agg(['mean','std']).reset_index().to_csv(O/'baseline_comparison_summary.csv',index=False)
rh.groupby(['suite','baseline']).agg({k:['mean','std'] for k in ['recovery','harm','net','recovery_rate','harm_rate','recovery_videos','harm_videos']}).to_csv(O/'recovery_harm_summary.csv')
# Status transitions retain zero cells and Real/Fake counts.
status=['stable_correct','stable_wrong','unstable'];trans=[]
for (seed,suite),x in pos.groupby(['seed','suite']):
 for baseline in ('uniform','confidence','learned'):
  for a in status:
   for z in status:
    y=x[(x[baseline+'_status']==a)&(x.proposed_status==z)]
    trans.append(dict(seed=seed,suite=suite,baseline=baseline,baseline_status=a,proposed_status=z,count=len(y),fraction=len(y)/78,real=(y.label==0).sum(),fake=(y.label==1).sum()))
pd.DataFrame(trans).to_csv(O/'position_stability_transitions.csv',index=False)
# Gate behavior by correctness and test disagreement quartiles. Quartile edges are validation-only.
v=pd.read_csv(O/'validation_predictions.csv');vr=v[(v.suite=='seen_blur_jpeg')&(v.method=='uniform')].copy();vr['d']=vr[['p1','p2','p3','p4']].max(1)-vr[['p1','p2','p3','p4']].min(1)
edges={seed:np.quantile(x.d,[0,.25,.5,.75,1]) for seed,x in vr.groupby('seed')}
behavior=[]
for (seed,suite),x in test.groupby(['seed','suite']):
 bounds=edges[seed].copy();bounds[0]=-1e-9;bounds[-1]=1+1e-9
 z=x.copy();z['validation_disagreement_bin']=pd.cut(z.disagreement,np.unique(bounds),include_lowest=True,duplicates='drop').astype(str)
 z['state']=np.select([((z.confidence>=.5)==z.label)&((z.learned>=.5)==z.label),((z.confidence>=.5)!=z.label)&((z.learned>=.5)!=z.label),((z.confidence>=.5)==z.label)],['both_correct','both_wrong','confidence_only'],default='learned_only')
 for (interval,state),y in z.groupby(['validation_disagreement_bin','state']):
  behavior.append(dict(seed=seed,suite=suite,bin=interval,state=state,events=len(y),confidence_selected=int((y.selected_aggregation=='confidence').sum()),learned_selected=int((y.selected_aggregation=='learned').sum())))
pd.DataFrame(behavior).to_csv(O/'gating_behavior_by_disagreement.csv',index=False)
# Demo candidates from genuine events; impossible categories are omitted and explained in report.
cases=[]
rules={
 'confidence_wrong_learned_and_proposed_correct':((test.confidence>=.5)!=test.label)&((test.learned>=.5)==test.label)&((test.proposed>=.5)==test.label),
 'learned_wrong_confidence_and_proposed_correct':((test.learned>=.5)!=test.label)&((test.confidence>=.5)==test.label)&((test.proposed>=.5)==test.label),
 'both_wrong_proposed_wrong':((test.learned>=.5)!=test.label)&((test.confidence>=.5)!=test.label),
 'proposed_harms_confidence':((test.confidence>=.5)==test.label)&((test.proposed>=.5)!=test.label)}
for typ,flag in rules.items():
 z=test[flag].copy();z['case_type']=typ;z['seed_frequency']=z.groupby(['suite','video_id']).seed.transform('nunique')
 cases.append(z.sort_values(['seed_frequency','video_id','mask_id'],ascending=[False,True,True]).drop_duplicates(['suite','video_id','seed']).head(3))
z=test.merge(pos[['seed','suite','video_id','confidence_status','proposed_status']],on=['seed','suite','video_id'],validate='many_to_one')
for typ,flag in {'confidence_unstable_to_proposed_stable_correct':(z.confidence_status=='unstable')&(z.proposed_status=='stable_correct'),
                  'proposed_remains_unstable':z.proposed_status=='unstable'}.items():
 y=z[flag].copy();y['case_type']=typ;y['seed_frequency']=y.groupby(['suite','video_id']).seed.transform('nunique')
 cases.append(y.sort_values(['seed_frequency','video_id','mask_id'],ascending=[False,True,True]).drop_duplicates(['suite','video_id','seed']).head(3))
if cases:pd.concat(cases,ignore_index=True).to_csv(O/'demo_case_candidates.csv',index=False)
# Plots show data only; no test-based method selection.
for name,tab in [('validation_disagreement_errors',dis.groupby('bin')[['confidence_error_rate','learned_error_rate']].mean()),('gating_behavior',beh.groupby('suite')[['confidence_selected','learned_selected']].sum())]:
 tab.plot.bar(figsize=(9,4));plt.tight_layout();plt.savefig(O/'figures'/f'{name}.png',dpi=160);plt.close()
rh.groupby(['suite','baseline'])[['recovery','harm']].mean().plot.bar(figsize=(9,4));plt.tight_layout();plt.savefig(O/'figures/recovery_harm.png',dpi=160);plt.close()
main=m[m.method.isin(['uniform','confidence','learned','proposed','reverse','mixture_05'])][['seed','suite','method','mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate']]
means=m.groupby(['suite','method'])[['mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate','worst_mask_accuracy']].mean().reset_index()
boot=b[(b.seed=='mean_of_3')&(b.comparison.isin(['proposed-confidence','proposed-learned','proposed-uniform']))][['suite','comparison','metric','difference','ci_low','ci_high']]
random=pd.read_csv(O/'random_gating_summary.csv')[['seed','suite','mean_mask_accuracy_mean','mean_mask_accuracy_std','strict_worst_position_accuracy_mean','position_flip_rate_mean']]
comparison=base[base.metric.isin(['mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate'])].groupby(['suite','comparison','metric']).difference.agg(['mean','std']).reset_index()
rec=rh.groupby(['suite','baseline'])[['recovery','harm','net']].mean().reset_index()
cb=clean[clean.method.isin(['uniform','confidence','learned','proposed'])].pivot(index='seed',columns='method',values='accuracy').reset_index()
demo=pd.read_csv(O/'demo_case_candidates.csv');demo_count=demo.groupby('case_type').size().reset_index(name='cases')
report=f'''# Disagreement-Guided Reliability Gating：验证集选阈值与测试集评估

## 实际执行与数据来源
在现有 `CV_ErrorFlip_GenD` 项目内读取 `runs_hda/hda_learned_seed{{2026,2027,2028}}/best.pt`、三类已保存特征缓存及原始 split manifest。用冻结模型补充 validation 的逐帧和三策略预测；test 直接读取前序 `results_hda_controlled/controlled_predictions.csv`。没有训练、改动 checkpoint、重划分数据或更改 0.5 分类阈值。每个 seed 的 validation 为 78 视频、60 source groups，test 为相同的 78 视频、52 source groups。每个混合退化 suite 为 12 个排列、936 个 video-mask events。全部三种聚合共享同一个 checkpoint 和四帧概率。

`validation_predictions.csv` 是新增冻结推理，`gating_predictions.csv` 保存测试逐事件的三基线、Proposed、Reverse 和固定 0.5 混合概率。`reproducibility_checks.csv` 显示前序受控实验的三种基础聚合 Mean-mask Accuracy 均精确复现。

## 验证集分歧与阈值
分歧分数为四帧 Fake Probability 的最大值减最小值。分箱边界和候选阈值仅由 Seen Blur+JPEG validation 分位数确定。验证集分箱显示，高分歧区的错误率更高，但这不意味着高分歧必然错误。高分歧处 Learned 的独有正确事件多于 Confidence；低分歧前两箱中两策略没有独有正确事件。

{md(dis[['seed','bin','events','confidence_error_rate','learned_error_rate','learned_only','confidence_only','all_correct','all_wrong']])}

预先固定的选择规则：先最大化 Strict Worst-position Accuracy，再比较 Mean-mask Accuracy，再按 q25、q50、q75 固定顺序打破平局。始终 Confidence 和始终 Learned 只作基线。三个 seed 都选 q25；q25 与 q50 在主、次指标上并列，故按固定顺序选 q25。没有用 test 修改阈值。

{md(sel[['seed','candidate','threshold','validation_strict_worst','validation_mean_mask','clean_accuracy','validation_learned_selection_fraction']])}

## 测试性能与强基线
Mean-mask、F1、AUC、FPR、FNR 在 video-mask event 级计算；Worst-mask 是 12 个 mask 各自 Accuracy 的最小值；Strict Worst 是一个视频 12 个位置全部正确的比例；Position Flip 是同一视频在 12 个位置出现不同预测类别的比例。方差使用总体方差（ddof=0）。每 seed 原值如下，全部指标的每 seed、Mean±Std 见 CSV。

{md(main)}

跨 seed 均值：

{md(means)}

Proposed 与固定 Learned 的所有测试事件**预测类别完全相同**。因此 Accuracy、F1、FPR、FNR、Worst-mask、Strict Worst 和 Position Flip 完全相同；AUC 与概率方差可因概率值变化而不同。Proposed 对 Confidence 的 Mean-mask 差在三个 suite 为 +0.68、+0.46、−0.11 个百分点；这是原有 Learned 与 Confidence 的差，不是门控的独立收益。

{md(audit)}

门控确实选择了两种策略：test 中约 57%–62% 的事件选 Learned，其余选 Confidence。相对 Learned，有 3,425/8,424 个混合退化事件概率值变化，但 0 个事件跨过 0.5 分类阈值。在选择 Confidence 的区域，Confidence 与 Learned 的预测类别本来一致。因此动态选择并未产生新的正确分类或位置稳定性改善。

## 消融与错误修复
Reverse Gating 在分类指标上等于固定 Confidence；固定 0.5 混合在某些套件的 Position Flip 更低，但不稳定支配平均准确率或 Strict Worst。Random Gating 用 validation 中 Proposed 的 Learned 使用比例，100 个固定随机种子，无测试集择优：

{md(random)}

Proposed 相对三个基线的 Recovery/Harm 见完整每 seed 表；以下为每 seed 事件数的三 seed 均值。相对 Learned 的 Recovery 与 Harm 均为零；相对 Confidence 的净变化沿用 Learned 的原始差异。Real 误报与 Fake 漏检拆分、去重视频数和分母明确的比率见 `recovery_harm_analysis.csv`。

{md(rec)}

门控没有修复 Learned 原有错误，也没有引入 Learned 原本没有的分类错误。因为硬门控只在 Confidence 与 Learned 之间二选一，若两者同一事件都错，Proposed 不可能给出第三种正确预测。清晰视频准确率如下；Proposed 未恢复 Uniform 的 Clean Accuracy：

{md(cb)}

## 配对 Source-group Bootstrap
每次抽样以 52 个来源组为单位，保留组内全部视频、12 个 mask 及同一组的三个 seed；10,000 次重采样，以下是三 seed 平均差的 95% 区间。每 seed 区间也保存在 `bootstrap_results.csv`。

{md(boot)}

Proposed − Learned 的分类指标差恒为零，区间 [0,0] 是逐事件预测类别相同的确定性结果，不应表述为证明两个概率输出或所有潜在应用完全等价。对 Confidence 的 Mean-mask 区间均跨零。区间跨零不等于证明没有真实效应，但此门控相对固定 Learned 没有观察到任何分类增益。

## Demo 与局限
真实案例的逐帧概率、分歧、阈值、聚合选择和三策略输出见 `demo_case_candidates.csv`。各类入选数：

{md(demo_count)}

“Learned 错、Confidence 对、Proposed 对”的情况在本次测试中为 **0 个**，因为选 Confidence 的区域两策略类别相同；候选表不构造修复。`position_stability_transitions.csv` 保存全部 Stable Correct、Stable Wrong、Unstable 转移，包含零单元。当前项目内没有找到这批 Celeb-DF 视频对应的原始人脸图像，未导出图片。高分歧与错误的相关性只来自此固定 validation split，不能解释为因果或跨数据集规律。

### Recommendations for Final Course Report
本次门控属于**情况 C：没有可靠的独立收益**。可以在论文补充实验中展示 validation 分歧分析、门控阈值选择与“0 次类别变化”的负结果；不宜把它作为新的主要方法贡献，也不应在 Abstract 声称其优于固定 Learned。课程报告已有 GenD/Adapter、HDA 受控对比及 Error-Flip 的完整正负结果，不需要为补强结论自动训练更复杂的门控网络。若未来研究可学习门控，应先有独立、更大规模的验证和外部测试，避免在当前 78 个测试视频上继续设计规则。

## 执行边界与复现
只新增 `results_disagreement_gating/`，未修改论文、历史结果或 GitHub。复现命令：

```bash
PYTHONPATH=code .venv/bin/python results_disagreement_gating/infer_gating_validation.py
.venv/bin/python results_disagreement_gating/analyze_disagreement_gating.py
.venv/bin/python results_disagreement_gating/finalize_gating.py
```
'''
(O/'analysis_report.md').write_text(report,encoding='utf-8')
print('audit',audit[['seed','suite','class_changed_vs_learned','class_disagreements_in_confidence_region']].to_string(index=False))
print('report written')
