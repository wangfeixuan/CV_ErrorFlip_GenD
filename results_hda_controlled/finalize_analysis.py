"""Finalize tables, source-group intervals, figures and Chinese reports."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[1];P=R/'results_paired_analysis';C=R/'results_hda_controlled';E=R/'results_hda_errorflip'
for x in (P,C,E):(x/'figures').mkdir(exist_ok=True)
fmt=lambda x:f'{100*x:.2f}%'
def md(df):
 cols=list(df.columns)
 def cell(x):
  if pd.isna(x):return 'N/A'
  if isinstance(x,(float,np.floating)):return f'{x:.4f}'
  return str(x).replace('|','\\|')
 lines=['| '+' | '.join(map(str,cols))+' |','| '+' | '.join(['---']*len(cols))+' |']
 lines += ['| '+' | '.join(cell(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)]
 return '\n'.join(lines)
# Clean accuracy uses the actual weighting rule on four clean frames.
cp=pd.read_csv(C/'controlled_predictions.csv',dtype={'mask':str});cp['mask']=cp['mask'].str.zfill(4);cp['correct']=cp.prediction==cp.label
cl=cp[cp.suite=='clean'].groupby(['seed','method']).correct.mean().rename('clean_accuracy').reset_index()
cl.to_csv(C/'controlled_clean_accuracy.csv',index=False)
cm=pd.read_csv(C/'controlled_metrics_per_seed.csv').drop(columns=['clean_accuracy'],errors='ignore').merge(cl,on=['seed','method'])
cm.to_csv(C/'controlled_metrics_per_seed.csv',index=False)
cs=cm.groupby(['suite','method']).agg({k:['mean','std'] for k in cm.select_dtypes('number').columns if k!='seed'});cs.columns=['_'.join(x) for x in cs.columns];cs.reset_index().to_csv(C/'controlled_metrics_summary.csv',index=False)
# Source group CIs for each seed; repeated masks remain within each sampled group.
rng=np.random.default_rng(20261213);ci=[]
vpos=pd.read_csv(E/'probability_stability.csv');vpos['all_correct']=vpos.all_correct.astype(bool);vpos['flip']=vpos.flip.astype(bool)
for (seed,suite),v in cp[cp.suite!='clean'].groupby(['seed','suite']):
 for baseline in ('uniform','confidence'):
  for metric in ('mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate'):
   nums=[];dens=[]
   for gid,x in v.groupby('group_id'):
    if metric=='mean_mask_accuracy':
     a=x[x.method=='learned'].correct.sum();b=x[x.method==baseline].correct.sum();n=len(x[x.method=='learned'])
    else:
     y=vpos[(vpos.seed==seed)&(vpos.suite==suite)&(vpos.group_id==gid)]
     col='all_correct' if metric=='strict_worst_position_accuracy' else 'flip'
     a=y[y.method=='learned'][col].sum();b=y[y.method==baseline][col].sum();n=len(y[y.method=='learned'])
    nums.append(a-b);dens.append(n)
   nums=np.asarray(nums);dens=np.asarray(dens);draw=rng.integers(0,len(nums),(10000,len(nums)))
   values=nums[draw].sum(1)/dens[draw].sum(1)
   ci.append(dict(seed=seed,suite=suite,comparison=f'learned-{baseline}',metric=metric,difference=nums.sum()/dens.sum(),ci_low=np.quantile(values,.025),ci_high=np.quantile(values,.975),groups=len(nums),resamples=10000))
pd.DataFrame(ci).to_csv(E/'bootstrap_per_seed.csv',index=False)
pd.DataFrame([x for x in ci if x['metric']=='mean_mask_accuracy']).to_csv(C/'bootstrap_per_seed.csv',index=False)
# Complete position status matrices, including zero cells.
t=pd.read_csv(E/'position_stability_transitions.csv');sts=['stable_correct','stable_wrong','unstable'];tr=[]
for (seed,suite,baseline),z in t.groupby(['seed','suite','baseline']):
 for a in sts:
  for b in sts:
   x=z[(z.baseline_status==a)&(z.learned_status==b)]
   tr.append(dict(seed=seed,suite=suite,baseline=baseline,baseline_status=a,learned_status=b,count=len(x),fraction=len(x)/78,real=(x.label==0).sum(),fake=(x.label==1).sum()))
pd.DataFrame(tr).to_csv(E/'position_stability_matrix.csv',index=False)
pd.DataFrame(tr).groupby(['suite','baseline','baseline_status','learned_status']).agg(count_mean=('count','mean'),count_std=('count','std'),fraction_mean=('fraction','mean'),fraction_std=('fraction','std')).reset_index().to_csv(E/'position_stability_summary.csv',index=False)
rh=pd.read_csv(E/'recovery_harm_summary.csv');rh.groupby(['suite','baseline']).agg({k:['mean','std'] for k in ['recovery_events','harm_events','net_corrected_events','recovery_rate','harm_rate','recovery_videos','harm_videos']}).to_csv(E/'recovery_harm_mean_std.csv')
# Event-level demo records retain probabilities and all four frame weights.
wide=cp[cp.suite!='clean'].pivot(index=['seed','suite','video_id','mask_id','mask','label'],columns='method',values=['probability','prediction','correct']+['w1','w2','w3','w4']).reset_index()
wide.columns=[('_'.join(map(str,x)).strip('_') if isinstance(x,tuple) else x) for x in wide.columns]
for k in ['mask','video_id','suite','seed','label','mask_id']:
 if k+'_':wide.rename(columns={k+'_':k},inplace=True)
raw=cp[(cp.suite!='clean')&(cp.method=='uniform')][['seed','suite','video_id','mask_id','p1','p2','p3','p4']]
wide=wide.merge(raw,on=['seed','suite','video_id','mask_id'],validate='one_to_one')
status=vpos.pivot(index=['seed','suite','video_id'],columns='method',values='status').reset_index()
wide=wide.merge(status,on=['seed','suite','video_id'],validate='many_to_one')
for method in ('uniform','confidence','learned'):
 wide[f'correct_{method}']=wide[f'correct_{method}'].astype(bool)
cases=[]
filters={
 'uniform_unstable_to_learned_all_correct':(wide['uniform']=='unstable')&(wide['learned']=='stable_correct'),
 'confidence_unstable_to_learned_all_correct':(wide['confidence']=='unstable')&(wide['learned']=='stable_correct'),
 'uniform_correct_learned_wrong':wide['correct_uniform']&~wide['correct_learned'],
 'learned_all_correct':wide['learned']=='stable_correct',
 'learned_all_wrong':wide['learned']=='stable_wrong',
 'all_three_flip':(wide['uniform']=='unstable')&(wide['confidence']=='unstable')&(wide['learned']=='unstable')}
for typ,flag in filters.items():
 x=wide[flag].copy();x['seed_frequency']=x.groupby(['suite','video_id']).seed.transform('nunique')
 x=x.sort_values(['seed_frequency','video_id','mask_id'],ascending=[False,True,True]).drop_duplicates(['suite','video_id','seed']).head(3)
 x['case_type']=typ;cases.append(x)
pd.concat(cases,ignore_index=True).to_csv(E/'demo_case_candidates.csv',index=False)
# A compact visual for the original paired study.
pmean=pd.read_csv(P/'position_sensitivity.csv').groupby('condition')[['G_position_flip','A_position_flip']].mean()
pmean.plot.bar(figsize=(7,4));plt.ylabel('Position Flip Rate');plt.tight_layout();plt.savefig(P/'figures/position_flip.png',dpi=160);plt.close()

pm=pd.read_csv(P/'degradation_error_groups.csv');pr=pd.read_csv(P/'recovery_harm_summary.csv');ps=pd.read_csv(P/'position_sensitivity.csv');pb=pd.read_csv(P/'bootstrap_results.csv');stage=pd.read_csv(P/'stage2_error_verification.csv');fr=pd.read_csv(P/'corrected_frame_rule_disagreement.csv')
grp=pm[pm.group.isin(['A','B','C'])].pivot_table(index=['condition','group'],columns='seed',values='count').reset_index()
rr=pr[pr.metric.isin(['overall_recovery_rate','overall_harm_rate','degradation_specific_recovery_rate','net_corrected_events'])].pivot_table(index=['condition','metric'],columns='seed',values='value').reset_index()
pos=ps.groupby('condition')[['G_position_flip','A_position_flip','G_strict_worst_accuracy','A_strict_worst_accuracy','stable_correction','newly_unstable']].mean().reset_index()
stagecount=stage.groupby(['seed','group']).size().unstack(fill_value=0).reset_index()
txt=f'''# 单域 Uniform Adapter 配对错误分析

## 数据与协议
复用 `runs_final/uniform_seed*/eval_test*.per_video.csv` 的逐视频预测；本次没有训练或重新推理。三个 seed 为 2026、2027、2028。固定测试集每个 seed 有 78 个视频、52 个 source groups。每种退化使用六个恰好两帧退化的位置，故每 seed、每条件为 468 个 video-mask events。阈值 0.5，四帧概率算术平均。四帧全 Blur 的 1111 仅用于 Stage 2 核对，未混入两帧统计。多 mask 与多 seed 是重复测量。

## 退化诱发错误与纠正
Group A 是 GenD Clean 正确、Degraded 错误、Adapter Degraded 正确；B 是前两条件相同但 Adapter Degraded 错误。B1 与 B2 是 B 的子集。C 是 GenD Degraded 正确、Adapter Degraded 错误。

{md(grp)}

Overall Recovery Rate = GenD Degraded 错而 Adapter Degraded 对 / 全部 GenD Degraded 错事件。Overall Harm Rate = GenD Degraded 对而 Adapter Degraded 错 / 全部 GenD Degraded 对事件。Degradation-specific Recovery Rate = A/(A+B)。Net Corrected Events = Overall Recovery Events − Harm Events；其单位是事件数。

{md(rr)}

Blur 的 A 为 12/13/13，B 为 4/3/3；JPEG 的 A 为 13/11/11，B 为 1/3/3；Resize 的 A 为 5/4/4，B 为 1/2/2。B2 在两帧退化三条件下均为零。Adapter 的收益不能概括为只修复退化诱发错误，因为总体纠正包括 GenD 原本在 Clean 就错的事件，同时 C 中也有新增错误。

## 位置敏感性
Position Flip 为同一视频六个 mask 预测类别不一致；Strict Worst 是六个 mask 全部正确。下面数值为对三个 seed 和每 seed 的 78 个视频求平均。

{md(pos)}

Adapter 降低了平均位置翻转比例，但仍有新出现的不稳定视频。稳定不等于正确：具体持续错误见逐视频表。

## 配对 Source-group Bootstrap
每次以原始 52 个 source groups 重采样 10,000 次，组内保留全部视频、mask 和 seed。以下差值以事件或视频的配对单位计算，区间不应解释为三个独立测试集。

{md(pb)}

## 四帧 Blur 的 Stage 2 错误视频
从 1111 的逐视频 CSV 独立计算 Group B，每个 seed 均为 4 个；B1/B2 细分如下。真实视频的错误为误报，伪造视频的错误为漏检。

{md(stagecount)}

共有 {stage.video_id.nunique()} 个不同 Video ID。逐视频概率、类别及跨 seed 出现次数保存在 `stage2_error_verification.csv`。

## 原统计修正
旧 `frame_rule_disagreement` 将基于真实标签的正确性与预测 Fake 类别比较，口径不一致。修正为“平均四帧 logits 的预测类别”与“平均四帧 Fake Probability 的预测类别”的比较，使用原始缓存与冻结 checkpoint 重新计算：

{md(fr[['seed','condition','model','disagreement_count','disagreement_rate']])}

旧 34.6%–37.2% 不应作为两规则不一致结论。错误分组的数量汇总纳入全部三个 seed，包括零样本，见 `corrected_statistics.csv`；分母为零的比率记为 N/A。

## Demo 与课程报告
`demo_case_candidates.csv` 仅列真实预测中的候选案例；若某类为空即不展示。报告适合展示纠正、持续错误、新增错误并列的表，以及 Stage 2 的真实误报和伪造漏检。不需要据此启动新的训练：本实验是已有单域模型的错误诊断，HDA 是否提供独立改进由后续同 checkpoint 对照判断。

## 局限
同源组 bootstrap 衡量该固定测试集来源组上的不确定性；它不证明跨数据集或身份完全隔离。六个 mask 与三个 seed 不能作为独立视频扩充样本量。原始图像未导出，案例表只引用项目内视频 ID。
'''
(P/'analysis_report.md').write_text(txt,encoding='utf-8')

ss=cm[['seed','suite','method','mean_mask_accuracy','worst_mask_accuracy','strict_worst_position_accuracy','position_flip_rate','clean_accuracy']]
summ=cm.groupby(['suite','method'])[['mean_mask_accuracy','strict_worst_position_accuracy','position_flip_rate','clean_accuracy']].mean().reset_index()
bd=pd.read_csv(E/'bootstrap_results.csv');hist=pd.read_csv(C/'historical_vs_controlled.csv');weights=pd.read_csv(C/'frame_weight_analysis.csv');wr=weights.groupby(['suite','method','frame_type']).mean_weight.mean().reset_index();recover=rh.groupby(['suite','baseline'])[['recovery_events','harm_events','net_corrected_events']].mean().reset_index()
ctxt=f'''# HDA 同 checkpoint 受控聚合分析

## 模型与复现
每个 seed 只加载 `runs_hda/hda_learned_seed*/best.pt`，固定 Residual Adapter、Classification Head、Reliability Scorer 和输入特征。使用原始 `heterogeneous_patterns()` 的 12 个排列和原始熵倒数 Confidence 权重；三种方法共享同一组四帧 Fake Probability，阈值均为 0.5。缓存为 `artifacts/features_{{blur_k9,jpeg_q30,resize_25}}.npz`。没有训练、改权重或重新提取特征。每 seed 每套件为 78 视频、936 事件、52 source groups。`reproducibility_checks.csv` 的九个 Learned 历史准确率均在浮点精度内还原。

## 受控性能
Mean-mask、F1、AUC、FPR、FNR 都以 video-mask event 计算；Worst-mask 为 12 个 mask 各自准确率的最小值；Strict Worst 为 12 个排列全部正确的视频比例。每 seed 的原值如下，跨 seed 均值见后表。

{md(ss)}

{md(summ)}

Learned 对 Uniform 的 Mean-mask 差：Blur+JPEG +0.32 个百分点，Blur+Resize +0.07，JPEG+Resize −0.46。对 Confidence 分别为 +0.68、+0.46、−0.11。Clean Accuracy 的跨 seed 均值为 Uniform 91.03%、Confidence 89.74%、Learned 90.17%，因此 Learned 比 Uniform 低 0.85 个百分点。

## 聚合独立贡献与历史训练混杂
`historical_vs_controlled.csv` 把分别训练的三模型结果和同一个 Learned checkpoint 切换规则的结果分开。两者不可合并求平均。受控结果不支持 Learned 在 Mean-mask Accuracy 上稳定优于 Uniform 或 Confidence；在三个 suite 中，Learned 对 Uniform 的 Strict Worst 均提高约 5 个百分点，但总体 Accuracy 提升很小或为负。论文中可以讨论最差位置稳健性的改善，不能把独立训练带来的全部差值归因于聚合规则。

## 权重机制
以下是每帧权重的平均值；每个样本有两帧 Clean、一帧退化类型 A、一帧退化类型 B。

{md(wr)}

Learned 对单帧 Clean 分配约 0.39，对单帧退化分配约 0.10；Confidence 的相应数值约 0.27 与 0.22。权重差异表明已学会偏向 Clean，但并不能单凭权重证明取证可靠性具有因果意义。逐帧正确率、最大权重及权重集中度在 `frame_weight_analysis.csv`。

## 统计区间
10,000 次 paired source-group bootstrap，组内保留所有视频、mask 和 seed。下表差值为 Learned − 对照；每 seed 的区间另见 `bootstrap_per_seed.csv`。

{md(bd)}

Mean-mask 差的三个套件区间均跨 0，不支持稳定的平均准确率优势。Clean 损失及 JPEG+Resize 的负差应在最终论文保留。

### Recommendations for Final Course Report
主结果表采用受控三策略的每 seed 与均值，另列历史独立训练结果并标明混杂。贡献应限定为在冻结模型下 Learned 对三套件的 Strict Worst 改善；图示可用 `figures/accuracy_controlled.png` 和 Error-Flip 的位置翻转图。Abstract 不应写 Learned 全面提升 Accuracy 或优于 Confidence。新的 Reliability Gating 训练不由本分析自动启动；若未来开展，应先设定独立验证集和预注册对照，避免在同一 78 视频测试集上继续选择方法。
'''
(C/'analysis_report.md').write_text(ctxt,encoding='utf-8')

fl=cm.groupby(['suite','method'])[['position_flip_rate','strict_worst_position_accuracy','worst_mask_accuracy','mean_mask_accuracy']].mean().reset_index();etxt=f'''# HDA 异构退化 Error-Flip 与位置稳定性

## 协议与来源
直接复用 `results_hda_controlled/controlled_predictions.csv`。三个 seed、每个 suite 78 个视频、12 个排列、936 个 video-mask events；每个 seed 仅对应一个 Learned checkpoint，三种聚合共享逐帧概率。阈值 0.5。方差使用总体方差（ddof=0）。相同口径下 Mean-mask Accuracy 与受控实验完全一致，复现检查见 `reproducibility_checks.csv`。与单域 Paired 分析使用不同模型与退化协议，两组数字不能直接相减。

## 位置翻转与最差位置
Position Flip 是 12 个排列中预测类别不一致；它不说明对错。Strict Worst 要求同一视频所有 12 个排列正确；Worst-mask 是 12 个排列各自准确率的最小值。以下为三个 seed 的均值：

{md(fl)}

Learned 相比 Uniform 在三套件均减少约 5.56 个百分点的 Position Flip，并提高约 5.1–5.6 个百分点的 Strict Worst。不过 Blur+JPEG 上 Learned 的 Flip 比 Confidence 高约 1.71 个百分点，JPEG+Resize 上两者相同。较低概率方差不必然带来更高准确率；逐视频的稳定错误与不稳定状态见 `probability_stability.csv`。

## 错误修复与新增错误
Recovery = 对照错误、Learned 正确；Harm = 对照正确、Learned 错误。Rate 的分母分别是对照错误事件和对照正确事件，分母为零记 N/A。以下事件数为三个 seed 的平均；每 seed 原值、Real/Fake 分布、去重视频数及事件级比率见 `recovery_harm_summary.csv`。

{md(recover)}

Learned 对 Uniform 在 JPEG+Resize 出现净新增错误约 4.33 个事件/seed；不能只报告改善案例。`position_stability_matrix.csv` 提供 Stable Correct、Stable Wrong、Unstable 的完整 3×3 转移，含零单元；`position_stability_summary.csv` 给出均值与标准差。Video-level Stable Recovery 与 event-level Recovery 不是同一个指标。

## 配对区间
以下 source-group bootstrap 抽样保留每个来源组内全部视频、mask 和 seed；10,000 次重采样。数值为 Learned − 对照。

{md(bd)}

Blur+JPEG 和 Blur+Resize 对 Uniform 的 Strict Worst 区间下界为正；JPEG+Resize 也为正。Mean-mask Accuracy 区间均跨零。区间跨零不等于证明两方法效果相同；位置翻转的区间也须与正确性一起看。

## 错误类型、位置与 Demo
`per_mask_error_analysis.csv` 完整保留 12 个排列的 Accuracy、FPR、FNR、Recovery、Harm；按帧位置的现象属于探索性结果，不推广到其他数据集。`recovery_harm_events.csv` 标记每个事件；`demo_case_candidates.csv` 仅含真实视频、mask、四帧概率、权重与三种输出。Stable Wrong 可分别是 Real 的误报和 Fake 的漏检，不能统称伪造痕迹丢失。没有从项目的人脸图像中额外导出展示素材。

### Recommendations for Final Course Report
主表同时列 Mean-mask、Worst-mask、Strict Worst 与 Position Flip；附表列 Recovery/Harm 和配对区间。Abstract 可以写 Learned 在三套件的 Strict Worst 相比 Uniform 提高约 5 个百分点，但平均准确率无稳定优势。Method Contribution 应描述冻结模型下的聚合规则，而非独立训练模型的性能差。Blur+JPEG 对 Confidence 的 Flip 变差、JPEG+Resize 的净 Harm，以及 Clean Accuracy 低于 Uniform 都需要保留。若 Learned 没有在目标错误翻转指标上全面领先，应将论文定位为受控的聚合机制诊断与局限分析。
'''
(E/'analysis_report.md').write_text(etxt,encoding='utf-8')
print('wrote reports and supplementary tables')
