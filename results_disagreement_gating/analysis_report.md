# Disagreement-Guided Reliability Gating：验证集选阈值与测试集评估

## 实际执行与数据来源
在现有 `CV_ErrorFlip_GenD` 项目内读取 `runs_hda/hda_learned_seed{2026,2027,2028}/best.pt`、三类已保存特征缓存及原始 split manifest。用冻结模型补充 validation 的逐帧和三策略预测；test 直接读取前序 `results_hda_controlled/controlled_predictions.csv`。没有训练、改动 checkpoint、重划分数据或更改 0.5 分类阈值。每个 seed 的 validation 为 78 视频、60 source groups，test 为相同的 78 视频、52 source groups。每个混合退化 suite 为 12 个排列、936 个 video-mask events。全部三种聚合共享同一个 checkpoint 和四帧概率。

`validation_predictions.csv` 是新增冻结推理，`gating_predictions.csv` 保存测试逐事件的三基线、Proposed、Reverse 和固定 0.5 混合概率。`reproducibility_checks.csv` 显示前序受控实验的三种基础聚合 Mean-mask Accuracy 均精确复现。

## 验证集分歧与阈值
分歧分数为四帧 Fake Probability 的最大值减最小值。分箱边界和候选阈值仅由 Seen Blur+JPEG validation 分位数确定。验证集分箱显示，高分歧区的错误率更高，但这不意味着高分歧必然错误。高分歧处 Learned 的独有正确事件多于 Confidence；低分歧前两箱中两策略没有独有正确事件。

| seed | bin | events | confidence_error_rate | learned_error_rate | learned_only | confidence_only | all_correct | all_wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026 | (-0.0009893, 0.0121] | 234 | 0.0043 | 0.0043 | 0 | 0 | 233 | 1 |
| 2026 | (0.0121, 0.247] | 234 | 0.0769 | 0.0769 | 0 | 0 | 216 | 18 |
| 2026 | (0.247, 0.935] | 235 | 0.1574 | 0.1404 | 13 | 9 | 188 | 22 |
| 2026 | (0.935, 1.0] | 233 | 0.2318 | 0.1159 | 40 | 13 | 152 | 13 |
| 2027 | (-0.00099214, 0.0118] | 234 | 0.0128 | 0.0128 | 0 | 0 | 231 | 3 |
| 2027 | (0.0118, 0.368] | 234 | 0.0598 | 0.0598 | 0 | 0 | 220 | 14 |
| 2027 | (0.368, 0.97] | 234 | 0.1795 | 0.1325 | 23 | 12 | 179 | 18 |
| 2027 | (0.97, 1.0] | 234 | 0.2650 | 0.1325 | 45 | 14 | 149 | 16 |
| 2028 | (-0.0009641000000000001, 0.0155] | 235 | 0.0043 | 0.0043 | 0 | 0 | 234 | 1 |
| 2028 | (0.0155, 0.268] | 233 | 0.0644 | 0.0644 | 0 | 0 | 218 | 15 |
| 2028 | (0.268, 0.876] | 235 | 0.2000 | 0.1660 | 8 | 0 | 187 | 35 |
| 2028 | (0.876, 1.0] | 233 | 0.2704 | 0.1588 | 38 | 12 | 148 | 21 |

预先固定的选择规则：先最大化 Strict Worst-position Accuracy，再比较 Mean-mask Accuracy，再按 q25、q50、q75 固定顺序打破平局。始终 Confidence 和始终 Learned 只作基线。三个 seed 都选 q25；q25 与 q50 在主、次指标上并列，故按固定顺序选 q25。没有用 test 修改阈值。

| seed | candidate | threshold | validation_strict_worst | validation_mean_mask | clean_accuracy | validation_learned_selection_fraction |
| --- | --- | --- | --- | --- | --- | --- |
| 2026 | q25 | 0.0121 | 0.7949 | 0.9156 | 0.9103 | 0.7500 |
| 2027 | q25 | 0.0118 | 0.7949 | 0.9156 | 0.9231 | 0.7500 |
| 2028 | q25 | 0.0155 | 0.8077 | 0.9017 | 0.9103 | 0.7489 |

## 测试性能与强基线
Mean-mask、F1、AUC、FPR、FNR 在 video-mask event 级计算；Worst-mask 是 12 个 mask 各自 Accuracy 的最小值；Strict Worst 是一个视频 12 个位置全部正确的比例；Position Flip 是同一视频在 12 个位置出现不同预测类别的比例。方差使用总体方差（ddof=0）。每 seed 原值如下，全部指标的每 seed、Mean±Std 见 CSV。

| seed | suite | method | mean_mask_accuracy | strict_worst_position_accuracy | position_flip_rate |
| --- | --- | --- | --- | --- | --- |
| 2026 | seen_blur_jpeg | uniform | 0.9081 | 0.8077 | 0.1667 |
| 2026 | seen_blur_jpeg | confidence | 0.9038 | 0.8462 | 0.1026 |
| 2026 | seen_blur_jpeg | learned | 0.9113 | 0.8590 | 0.1154 |
| 2026 | seen_blur_jpeg | proposed | 0.9113 | 0.8590 | 0.1154 |
| 2026 | seen_blur_jpeg | reverse | 0.9038 | 0.8462 | 0.1026 |
| 2026 | seen_blur_jpeg | mixture_05 | 0.9060 | 0.8590 | 0.0897 |
| 2026 | unseen_blur_resize | uniform | 0.9156 | 0.8333 | 0.1282 |
| 2026 | unseen_blur_resize | confidence | 0.9113 | 0.8333 | 0.1154 |
| 2026 | unseen_blur_resize | learned | 0.9145 | 0.8846 | 0.0769 |
| 2026 | unseen_blur_resize | proposed | 0.9145 | 0.8846 | 0.0769 |
| 2026 | unseen_blur_resize | reverse | 0.9113 | 0.8333 | 0.1154 |
| 2026 | unseen_blur_resize | mixture_05 | 0.9081 | 0.8718 | 0.0769 |
| 2026 | unseen_jpeg_resize | uniform | 0.9167 | 0.8077 | 0.1667 |
| 2026 | unseen_jpeg_resize | confidence | 0.9081 | 0.8333 | 0.1154 |
| 2026 | unseen_jpeg_resize | learned | 0.9092 | 0.8718 | 0.0897 |
| 2026 | unseen_jpeg_resize | proposed | 0.9092 | 0.8718 | 0.0897 |
| 2026 | unseen_jpeg_resize | reverse | 0.9081 | 0.8333 | 0.1154 |
| 2026 | unseen_jpeg_resize | mixture_05 | 0.9071 | 0.8590 | 0.0897 |
| 2027 | seen_blur_jpeg | uniform | 0.9060 | 0.7949 | 0.1795 |
| 2027 | seen_blur_jpeg | confidence | 0.9103 | 0.8333 | 0.1154 |
| 2027 | seen_blur_jpeg | learned | 0.9071 | 0.8590 | 0.1154 |
| 2027 | seen_blur_jpeg | proposed | 0.9071 | 0.8590 | 0.1154 |
| 2027 | seen_blur_jpeg | reverse | 0.9103 | 0.8333 | 0.1154 |
| 2027 | seen_blur_jpeg | mixture_05 | 0.9135 | 0.8590 | 0.1026 |
| 2027 | unseen_blur_resize | uniform | 0.9156 | 0.8077 | 0.1667 |
| 2027 | unseen_blur_resize | confidence | 0.9135 | 0.8333 | 0.1282 |
| 2027 | unseen_blur_resize | learned | 0.9167 | 0.8846 | 0.1026 |
| 2027 | unseen_blur_resize | proposed | 0.9167 | 0.8846 | 0.1026 |
| 2027 | unseen_blur_resize | reverse | 0.9135 | 0.8333 | 0.1282 |
| 2027 | unseen_blur_resize | mixture_05 | 0.9177 | 0.8846 | 0.0897 |
| 2027 | unseen_jpeg_resize | uniform | 0.9092 | 0.7692 | 0.2051 |
| 2027 | unseen_jpeg_resize | confidence | 0.9188 | 0.8333 | 0.1282 |
| 2027 | unseen_jpeg_resize | learned | 0.9092 | 0.8462 | 0.1410 |
| 2027 | unseen_jpeg_resize | proposed | 0.9092 | 0.8462 | 0.1410 |
| 2027 | unseen_jpeg_resize | reverse | 0.9188 | 0.8333 | 0.1282 |
| 2027 | unseen_jpeg_resize | mixture_05 | 0.9113 | 0.8462 | 0.1282 |
| 2028 | seen_blur_jpeg | uniform | 0.9017 | 0.8205 | 0.1538 |
| 2028 | seen_blur_jpeg | confidence | 0.8910 | 0.8718 | 0.0641 |
| 2028 | seen_blur_jpeg | learned | 0.9071 | 0.8590 | 0.1026 |
| 2028 | seen_blur_jpeg | proposed | 0.9071 | 0.8590 | 0.1026 |
| 2028 | seen_blur_jpeg | reverse | 0.8910 | 0.8718 | 0.0641 |
| 2028 | seen_blur_jpeg | mixture_05 | 0.8964 | 0.8718 | 0.0769 |
| 2028 | unseen_blur_resize | uniform | 0.9103 | 0.8333 | 0.1410 |
| 2028 | unseen_blur_resize | confidence | 0.9049 | 0.8718 | 0.0769 |
| 2028 | unseen_blur_resize | learned | 0.9124 | 0.8718 | 0.0897 |
| 2028 | unseen_blur_resize | proposed | 0.9124 | 0.8718 | 0.0897 |
| 2028 | unseen_blur_resize | reverse | 0.9049 | 0.8718 | 0.0769 |
| 2028 | unseen_blur_resize | mixture_05 | 0.9060 | 0.8718 | 0.0769 |
| 2028 | unseen_jpeg_resize | uniform | 0.9156 | 0.8462 | 0.1282 |
| 2028 | unseen_jpeg_resize | confidence | 0.9038 | 0.8590 | 0.0897 |
| 2028 | unseen_jpeg_resize | learned | 0.9092 | 0.8718 | 0.1026 |
| 2028 | unseen_jpeg_resize | proposed | 0.9092 | 0.8718 | 0.1026 |
| 2028 | unseen_jpeg_resize | reverse | 0.9038 | 0.8590 | 0.0897 |
| 2028 | unseen_jpeg_resize | mixture_05 | 0.9049 | 0.8718 | 0.0897 |

跨 seed 均值：

| suite | method | mean_mask_accuracy | strict_worst_position_accuracy | position_flip_rate | worst_mask_accuracy |
| --- | --- | --- | --- | --- | --- |
| seen_blur_jpeg | confidence | 0.9017 | 0.8504 | 0.0940 | 0.8803 |
| seen_blur_jpeg | learned | 0.9085 | 0.8590 | 0.1111 | 0.8932 |
| seen_blur_jpeg | mixture_05 | 0.9053 | 0.8632 | 0.0897 | 0.8932 |
| seen_blur_jpeg | proposed | 0.9085 | 0.8590 | 0.1111 | 0.8932 |
| seen_blur_jpeg | reverse | 0.9017 | 0.8504 | 0.0940 | 0.8803 |
| seen_blur_jpeg | uniform | 0.9053 | 0.8077 | 0.1667 | 0.8846 |
| unseen_blur_resize | confidence | 0.9099 | 0.8462 | 0.1068 | 0.8889 |
| unseen_blur_resize | learned | 0.9145 | 0.8803 | 0.0897 | 0.8974 |
| unseen_blur_resize | mixture_05 | 0.9106 | 0.8761 | 0.0812 | 0.9017 |
| unseen_blur_resize | proposed | 0.9145 | 0.8803 | 0.0897 | 0.8974 |
| unseen_blur_resize | reverse | 0.9099 | 0.8462 | 0.1068 | 0.8889 |
| unseen_blur_resize | uniform | 0.9138 | 0.8248 | 0.1453 | 0.8932 |
| unseen_jpeg_resize | confidence | 0.9103 | 0.8419 | 0.1111 | 0.8846 |
| unseen_jpeg_resize | learned | 0.9092 | 0.8632 | 0.1111 | 0.8846 |
| unseen_jpeg_resize | mixture_05 | 0.9078 | 0.8590 | 0.1026 | 0.8932 |
| unseen_jpeg_resize | proposed | 0.9092 | 0.8632 | 0.1111 | 0.8846 |
| unseen_jpeg_resize | reverse | 0.9103 | 0.8419 | 0.1111 | 0.8846 |
| unseen_jpeg_resize | uniform | 0.9138 | 0.8077 | 0.1667 | 0.8932 |

Proposed 与固定 Learned 的所有测试事件**预测类别完全相同**。因此 Accuracy、F1、FPR、FNR、Worst-mask、Strict Worst 和 Position Flip 完全相同；AUC 与概率方差可因概率值变化而不同。Proposed 对 Confidence 的 Mean-mask 差在三个 suite 为 +0.68、+0.46、−0.11 个百分点；这是原有 Learned 与 Confidence 的差，不是门控的独立收益。

| seed | suite | events | confidence_selected | learned_selected | probability_changed_vs_learned | class_changed_vs_learned | confidence_learned_class_disagreements | class_disagreements_in_confidence_region | proposed_vs_learned_accuracy_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026 | seen_blur_jpeg | 936 | 383 | 553 | 383 | 0 | 39 | 0 | 0.0000 |
| 2026 | unseen_blur_resize | 936 | 357 | 579 | 356 | 0 | 33 | 0 | 0.0000 |
| 2026 | unseen_jpeg_resize | 936 | 369 | 567 | 369 | 0 | 35 | 0 | 0.0000 |
| 2027 | seen_blur_jpeg | 936 | 375 | 561 | 374 | 0 | 49 | 0 | 0.0000 |
| 2027 | unseen_blur_resize | 936 | 366 | 570 | 366 | 0 | 41 | 0 | 0.0000 |
| 2027 | unseen_jpeg_resize | 936 | 367 | 569 | 366 | 0 | 51 | 0 | 0.0000 |
| 2028 | seen_blur_jpeg | 936 | 407 | 529 | 407 | 0 | 19 | 0 | 0.0000 |
| 2028 | unseen_blur_resize | 936 | 405 | 531 | 405 | 0 | 13 | 0 | 0.0000 |
| 2028 | unseen_jpeg_resize | 936 | 399 | 537 | 399 | 0 | 17 | 0 | 0.0000 |

门控确实选择了两种策略：test 中约 57%–62% 的事件选 Learned，其余选 Confidence。相对 Learned，有 3,425/8,424 个混合退化事件概率值变化，但 0 个事件跨过 0.5 分类阈值。在选择 Confidence 的区域，Confidence 与 Learned 的预测类别本来一致。因此动态选择并未产生新的正确分类或位置稳定性改善。

## 消融与错误修复
Reverse Gating 在分类指标上等于固定 Confidence；固定 0.5 混合在某些套件的 Position Flip 更低，但不稳定支配平均准确率或 Strict Worst。Random Gating 用 validation 中 Proposed 的 Learned 使用比例，100 个固定随机种子，无测试集择优：

| seed | suite | mean_mask_accuracy_mean | mean_mask_accuracy_std | strict_worst_position_accuracy_mean | position_flip_rate_mean |
| --- | --- | --- | --- | --- | --- |
| 2026 | seen_blur_jpeg | 0.9096 | 0.0027 | 0.8558 | 0.1176 |
| 2026 | unseen_blur_resize | 0.9142 | 0.0027 | 0.8617 | 0.0999 |
| 2026 | unseen_jpeg_resize | 0.9091 | 0.0027 | 0.8567 | 0.1049 |
| 2027 | seen_blur_jpeg | 0.9080 | 0.0033 | 0.8408 | 0.1328 |
| 2027 | unseen_blur_resize | 0.9163 | 0.0031 | 0.8556 | 0.1286 |
| 2027 | unseen_jpeg_resize | 0.9117 | 0.0032 | 0.8405 | 0.1421 |
| 2028 | seen_blur_jpeg | 0.9034 | 0.0022 | 0.8628 | 0.0963 |
| 2028 | unseen_blur_resize | 0.9104 | 0.0018 | 0.8718 | 0.0897 |
| 2028 | unseen_jpeg_resize | 0.9077 | 0.0020 | 0.8688 | 0.1014 |

Proposed 相对三个基线的 Recovery/Harm 见完整每 seed 表；以下为每 seed 事件数的三 seed 均值。相对 Learned 的 Recovery 与 Harm 均为零；相对 Confidence 的净变化沿用 Learned 的原始差异。Real 误报与 Fake 漏检拆分、去重视频数和分母明确的比率见 `recovery_harm_analysis.csv`。

| suite | baseline | recovery | harm | net |
| --- | --- | --- | --- | --- |
| seen_blur_jpeg | confidence | 21.0000 | 14.6667 | 6.3333 |
| seen_blur_jpeg | learned | 0.0000 | 0.0000 | 0.0000 |
| seen_blur_jpeg | uniform | 23.6667 | 20.6667 | 3.0000 |
| unseen_blur_resize | confidence | 16.6667 | 12.3333 | 4.3333 |
| unseen_blur_resize | learned | 0.0000 | 0.0000 | 0.0000 |
| unseen_blur_resize | uniform | 19.6667 | 19.0000 | 0.6667 |
| unseen_jpeg_resize | confidence | 16.6667 | 17.6667 | -1.0000 |
| unseen_jpeg_resize | learned | 0.0000 | 0.0000 | 0.0000 |
| unseen_jpeg_resize | uniform | 23.3333 | 27.6667 | -4.3333 |

门控没有修复 Learned 原有错误，也没有引入 Learned 原本没有的分类错误。因为硬门控只在 Confidence 与 Learned 之间二选一，若两者同一事件都错，Proposed 不可能给出第三种正确预测。清晰视频准确率如下；Proposed 未恢复 Uniform 的 Clean Accuracy：

| seed | confidence | learned | proposed | uniform |
| --- | --- | --- | --- | --- |
| 2026 | 0.8974 | 0.8974 | 0.8974 | 0.9103 |
| 2027 | 0.8974 | 0.9103 | 0.9103 | 0.9103 |
| 2028 | 0.8974 | 0.8974 | 0.8974 | 0.9103 |

## 配对 Source-group Bootstrap
每次抽样以 52 个来源组为单位，保留组内全部视频、12 个 mask 及同一组的三个 seed；10,000 次重采样，以下是三 seed 平均差的 95% 区间。每 seed 区间也保存在 `bootstrap_results.csv`。

| suite | comparison | metric | difference | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| seen_blur_jpeg | proposed-uniform | mean_mask_accuracy | 0.0032 | -0.0285 | 0.0331 |
| seen_blur_jpeg | proposed-uniform | strict_worst_position_accuracy | 0.0513 | 0.0143 | 0.0958 |
| seen_blur_jpeg | proposed-uniform | position_flip_rate | -0.0556 | -0.1098 | 0.0000 |
| seen_blur_jpeg | proposed-confidence | mean_mask_accuracy | 0.0068 | -0.0169 | 0.0306 |
| seen_blur_jpeg | proposed-confidence | strict_worst_position_accuracy | 0.0085 | -0.0183 | 0.0342 |
| seen_blur_jpeg | proposed-confidence | position_flip_rate | 0.0171 | -0.0233 | 0.0649 |
| seen_blur_jpeg | proposed-learned | mean_mask_accuracy | 0.0000 | 0.0000 | 0.0000 |
| seen_blur_jpeg | proposed-learned | strict_worst_position_accuracy | 0.0000 | 0.0000 | 0.0000 |
| seen_blur_jpeg | proposed-learned | position_flip_rate | 0.0000 | 0.0000 | 0.0000 |
| unseen_blur_resize | proposed-uniform | mean_mask_accuracy | 0.0007 | -0.0307 | 0.0305 |
| unseen_blur_resize | proposed-uniform | strict_worst_position_accuracy | 0.0556 | 0.0098 | 0.1084 |
| unseen_blur_resize | proposed-uniform | position_flip_rate | -0.0556 | -0.1152 | 0.0000 |
| unseen_blur_resize | proposed-confidence | mean_mask_accuracy | 0.0046 | -0.0254 | 0.0310 |
| unseen_blur_resize | proposed-confidence | strict_worst_position_accuracy | 0.0342 | 0.0000 | 0.0714 |
| unseen_blur_resize | proposed-confidence | position_flip_rate | -0.0171 | -0.0630 | 0.0295 |
| unseen_blur_resize | proposed-learned | mean_mask_accuracy | 0.0000 | 0.0000 | 0.0000 |
| unseen_blur_resize | proposed-learned | strict_worst_position_accuracy | 0.0000 | 0.0000 | 0.0000 |
| unseen_blur_resize | proposed-learned | position_flip_rate | 0.0000 | 0.0000 | 0.0000 |
| unseen_jpeg_resize | proposed-uniform | mean_mask_accuracy | -0.0046 | -0.0417 | 0.0300 |
| unseen_jpeg_resize | proposed-uniform | strict_worst_position_accuracy | 0.0556 | 0.0188 | 0.0978 |
| unseen_jpeg_resize | proposed-uniform | position_flip_rate | -0.0556 | -0.1053 | -0.0045 |
| unseen_jpeg_resize | proposed-confidence | mean_mask_accuracy | -0.0011 | -0.0304 | 0.0251 |
| unseen_jpeg_resize | proposed-confidence | strict_worst_position_accuracy | 0.0214 | -0.0041 | 0.0513 |
| unseen_jpeg_resize | proposed-confidence | position_flip_rate | 0.0000 | -0.0398 | 0.0427 |
| unseen_jpeg_resize | proposed-learned | mean_mask_accuracy | 0.0000 | 0.0000 | 0.0000 |
| unseen_jpeg_resize | proposed-learned | strict_worst_position_accuracy | 0.0000 | 0.0000 | 0.0000 |
| unseen_jpeg_resize | proposed-learned | position_flip_rate | 0.0000 | 0.0000 | 0.0000 |

Proposed − Learned 的分类指标差恒为零，区间 [0,0] 是逐事件预测类别相同的确定性结果，不应表述为证明两个概率输出或所有潜在应用完全等价。对 Confidence 的 Mean-mask 区间均跨零。区间跨零不等于证明没有真实效应，但此门控相对固定 Learned 没有观察到任何分类增益。

## Demo 与局限
真实案例的逐帧概率、分歧、阈值、聚合选择和三策略输出见 `demo_case_candidates.csv`。各类入选数：

| case_type | cases |
| --- | --- |
| both_wrong_proposed_wrong | 3 |
| confidence_unstable_to_proposed_stable_correct | 3 |
| confidence_wrong_learned_and_proposed_correct | 3 |
| proposed_harms_confidence | 3 |
| proposed_remains_unstable | 3 |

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
