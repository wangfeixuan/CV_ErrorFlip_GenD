# HDA 异构退化 Error-Flip 与位置稳定性

## 协议与来源
直接复用 `results_hda_controlled/controlled_predictions.csv`。三个 seed、每个 suite 78 个视频、12 个排列、936 个 video-mask events；每个 seed 仅对应一个 Learned checkpoint，三种聚合共享逐帧概率。阈值 0.5。方差使用总体方差（ddof=0）。相同口径下 Mean-mask Accuracy 与受控实验完全一致，复现检查见 `reproducibility_checks.csv`。与单域 Paired 分析使用不同模型与退化协议，两组数字不能直接相减。

## 位置翻转与最差位置
Position Flip 是 12 个排列中预测类别不一致；它不说明对错。Strict Worst 要求同一视频所有 12 个排列正确；Worst-mask 是 12 个排列各自准确率的最小值。以下为三个 seed 的均值：

| suite | method | position_flip_rate | strict_worst_position_accuracy | worst_mask_accuracy | mean_mask_accuracy |
| --- | --- | --- | --- | --- | --- |
| seen_blur_jpeg | confidence | 0.0940 | 0.8504 | 0.8803 | 0.9017 |
| seen_blur_jpeg | learned | 0.1111 | 0.8590 | 0.8932 | 0.9085 |
| seen_blur_jpeg | uniform | 0.1667 | 0.8077 | 0.8846 | 0.9053 |
| unseen_blur_resize | confidence | 0.1068 | 0.8462 | 0.8889 | 0.9099 |
| unseen_blur_resize | learned | 0.0897 | 0.8803 | 0.8974 | 0.9145 |
| unseen_blur_resize | uniform | 0.1453 | 0.8248 | 0.8932 | 0.9138 |
| unseen_jpeg_resize | confidence | 0.1111 | 0.8419 | 0.8846 | 0.9103 |
| unseen_jpeg_resize | learned | 0.1111 | 0.8632 | 0.8846 | 0.9092 |
| unseen_jpeg_resize | uniform | 0.1667 | 0.8077 | 0.8932 | 0.9138 |

Learned 相比 Uniform 在三套件均减少约 5.56 个百分点的 Position Flip，并提高约 5.1–5.6 个百分点的 Strict Worst。不过 Blur+JPEG 上 Learned 的 Flip 比 Confidence 高约 1.71 个百分点，JPEG+Resize 上两者相同。较低概率方差不必然带来更高准确率；逐视频的稳定错误与不稳定状态见 `probability_stability.csv`。

## 错误修复与新增错误
Recovery = 对照错误、Learned 正确；Harm = 对照正确、Learned 错误。Rate 的分母分别是对照错误事件和对照正确事件，分母为零记 N/A。以下事件数为三个 seed 的平均；每 seed 原值、Real/Fake 分布、去重视频数及事件级比率见 `recovery_harm_summary.csv`。

| suite | baseline | recovery_events | harm_events | net_corrected_events |
| --- | --- | --- | --- | --- |
| seen_blur_jpeg | confidence | 21.0000 | 14.6667 | 6.3333 |
| seen_blur_jpeg | uniform | 23.6667 | 20.6667 | 3.0000 |
| unseen_blur_resize | confidence | 16.6667 | 12.3333 | 4.3333 |
| unseen_blur_resize | uniform | 19.6667 | 19.0000 | 0.6667 |
| unseen_jpeg_resize | confidence | 16.6667 | 17.6667 | -1.0000 |
| unseen_jpeg_resize | uniform | 23.3333 | 27.6667 | -4.3333 |

Learned 对 Uniform 在 JPEG+Resize 出现净新增错误约 4.33 个事件/seed；不能只报告改善案例。`position_stability_matrix.csv` 提供 Stable Correct、Stable Wrong、Unstable 的完整 3×3 转移，含零单元；`position_stability_summary.csv` 给出均值与标准差。Video-level Stable Recovery 与 event-level Recovery 不是同一个指标。

## 配对区间
以下 source-group bootstrap 抽样保留每个来源组内全部视频、mask 和 seed；10,000 次重采样。数值为 Learned − 对照。

| suite | comparison | metric | difference | ci_low | ci_high | groups | resamples | unit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seen_blur_jpeg | learned-uniform | mean_mask_accuracy | 0.0032 | -0.0285 | 0.0331 | 52 | 10000 | source_group |
| seen_blur_jpeg | learned-uniform | strict_worst_position_accuracy | 0.0513 | 0.0145 | 0.0947 | 52 | 10000 | source_group |
| seen_blur_jpeg | learned-uniform | position_flip_rate | -0.0556 | -0.1096 | 0.0000 | 52 | 10000 | source_group |
| seen_blur_jpeg | learned-confidence | mean_mask_accuracy | 0.0068 | -0.0170 | 0.0308 | 52 | 10000 | source_group |
| seen_blur_jpeg | learned-confidence | strict_worst_position_accuracy | 0.0085 | -0.0183 | 0.0342 | 52 | 10000 | source_group |
| seen_blur_jpeg | learned-confidence | position_flip_rate | 0.0171 | -0.0231 | 0.0649 | 52 | 10000 | source_group |
| unseen_blur_resize | learned-uniform | mean_mask_accuracy | 0.0007 | -0.0313 | 0.0296 | 52 | 10000 | source_group |
| unseen_blur_resize | learned-uniform | strict_worst_position_accuracy | 0.0556 | 0.0095 | 0.1070 | 52 | 10000 | source_group |
| unseen_blur_resize | learned-uniform | position_flip_rate | -0.0556 | -0.1139 | 0.0000 | 52 | 10000 | source_group |
| unseen_blur_resize | learned-confidence | mean_mask_accuracy | 0.0046 | -0.0260 | 0.0316 | 52 | 10000 | source_group |
| unseen_blur_resize | learned-confidence | strict_worst_position_accuracy | 0.0342 | 0.0037 | 0.0720 | 52 | 10000 | source_group |
| unseen_blur_resize | learned-confidence | position_flip_rate | -0.0171 | -0.0614 | 0.0294 | 52 | 10000 | source_group |
| unseen_jpeg_resize | learned-uniform | mean_mask_accuracy | -0.0046 | -0.0418 | 0.0285 | 52 | 10000 | source_group |
| unseen_jpeg_resize | learned-uniform | strict_worst_position_accuracy | 0.0556 | 0.0185 | 0.0976 | 52 | 10000 | source_group |
| unseen_jpeg_resize | learned-uniform | position_flip_rate | -0.0556 | -0.1047 | -0.0044 | 52 | 10000 | source_group |
| unseen_jpeg_resize | learned-confidence | mean_mask_accuracy | -0.0011 | -0.0310 | 0.0258 | 52 | 10000 | source_group |
| unseen_jpeg_resize | learned-confidence | strict_worst_position_accuracy | 0.0214 | -0.0042 | 0.0513 | 52 | 10000 | source_group |
| unseen_jpeg_resize | learned-confidence | position_flip_rate | 0.0000 | -0.0402 | 0.0417 | 52 | 10000 | source_group |

Blur+JPEG 和 Blur+Resize 对 Uniform 的 Strict Worst 区间下界为正；JPEG+Resize 也为正。Mean-mask Accuracy 区间均跨零。区间跨零不等于证明两方法效果相同；位置翻转的区间也须与正确性一起看。

## 错误类型、位置与 Demo
`per_mask_error_analysis.csv` 完整保留 12 个排列的 Accuracy、FPR、FNR、Recovery、Harm；按帧位置的现象属于探索性结果，不推广到其他数据集。`recovery_harm_events.csv` 标记每个事件；`demo_case_candidates.csv` 仅含真实视频、mask、四帧概率、权重与三种输出。Stable Wrong 可分别是 Real 的误报和 Fake 的漏检，不能统称伪造痕迹丢失。没有从项目的人脸图像中额外导出展示素材。

### Recommendations for Final Course Report
主表同时列 Mean-mask、Worst-mask、Strict Worst 与 Position Flip；附表列 Recovery/Harm 和配对区间。Abstract 可以写 Learned 在三套件的 Strict Worst 相比 Uniform 提高约 5 个百分点，但平均准确率无稳定优势。Method Contribution 应描述冻结模型下的聚合规则，而非独立训练模型的性能差。Blur+JPEG 对 Confidence 的 Flip 变差、JPEG+Resize 的净 Harm，以及 Clean Accuracy 低于 Uniform 都需要保留。若 Learned 没有在目标错误翻转指标上全面领先，应将论文定位为受控的聚合机制诊断与局限分析。
