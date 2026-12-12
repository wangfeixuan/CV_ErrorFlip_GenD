# 单域 Uniform Adapter 配对错误分析

## 数据与协议
复用 `runs_final/uniform_seed*/eval_test*.per_video.csv` 的逐视频预测；本次没有训练或重新推理。三个 seed 为 2026、2027、2028。固定测试集每个 seed 有 78 个视频、52 个 source groups。每种退化使用六个恰好两帧退化的位置，故每 seed、每条件为 468 个 video-mask events。阈值 0.5，四帧概率算术平均。四帧全 Blur 的 1111 仅用于 Stage 2 核对，未混入两帧统计。多 mask 与多 seed 是重复测量。

## 退化诱发错误与纠正
Group A 是 GenD Clean 正确、Degraded 错误、Adapter Degraded 正确；B 是前两条件相同但 Adapter Degraded 错误。B1 与 B2 是 B 的子集。C 是 GenD Degraded 正确、Adapter Degraded 错误。

| condition | group | 2026 | 2027 | 2028 |
| --- | --- | --- | --- | --- |
| blur | A | 12.0000 | 13.0000 | 13.0000 |
| blur | B | 4.0000 | 3.0000 | 3.0000 |
| blur | C | 8.0000 | 12.0000 | 12.0000 |
| jpeg | A | 13.0000 | 11.0000 | 11.0000 |
| jpeg | B | 1.0000 | 3.0000 | 3.0000 |
| jpeg | C | 13.0000 | 17.0000 | 18.0000 |
| resize | A | 5.0000 | 4.0000 | 4.0000 |
| resize | B | 1.0000 | 2.0000 | 2.0000 |
| resize | C | 14.0000 | 15.0000 | 18.0000 |

Overall Recovery Rate = GenD Degraded 错而 Adapter Degraded 对 / 全部 GenD Degraded 错事件。Overall Harm Rate = GenD Degraded 对而 Adapter Degraded 错 / 全部 GenD Degraded 对事件。Degradation-specific Recovery Rate = A/(A+B)。Net Corrected Events = Overall Recovery Events − Harm Events；其单位是事件数。

| condition | metric | 2026 | 2027 | 2028 |
| --- | --- | --- | --- | --- |
| blur | degradation_specific_recovery_rate | 0.7500 | 0.8125 | 0.8125 |
| blur | net_corrected_events | 33.0000 | 32.0000 | 37.0000 |
| blur | overall_harm_rate | 0.0206 | 0.0308 | 0.0308 |
| blur | overall_recovery_rate | 0.5190 | 0.5570 | 0.6203 |
| jpeg | degradation_specific_recovery_rate | 0.9286 | 0.7857 | 0.7857 |
| jpeg | net_corrected_events | 25.0000 | 17.0000 | 22.0000 |
| jpeg | overall_harm_rate | 0.0316 | 0.0413 | 0.0437 |
| jpeg | overall_recovery_rate | 0.6786 | 0.6071 | 0.7143 |
| resize | degradation_specific_recovery_rate | 0.8333 | 0.6667 | 0.6667 |
| resize | net_corrected_events | 11.0000 | 12.0000 | 17.0000 |
| resize | overall_harm_rate | 0.0338 | 0.0362 | 0.0435 |
| resize | overall_recovery_rate | 0.4630 | 0.5000 | 0.6481 |

Blur 的 A 为 12/13/13，B 为 4/3/3；JPEG 的 A 为 13/11/11，B 为 1/3/3；Resize 的 A 为 5/4/4，B 为 1/2/2。B2 在两帧退化三条件下均为零。Adapter 的收益不能概括为只修复退化诱发错误，因为总体纠正包括 GenD 原本在 Clean 就错的事件，同时 C 中也有新增错误。

## 位置敏感性
Position Flip 为同一视频六个 mask 预测类别不一致；Strict Worst 是六个 mask 全部正确。下面数值为对三个 seed 和每 seed 的 78 个视频求平均。

| condition | G_position_flip | A_position_flip | G_strict_worst_accuracy | A_strict_worst_accuracy | stable_correction | newly_unstable |
| --- | --- | --- | --- | --- | --- | --- |
| blur | 0.1026 | 0.0726 | 0.7692 | 0.8803 | 0.1410 | 0.0556 |
| jpeg | 0.1795 | 0.0983 | 0.7564 | 0.8590 | 0.1581 | 0.0513 |
| resize | 0.1154 | 0.0940 | 0.7949 | 0.8675 | 0.1111 | 0.0598 |

Adapter 降低了平均位置翻转比例，但仍有新出现的不稳定视频。稳定不等于正确：具体持续错误见逐视频表。

## 配对 Source-group Bootstrap
每次以原始 52 个 source groups 重采样 10,000 次，组内保留全部视频、mask 和 seed。以下差值以事件或视频的配对单位计算，区间不应解释为三个独立测试集。

| condition | metric | estimate | ci_low | ci_high | resamples | groups | unit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| blur | accuracy_difference | 0.0726 | 0.0146 | 0.1404 | 10000 | 52 | source_group |
| blur | degradation_error_difference | -0.0028 | -0.0385 | 0.0315 | 10000 | 52 | source_group |
| jpeg | accuracy_difference | 0.0456 | -0.0167 | 0.1081 | 10000 | 52 | source_group |
| jpeg | degradation_error_difference | 0.0000 | -0.0282 | 0.0257 | 10000 | 52 | source_group |
| resize | accuracy_difference | 0.0285 | -0.0243 | 0.0817 | 10000 | 52 | source_group |
| resize | degradation_error_difference | -0.0185 | -0.0457 | 0.0044 | 10000 | 52 | source_group |

## 四帧 Blur 的 Stage 2 错误视频
从 1111 的逐视频 CSV 独立计算 Group B，每个 seed 均为 4 个；B1/B2 细分如下。真实视频的错误为误报，伪造视频的错误为漏检。

| seed | B1 | B2 |
| --- | --- | --- |
| 2026 | 4 | 0 |
| 2027 | 3 | 1 |
| 2028 | 4 | 0 |

共有 6 个不同 Video ID。逐视频概率、类别及跨 seed 出现次数保存在 `stage2_error_verification.csv`。

## 原统计修正
旧 `frame_rule_disagreement` 将基于真实标签的正确性与预测 Fake 类别比较，口径不一致。修正为“平均四帧 logits 的预测类别”与“平均四帧 Fake Probability 的预测类别”的比较，使用原始缓存与冻结 checkpoint 重新计算：

| seed | condition | model | disagreement_count | disagreement_rate |
| --- | --- | --- | --- | --- |
| 2026 | clean | GenD | 1 | 0.0128 |
| 2026 | clean | Uniform_Adapter | 1 | 0.0128 |
| 2026 | blur_1111 | GenD | 0 | 0.0000 |
| 2026 | blur_1111 | Uniform_Adapter | 0 | 0.0000 |
| 2026 | jpeg_1111 | GenD | 1 | 0.0128 |
| 2026 | jpeg_1111 | Uniform_Adapter | 2 | 0.0256 |
| 2026 | resize_1111 | GenD | 0 | 0.0000 |
| 2026 | resize_1111 | Uniform_Adapter | 0 | 0.0000 |
| 2027 | clean | GenD | 1 | 0.0128 |
| 2027 | clean | Uniform_Adapter | 0 | 0.0000 |
| 2027 | blur_1111 | GenD | 0 | 0.0000 |
| 2027 | blur_1111 | Uniform_Adapter | 0 | 0.0000 |
| 2027 | jpeg_1111 | GenD | 1 | 0.0128 |
| 2027 | jpeg_1111 | Uniform_Adapter | 2 | 0.0256 |
| 2027 | resize_1111 | GenD | 0 | 0.0000 |
| 2027 | resize_1111 | Uniform_Adapter | 3 | 0.0385 |
| 2028 | clean | GenD | 1 | 0.0128 |
| 2028 | clean | Uniform_Adapter | 1 | 0.0128 |
| 2028 | blur_1111 | GenD | 0 | 0.0000 |
| 2028 | blur_1111 | Uniform_Adapter | 3 | 0.0385 |
| 2028 | jpeg_1111 | GenD | 1 | 0.0128 |
| 2028 | jpeg_1111 | Uniform_Adapter | 2 | 0.0256 |
| 2028 | resize_1111 | GenD | 0 | 0.0000 |
| 2028 | resize_1111 | Uniform_Adapter | 5 | 0.0641 |

旧 34.6%–37.2% 不应作为两规则不一致结论。错误分组的数量汇总纳入全部三个 seed，包括零样本，见 `corrected_statistics.csv`；分母为零的比率记为 N/A。

## Demo 与课程报告
`demo_case_candidates.csv` 仅列真实预测中的候选案例；若某类为空即不展示。报告适合展示纠正、持续错误、新增错误并列的表，以及 Stage 2 的真实误报和伪造漏检。不需要据此启动新的训练：本实验是已有单域模型的错误诊断，HDA 是否提供独立改进由后续同 checkpoint 对照判断。

## 局限
同源组 bootstrap 衡量该固定测试集来源组上的不确定性；它不证明跨数据集或身份完全隔离。六个 mask 与三个 seed 不能作为独立视频扩充样本量。原始图像未导出，案例表只引用项目内视频 ID。
