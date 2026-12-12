# HDA 同 checkpoint 受控聚合分析

## 模型与复现
每个 seed 只加载 `runs_hda/hda_learned_seed*/best.pt`，固定 Residual Adapter、Classification Head、Reliability Scorer 和输入特征。使用原始 `heterogeneous_patterns()` 的 12 个排列和原始熵倒数 Confidence 权重；三种方法共享同一组四帧 Fake Probability，阈值均为 0.5。缓存为 `artifacts/features_{blur_k9,jpeg_q30,resize_25}.npz`。没有训练、改权重或重新提取特征。每 seed 每套件为 78 视频、936 事件、52 source groups。`reproducibility_checks.csv` 的九个 Learned 历史准确率均在浮点精度内还原。

## 受控性能
Mean-mask、F1、AUC、FPR、FNR 都以 video-mask event 计算；Worst-mask 为 12 个 mask 各自准确率的最小值；Strict Worst 为 12 个排列全部正确的视频比例。每 seed 的原值如下，跨 seed 均值见后表。

| seed | suite | method | mean_mask_accuracy | worst_mask_accuracy | strict_worst_position_accuracy | position_flip_rate | clean_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026 | seen_blur_jpeg | confidence | 0.9038 | 0.8718 | 0.8462 | 0.1026 | 0.8974 |
| 2026 | seen_blur_jpeg | learned | 0.9113 | 0.8974 | 0.8590 | 0.1154 | 0.8974 |
| 2026 | seen_blur_jpeg | uniform | 0.9081 | 0.8846 | 0.8077 | 0.1667 | 0.9103 |
| 2026 | unseen_blur_resize | confidence | 0.9113 | 0.8718 | 0.8333 | 0.1154 | 0.8974 |
| 2026 | unseen_blur_resize | learned | 0.9145 | 0.8974 | 0.8846 | 0.0769 | 0.8974 |
| 2026 | unseen_blur_resize | uniform | 0.9156 | 0.8846 | 0.8333 | 0.1282 | 0.9103 |
| 2026 | unseen_jpeg_resize | confidence | 0.9081 | 0.8718 | 0.8333 | 0.1154 | 0.8974 |
| 2026 | unseen_jpeg_resize | learned | 0.9092 | 0.8846 | 0.8718 | 0.0897 | 0.8974 |
| 2026 | unseen_jpeg_resize | uniform | 0.9167 | 0.8846 | 0.8077 | 0.1667 | 0.9103 |
| 2027 | seen_blur_jpeg | confidence | 0.9103 | 0.8846 | 0.8333 | 0.1154 | 0.8974 |
| 2027 | seen_blur_jpeg | learned | 0.9071 | 0.8974 | 0.8590 | 0.1154 | 0.9103 |
| 2027 | seen_blur_jpeg | uniform | 0.9060 | 0.8846 | 0.7949 | 0.1795 | 0.9103 |
| 2027 | unseen_blur_resize | confidence | 0.9135 | 0.8974 | 0.8333 | 0.1282 | 0.8974 |
| 2027 | unseen_blur_resize | learned | 0.9167 | 0.8974 | 0.8846 | 0.1026 | 0.9103 |
| 2027 | unseen_blur_resize | uniform | 0.9156 | 0.8974 | 0.8077 | 0.1667 | 0.9103 |
| 2027 | unseen_jpeg_resize | confidence | 0.9188 | 0.8974 | 0.8333 | 0.1282 | 0.8974 |
| 2027 | unseen_jpeg_resize | learned | 0.9092 | 0.8846 | 0.8462 | 0.1410 | 0.9103 |
| 2027 | unseen_jpeg_resize | uniform | 0.9092 | 0.8846 | 0.7692 | 0.2051 | 0.9103 |
| 2028 | seen_blur_jpeg | confidence | 0.8910 | 0.8846 | 0.8718 | 0.0641 | 0.8974 |
| 2028 | seen_blur_jpeg | learned | 0.9071 | 0.8846 | 0.8590 | 0.1026 | 0.8974 |
| 2028 | seen_blur_jpeg | uniform | 0.9017 | 0.8846 | 0.8205 | 0.1538 | 0.9103 |
| 2028 | unseen_blur_resize | confidence | 0.9049 | 0.8974 | 0.8718 | 0.0769 | 0.8974 |
| 2028 | unseen_blur_resize | learned | 0.9124 | 0.8974 | 0.8718 | 0.0897 | 0.8974 |
| 2028 | unseen_blur_resize | uniform | 0.9103 | 0.8974 | 0.8333 | 0.1410 | 0.9103 |
| 2028 | unseen_jpeg_resize | confidence | 0.9038 | 0.8846 | 0.8590 | 0.0897 | 0.8974 |
| 2028 | unseen_jpeg_resize | learned | 0.9092 | 0.8846 | 0.8718 | 0.1026 | 0.8974 |
| 2028 | unseen_jpeg_resize | uniform | 0.9156 | 0.9103 | 0.8462 | 0.1282 | 0.9103 |

| suite | method | mean_mask_accuracy | strict_worst_position_accuracy | position_flip_rate | clean_accuracy |
| --- | --- | --- | --- | --- | --- |
| seen_blur_jpeg | confidence | 0.9017 | 0.8504 | 0.0940 | 0.8974 |
| seen_blur_jpeg | learned | 0.9085 | 0.8590 | 0.1111 | 0.9017 |
| seen_blur_jpeg | uniform | 0.9053 | 0.8077 | 0.1667 | 0.9103 |
| unseen_blur_resize | confidence | 0.9099 | 0.8462 | 0.1068 | 0.8974 |
| unseen_blur_resize | learned | 0.9145 | 0.8803 | 0.0897 | 0.9017 |
| unseen_blur_resize | uniform | 0.9138 | 0.8248 | 0.1453 | 0.9103 |
| unseen_jpeg_resize | confidence | 0.9103 | 0.8419 | 0.1111 | 0.8974 |
| unseen_jpeg_resize | learned | 0.9092 | 0.8632 | 0.1111 | 0.9017 |
| unseen_jpeg_resize | uniform | 0.9138 | 0.8077 | 0.1667 | 0.9103 |

Learned 对 Uniform 的 Mean-mask 差：Blur+JPEG +0.32 个百分点，Blur+Resize +0.07，JPEG+Resize −0.46。对 Confidence 分别为 +0.68、+0.46、−0.11。Clean Accuracy 的跨 seed 均值为 Uniform 91.03%、Confidence 89.74%、Learned 90.17%，因此 Learned 比 Uniform 低 0.85 个百分点。

## 聚合独立贡献与历史训练混杂
`historical_vs_controlled.csv` 把分别训练的三模型结果和同一个 Learned checkpoint 切换规则的结果分开。两者不可合并求平均。受控结果不支持 Learned 在 Mean-mask Accuracy 上稳定优于 Uniform 或 Confidence；在三个 suite 中，Learned 对 Uniform 的 Strict Worst 均提高约 5 个百分点，但总体 Accuracy 提升很小或为负。论文中可以讨论最差位置稳健性的改善，不能把独立训练带来的全部差值归因于聚合规则。

## 权重机制
以下是每帧权重的平均值；每个样本有两帧 Clean、一帧退化类型 A、一帧退化类型 B。

| suite | method | frame_type | mean_weight |
| --- | --- | --- | --- |
| seen_blur_jpeg | confidence | blur | 0.2314 |
| seen_blur_jpeg | confidence | clean | 0.2736 |
| seen_blur_jpeg | confidence | jpeg | 0.2213 |
| seen_blur_jpeg | learned | blur | 0.1050 |
| seen_blur_jpeg | learned | clean | 0.3954 |
| seen_blur_jpeg | learned | jpeg | 0.1042 |
| unseen_blur_resize | confidence | blur | 0.2321 |
| unseen_blur_resize | confidence | clean | 0.2755 |
| unseen_blur_resize | confidence | resize | 0.2169 |
| unseen_blur_resize | learned | blur | 0.1041 |
| unseen_blur_resize | learned | clean | 0.3927 |
| unseen_blur_resize | learned | resize | 0.1104 |
| unseen_jpeg_resize | confidence | clean | 0.2793 |
| unseen_jpeg_resize | confidence | jpeg | 0.2233 |
| unseen_jpeg_resize | confidence | resize | 0.2180 |
| unseen_jpeg_resize | learned | clean | 0.3932 |
| unseen_jpeg_resize | learned | jpeg | 0.1031 |
| unseen_jpeg_resize | learned | resize | 0.1104 |

Learned 对单帧 Clean 分配约 0.39，对单帧退化分配约 0.10；Confidence 的相应数值约 0.27 与 0.22。权重差异表明已学会偏向 Clean，但并不能单凭权重证明取证可靠性具有因果意义。逐帧正确率、最大权重及权重集中度在 `frame_weight_analysis.csv`。

## 统计区间
10,000 次 paired source-group bootstrap，组内保留所有视频、mask 和 seed。下表差值为 Learned − 对照；每 seed 的区间另见 `bootstrap_per_seed.csv`。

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

Mean-mask 差的三个套件区间均跨 0，不支持稳定的平均准确率优势。Clean 损失及 JPEG+Resize 的负差应在最终论文保留。

### Recommendations for Final Course Report
主结果表采用受控三策略的每 seed 与均值，另列历史独立训练结果并标明混杂。贡献应限定为在冻结模型下 Learned 对三套件的 Strict Worst 改善；图示可用 `figures/accuracy_controlled.png` 和 Error-Flip 的位置翻转图。Abstract 不应写 Learned 全面提升 Accuracy 或优于 Confidence。新的 Reliability Gating 训练不由本分析自动启动；若未来开展，应先设定独立验证集和预注册对照，避免在同一 78 视频测试集上继续选择方法。
