# 复现顺序

在 `/root/autodl-tmp/CV_ErrorFlip_GenD` 运行。脚本仅读取现有 checkpoint、特征缓存、逐视频预测 CSV 和 source-group manifest；输出写入三个新增结果目录。需要项目的 `.venv` 和 `PYTHONPATH=code`。

```bash
PYTHONPATH=code .venv/bin/python results_paired_analysis/analyze_paired.py
.venv/bin/python results_paired_analysis/finalize_paired_cases.py
PYTHONPATH=code .venv/bin/python results_paired_analysis/correct_frame_rule.py
PYTHONPATH=code .venv/bin/python results_hda_controlled/infer_hda_controlled.py
.venv/bin/python results_hda_controlled/analyze_hda.py
.venv/bin/python results_hda_controlled/finalize_analysis.py
```

`analyze_hda.py` 同时生成受控聚合与 Error-Flip 的基础统计；`finalize_analysis.py` 补充每 seed 置信区间、汇总表、Demo 明细和报告。`results_hda_errorflip/analyze_hda_errorflip.py` 是同一分析脚本的副本，可以单独从受控预测重新生成 Error-Flip 结果；不要在上述顺序中重复执行它。

测试集是每 seed 相同的 78 个视频与 52 个 source groups。两帧单域退化为每条件每 seed 468 个事件，HDA 每 suite 每 seed 936 个事件。Bootstrap 均为 10,000 次来源组重采样。运行脚本会原地重建这三个新增目录的输出表，不触碰历史实验文件。
