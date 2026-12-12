# Deepfake Detection under Partial Frame Degradation

Residual adaptation and learned frame weighting for GenD · AI3143 Computer Vision

## Compile the report

Open `main.tex` in Overleaf and choose **pdfLaTeX**. The five vector figures and the references are included. No model files, Python environment or raw data are needed to compile. The report uses the supplied IEEE Transactions journal template with the unmodified IEEEtran.cls (v1.8b). The class uses the letterpaper option for US Letter, with Times text and math via mathptmx. Course information takes the place of the sample publication header. The original class license and credits are included in IEEEtran.cls. The public copy compiles anonymously. A private copy can define `\PaperAuthors` in a local `authors.tex` file. Keep that file and any compiled document with student numbers out of version control.

For a local TeX Live installation, run the following from this directory.

```bash
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

## Rebuild the figures

```bash
python -m pip install numpy matplotlib pandas pillow reportlab pymupdf
python architecture.py
python figures.py
```

The architecture script draws Figure 2 as a vector PDF and exports a high-resolution PNG. It uses the Grace Hopper illustration from Matplotlib sample data to depict clean, blurred and JPEG-compressed inputs. This example is independent of the test videos. The class and weight vectors in the schematic are symbolic. The main paper uses the PDF files directly. Install Ghostscript to embed the Times fonts when regenerating the figures. All figure captions are set by LaTeX.

The published snapshot in `plot_data.json` uses probabilities and proportions before rounding. Figure 1 contains the six anonymized scores for one real clip, with the first bit of each mask corresponding to frame 1. Figure 2 is a schematic. Figures 3–5 use aggregate results.

- `paired` stores mean accuracy, all-six accuracy and flip rate.
- `mixed` stores mean accuracy, all-twelve accuracy, flip rate, fake recall, false positive rate and balanced accuracy for each pooling rule. The three metric entries within each suite give the learned-minus-equal estimate and its lower and upper 95% bounds.

## Optional audit using the original analysis export

If you have the complete four-task experiment export, unpack it locally and pass the directory containing the four results folders.

```bash
python summarize.py /path/to/CV_ErrorFlip_GenD
python figures.py
```

The script regenerates the plot snapshot and checks the saved paired predictions, aggregation calculations, split separation between validation and test, and gate decisions. It reads the previously computed confidence bounds and verifies the differences. It does not train models or resample bootstrap intervals. Per-video inputs, identities, checkpoints, and caches are excluded from this report package.

| Input in the analysis export | Purpose |
| --- | --- |
| `results_paired_analysis/paired_predictions.csv` | Real example, six-placement metrics, corrections and new errors |
| `results_hda_controlled/controlled_predictions.csv` | Shared frame scores and aggregation weights |
| `results_hda_errorflip/bootstrap_results.csv` | Paired source-group intervals |
| `results_disagreement_gating/validation_predictions.csv` and `gating_predictions.csv` | Split checks, mixed test predictions and gate audit |

## Other sources in the project repository

Table 1 uses `results/aggregate_all_conditions.summary.csv` with training count 2. The mask adapter corresponds to `uniform` in Experiment A. The incremental comparison with clean-only training uses `results/bootstrap_all_conditions.csv`. The GenD comparison is from the later paired analysis. Table 4 uses the test rows of `diagnostics/adapter_mechanism_stage2_20261125/adapter_summary.csv` and `residual_metrics_summary.csv` (R2 and R4, all videos). The separate DFDC transfer check uses `results_dfdc/aggregate_celebdf.summary.csv`.

Experiment B uses a separate learned checkpoint for each seed. Its `uniform` rule means equal pooling on those fixed scores. A and B have different training protocols and test patterns. Report the two comparisons separately. The tables are typeset in LaTeX and should be updated alongside the text if results change.
