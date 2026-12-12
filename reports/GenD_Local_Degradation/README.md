# How Partial Frame Degradation Affects Deepfake Detection with GenD

Computer Vision course project

## Compile the report

Open the project in Overleaf. Choose **main.tex** as the main file and **pdfLaTeX** as the compiler. The references and all five vector figures are included. Compiling the report requires no model weights, datasets or Python installation.

The report uses the [official NeurIPS 2026 style](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip) in preprint mode. The style file is unmodified. The first-page notice in main.tex identifies this as a course project. The report includes no conference submission or acceptance claim.

This public source has a fixed anonymous byline and loads no private author files.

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

The architecture script draws Figure 2 as a vector PDF and exports a high-resolution PNG. It uses the Grace Hopper illustration from Matplotlib sample data to depict clean, blurred and JPEG-compressed inputs. This example is independent of the test videos. The two rows show separately trained models. Only the learned rule in B uses the scorer. The main paper uses the PDF files directly. Install Ghostscript to embed the Times fonts when regenerating the figures. All figure captions are set by LaTeX.

### Optional horizontal layout

Run python architecture_horizontal.py to produce figures/horizontal.pdf and figures/horizontal.png. This alternative layout illustrates learned pooling in experiment B with clean, blurred, JPEG-compressed and resized thumbnails. The four thumbnails show transformations individually. A mixed test example contains two clean frames and two different degradations.

The script uses a local figures/portrait.png if available. Otherwise it uses the Matplotlib example portrait. The input portrait and both generated outputs are ignored by Git. The default public report keeps its existing two-row diagram.

The published snapshot in `plot_data.json` uses probabilities and proportions before rounding. Figure 1 contains the six anonymized scores for one real clip, with the first bit of each mask corresponding to frame 1. Figure 2 is a schematic. Figures 3–5 use aggregate results.

- `paired` stores mean accuracy, all-six accuracy and flip rate.
- `mixed` stores mean accuracy, all-twelve accuracy, flip rate, fake recall, false positive rate and balanced accuracy for each pooling rule. The three metric entries within each suite give the learned-minus-equal estimate and its lower and upper 95% bounds.

## Optional audit using the original analysis export

If you have the complete four-task experiment export, unpack it locally and pass the directory containing the four results folders.

```bash
python summarize.py /path/to/CV_ErrorFlip_GenD
python figures.py
```

The script checks all four clean and degraded correctness flags against the exported four-state counts. It prints both the number of induced errors fixed and the stricter number for which the adapter also succeeds on clean input. It regenerates the plot snapshot and checks the saved paired predictions, aggregation calculations, split separation between validation and test, and gate decisions. It reads the previously computed confidence bounds and verifies the differences. It does not train models or resample bootstrap intervals. Per-video inputs, identities, checkpoints, and caches are excluded from this report package.

| Input in the analysis export | Purpose |
| --- | --- |
| `results_paired_analysis/paired_predictions.csv and four_state_combinations.csv` | Real example, six-placement metrics, corrections and new errors |
| `results_hda_controlled/controlled_predictions.csv` | Shared frame scores and aggregation weights |
| `results_hda_errorflip/bootstrap_results.csv` | Paired source-group intervals |
| `results_disagreement_gating/validation_predictions.csv` and `gating_predictions.csv` | Split checks, mixed test predictions and gate audit |

## Other sources in the project repository

Table 1 uses `results/aggregate_all_conditions.summary.csv` with training count 2. The mask adapter corresponds to `uniform` in Experiment A. The incremental comparison with clean-only training uses `results/bootstrap_all_conditions.csv`. The GenD comparison is from the later paired analysis. Table 3 uses the three fixed-score pooling rules from the controlled export. Each false-positive rate is based on 972 real decisions per pair. Balanced accuracy averages specificity and fake recall. Table 4 uses the test rows of `diagnostics/adapter_mechanism_stage2_20261125/adapter_summary.csv` and `residual_metrics_summary.csv` (R2 and R4, all videos). The separate DFDC transfer check uses `results_dfdc/aggregate_celebdf.summary.csv`.

Experiment B uses a separate learned checkpoint for each seed. Its `uniform` rule means equal pooling on those fixed scores. A and B have different training protocols and test patterns. Report the two comparisons separately. The tables are typeset in LaTeX and should be updated alongside the text if results change.
