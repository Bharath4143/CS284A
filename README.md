# Bound or Just Open? Predicting JUND binding in a cell type a model has never seen

The protein JUND binds DNA at places that differ between cell types, mostly where the DNA is **open** and contains JUND's word `TGA(C/G)TCA`. Using public ENCODE data for six human cell types, we train models on five cell types and test them on the sixth, on chromosomes they never saw. We ask how much of the prediction comes from DNA openness and how much from reading the DNA letters. The model ladder runs from logistic regressions on openness (M1, M2) to CNNs on openness (M1b), on sequence (M4) and on both (M5), plus a fusion of M1b and M4 (M5b).

**Main finding:** in a new cell type, openness carries most of the signal. Among open regions, the DNA letters add clearly and reliably (M5 vs M1b: +0.085 AUPRC on open bins, 95% CI [0.074, 0.097]). The sequence CNN rediscovers JUND's motif on its own.

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook project.ipynb      # or: jupyter nbconvert --to notebook --execute project.ipynb
```

`project.ipynb` runs in about 15 seconds on a laptop CPU. No GPU or downloads are needed.

## Files

| File | Description |
|---|---|
| `README.md` | This file: project summary and a one-line description of every file. |
| `project.ipynb` | Demo notebook: loads the trained models and sample data, predicts JUND binding in a held-out cell type, shows where the models succeed and fail, and summarises the full results. |
| `project.html` | `project.ipynb` exported to HTML with the outputs of all cells. |
| `requirements.txt` | Python packages (and tested versions) for the demo and for the offline training code. |
| `.gitignore` | Keeps caches and the ~5 GB of full-scale downloads out of the repository. |
| `data/demo_examples.npz` | 2,000 sample windows from chromosome 21 in HepG2 (unseen DNA, unseen cell type): 1,000 DNA letters, HepG2 openness, and true labels in all six cell types, plus JUND's JASPAR motif counts. |
| `data/demo_region.npz` | A contiguous 60-kb stretch of chromosome 21 (letters, openness in all six cell types, bound/open labels per bin) for the genome-browser figure. |
| `models/m1b_cnn_openness.pt` | Weights of M1b, the CNN that sees only openness (trained with HepG2 held out). |
| `models/m4_cnn_sequence.pt` | Weights of M4, the CNN that sees only DNA letters (trained with HepG2 held out). |
| `models/m5_cnn_sequence_openness.pt` | Weights of M5, the CNN that sees DNA letters and openness (trained with HepG2 held out). |
| `models/linear_models.json` | M0 base rate, M1 and M2 logistic regressions, and M5b fusion weights, stored as plain numbers, plus the settings used. |
| `models/training_log.csv` | Epochs run, best epoch and validation AUPRC for each of the three demo CNNs. |
| `models/full_test_metrics.csv` | AUPRC, AUROC and recall at 10/25/50% FDR of every demo model on the full HepG2 test set (all of chromosomes 8 and 21, about 3.4 million pairs). |
| `results/all_results.csv` | Full-run results: every model × split (R1, R2, six R3 rounds) × bin group, with AUPRC, AUROC, recall at FDR and prevalence. |
| `results/seed_results.csv` | Full-run AUPRC of each CNN for each of its 3 training seeds. |
| `results/alphagenome_chr21.csv` | Full-run AUPRC of AlphaGenome (M6, reference only) and our R2 models on the chromosome-21 test pairs of each cell type. |
| `results/bootstrap_comparisons.csv` | Full-run model comparisons with 95% block-bootstrap intervals (1,000 resamples of 1-Mb genome blocks). |
| `src/jund_project_full.ipynb` | The full analysis: downloads the data, builds the whole-genome dataset, trains all models on all splits (72 CNNs), evaluates, bootstraps and interprets them (about 6.5 h on a GPU). |
| `src/jund_project_full_executed.ipynb` | The same full analysis with all cell outputs from the final run (tables, figures, training logs); its AlphaGenome (M6) scores use predictions fetched beforehand with `src/alphagenome_predict.py`. |
| `src/jund_project_full.py` | The same full analysis exported as a plain Python script. |
| `src/train_demo_models.py` | Offline script that re-runs the full pipeline for the HepG2-held-out split only, saves the models in `models/`, and exports the sample data in `data/` (about 25 min on a GPU). |
| `src/jund_models.py` | Model definition and helper functions (inputs, strand averaging, features, motif scan, mutagenesis, metrics) imported by `project.ipynb`. |
| `src/alphagenome_predict.py` | Fetches AlphaGenome's JUND ChIP-seq predictions on chromosome 21 (model M6, a reference point) through the AlphaGenome API. |

## How the demo models were made

The full notebook does not save its models. `src/train_demo_models.py` copies its data and model code cell for cell. It retrains one round of the main experiment (R3):

- **Train:** chromosomes 1–22 and X except 8, 9 and 21, in GM12878, K562, H1, HeLa-S3 and MCF-7.
- **Validate:** chromosome 9 in the same five cell types.
- **Test:** chromosomes 8 and 21 in **HepG2**.

Each CNN is trained with one seed; the full run averages three. The demo models closely reproduce the full run's HepG2 numbers:

| Full HepG2 test set, all bins | M1 | M1b | M2 | M4 | M5 | M5b |
|---|---|---|---|---|---|---|
| Demo models (1 seed) | 0.278 | 0.309 | 0.336 | 0.170 | 0.407 | 0.392 |
| Full run (3 seeds averaged) | 0.278 | 0.315 | 0.336 | 0.179 | 0.412 | 0.401 |

To rebuild them, download the data with `src/jund_project_full.ipynb` (or let the script download it), then run:

```bash
python src/train_demo_models.py --data-dir data_full --out-dir .
```

## Data sources

All data are public:

- **JUND ChIP-seq and DNase-seq** from [ENCODE](https://www.encodeproject.org), GRCh38. The accession numbers are listed in `src/jund_project_full.ipynb`, Section 1.
- **hg38 genome sequence** from UCSC.
- **hg38 blacklist v2** from the Boyle lab.
- **JUND motif:** JASPAR 2024, MA0491.3.

The demo data are small extracts of these files, about 0.6 MB in total.
