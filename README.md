# CS284A: Predicting JUND binding across unseen chromosomes and cell types

Group 10 final project for CS 184A/284A (Fall 2026).

JUND is a transcription factor that binds different sites in different cell types, mostly where the DNA is open and contains its motif `TGA(C/G)TCA`. We use ENCODE data for six cell types (GM12878, K562, HepG2, H1, HeLa-S3, MCF-7), train on five, and test on the sixth on chromosomes that were held out (8 and 21). We compare logistic regression baselines on openness (M1, M2), CNNs on openness (M1b), sequence (M4) and both (M5), and a late fusion of M1b and M4 (M5b).

Main result: in a new cell type most of the signal comes from openness. Sequence only helps within open regions (M5 vs M1b on open bins: +0.085 AUPRC, 95% CI [0.074, 0.097]).

Slides from our final presentation: [`final_presentation.pdf`](final_presentation.pdf).

Full analysis with all outputs from our final run: [`src/jund_project_full_executed.ipynb`](src/jund_project_full_executed.ipynb). The demo (`project.ipynb`) covers one held-out cell type only.

## Running the demo

```bash
pip install -r requirements.txt
jupyter notebook project.ipynb
```

The notebook runs on a CPU in about a minute (no GPU needed).

## Files

| File | Description |
|---|---|
| `README.md` | This file. |
| `project.ipynb` | Demo notebook: loads the trained models and sample data, makes predictions in a held-out cell type (HepG2), looks at errors, and shows the results of the full run. |
| `project.html` | HTML export of `project.ipynb` with all outputs. |
| `final_presentation.pdf` | Slides from our final presentation. |
| `requirements.txt` | Python packages needed for the demo and for the training code. |
| `.gitignore` | Ignores caches and the full downloaded data (~5 GB). |
| `data/demo_examples.npz` | 2,000 windows from chr21 in HepG2: sequence, HepG2 DNase signal, labels in all six cell types, and the JASPAR JUND motif. |
| `data/demo_region.npz` | A 60 kb region of chr21 with sequence, DNase signal in all six cell types and labels, used for the region plot. |
| `models/m1b_cnn_openness.pt` | M1b weights (CNN on openness only), trained with HepG2 held out. |
| `models/m4_cnn_sequence.pt` | M4 weights (CNN on sequence only), trained with HepG2 held out. |
| `models/m5_cnn_sequence_openness.pt` | M5 weights (CNN on sequence + openness), trained with HepG2 held out. |
| `models/linear_models.json` | M0 base rate, M1/M2 logistic regression coefficients, M5b fusion weights and the settings used. |
| `models/training_log.csv` | Epochs, best epoch and validation AUPRC for the three demo CNNs. |
| `models/full_test_metrics.csv` | Scores of the demo models on the full HepG2 test set (chr8 + chr21, about 3.4 million pairs). |
| `results/all_results.csv` | Full run: AUPRC, AUROC, recall at fixed FDR and prevalence for every model, split and bin group. |
| `results/seed_results.csv` | Full run: AUPRC of each CNN for each of the 3 seeds. |
| `results/alphagenome_chr21.csv` | Full run: AlphaGenome (M6) vs our R2 models on the chr21 test pairs of each cell type. |
| `results/bootstrap_comparisons.csv` | Full run: model comparisons with 95% block bootstrap intervals. |
| `src/jund_project_full.ipynb` | Full analysis: downloads the data, builds the dataset, trains all models on all splits, evaluation, bootstrap and interpretation (~6.5 h on a GPU). |
| `src/jund_project_full_executed.ipynb` | The full analysis notebook with outputs from our final run. |
| `src/jund_project_full.py` | The full analysis as a plain Python script. |
| `src/train_demo_models.py` | Retrains the HepG2-held-out split only, saves the models to `models/` and the sample data to `data/` (~25 min on a GPU). |
| `src/jund_models.py` | CNN definition and helper functions used by `project.ipynb`. |
| `src/alphagenome_predict.py` | Gets AlphaGenome JUND predictions for chr21 from the AlphaGenome API (M6). |

## Demo models

The full notebook doesn't save its trained models, so `src/train_demo_models.py` reruns the same code for one R3 split: train on GM12878, K562, H1, HeLa-S3 and MCF-7 (all chromosomes except 8, 9, 21), validate on chr9, test on chr8 and chr21 in HepG2. The CNNs are trained with one seed instead of three. Results on the full HepG2 test set (AUPRC, all bins) are close to the full run:

| | M1 | M1b | M2 | M4 | M5 | M5b |
|---|---|---|---|---|---|---|
| demo models (1 seed) | 0.278 | 0.309 | 0.336 | 0.170 | 0.407 | 0.392 |
| full run (3 seeds) | 0.278 | 0.315 | 0.336 | 0.179 | 0.412 | 0.401 |

To retrain them (needs the full data, ~15 GB RAM and a GPU):

```bash
python src/train_demo_models.py --data-dir data_full --out-dir .
```

## Data

- JUND ChIP-seq and DNase-seq from [ENCODE](https://www.encodeproject.org) (GRCh38); accession numbers are in `src/jund_project_full.ipynb`, section 1
- hg38 genome from UCSC
- hg38 blacklist v2 (Boyle lab)
- JUND motif MA0491.3 from JASPAR 2024
