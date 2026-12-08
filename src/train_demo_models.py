"""Train the demo models offline and export the small files that project.ipynb needs.

The full analysis (src/jund_project_full.ipynb) trains 72 CNNs and takes about 6.5 hours, and it
does not save any models. This script re-runs exactly the same data pipeline and model code (the
notebook cells are copied below, marked "notebook cell N") but trains only ONE round of the main
experiment, R3 with HepG2 held out:

    train: chromosomes 1-22 + X except 8, 9, 21, in GM12878, K562, H1, HeLa-S3, MCF-7
    valid: chromosome 9 (same five cell types), used for early stopping and for the M5b fusion
    test : chromosomes 8 and 21 in HepG2, a cell type the models never saw

It fits M1, M2 (logistic regressions), M1b, M4, M5 (CNNs, one seed each) and M5b (fusion of M1b and
M4), scores the full test set, and writes:

    models/m1b_cnn_openness.pt, models/m4_cnn_sequence.pt, models/m5_cnn_sequence_openness.pt
    models/linear_models.json        M0 rate, M1/M2 logistic regressions, M5b fusion weights
    models/training_log.csv          epochs, best epoch, validation AUPRC per CNN
    models/full_test_metrics.csv     every model scored on the full HepG2 test set (chr8 + chr21)
    data/demo_examples.npz           ~2,000 chr21 HepG2 test windows (DNA + openness + labels)
    data/demo_region.npz             one 60-kb stretch of chr21 with openness in all six cell types

Needs about 15 GB of RAM, a GPU, pyBigWig, and the ~5 GB of downloaded data (it downloads anything
missing on first use, like the notebook does). Run from the repository root:

    python src/train_demo_models.py --data-dir /path/to/data
"""
import argparse
import json

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--data-dir", default="data_full", help="folder with (or for) the full downloaded data")
parser.add_argument("--out-dir", default=".", help="repository root: models/ and data/ are written here")
args = parser.parse_args()

# ---- notebook cell 5 ----
import gzip
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import pyBigWig
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

# ---- notebook cell 7, adapted: where the full data lives ----
DATA_DIR = Path(args.data_dir)

# ---- notebook cell 9 ----
CELL_TYPES = ["GM12878", "K562", "HepG2", "H1", "HeLa-S3", "MCF-7"]
# GM12878 = immune B cells, K562 = blood cancer, HepG2 = liver cancer,
# H1 = embryonic stem cells, HeLa-S3 = cervical cancer, MCF-7 = breast cancer

ALL_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
TEST_CHROMS = ["chr8", "chr21"]
VALID_CHROMS = ["chr9"]
TRAIN_CHROMS = [c for c in ALL_CHROMS if c not in TEST_CHROMS + VALID_CHROMS]

# ---- notebook cell 11 ----
BIN_SIZE = 200            # letters per bin
BIN_STRIDE = 50           # a new bin starts every 50 letters, so neighbouring bins overlap
WINDOW_SIZE = 1000        # letters the model sees around each bin
DNASE_RESOLUTION = 10     # openness is stored in steps of 10 letters

# ---- notebook cell 13 ----
NEGATIVES_PER_POSITIVE = 10   # unbound training examples kept per bound example
N_FILTERS = 128               # CNN filters per layer
BATCH_SIZE = 256              # each batch is half bound, half unbound
STEPS_PER_EPOCH = 1000        # batches per epoch
MAX_EPOCHS = 30
PATIENCE = 5                  # stop after this many epochs without improvement on validation
LEARNING_RATE = 1e-3
M5_LEARNING_RATE = 3e-4       # the sequence+openness CNN peaked after 1-3 epochs at 1e-3, so it learns more slowly
N_VALIDATION_PAIRS = 300_000  # validation examples scored after each epoch (about 1,500 of them bound)
N_SEEDS = 3                   # every CNN is trained with 3 seeds; its test score is the average of the 3

# ---- notebook cell 15 ----
N_BOOTSTRAP = 1000
R1_TEST_SHARE = 0.025             # R1 scores a random 2.5% of bins (see the introduction)
BOOTSTRAP_BLOCK_SIZE = 1_000_000  # resample the genome in 1-million-letter blocks

SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")      # Apple-silicon GPU
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")     # NVIDIA GPU (e.g. Colab)
else:
    DEVICE = torch.device("cpu")
print("Running on:", DEVICE)

# ---- notebook cell 18 ----
# High-confidence JUND peaks -> "bound" labels
JUND_IDR_PEAKS = {
    "GM12878": ["ENCFF873DJD", "ENCFF023QWA"],
    "K562":    ["ENCFF273KIA", "ENCFF213EYD"],
    "HepG2":   ["ENCFF539GRW", "ENCFF430PEI", "ENCFF383BYS"],
    "H1":      ["ENCFF646IUA", "ENCFF443HNU"],
    "HeLa-S3": ["ENCFF995QMN"],
    "MCF-7":   ["ENCFF569ZCY"],
}
# All candidate JUND peaks including weak ones -> used only to mark "ambiguous" bins
JUND_RELAXED_PEAKS = {
    "GM12878": ["ENCFF397FAV", "ENCFF269IWU"],
    "K562":    ["ENCFF178SFK", "ENCFF382LAV"],
    "HepG2":   ["ENCFF164PZP", "ENCFF475AUL", "ENCFF662KJW"],
    "H1":      ["ENCFF256OTC", "ENCFF674APU"],
    "HeLa-S3": ["ENCFF310CQP"],
    "MCF-7":   ["ENCFF207SFL"],
}

# ---- notebook cell 20 ----
DNASE_SIGNAL = {          # bigWig, "read-depth normalized signal", ~0.6-0.75 GB each
    "GM12878": "ENCFF743ULW",
    "K562":    "ENCFF413AHU",
    "HepG2":   "ENCFF842XRQ",
    "H1":      "ENCFF232GUZ",
    "HeLa-S3": "ENCFF977IGB",
    "MCF-7":   "ENCFF949ANK",
}
DNASE_PEAKS = {
    "GM12878": "ENCFF073ORT",
    "K562":    "ENCFF821KDJ",
    "HepG2":   "ENCFF209DJG",
    "H1":      "ENCFF643ZJV",
    "HeLa-S3": "ENCFF950NDW",
    "MCF-7":   "ENCFF835KCG",
}

# ---- notebook cell 22 ----
def download(url, path):
    # Download url to path, unless we already have it.
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with requests.get(url, stream=True, timeout=600) as response:
        response.raise_for_status()
        with open(partial, "wb") as f:
            for piece in response.iter_content(chunk_size=1 << 20):
                f.write(piece)
    partial.rename(path)
    return path

def encode_file(accession, extension="bed.gz"):
    url = f"https://www.encodeproject.org/files/{accession}/@@download/{accession}.{extension}"
    return download(url, DATA_DIR / "encode" / f"{accession}.{extension}")

# ---- notebook cell 24 ----
start_time = time.time()

for cell in CELL_TYPES:
    for accession in JUND_IDR_PEAKS[cell] + JUND_RELAXED_PEAKS[cell] + [DNASE_PEAKS[cell]]:
        encode_file(accession)
    encode_file(DNASE_SIGNAL[cell], "bigWig")
    print(f"{cell}: done", flush=True)

CHROM_SIZES_FILE = download("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes",
                            DATA_DIR / "genome" / "hg38.chrom.sizes")
for chrom in ALL_CHROMS:
    download(f"https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{chrom}.fa.gz",
             DATA_DIR / "genome" / f"{chrom}.fa.gz")

BLACKLIST_FILE = download("https://github.com/Boyle-Lab/Blacklist/raw/master/lists/hg38-blacklist.v2.bed.gz",
                          DATA_DIR / "hg38-blacklist.v2.bed.gz")
JASPAR_FILE = download("https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt",
                       DATA_DIR / "JASPAR2024_CORE_vertebrates_non-redundant.txt")

total_mb = sum(f.stat().st_size for f in DATA_DIR.rglob("*") if f.is_file()) / 1e6
print(f"Data ready: {total_mb:.0f} MB in {DATA_DIR}  ({time.time() - start_time:.0f} s)")

# ---- notebook cell 26 ----
LETTER_TO_CODE = np.full(256, 4, dtype=np.uint8)       # anything unexpected becomes N (4)
for code_number, letter in enumerate("ACGT"):
    LETTER_TO_CODE[ord(letter)] = code_number
    LETTER_TO_CODE[ord(letter.lower())] = code_number

def read_chromosome(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    letters = b"".join(raw.split(b"\n")[1:])           # drop the ">chr21" header line, join the rest
    return LETTER_TO_CODE[np.frombuffer(letters, dtype=np.uint8)]

# ---- notebook cell 28 ----
chrom_length = pd.read_csv(CHROM_SIZES_FILE, sep="\t", header=None, index_col=0)[1].to_dict()

ALIGN = 1000
chrom_offset = {}
position = 0
for chrom in ALL_CHROMS:
    position += WINDOW_SIZE + (-(position + WINDOW_SIZE)) % ALIGN   # N-padding before this chromosome
    chrom_offset[chrom] = position                                 # global position of the chromosome's first letter
    position += chrom_length[chrom]
position += WINDOW_SIZE + (-(position + WINDOW_SIZE)) % ALIGN

genome = np.full(position, 4, dtype=np.uint8)                       # start as all N, then fill in
start_time = time.time()
for chrom in ALL_CHROMS:
    letters = read_chromosome(DATA_DIR / "genome" / f"{chrom}.fa.gz")
    assert len(letters) == chrom_length[chrom], chrom
    genome[chrom_offset[chrom]: chrom_offset[chrom] + len(letters)] = letters
print(f"genome array: {len(genome):,} letters ({len(genome) / 1e9:.1f} GB) in {time.time() - start_time:.0f} s")

# ---- notebook cell 31 ----
def read_peaks(paths, with_signal=False):
    columns = [0, 1, 2, 6] if with_signal else [0, 1, 2]
    names = ["chrom", "start", "end", "signal"] if with_signal else ["chrom", "start", "end"]
    tables = [pd.read_csv(p, sep="\t", header=None, usecols=columns, names=names) for p in paths]
    table = pd.concat(tables, ignore_index=True)
    return table[table["chrom"].isin(ALL_CHROMS)].reset_index(drop=True)

# ---- notebook cell 32 ----
jund_peaks = {c: read_peaks([encode_file(a) for a in JUND_IDR_PEAKS[c]]) for c in CELL_TYPES}
jund_relaxed = {c: read_peaks([encode_file(a) for a in JUND_RELAXED_PEAKS[c]]) for c in CELL_TYPES}
dnase_peaks = {c: read_peaks([encode_file(DNASE_PEAKS[c])], with_signal=True) for c in CELL_TYPES}
blacklist = read_peaks([BLACKLIST_FILE])


# ---- notebook cell 37 ----
def bins_overlapping(starts, ends, n_bins):
    # True for every grid bin that overlaps at least one interval [start, end).
    first_bin = np.maximum((starts - BIN_SIZE) // BIN_STRIDE + 1, 0)
    last_bin = np.minimum((ends - 1) // BIN_STRIDE, n_bins - 1)
    valid = first_bin <= last_bin
    counter = np.zeros(n_bins + 1, dtype=np.int64)
    np.add.at(counter, first_bin[valid], 1)
    np.add.at(counter, last_bin[valid] + 1, -1)
    return np.cumsum(counter[:n_bins]) > 0

# ---- notebook cell 41 ----
bin_chrom_parts, bin_start_parts, label_parts, open_parts = [], [], [], []
start_time = time.time()

for chrom_index, chrom in enumerate(ALL_CHROMS):
    n_bins = (chrom_length[chrom] - BIN_SIZE) // BIN_STRIDE + 1
    bin_starts = np.arange(n_bins) * BIN_STRIDE

    # step 2: which bins to keep
    letters = genome[chrom_offset[chrom]: chrom_offset[chrom] + chrom_length[chrom]]
    unknown_so_far = np.concatenate([[0], np.cumsum(letters == 4, dtype=np.int32)])
    has_unknown = (unknown_so_far[bin_starts + BIN_SIZE] - unknown_so_far[bin_starts]) > 0
    bad_regions = blacklist[blacklist.chrom == chrom]
    in_blacklist = bins_overlapping(bad_regions.start.values, bad_regions.end.values, n_bins)
    keep = ~has_unknown & ~in_blacklist

    # step 3: labels and openness for each cell type
    labels = np.zeros((n_bins, len(CELL_TYPES)), dtype=np.int8)
    is_open = np.zeros((n_bins, len(CELL_TYPES)), dtype=bool)
    for j, cell in enumerate(CELL_TYPES):
        strong = jund_peaks[cell][jund_peaks[cell].chrom == chrom]
        weak = jund_relaxed[cell][jund_relaxed[cell].chrom == chrom]
        dnase = dnase_peaks[cell][dnase_peaks[cell].chrom == chrom]
        bound = bins_overlapping(strong.start.values, strong.end.values, n_bins)
        weak_only = bins_overlapping(weak.start.values, weak.end.values, n_bins) & ~bound
        labels[:, j] = np.where(bound, 1, np.where(weak_only, -1, 0))
        is_open[:, j] = bins_overlapping(dnase.start.values, dnase.end.values, n_bins)

    bin_chrom_parts.append(np.full(keep.sum(), chrom_index, dtype=np.uint8))
    bin_start_parts.append(bin_starts[keep].astype(np.int32))
    label_parts.append(labels[keep])
    open_parts.append(is_open[keep])

# ---- notebook cell 43 ----
bin_chrom_id = np.concatenate(bin_chrom_parts)
bin_start = np.concatenate(bin_start_parts)
chrom_offset_by_id = np.array([chrom_offset[c] for c in ALL_CHROMS], dtype=np.int64)
bin_global_start = bin_start + chrom_offset_by_id[bin_chrom_id]
bin_labels = np.concatenate(label_parts)
bin_is_open = np.concatenate(open_parts)
del bin_chrom_parts, bin_start_parts, label_parts, open_parts
print(f"{len(bin_chrom_id):,} bins kept, labels array shape {bin_labels.shape} ({time.time() - start_time:.0f} s)")

def chrom_mask(chroms):
    # True for bins on the given chromosomes.
    return np.isin(bin_chrom_id, [ALL_CHROMS.index(c) for c in chroms])

# ---- notebook cell 51 ----
dnase_track = np.zeros((len(CELL_TYPES), len(genome) // DNASE_RESOLUTION), dtype=np.float16)
start_time = time.time()

typical_signal = {}
for j, cell in enumerate(CELL_TYPES):
    signal_file = pyBigWig.open(str(encode_file(DNASE_SIGNAL[cell], "bigWig")))

    # per-cell scale: median signal at the centres of this cell type's DNase peaks on chromosome 1
    reference_chrom = ALL_CHROMS[0]
    peaks_here = dnase_peaks[cell][dnase_peaks[cell].chrom == reference_chrom]
    reference_values = signal_file.values(reference_chrom, 0, chrom_length[reference_chrom], numpy=True)
    centres = ((peaks_here.start.values + peaks_here.end.values) // 2)
    typical_signal[cell] = float(np.nanmedian(reference_values[centres]))
    del reference_values

    for chrom in ALL_CHROMS:
        n_steps = chrom_length[chrom] // DNASE_RESOLUTION
        per_letter = signal_file.values(chrom, 0, n_steps * DNASE_RESOLUTION, numpy=True)
        per_step = np.nan_to_num(per_letter).reshape(n_steps, DNASE_RESOLUTION).mean(axis=1)
        first_step = chrom_offset[chrom] // DNASE_RESOLUTION
        dnase_track[j, first_step: first_step + n_steps] = np.log1p(np.maximum(per_step, 0) / typical_signal[cell])
    signal_file.close()
    print(f"{cell}: done ({time.time() - start_time:.0f} s)", flush=True)

print("openness track shape (cell types, 10-letter steps):", dnase_track.shape)
pd.Series(typical_signal, name="typical open-region signal (divided out)").round(3).to_frame()

# ---- notebook cell 55 ----
N_CHANNELS = {"sequence": 4, "openness": 1, "both": 5}

def make_inputs(bin_ids, cell_ids, inputs="both"):
    # Model input for a batch of (bin, cell type) pairs: shape (batch, channels, 1000).
    window_starts = bin_global_start[bin_ids] + BIN_SIZE // 2 - WINDOW_SIZE // 2
    parts = []
    if inputs in ("sequence", "both"):
        letter_positions = window_starts[:, None] + np.arange(WINDOW_SIZE)
        letter_codes = torch.from_numpy(genome[letter_positions]).to(DEVICE).long()
        one_hot = F.one_hot(letter_codes, num_classes=5)[:, :, :4]      # drop the N column -> N is all zeros
        parts.append(one_hot.float().permute(0, 2, 1))                  # (batch, 4, 1000), like HW3's CNN input
    if inputs in ("openness", "both"):
        steps = window_starts[:, None] // DNASE_RESOLUTION + np.arange(WINDOW_SIZE // DNASE_RESOLUTION)
        openness = torch.from_numpy(dnase_track[cell_ids[:, None], steps].astype(np.float32)).to(DEVICE)
        parts.append(openness.repeat_interleave(DNASE_RESOLUTION, dim=1).unsqueeze(1))   # (batch, 1, 1000)
    return torch.cat(parts, dim=1)

# ---- notebook cell 57 ----
def reverse_complement(x):
    if x.shape[1] == 1:                              # openness only: just read backwards
        return x.flip(dims=[2])
    other_strand = x[:, :4].flip(dims=[1, 2])        # swap A<->T, C<->G and read backwards
    if x.shape[1] == 4:
        return other_strand
    return torch.cat([other_strand, x[:, 4:].flip(dims=[2])], dim=1)

def to_letters(window):
    # Turn a one-hot window back into a string (for printing).
    return "".join("ACGT"[c] for c in window[:4].argmax(0).cpu().numpy())

# ---- notebook cell 61 ----
def all_pairs(bin_mask, cells):
    # All (bin, cell type) pairs for the chosen bins and cell types, without ambiguous ones (used for test sets).
    bin_ids = np.where(bin_mask)[0]
    cell_ids = np.array([CELL_TYPES.index(c) for c in cells])
    pair_bins = np.repeat(bin_ids, len(cell_ids))
    pair_cells = np.tile(cell_ids, len(bin_ids))
    labels = bin_labels[pair_bins, pair_cells]
    keep = labels >= 0
    return {"bin": pair_bins[keep], "cell": pair_cells[keep], "y": labels[keep].astype(np.float32)}

# ---- notebook cells 63 + 65, reduced to the single split this script trains ----
is_train_chrom = chrom_mask(TRAIN_CHROMS)
is_valid_chrom = chrom_mask(VALID_CHROMS)
is_test_chrom = chrom_mask(TEST_CHROMS)

HELD_OUT = "HepG2"
SPLITS = {f"R3 held-out {HELD_OUT}": dict(
    train_mask=is_train_chrom,
    valid_mask=is_valid_chrom,
    test=all_pairs(is_test_chrom, [HELD_OUT]),
    test_cell=HELD_OUT, training_cells=[c for c in CELL_TYPES if c != HELD_OUT])}


# ---- notebook cell 67 ----
def label_counts(bin_mask, cells):
    labels = bin_labels[bin_mask][:, [CELL_TYPES.index(c) for c in cells]]
    return int((labels >= 0).sum()), int((labels == 1).sum())

size_rows = {}
for name, split in SPLITS.items():
    n_pairs, n_bound = label_counts(split["train_mask"], split["training_cells"])
    split["train_bound_rate"] = n_bound / n_pairs
    size_rows[name] = {"train pairs": n_pairs, "train bound": n_bound,
                       "test pairs": len(split["test"]["y"]), "test bound": int(split["test"]["y"].sum()),
                       "test bound %": round(100 * split["test"]["y"].mean(), 3)}

# ---- notebook cell 70 ----
def random_pairs(bin_mask, cells, n, seed=SEED):
    # n random (bin, cell type) pairs from the chosen bins and cell types, without ambiguous ones.
    local_rng = np.random.default_rng(seed)
    candidate_bins = np.where(bin_mask)[0]
    cell_ids = np.array([CELL_TYPES.index(c) for c in cells])
    pair_bins = local_rng.choice(candidate_bins, 2 * n)
    pair_cells = local_rng.choice(cell_ids, 2 * n)
    labels = bin_labels[pair_bins, pair_cells]
    keep = np.where(labels >= 0)[0][:n]
    return {"bin": pair_bins[keep], "cell": pair_cells[keep], "y": labels[keep].astype(np.float32)}

def training_sample(bin_mask, cells, seed=SEED):
    local_rng = np.random.default_rng(seed)
    bin_ids = np.where(bin_mask)[0]
    cell_ids = np.array([CELL_TYPES.index(c) for c in cells])
    labels = bin_labels[bin_ids][:, cell_ids]                 # (bins in split, cell types in split)
    is_open = bin_is_open[bin_ids][:, cell_ids]

    positive_rows, positive_cols = np.nonzero(labels == 1)
    open_rows, open_cols = np.nonzero((labels == 0) & is_open)
    n_each = NEGATIVES_PER_POSITIVE * len(positive_rows) // 2
    pick = local_rng.choice(len(open_rows), min(n_each, len(open_rows)), replace=False)
    random_negatives = random_pairs(bin_mask, cells, 3 * n_each, seed=seed + 1)
    random_negatives = {k: v[random_negatives["y"] == 0][:n_each] for k, v in random_negatives.items()}

    pair_bins = np.concatenate([bin_ids[positive_rows], bin_ids[open_rows[pick]], random_negatives["bin"]])
    pair_cells = np.concatenate([cell_ids[positive_cols], cell_ids[open_cols[pick]], random_negatives["cell"]])
    unique_pairs = np.unique(pair_bins * len(CELL_TYPES) + pair_cells)      # one number per pair -> remove duplicates
    pair_bins, pair_cells = unique_pairs // len(CELL_TYPES), unique_pairs % len(CELL_TYPES)
    return {"bin": pair_bins, "cell": pair_cells, "y": bin_labels[pair_bins, pair_cells].astype(np.float32)}

# ---- notebook cell 75 ----
def read_jaspar(path):
    motifs, current_id, current_name, rows = {}, None, None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):                          # e.g. ">MA0491.3   JUND"
            current_id, current_name = line[1:].split()[:2]
            rows = []
        elif line.strip():                                # e.g. "A  [ 70166 644 1365 ... ]"
            rows.append([float(v) for v in re.findall(r"[-\d.]+", line)])
            if len(rows) == 4:
                motifs[current_id] = (current_name, np.array(rows))
    return motifs

JASPAR = read_jaspar(JASPAR_FILE)
print(f"JASPAR motifs loaded: {len(JASPAR)}")

JUND_MOTIF_ID = "MA0491.3"     # notebook cell 77: JUND's main motif TGA(C/G)TCA

# ---- notebook cell 79 ----
jund_counts = JASPAR[JUND_MOTIF_ID][1]
jund_probabilities = (jund_counts + 0.25) / (jund_counts + 0.25).sum(0)
JUND_PWM = np.log2(jund_probabilities / 0.25)

print("best possible score:", round(JUND_PWM.max(0).sum(), 2))
print("consensus (best letter at each position):", "".join("ACGT"[i] for i in JUND_PWM.argmax(0)))

STRONG_MOTIF = 0.8 * JUND_PWM.max(0).sum()     # notebook cell 83: at least 80% of the best possible score

# ---- notebook cell 81 ----
def in_chunks(n, size):
    # Yield index arrays [0..size), [size..2*size), ... covering range(n).
    for first in range(0, n, size):
        yield np.arange(first, min(first + size, n))

@torch.no_grad()
def best_motif_score(bin_ids, pwm, chunk=40_000):
    forward = torch.tensor(pwm, dtype=torch.float32, device=DEVICE)[None]   # (1, 4, motif length)
    backward = forward.flip(dims=[1, 2])                                    # the motif on the other strand
    scores = []
    for idx in in_chunks(len(bin_ids), chunk):
        x = make_inputs(bin_ids[idx], np.zeros(len(idx), dtype=int), inputs="sequence")
        best = torch.maximum(F.conv1d(x, forward).amax(dim=(1, 2)), F.conv1d(x, backward).amax(dim=(1, 2)))
        scores.append(best.cpu().numpy())
    return np.concatenate(scores)

start_time = time.time()
bin_motif_score = best_motif_score(np.arange(len(bin_chrom_id)), JUND_PWM)
print(f"motif score computed for {len(bin_motif_score):,} bins in {time.time() - start_time:.0f} s")

# ---- notebook cell 86 ----
def dnase_features(pairs, chunk=200_000):
    out = []
    for idx in in_chunks(len(pairs["y"]), chunk):
        window_starts = bin_global_start[pairs["bin"][idx]] + BIN_SIZE // 2 - WINDOW_SIZE // 2
        steps = window_starts[:, None] // DNASE_RESOLUTION + np.arange(WINDOW_SIZE // DNASE_RESOLUTION)
        values = dnase_track[pairs["cell"][idx][:, None], steps].astype(np.float32)
        middle = values[:, 40:60]                           # steps 40-59 = the 200 letters of the bin
        out.append(np.stack([middle.mean(1), middle.max(1), values.mean(1), values.max(1)], axis=1))
    return np.concatenate(out)

def openness_and_motif_features(pairs):
    return np.column_stack([dnase_features(pairs), bin_motif_score[pairs["bin"]]])

# ---- notebook cell 88 ----
def fit_logistic_regression(features, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    return model.fit(features, labels)

# ---- notebook cell 90 ----
def other_cells_average(pairs, training_cells):
    columns = [CELL_TYPES.index(c) for c in training_cells]
    return (bin_labels[pairs["bin"]][:, columns] == 1).mean(axis=1)

# ---- notebook cell 93 ----
class BindingCNN(nn.Module):
    def __init__(self, n_input_channels, n_filters=N_FILTERS):
        super().__init__()
        self.conv1 = nn.Conv1d(n_input_channels, n_filters, kernel_size=20)
        self.pool1 = nn.MaxPool1d(4)
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel_size=8)
        self.dropout = nn.Dropout(0.2)
        self.dense = nn.Linear(n_filters, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = F.relu(self.conv2(x))
        x = x.amax(dim=2)                         # global max-pool: strongest match anywhere
        x = F.relu(self.dense(self.dropout(x)))
        return self.output(x).squeeze(1)          # logit

for name, inputs in [("M1b", "openness"), ("M4", "sequence"), ("M5", "both")]:
    print(f"{name}: {sum(p.numel() for p in BindingCNN(N_CHANNELS[inputs]).parameters()):,} parameters")

# ---- notebook cell 95 ----
@torch.no_grad()
def predict_windows(model, bin_ids, cell_ids, inputs, chunk=1024):   # 1024 windows ≈ 0.5 GB per layer output; larger chunks used >20 GB RAM
    model.eval()
    probabilities = []
    for idx in in_chunks(len(bin_ids), chunk):
        x = make_inputs(bin_ids[idx], cell_ids[idx], inputs)
        logit = (model(x) + model(reverse_complement(x))) / 2
        probabilities.append(torch.sigmoid(logit).float().cpu().numpy())
    return np.concatenate(probabilities)

def predict_cnn(model, pairs, inputs):
    # Probability of 'bound' for each pair, averaged over both DNA strands.
    if inputs == "sequence":
        unique_bins, position_in_unique = np.unique(pairs["bin"], return_inverse=True)
        per_bin = predict_windows(model, unique_bins, np.zeros(len(unique_bins), dtype=int), inputs)
        return per_bin[position_in_unique]
    return predict_windows(model, pairs["bin"], pairs["cell"], inputs)

# ---- notebook cell 97 ----
def train_cnn(train_pairs, valid_pairs, inputs, seed=SEED):
    torch.manual_seed(seed)
    local_rng = np.random.default_rng(seed)
    model = BindingCNN(N_CHANNELS[inputs]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=M5_LEARNING_RATE if inputs == "both" else LEARNING_RATE)
    loss_function = nn.BCEWithLogitsLoss()
    positives = np.where(train_pairs["y"] == 1)[0]
    negatives = np.where(train_pairs["y"] == 0)[0]

    best_score, best_weights, epochs_without_improvement, history = -1.0, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for step in range(STEPS_PER_EPOCH):
            # a balanced batch: half bound, half unbound
            batch = np.concatenate([local_rng.choice(positives, BATCH_SIZE // 2),
                                    local_rng.choice(negatives, BATCH_SIZE // 2)])
            x = make_inputs(train_pairs["bin"][batch], train_pairs["cell"][batch], inputs)
            flip = torch.rand(len(batch), device=DEVICE) < 0.5          # random strand for each example
            x = torch.where(flip[:, None, None], reverse_complement(x), x)
            y = torch.from_numpy(train_pairs["y"][batch]).to(DEVICE)
            loss = loss_function(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # early stopping on validation AUPRC
        valid_auprc = average_precision_score(valid_pairs["y"], predict_cnn(model, valid_pairs, inputs))
        history.append((epoch, loss.item(), valid_auprc))
        if valid_auprc > best_score:
            best_score, epochs_without_improvement = valid_auprc, 0
            best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    model.load_state_dict(best_weights)
    return model, history

# ---- notebook cell 111 ----
def curve_from_sorted(sorted_scores, sorted_labels, sorted_weights=None):
    # Precision, recall and false-positive rate at every distinct score (scores sorted high -> low).
    w = np.ones(len(sorted_labels)) if sorted_weights is None else sorted_weights
    true_pos = np.cumsum(w * sorted_labels)
    false_pos = np.cumsum(w * (1 - sorted_labels))
    last_of_tie = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]   # equal scores form one threshold
    true_pos, false_pos = true_pos[last_of_tie], false_pos[last_of_tie]
    precision = true_pos / np.maximum(true_pos + false_pos, 1e-12)   # 0/0 (nothing called yet) counts as 0
    recall = true_pos / max(true_pos[-1], 1e-12)
    false_pos_rate = false_pos / max(false_pos[-1], 1e-12)
    return precision, recall, false_pos_rate

def auprc_from_curve(precision, recall):
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

def area_under(x, y):
    # Trapezoid rule: area under the curve through the points (x, y).
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))

def ranking_metrics(labels, scores):
    order = np.argsort(-scores, kind="stable")
    precision, recall, false_pos_rate = curve_from_sorted(scores[order], labels[order].astype(np.float64))
    recall_at = lambda fdr: float(recall[precision >= 1 - fdr].max()) if (precision >= 1 - fdr).any() else 0.0
    return {"AUPRC": auprc_from_curve(precision, recall),
            "AUROC": area_under(np.r_[0.0, false_pos_rate], np.r_[0.0, recall]),
            "recall @10% FDR": recall_at(0.10),
            "recall @25% FDR": recall_at(0.25),
            "recall @50% FDR": recall_at(0.50),
            "prevalence": float(labels.mean()),
            "test pairs": len(labels),
            "bound pairs": int(labels.sum())}

# check against scikit-learn on random data with ties
check_rng = np.random.default_rng(1)
check_labels = (check_rng.random(20_000) < 0.05).astype(float)
check_scores = np.round(check_rng.random(20_000) + check_labels * 0.3, 2)
mine = ranking_metrics(check_labels, check_scores)
assert abs(mine["AUPRC"] - average_precision_score(check_labels, check_scores)) < 1e-9
assert abs(mine["AUROC"] - roc_auc_score(check_labels, check_scores)) < 1e-9
print("fast metrics match scikit-learn")


# =====================================================================================
# New for the demo: train one split, save the models, export a small data sample
# =====================================================================================
OUT_DIR = Path(args.out_dir)
MODELS_DIR, DEMO_DATA_DIR = OUT_DIR / "models", OUT_DIR / "data"
MODELS_DIR.mkdir(exist_ok=True)
DEMO_DATA_DIR.mkdir(exist_ok=True)

split = SPLITS[f"R3 held-out {HELD_OUT}"]
train = training_sample(split["train_mask"], split["training_cells"])
valid = random_pairs(split["valid_mask"], split["training_cells"], N_VALIDATION_PAIRS)
test = split["test"]
print(f"train pairs {len(train['y']):,} ({train['y'].mean():.1%} bound), "
      f"valid pairs {len(valid['y']):,}, test pairs {len(test['y']):,}", flush=True)

# ---- M0, M1, M2, M3 (same as fit_all_models in notebook cell 100) ----
scores = {"M0 base rate": np.full(len(test["y"]), split["train_bound_rate"], dtype=np.float32)}
m1 = fit_logistic_regression(dnase_features(train), train["y"])
scores["M1 openness"] = m1.predict_proba(dnase_features(test))[:, 1]
m2 = fit_logistic_regression(openness_and_motif_features(train), train["y"])
scores["M2 openness+motif"] = m2.predict_proba(openness_and_motif_features(test))[:, 1]
scores["M3 other-cells average"] = other_cells_average(test, split["training_cells"])

# ---- CNNs: one seed each (the full notebook averages three) ----
CNN_MODELS = [("M1b CNN openness", "openness", "m1b_cnn_openness.pt"),
              ("M4 CNN sequence", "sequence", "m4_cnn_sequence.pt"),
              ("M5 CNN sequence+openness", "both", "m5_cnn_sequence_openness.pt")]
valid_scores, log = {}, []
for model_name, inputs, file_name in CNN_MODELS:
    start_time = time.time()
    model, history = train_cnn(train, valid, inputs, seed=SEED)
    scores[model_name] = predict_cnn(model, test, inputs)
    valid_scores[model_name] = predict_cnn(model, valid, inputs)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, MODELS_DIR / file_name)
    best_epoch, _, best_valid = max(history, key=lambda h: h[2])
    log.append({"model": model_name, "inputs": inputs, "epochs run": len(history), "best epoch": best_epoch,
                "validation AUPRC": round(best_valid, 4), "minutes": round((time.time() - start_time) / 60, 1)})
    print(log[-1], flush=True)

# ---- M5b: fuse M1b and M4 logits with a logistic regression fitted on validation pairs ----
to_logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
fusion_names = ["M1b CNN openness", "M4 CNN sequence"]
fusion = LogisticRegression(max_iter=1000).fit(np.column_stack([to_logit(valid_scores[m]) for m in fusion_names]), valid["y"])
scores["M5b fusion M1b+M4"] = fusion.predict_proba(np.column_stack([to_logit(scores[m]) for m in fusion_names]))[:, 1]
pd.DataFrame(log).to_csv(MODELS_DIR / "training_log.csv", index=False)

# ---- score every model on the full test set (same groups as notebook cell 113) ----
training_columns = [CELL_TYPES.index(c) for c in split["training_cells"]]
groups = {"all bins": np.ones(len(test["y"]), dtype=bool),
          "open bins only": bin_is_open[test["bin"], test["cell"]],
          "cell-specific bins": (test["y"] == 0) | ((bin_labels[test["bin"]][:, training_columns] == 1).sum(1) <= 1)}
rows = [{"group": g, "model": m, **ranking_metrics(test["y"][mask], s[mask])}
        for g, mask in groups.items() for m, s in scores.items()]
metrics = pd.DataFrame(rows)
metrics.to_csv(MODELS_DIR / "full_test_metrics.csv", index=False)
print(metrics.pivot(index="model", columns="group", values="AUPRC").round(3), flush=True)

# ---- the linear models, stored as plain numbers (no pickle, so any sklearn version can read them) ----
def logistic_parameters(pipeline):
    scaler, regression = pipeline.named_steps["standardscaler"], pipeline.named_steps["logisticregression"]
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": regression.coef_[0].tolist(), "intercept": float(regression.intercept_[0])}

linear_models = {
    "held_out_cell": HELD_OUT, "training_cells": split["training_cells"],
    "M0 base rate": split["train_bound_rate"],
    "M1 openness": logistic_parameters(m1),
    "M2 openness+motif": logistic_parameters(m2),
    "M5b fusion M1b+M4": {"inputs": ["logit M1b", "logit M4"], "coef": fusion.coef_[0].tolist(),
                           "intercept": float(fusion.intercept_[0])},
    "settings": {"BIN_SIZE": BIN_SIZE, "BIN_STRIDE": BIN_STRIDE, "WINDOW_SIZE": WINDOW_SIZE,
                 "DNASE_RESOLUTION": DNASE_RESOLUTION, "N_FILTERS": N_FILTERS, "CELL_TYPES": CELL_TYPES,
                 "JUND_MOTIF_ID": JUND_MOTIF_ID, "STRONG_MOTIF": float(STRONG_MOTIF)},
}
(MODELS_DIR / "linear_models.json").write_text(json.dumps(linear_models, indent=2))

# ---- demo sample 1: ~2,000 chr21 test windows in HepG2 ----
export_rng = np.random.default_rng(SEED)
held_out_id = CELL_TYPES.index(HELD_OUT)
on_chr21 = bin_chrom_id[test["bin"]] == ALL_CHROMS.index("chr21")
test_open = bin_is_open[test["bin"], test["cell"]]
pools = {"bound": np.where(on_chr21 & (test["y"] == 1))[0],
         "open, unbound": np.where(on_chr21 & (test["y"] == 0) & test_open)[0],
         "closed, unbound": np.where(on_chr21 & (test["y"] == 0) & ~test_open)[0]}
wanted = {"bound": 700, "open, unbound": 600, "closed, unbound": 700}
chosen = np.sort(np.concatenate([export_rng.choice(p, min(wanted[k], len(p)), replace=False) for k, p in pools.items()]))
ex_bins = test["bin"][chosen]
window_starts = bin_global_start[ex_bins] + BIN_SIZE // 2 - WINDOW_SIZE // 2
steps = window_starts[:, None] // DNASE_RESOLUTION + np.arange(WINDOW_SIZE // DNASE_RESOLUTION)
np.savez_compressed(
    DEMO_DATA_DIR / "demo_examples.npz",
    sequence=genome[window_starts[:, None] + np.arange(WINDOW_SIZE)],          # (n, 1000) letter codes A0 C1 G2 T3 N4
    openness=dnase_track[held_out_id][steps],                                   # (n, 100) HepG2 openness, 10-letter steps
    label=test["y"][chosen].astype(np.int8),                                     # 1 bound / 0 unbound in HepG2
    is_open=test_open[chosen],                                                   # inside a HepG2 DNase peak
    labels_all_cells=bin_labels[ex_bins],                                        # (n, 6) labels in every cell type (for M3)
    bin_start=bin_start[ex_bins],                                                # chr21 coordinate of the 200-letter bin
    full_test_prevalence=np.float32(test["y"][on_chr21].mean()),
    cell_types=np.array(CELL_TYPES), jund_counts=jund_counts)

# ---- demo sample 2: a contiguous 60-kb stretch of chr21 for a genome-browser view ----
chr21_id = ALL_CHROMS.index("chr21")
chr21_bins = np.where(bin_chrom_id == chr21_id)[0]
n_bound_here = (bin_labels[chr21_bins] == 1).sum(1)
REGION = 60_000
best_start, best_score = None, -1
for b in chr21_bins[(bin_labels[chr21_bins, held_out_id] == 1)][::20]:          # candidate centres on HepG2 sites
    lo = bin_start[b] - REGION // 2
    inside = chr21_bins[(bin_start[chr21_bins] >= lo) & (bin_start[chr21_bins] < lo + REGION)]
    hep = (bin_labels[inside, held_out_id] == 1).sum()
    other_only = ((bin_labels[inside] == 1).any(1) & (bin_labels[inside, held_out_id] != 1)).sum()
    score = min(hep, 60) + min(other_only, 60)                                    # some HepG2 sites + some elsewhere
    if score > best_score and len(inside) > 0.9 * REGION / BIN_STRIDE:
        best_start, best_score = lo, score
region_start = best_start // 1000 * 1000
region_bins = chr21_bins[(bin_start[chr21_bins] >= region_start) & (bin_start[chr21_bins] < region_start + REGION)]
g0 = chrom_offset["chr21"] + region_start - WINDOW_SIZE // 2                     # global start incl. a half-window margin
g1 = g0 + REGION + WINDOW_SIZE
np.savez_compressed(
    DEMO_DATA_DIR / "demo_region.npz",
    chrom="chr21", region_start=region_start, margin=WINDOW_SIZE // 2,
    sequence=genome[g0:g1],                                                      # letters, with 500-letter margins
    openness=dnase_track[:, g0 // DNASE_RESOLUTION: g1 // DNASE_RESOLUTION],    # (6, steps) all cell types
    bin_start=bin_start[region_bins], labels=bin_labels[region_bins], is_open=bin_is_open[region_bins],
    cell_types=np.array(CELL_TYPES))
print(f"region chr21:{region_start:,}-{region_start + REGION:,} exported; done", flush=True)
