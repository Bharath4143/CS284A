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

PROJECT_DIR = Path.cwd()
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CELL_TYPES = ["GM12878", "K562", "HepG2", "H1", "HeLa-S3", "MCF-7"]
# GM12878 = immune B cells, K562 = blood cancer, HepG2 = liver cancer,
# H1 = embryonic stem cells, HeLa-S3 = cervical cancer, MCF-7 = breast cancer

ALL_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
TEST_CHROMS = ["chr8", "chr21"]
VALID_CHROMS = ["chr9"]
TRAIN_CHROMS = [c for c in ALL_CHROMS if c not in TEST_CHROMS + VALID_CHROMS]

BIN_SIZE = 200            # letters per bin
BIN_STRIDE = 50           # a new bin starts every 50 letters, so neighbouring bins overlap
WINDOW_SIZE = 1000        # letters the model sees around each bin
DNASE_RESOLUTION = 10     # openness is stored in steps of 10 letters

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

LETTER_TO_CODE = np.full(256, 4, dtype=np.uint8)       # anything unexpected becomes N (4)
for code_number, letter in enumerate("ACGT"):
    LETTER_TO_CODE[ord(letter)] = code_number
    LETTER_TO_CODE[ord(letter.lower())] = code_number

def read_chromosome(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    letters = b"".join(raw.split(b"\n")[1:])           # drop the ">chr21" header line, join the rest
    return LETTER_TO_CODE[np.frombuffer(letters, dtype=np.uint8)]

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

pd.DataFrame({
    "length (million letters)": [chrom_length[c] / 1e6 for c in ALL_CHROMS],
    "role": ["train" if c in TRAIN_CHROMS else "validation" if c in VALID_CHROMS else "test" for c in ALL_CHROMS],
}, index=ALL_CHROMS).round(1)

def read_peaks(paths, with_signal=False):
    columns = [0, 1, 2, 6] if with_signal else [0, 1, 2]
    names = ["chrom", "start", "end", "signal"] if with_signal else ["chrom", "start", "end"]
    tables = [pd.read_csv(p, sep="\t", header=None, usecols=columns, names=names) for p in paths]
    table = pd.concat(tables, ignore_index=True)
    return table[table["chrom"].isin(ALL_CHROMS)].reset_index(drop=True)

jund_peaks = {c: read_peaks([encode_file(a) for a in JUND_IDR_PEAKS[c]]) for c in CELL_TYPES}
jund_relaxed = {c: read_peaks([encode_file(a) for a in JUND_RELAXED_PEAKS[c]]) for c in CELL_TYPES}
dnase_peaks = {c: read_peaks([encode_file(DNASE_PEAKS[c])], with_signal=True) for c in CELL_TYPES}
blacklist = read_peaks([BLACKLIST_FILE])

dnase_peaks["HepG2"].head()

pd.DataFrame({
    "JUND high-confidence peaks": {c: len(jund_peaks[c]) for c in CELL_TYPES},
    "JUND candidate peaks (incl. weak)": {c: len(jund_relaxed[c]) for c in CELL_TYPES},
    "DNase (open) peaks": {c: len(dnase_peaks[c]) for c in CELL_TYPES},
}).rename_axis("cell type")

def bins_overlapping(starts, ends, n_bins):
    # True for every grid bin that overlaps at least one interval [start, end).
    first_bin = np.maximum((starts - BIN_SIZE) // BIN_STRIDE + 1, 0)
    last_bin = np.minimum((ends - 1) // BIN_STRIDE, n_bins - 1)
    valid = first_bin <= last_bin
    counter = np.zeros(n_bins + 1, dtype=np.int64)
    np.add.at(counter, first_bin[valid], 1)
    np.add.at(counter, last_bin[valid] + 1, -1)
    return np.cumsum(counter[:n_bins]) > 0

def bins_overlapping_slow(starts, ends, n_bins):
    bin_starts = np.arange(n_bins) * BIN_STRIDE
    return np.array([any(b < e and b + BIN_SIZE > s for s, e in zip(starts, ends)) for b in bin_starts])

check_rng = np.random.default_rng(0)
for _ in range(200):
    starts = check_rng.integers(0, 3000, size=3)
    ends = starts + check_rng.integers(1, 400, size=3)
    assert (bins_overlapping(starts, ends, 20) == bins_overlapping_slow(starts, ends, 20)).all()
print("overlap test works")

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

pd.DataFrame({
    "bound %": (bin_labels == 1).mean(0) * 100,
    "ambiguous %": (bin_labels == -1).mean(0) * 100,
    "open %": bin_is_open.mean(0) * 100,
    "bound bins that are open %": [(bin_is_open[:, j] & (bin_labels[:, j] == 1)).sum() / (bin_labels[:, j] == 1).sum() * 100
                                   for j in range(len(CELL_TYPES))],
    "bound bins": (bin_labels == 1).sum(0),
}, index=CELL_TYPES).round(2)

bound_somewhere = (bin_labels == 1).any(axis=1)
n_cell_types_bound = (bin_labels[bound_somewhere] == 1).sum(axis=1)
counts = np.bincount(n_cell_types_bound, minlength=7)[1:]

plt.figure(figsize=(5, 2.8))
plt.bar(range(1, 7), counts, color="#C44E52")
plt.xlabel("number of cell types where the bin is bound")
plt.ylabel("number of bins")
plt.title("How widely is each JUND site shared?")
plt.tight_layout()
plt.show()
print(f"Bound in exactly one cell type: {counts[0] / counts.sum():.0%} of bound bins")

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

# choose a test-chromosome bin bound in 2-4 cell types and show 20 kb around it
on_test_chrom = chrom_mask(["chr21"])
n_bound_here = (bin_labels == 1).sum(1)
candidates = np.where(on_test_chrom & (n_bound_here >= 2) & (n_bound_here <= 4))[0]
center_bin = candidates[len(candidates) // 2]
region_start = bin_global_start[center_bin] - 10_000
region_end = bin_global_start[center_bin] + 10_000
bins_in_region = np.where((bin_global_start >= region_start) & (bin_global_start < region_end))[0]
x_kb = (np.arange(region_start, region_end, DNASE_RESOLUTION) - region_start) / 1000

fig, axes = plt.subplots(len(CELL_TYPES), 1, figsize=(10, 6), sharex=True)
for j, (ax, cell) in enumerate(zip(axes, CELL_TYPES)):
    ax.fill_between(x_kb, dnase_track[j, region_start // 10: region_end // 10].astype(float), color="#55A868", lw=0)
    for b in bins_in_region[bin_labels[bins_in_region, j] == 1]:
        ax.axvspan((bin_global_start[b] - region_start) / 1000, (bin_global_start[b] + BIN_SIZE - region_start) / 1000,
                   color="#C44E52", alpha=0.5, lw=0)
    ax.set_ylabel(cell, rotation=0, ha="right", va="center")
    ax.set_yticks([])
axes[-1].set_xlabel(f"kb along {ALL_CHROMS[bin_chrom_id[center_bin]]} (from position {bin_start[center_bin] - 10_000:,})")
axes[0].set_title("Openness (green) and JUND-bound bins (red) in six cell types")
plt.tight_layout()
plt.show()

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

example_bin = np.where(bin_labels[:, CELL_TYPES.index("HepG2")] == 1)[0][:1]
x = make_inputs(example_bin, np.array([CELL_TYPES.index("HepG2")]), inputs="both")

print("input shape (batch, rows, letters):", tuple(x.shape))
print("first 40 letters:        ", to_letters(x[0])[:40])
print("other strand, last 40 (read in reverse, so it matches the line above):",
      to_letters(reverse_complement(x)[0])[-40:][::-1].translate(str.maketrans("ACGT", "TGCA")))
assert torch.equal(reverse_complement(reverse_complement(x)), x)   # flipping twice gives back the original

def all_pairs(bin_mask, cells):
    # All (bin, cell type) pairs for the chosen bins and cell types, without ambiguous ones (used for test sets).
    bin_ids = np.where(bin_mask)[0]
    cell_ids = np.array([CELL_TYPES.index(c) for c in cells])
    pair_bins = np.repeat(bin_ids, len(cell_ids))
    pair_cells = np.tile(cell_ids, len(bin_ids))
    labels = bin_labels[pair_bins, pair_cells]
    keep = labels >= 0
    return {"bin": pair_bins[keep], "cell": pair_cells[keep], "y": labels[keep].astype(np.float32)}

is_train_chrom = chrom_mask(TRAIN_CHROMS)
is_valid_chrom = chrom_mask(VALID_CHROMS)
is_test_chrom = chrom_mask(TEST_CHROMS)
random_number = rng.random(len(bin_chrom_id)).astype(np.float32)   # one random number per bin, for R1

SPLITS = {
    "R1 random": dict(
        train_mask=random_number < 0.8,
        valid_mask=(random_number >= 0.8) & (random_number < 0.9),
        test=all_pairs(random_number >= 1 - R1_TEST_SHARE, CELL_TYPES),
        test_cell=None, training_cells=CELL_TYPES),
    "R2 held-out chromosomes": dict(
        train_mask=is_train_chrom,
        valid_mask=is_valid_chrom,
        test=all_pairs(is_test_chrom, CELL_TYPES),
        test_cell=None, training_cells=CELL_TYPES),
}

for held_out in CELL_TYPES:
    others = [c for c in CELL_TYPES if c != held_out]
    SPLITS[f"R3 held-out {held_out}"] = dict(
        train_mask=is_train_chrom,
        valid_mask=is_valid_chrom,
        test=all_pairs(is_test_chrom, [held_out]),
        test_cell=held_out, training_cells=others)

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
pd.DataFrame(size_rows).T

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

r2 = SPLITS["R2 held-out chromosomes"]
example_sample = training_sample(r2["train_mask"], r2["training_cells"])
print(f"R2 training sample: {len(example_sample['y']):,} pairs, {example_sample['y'].mean():.1%} bound")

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

LETTER_COLORS = {"A": "#2CA02C", "C": "#1F77B4", "G": "#FF9F1C", "T": "#D62728"}
LOGO_FONT = FontProperties(family="DejaVu Sans", weight="bold")

def information_content(counts):
    # Bits of information per column (0 = no preference, 2 = one letter only).
    p = (counts + 0.1) / (counts + 0.1).sum(0)
    return 2 + (p * np.log2(p)).sum(0)

def draw_letter(ax, letter, x, y, height):
    path = TextPath((0, 0), letter, size=1, prop=LOGO_FONT)
    box = path.get_extents()
    shape = transforms.Affine2D().translate(-box.x0, -box.y0).scale(0.9 / box.width, height / box.height).translate(x + 0.05, y)
    ax.add_patch(PathPatch(shape.transform_path(path), facecolor=LETTER_COLORS[letter], linewidth=0))

def draw_logo(ax, counts, title=""):
    p = (counts + 0.1) / (counts + 0.1).sum(0)
    ic = information_content(counts)
    for column in range(p.shape[1]):
        y = 0.0
        for row in np.argsort(p[:, column]):            # smallest letter at the bottom
            height = p[row, column] * ic[column]
            if height > 0.01:
                draw_letter(ax, "ACGT"[row], column, y, height)
                y += height
    ax.set_xlim(0, p.shape[1]); ax.set_ylim(0, 2); ax.set_xticks([])
    ax.set_title(title, fontsize=9)

JUND_MOTIF_ID = "MA0491.3"     # JUND's main motif TGA(C/G)TCA (JASPAR also has MA0492.2, the related TGACGTCA form)
fig, ax = plt.subplots(figsize=(4, 1.8))
draw_logo(ax, JASPAR[JUND_MOTIF_ID][1], f"JUND motif ({JUND_MOTIF_ID})")
ax.set_ylabel("bits")
plt.show()

jund_counts = JASPAR[JUND_MOTIF_ID][1]
jund_probabilities = (jund_counts + 0.25) / (jund_counts + 0.25).sum(0)
JUND_PWM = np.log2(jund_probabilities / 0.25)

print("best possible score:", round(JUND_PWM.max(0).sum(), 2))
print("consensus (best letter at each position):", "".join("ACGT"[i] for i in JUND_PWM.argmax(0)))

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

STRONG_MOTIF = 0.8 * JUND_PWM.max(0).sum()     # at least 80% of the best possible score
check = random_pairs(is_train_chrom, CELL_TYPES, 5_000_000)
has_strong_motif = bin_motif_score[check["bin"]] > STRONG_MOTIF
print(f"bound rate WITH a strong JUND motif:    {check['y'][has_strong_motif].mean():.2%}")
print(f"bound rate WITHOUT a strong JUND motif: {check['y'][~has_strong_motif].mean():.2%}")
print("(computed on 5 million random training pairs)")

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

def fit_logistic_regression(features, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    return model.fit(features, labels)

def other_cells_average(pairs, training_cells):
    columns = [CELL_TYPES.index(c) for c in training_cells]
    return (bin_labels[pairs["bin"]][:, columns] == 1).mean(axis=1)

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

CNN_MODELS = [("M1b CNN openness", "openness"), ("M4 CNN sequence", "sequence"), ("M5 CNN sequence+openness", "both")]

def fit_all_models(split):
    train = training_sample(split["train_mask"], split["training_cells"])
    valid = random_pairs(split["valid_mask"], split["training_cells"], N_VALIDATION_PAIRS)
    test = split["test"]
    scores, trained_cnns, log = {}, {}, []
    seed_scores, valid_scores = {}, {}    # per-seed test predictions, and seed-averaged validation predictions

    # M0: every pair gets the training bound rate (a constant)
    scores["M0 base rate"] = np.full(len(test["y"]), split["train_bound_rate"], dtype=np.float32)

    # M1 and M2: logistic regression
    m1 = fit_logistic_regression(dnase_features(train), train["y"])
    scores["M1 openness"] = m1.predict_proba(dnase_features(test))[:, 1]
    m2 = fit_logistic_regression(openness_and_motif_features(train), train["y"])
    scores["M2 openness+motif"] = m2.predict_proba(openness_and_motif_features(test))[:, 1]

    # M3: only meaningful when the test cell type is not a training cell type
    if split["test_cell"] is not None:
        scores["M3 other-cells average"] = other_cells_average(test, split["training_cells"])

    # CNNs: M1b, M4, M5, each trained with N_SEEDS seeds; the test score is the average over seeds
    for model_name, inputs in CNN_MODELS:
        seed_scores[model_name], valid_per_seed = [], []
        for k in range(N_SEEDS):
            model, history = train_cnn(train, valid, inputs, seed=SEED + k)
            seed_scores[model_name].append(predict_cnn(model, test, inputs).astype(np.float32))
            valid_per_seed.append(predict_cnn(model, valid, inputs))
            if k == 0:
                trained_cnns[model_name] = model          # the first seed's CNN is kept for Section 12
            best_epoch, _, best_valid = max(history, key=lambda h: h[2])
            log.append({"model": model_name, "seed": SEED + k, "epochs run": len(history), "best epoch": best_epoch,
                        "validation AUPRC": round(best_valid, 4)})
            print(f"   {model_name} (seed {k + 1}): {len(history)} epochs, best epoch {best_epoch}, "
                  f"best validation AUPRC {best_valid:.4f}", flush=True)
        scores[model_name] = np.mean(seed_scores[model_name], axis=0)
        valid_scores[model_name] = np.mean(valid_per_seed, axis=0)
    scores = {name: values.astype(np.float32) for name, values in scores.items()}

    # M5b: combine M1b and M4 with a logistic regression fitted on the validation pairs
    to_logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    fusion_inputs = [("M1b CNN openness", "openness"), ("M4 CNN sequence", "sequence")]
    valid_features = np.column_stack([to_logit(valid_scores[m]) for m, _ in fusion_inputs])
    test_features = np.column_stack([to_logit(scores[m]) for m, _ in fusion_inputs])
    fusion = LogisticRegression(max_iter=1000).fit(valid_features, valid["y"])
    scores["M5b fusion M1b+M4"] = fusion.predict_proba(test_features)[:, 1]
    log.append({"model": "M5b fusion M1b+M4", "fusion weight openness": round(fusion.coef_[0][0], 3),
                "fusion weight sequence": round(fusion.coef_[0][1], 3)})
    return scores, trained_cnns, log, seed_scores

predictions = {}     # predictions[split name][model name] = probability for every test pair
cnn_models = {}      # cnn_models[(split name, model name)] = trained CNN (kept for Section 12)
seed_predictions = {}   # seed_predictions[split name][CNN name] = list of per-seed predictions
training_log = []

for split_name, split in SPLITS.items():
    start_time = time.time()
    scores, trained_cnns, log, seed_scores = fit_all_models(split)
    predictions[split_name] = scores
    seed_predictions[split_name] = seed_scores
    for model_name, model in trained_cnns.items():
        cnn_models[(split_name, model_name)] = model
    training_log += [{"split": split_name, **row} for row in log]
    print(f"{split_name:28s} done in {time.time() - start_time:5.0f} s", flush=True)

pd.DataFrame(training_log)

ALPHAGENOME_DIR = DATA_DIR / "alphagenome"
ALPHAGENOME_ENV = PROJECT_DIR / "alphagenome_env"
alphagenome_python = ALPHAGENOME_ENV / "bin" / "python"

if not os.environ.get("ALPHAGENOME_API_KEY"):
    print("ALPHAGENOME_API_KEY is not set: skipping M6.")
else:
    if not alphagenome_python.exists():
        print("creating the AlphaGenome environment (one time) ...")
        subprocess.run([sys.executable, "-m", "venv", str(ALPHAGENOME_ENV)], check=True)
        subprocess.run([str(ALPHAGENOME_ENV / "bin" / "pip"), "install", "--quiet", "alphagenome"], check=True)
    start_time = time.time()
    finished = subprocess.run([str(alphagenome_python), str(PROJECT_DIR / "alphagenome_predict.py"),
                               str(ALPHAGENOME_DIR), *CELL_TYPES], capture_output=True, text=True)
    print(finished.stdout[-2500:])
    if finished.returncode != 0:
        print("AlphaGenome step failed (the rest of the notebook continues):", finished.stderr[-2500:])
    print(f"AlphaGenome step took {time.time() - start_time:.0f} s")

def alphagenome_scores_for_bins(cell, bin_ids):
    saved = np.load(ALPHAGENOME_DIR / f"alphagenome_chr21_{cell}.npz")
    values, resolution = saved["values"].astype(np.float64), int(saved["resolution"])
    running_sum = np.concatenate([[0.0], np.cumsum(values)])
    first = np.minimum(bin_start[bin_ids] // resolution, len(values) - 1)
    last = np.minimum((bin_start[bin_ids] + BIN_SIZE - 1) // resolution, len(values) - 1)
    return (running_sum[last + 1] - running_sum[first]) / (last - first + 1)

r2_test = SPLITS["R2 held-out chromosomes"]["test"]
on_chr21 = bin_chrom_id[r2_test["bin"]] == ALL_CHROMS.index("chr21")
alphagenome_cells = [c for c in CELL_TYPES if (ALPHAGENOME_DIR / f"alphagenome_chr21_{c}.npz").exists()]
alphagenome_rows = []
for cell in alphagenome_cells:
    in_cell = on_chr21 & (r2_test["cell"] == CELL_TYPES.index(cell))
    labels = r2_test["y"][in_cell]
    m6 = alphagenome_scores_for_bins(cell, r2_test["bin"][in_cell])
    track_kind = str(np.load(ALPHAGENOME_DIR / f"alphagenome_chr21_{cell}.npz")["track_kind"])
    row = {"cell type": cell, "AlphaGenome JUND track": track_kind, "prevalence": round(labels.mean(), 4),
           "M6 AlphaGenome": average_precision_score(labels, m6)}
    for model_name in ["M1 openness", "M1b CNN openness", "M5 CNN sequence+openness", "M5b fusion M1b+M4"]:
        row[model_name] = average_precision_score(labels, predictions["R2 held-out chromosomes"][model_name][in_cell])
    alphagenome_rows.append(row)

if alphagenome_rows:
    alphagenome_table = pd.DataFrame(alphagenome_rows).set_index("cell type").round(3)
    alphagenome_table.to_csv(RESULTS_DIR / "alphagenome_chr21.csv")
    display(alphagenome_table)
else:
    print("No AlphaGenome results available.")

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

def test_groups(split):
    test = split["test"]
    groups = {"all bins": np.ones(len(test["y"]), dtype=bool),
              "open bins only": bin_is_open[test["bin"], test["cell"]]}
    if split["test_cell"] is not None:
        training_columns = [CELL_TYPES.index(c) for c in split["training_cells"]]
        n_training_cells_bound = (bin_labels[test["bin"]][:, training_columns] == 1).sum(axis=1)
        groups["cell-specific bins"] = (test["y"] == 0) | (n_training_cells_bound <= 1)
    return groups

rows = []
for split_name, split in SPLITS.items():
    for group_name, in_group in test_groups(split).items():
        labels = split["test"]["y"][in_group]
        if labels.sum() < 5:
            continue
        for model_name, scores in predictions[split_name].items():
            rows.append({"split": split_name, "group": group_name, "model": model_name,
                         **ranking_metrics(labels, scores[in_group])})
results = pd.DataFrame(rows)
results.to_csv(RESULTS_DIR / "all_results.csv", index=False)
print(f"{len(results)} result rows saved")
results.head()

seed_rows = []
for split_name, split in SPLITS.items():
    for group_name, in_group in test_groups(split).items():
        labels = split["test"]["y"][in_group]
        if labels.sum() < 5:
            continue
        for model_name, per_seed in seed_predictions[split_name].items():
            row = {"split": split_name, "group": group_name, "model": model_name}
            for k, s in enumerate(per_seed):
                row[f"seed {k + 1}"] = ranking_metrics(labels, s[in_group])["AUPRC"]
            seed_rows.append(row)
seed_results = pd.DataFrame(seed_rows)
seed_results.to_csv(RESULTS_DIR / "seed_results.csv", index=False)

seed_columns = [f"seed {k + 1}" for k in range(N_SEEDS)]
seed_results["family"] = seed_results.split.str.split().str[0]
per_seed_means = seed_results.groupby(["family", "group", "model"])[seed_columns].mean()   # R3: mean over 6 cell types
pd.DataFrame({"AUPRC, mean of seeds": per_seed_means.mean(axis=1),
              "sd across seeds": per_seed_means.std(axis=1, ddof=1)}).round(3)

LADDER = ["M1 openness", "M1b CNN openness", "M2 openness+motif", "M4 CNN sequence", "M5 CNN sequence+openness", "M5b fusion M1b+M4"]

h1 = results[(results.group == "all bins") & results.model.isin(LADDER)].copy()
h1["split family"] = h1.split.str.split().str[0]          # "R1", "R2" or "R3"
h1_table = h1.groupby(["model", "split family"])["AUPRC"].mean().unstack().round(3)
h1_table.columns = ["R1 random", "R2 held-out chrom", "R3 held-out chrom + cell (mean of 6)"]
h1_table

ax = h1_table.T.plot.bar(figsize=(9, 3.5), rot=0, color=["#55A868", "#A6D8B0", "#8172B3", "#999999", "#4C72B0", "#C44E52"])
ax.set_ylabel("AUPRC (all bins)")
ax.set_title("Same models, stricter splits")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

r3 = results[results.split.str.startswith("R3")].copy()
r3["held-out cell"] = r3.split.str.replace("R3 held-out ", "")

def r3_table(group_name):
    table = r3[r3.group == group_name].pivot(index="held-out cell", columns="model", values="AUPRC")
    table.loc["mean"] = table.mean()
    prevalence = r3[(r3.group == group_name) & (r3.model == "M0 base rate")].set_index("held-out cell")["prevalence"]
    table["prevalence"] = prevalence
    table.loc["mean", "prevalence"] = prevalence.mean()
    return table.drop(columns="M0 base rate").round(3)

r3_table("all bins")

r3_table("open bins only")

r3_table("cell-specific bins")

r3_means = r3[r3.model != "M0 base rate"].groupby(["group", "model"])["AUPRC"].mean().unstack(0)
r3_means = r3_means[["all bins", "open bins only", "cell-specific bins"]]
ax = r3_means.plot.bar(figsize=(9, 3.8), rot=15, color=["#4C72B0", "#55A868", "#C44E52"])
ax.set_ylabel("mean AUPRC over 6 held-out cell types")
ax.set_title("R3: new DNA in a new cell type")
plt.tight_layout()
plt.show()

def r3_test_sets(group_name):
    # One test set per held-out cell type (R3), restricted to one group of bins.
    sets = []
    for split_name, split in SPLITS.items():
        if split["test_cell"] is None:
            continue
        in_group = test_groups(split)[group_name]
        test = split["test"]
        sets.append({"name": split["test_cell"],
                     "labels": test["y"][in_group],
                     "bins": test["bin"][in_group],
                     "cells": test["cell"][in_group],
                     "blocks": bin_global_start[test["bin"][in_group]] // BOOTSTRAP_BLOCK_SIZE,
                     "scores": {model: s[in_group] for model, s in predictions[split_name].items()}})
    return sets

def whole_test_set(split_name):
    # The whole test set of R1 or R2 (one model, so all its pairs can be ranked together).
    test = SPLITS[split_name]["test"]
    return [{"name": split_name, "labels": test["y"], "bins": test["bin"], "cells": test["cell"],
             "blocks": bin_global_start[test["bin"]] // BOOTSTRAP_BLOCK_SIZE,
             "scores": predictions[split_name]}]

def block_bootstrap(test_sets, model_a, model_b=None, n_resamples=N_BOOTSTRAP, seed=SEED):
    # Mean AUPRC over test sets, with 95% intervals from resampling genome blocks inside each test set.
    local_rng = np.random.default_rng(seed)
    models = [model_a] if model_b is None else [model_a, model_b]
    prepared = []                       # per test set: number of blocks, and each model's scores sorted once
    for t in test_sets:
        block_names, block_index = np.unique(t["blocks"], return_inverse=True)
        sorted_versions = {}
        for m in models:
            order = np.argsort(-t["scores"][m], kind="stable")
            sorted_versions[m] = (t["scores"][m][order], t["labels"][order].astype(np.float64), block_index[order])
        prepared.append((len(block_names), sorted_versions))

    def mean_auprc(times_drawn_per_set):
        result = {}
        for m in models:
            values = []
            for (n_blocks, sorted_versions), times_drawn in zip(prepared, times_drawn_per_set):
                sorted_scores, sorted_labels, sorted_blocks = sorted_versions[m]
                weights = None if times_drawn is None else times_drawn[sorted_blocks].astype(np.float64)
                if weights is not None and (weights * sorted_labels).sum() == 0:
                    continue                                   # this resample drew no bound pairs here
                precision, recall, _ = curve_from_sorted(sorted_scores, sorted_labels, weights)
                values.append(auprc_from_curve(precision, recall))
            result[m] = np.mean(values)
        return result

    observed = mean_auprc([None] * len(prepared))
    resamples = []
    for _ in range(n_resamples):
        times_drawn = [np.bincount(local_rng.integers(0, n, n), minlength=n) for n, _ in prepared]
        resamples.append(mean_auprc(times_drawn))

    interval = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    out = {"A": observed[model_a], "A 95% CI": interval([r[model_a] for r in resamples])}
    if model_b is not None:
        difference = np.array([r[model_a] - r[model_b] for r in resamples])
        out.update({"B": observed[model_b], "A - B": observed[model_a] - observed[model_b],
                    "A - B 95% CI": interval(difference),
                    "A reliably better": bool(np.percentile(difference, 2.5) > 0)})
    return out

COMPARISONS = [
    ("all bins",           "M5 CNN sequence+openness", "M1b CNN openness"),
    ("open bins only",     "M5 CNN sequence+openness", "M1b CNN openness"),
    ("cell-specific bins", "M5 CNN sequence+openness", "M1b CNN openness"),
    ("all bins",           "M5b fusion M1b+M4",        "M1b CNN openness"),
    ("open bins only",     "M5b fusion M1b+M4",        "M1b CNN openness"),
    ("cell-specific bins", "M5b fusion M1b+M4",        "M1b CNN openness"),
    ("all bins",           "M1b CNN openness",         "M1 openness"),
    ("open bins only",     "M2 openness+motif",        "M1 openness"),
    ("all bins",           "M5 CNN sequence+openness", "M4 CNN sequence"),
    ("all bins",           "M5 CNN sequence+openness", "M3 other-cells average"),
    ("cell-specific bins", "M5 CNN sequence+openness", "M3 other-cells average"),
]

start_time = time.time()
test_sets_by_group = {}
bootstrap_rows = []
for group_name, model_a, model_b in COMPARISONS:
    if group_name not in test_sets_by_group:
        test_sets_by_group[group_name] = r3_test_sets(group_name)
    r = block_bootstrap(test_sets_by_group[group_name], model_a, model_b)
    bootstrap_rows.append({"group (R3, mean of 6 cell types)": group_name, "A": model_a, "B": model_b,
                           "AUPRC A": round(r["A"], 3), "AUPRC B": round(r["B"], 3), "A − B": round(r["A - B"], 3),
                           "95% CI of A − B": f"[{r['A - B 95% CI'][0]:.3f}, {r['A - B 95% CI'][1]:.3f}]",
                           "A reliably better?": r["A reliably better"]})
print(f"bootstrap ({N_BOOTSTRAP} resamples) done in {time.time() - start_time:.0f} s")
bootstrap_table = pd.DataFrame(bootstrap_rows)
bootstrap_table.to_csv(RESULTS_DIR / "bootstrap_comparisons.csv", index=False)
bootstrap_table

ci_rows = []
for family_name, test_sets in [("R1 random", whole_test_set("R1 random")),
                               ("R2 held-out chromosomes", whole_test_set("R2 held-out chromosomes")),
                               ("R3 (mean of 6 cell types)", r3_test_sets("all bins"))]:
    row = {"split": family_name}
    for model in ["M5 CNN sequence+openness", "M5b fusion M1b+M4"]:
        r = block_bootstrap(test_sets, model)
        row[model] = f"{r['A']:.3f}  [{r['A 95% CI'][0]:.3f}, {r['A 95% CI'][1]:.3f}]"
    ci_rows.append(row)
pd.DataFrame(ci_rows).set_index("split")

def reliability(labels, probabilities, n_groups=10):
    order = np.argsort(probabilities)
    groups = np.array_split(order, n_groups)            # equal-size groups from lowest to highest prediction
    predicted = np.array([probabilities[g].mean() for g in groups])
    observed = np.array([labels[g].mean() for g in groups])
    ece = sum(len(g) / len(labels) * abs(p - o) for g, p, o in zip(groups, predicted, observed))
    return predicted, observed, ece

calibration_sets = r3_test_sets("all bins")           # all six R3 rounds together
labels = np.concatenate([t["labels"] for t in calibration_sets])
raw = np.clip(np.concatenate([t["scores"]["M5 CNN sequence+openness"] for t in calibration_sets]), 1e-6, 1 - 1e-6)
true_rate = np.mean([SPLITS[s]["train_bound_rate"] for s in SPLITS if s.startswith("R3")])
corrected_logit = np.log(raw / (1 - raw)) + np.log(true_rate / (1 - true_rate)) - np.log(0.5 / 0.5)
corrected = 1 / (1 + np.exp(-corrected_logit))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, (title, probabilities) in zip(axes, [("raw (trained on 50/50 batches)", raw), ("after prior correction", corrected)]):
    predicted, observed, ece = reliability(labels, probabilities)
    top = max(predicted.max(), observed.max())
    ax.plot([0, top], [0, top], "--", color="#999", label="perfect")
    ax.plot(predicted, observed, "o-", color="#4C72B0", label="M5")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed bound fraction")
    ax.set_title(f"{title}\nECE = {ece:.4f}")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

@torch.no_grad()
def filter_counts(model, pairs, inputs, max_windows=4000, chunk=500):
    # Letter counts (n_filters, 4, 20) of the stretches where each first-layer filter fires strongly.
    positives = np.where(pairs["y"] == 1)[0][:max_windows]
    width = model.conv1.kernel_size[0]

    # pass 1: the strongest activation of each filter
    max_activation = torch.zeros(model.conv1.out_channels, device=DEVICE)
    for idx in in_chunks(len(positives), chunk):
        x = make_inputs(pairs["bin"][positives[idx]], pairs["cell"][positives[idx]], inputs)
        max_activation = torch.maximum(max_activation, F.relu(model.conv1(x)).amax(dim=(0, 2)))

    # pass 2: count letters wherever a filter fires above half its maximum
    counts = np.zeros((model.conv1.out_channels, 4, width))
    for idx in in_chunks(len(positives), chunk):
        x = make_inputs(pairs["bin"][positives[idx]], pairs["cell"][positives[idx]], inputs)
        activation = F.relu(model.conv1(x))
        fires = (activation > 0.5 * max_activation[None, :, None]).nonzero().cpu().numpy()   # rows: (window, filter, position)
        letters = x[:, :4].argmax(1).cpu().numpy()
        is_letter = x[:, :4].sum(1).cpu().numpy() > 0
        window, f, pos = fires[:, 0:1], fires[:, 1:2], fires[:, 2:3] + np.arange(width)   # every letter of every fired stretch
        np.add.at(counts, (np.broadcast_to(f, pos.shape), letters[window, pos], np.broadcast_to(np.arange(width), pos.shape)),
                  is_letter[window, pos].astype(float))
    return counts

def motif_similarity(counts_a, counts_b, min_overlap=6):
    def centred(c):
        p = (c + 0.1) / (c + 0.1).sum(0)
        p = p - p.mean(0)
        return p / (np.linalg.norm(p, axis=0) + 1e-9)
    a = centred(counts_a)
    best = 0.0
    for b in (centred(counts_b), centred(counts_b[::-1, ::-1])):        # both strands
        for shift in range(-(b.shape[1] - min_overlap), a.shape[1] - min_overlap + 1):
            a_first, b_first = max(shift, 0), max(-shift, 0)
            n = min(a.shape[1] - a_first, b.shape[1] - b_first)
            if n >= min_overlap:
                best = max(best, (a[:, a_first:a_first + n] * b[:, b_first:b_first + n]).sum(0).mean())
    return best

def trim(counts, min_ic=0.3):
    ic = information_content(counts)
    informative = np.where(ic >= min_ic)[0]
    return counts[:, informative[0]: informative[-1] + 1] if len(informative) else counts

# self-check: JUND's motif is identical to itself, and to its own reverse complement
assert motif_similarity(jund_counts, jund_counts) > 0.99
assert motif_similarity(jund_counts, jund_counts[::-1, ::-1]) > 0.99

r2_split = SPLITS["R2 held-out chromosomes"]
r2_sequence_model = cnn_models[("R2 held-out chromosomes", "M4 CNN sequence")]

start_time = time.time()
counts_per_filter = filter_counts(r2_sequence_model, training_sample(r2_split["train_mask"], r2_split["training_cells"]), inputs="sequence")

filter_rows = []
for f, counts in enumerate(counts_per_filter):
    n_sites = counts[:, 0].sum()
    core = trim(counts)
    if n_sites < 20 or core.shape[1] < 6:          # skip filters that rarely fire or carry no pattern
        continue
    similarities = {motif_id: motif_similarity(core, m) for motif_id, (_, m) in JASPAR.items()}
    best_id = max(similarities, key=similarities.get)
    filter_rows.append({"filter": f, "sites": int(n_sites), "information (bits)": round(information_content(core).sum(), 1),
                        "best JASPAR match": JASPAR[best_id][0], "match id": best_id, "similarity": round(similarities[best_id], 2)})

filter_table = pd.DataFrame(filter_rows).sort_values("information (bits)", ascending=False).reset_index(drop=True)
print(f"matched {len(filter_table)} filters against {len(JASPAR)} JASPAR motifs in {time.time() - start_time:.0f} s")
filter_table.head(15)

fig, axes = plt.subplots(2, 4, figsize=(12, 3.8))
for ax, (_, row) in zip(axes.ravel(), filter_table.head(8).iterrows()):
    draw_logo(ax, trim(counts_per_filter[row["filter"]]), f"filter {row['filter']} ≈ {row['best JASPAR match']} ({row['similarity']})")
plt.tight_layout()
plt.show()

AP1_NAMES = "JUN|FOS|ATF|BATF|JDP|MAF|NFE2|BACH"   # AP-1 family and close relatives (same TGA(C/G)TCA-type word)
is_ap1 = filter_table["best JASPAR match"].str.upper().str.contains(AP1_NAMES)
print(f"{is_ap1.sum()} of {len(filter_table)} informative filters best match an AP-1-family motif")

@torch.no_grad()
def filter_strength(model, pairs, inputs, chunk=2000):
    # Strongest activation of each first-layer filter in each window: (windows, filters).
    out = []
    for idx in in_chunks(len(pairs["y"]), chunk):
        x = make_inputs(pairs["bin"][idx], pairs["cell"][idx], inputs)
        out.append(F.relu(model.conv1(x)).amax(dim=2).cpu().numpy())
    return np.concatenate(out)

test_pairs = r2_split["test"]
bound_pairs = {k: v[test_pairs["y"] == 1] for k, v in test_pairs.items()}
print(f"{len(bound_pairs['y']):,} bound test pairs")
strength = filter_strength(r2_sequence_model, bound_pairs, inputs="sequence")
strength = strength / (strength.mean(0, keepdims=True) + 1e-9)    # 1.0 = average across all bound bins
match_of = dict(zip(filter_table["filter"], filter_table["best JASPAR match"] + " (" + filter_table["similarity"].astype(str) + ")"))

partner_rows = []
for j, cell in enumerate(CELL_TYPES):
    in_cell = bound_pairs["cell"] == j
    enrichment = strength[in_cell].mean(0)
    top_filters = [f for f in np.argsort(enrichment)[::-1] if f in match_of][:3]
    for f in top_filters:
        partner_rows.append({"cell type": cell, "bound test bins": int(in_cell.sum()), "filter": int(f),
                             "enrichment": round(enrichment[f], 2), "best JASPAR match": match_of[f]})
pd.DataFrame(partner_rows)

@torch.no_grad()
def mutation_importance(model, bin_id, cell_id, inputs, batch=3000):
    # Drop in logit when each letter is mutated (averaged over the 3 alternatives): shape (1000,).
    x = make_inputs(np.array([bin_id]), np.array([cell_id]), inputs)
    model.eval()
    reference = ((model(x) + model(reverse_complement(x))) / 2).item()

    current_letter = x[0, :4].argmax(0)
    has_letter = x[0, :4].sum(0) > 0
    positions = torch.arange(WINDOW_SIZE, device=DEVICE)[has_letter].repeat_interleave(3)   # each position 3 times
    new_letter = (current_letter[positions] + torch.tensor([1, 2, 3], device=DEVICE).repeat(len(positions) // 3)) % 4
    variants = x.expand(len(positions), -1, -1).clone()        # one copy of the window per mutation
    rows = torch.arange(len(positions), device=DEVICE)
    variants[rows, :4, positions] = 0                          # erase the old letter ...
    variants[rows, new_letter, positions] = 1                  # ... and write the new one

    drops = []
    for first in range(0, len(positions), batch):
        v = variants[first:first + batch]
        drops.append((reference - (model(v) + model(reverse_complement(v))) / 2).cpu().numpy())
    importance = np.zeros(WINDOW_SIZE)
    importance[has_letter.cpu().numpy()] = np.concatenate(drops).reshape(-1, 3).mean(1)   # average of the 3 mutations
    return importance, to_letters(x[0])

HELD_OUT = "HepG2"
r3_split = SPLITS[f"R3 held-out {HELD_OUT}"]
JUND_WORD = re.compile(r"TGA[CG]TCA|TGACGTCA")   # each form is its own reverse complement

def run_mutagenesis(model_name, inputs, n_windows=60):
    model = cnn_models[(f"R3 held-out {HELD_OUT}", model_name)]
    scores = predictions[f"R3 held-out {HELD_OUT}"][model_name]
    top_correct = np.argsort(-(scores * r3_split["test"]["y"]))[:n_windows]   # most confident true positives
    hits, word_anywhere, examples = 0, 0, []
    for k in top_correct:
        importance, letters = mutation_importance(model, r3_split["test"]["bin"][k], r3_split["test"]["cell"][k], inputs)
        smooth = np.convolve(importance, np.ones(10), mode="valid")      # importance summed over 10 letters
        best = int(smooth.argmax())
        hits += bool(JUND_WORD.search(letters[max(best - 5, 0): best + 15]))
        word_anywhere += bool(JUND_WORD.search(letters))
        examples.append((importance, letters, best))
    return hits, word_anywhere, examples

start_time = time.time()
ism = {}
for model_name, inputs in [("M4 CNN sequence", "sequence"), ("M5 CNN sequence+openness", "both")]:
    hits, word_anywhere, examples = run_mutagenesis(model_name, inputs)
    ism[model_name] = (hits, examples)
    biggest_effect = np.mean([e[0].max() for e in examples])
    print(f"{model_name:26s}: JUND's word in the most important stretch in {hits}/{len(examples)} windows "
          f"(word anywhere in the window: {word_anywhere}/{len(examples)}); "
          f"mean largest single-letter effect = {biggest_effect:.2f} logit")
print(f"mutagenesis took {time.time() - start_time:.0f} s")

importance, letters, best = ism["M4 CNN sequence"][1][0]
zoom_start = max(best - 10, 0)

fig, axes = plt.subplots(2, 1, figsize=(11, 4), gridspec_kw={"height_ratios": [1.2, 1]})
axes[0].plot(importance, color="#4C72B0", lw=0.8)
axes[0].axvspan(best, best + 10, color="#C44E52", alpha=0.25)
axes[0].set_xlabel("position in the 1,000-letter window")
axes[0].set_ylabel("importance (logit drop)")
axes[0].set_title(f"In-silico mutagenesis, sequence-only model (M4), top {HELD_OUT} prediction (held-out cell type)")

top_height = max(importance[zoom_start: zoom_start + 30].max(), 1e-3)
for i, letter in enumerate(letters[zoom_start: zoom_start + 30]):
    height = importance[zoom_start + i]
    if height > 0:
        draw_letter(axes[1], letter, i, 0, height)
axes[1].set_xlim(0, 30); axes[1].set_ylim(0, top_height * 1.1); axes[1].set_xticks([])
axes[1].set_title(f"zoom on positions {zoom_start}–{zoom_start + 29}: letter height = importance  |  sequence: {letters[zoom_start: zoom_start + 30]}")
plt.tight_layout()
plt.show()

error_sets = r3_test_sets("all bins")
labels = np.concatenate([t["labels"] for t in error_sets])
pooled_bins = np.concatenate([t["bins"] for t in error_sets])
pooled_cells = np.concatenate([t["cells"] for t in error_sets])

called_bound_parts = []
for t in error_sets:                                   # one cut-off per held-out cell type (its own model)
    called = np.zeros(len(t["labels"]), dtype=bool)
    called[np.argsort(-t["scores"]["M5 CNN sequence+openness"])[: int(t["labels"].sum())]] = True
    called_bound_parts.append(called)
called_bound = np.concatenate(called_bound_parts)

error_rows = {}
for name, mask in [("true positives", called_bound & (labels == 1)),
                   ("false positives", called_bound & (labels == 0)),
                   ("false negatives", ~called_bound & (labels == 1)),
                   ("all unbound (reference)", labels == 0)]:
    error_rows[name] = {"count": int(mask.sum()),
                        "open %": round(100 * bin_is_open[pooled_bins[mask], pooled_cells[mask]].mean(), 1),
                        "strong JUND motif %": round(100 * (bin_motif_score[pooled_bins[mask]] > STRONG_MOTIF).mean(), 1)}
pd.DataFrame(error_rows).T

def mean_auprc(group, model, family="R3"):
    rows = results[(results.group == group) & (results.model == model) & results.split.str.startswith(family)]
    return rows["AUPRC"].mean()

print("HYPOTHESIS 1: stricter splits (AUPRC, all bins)")
for model in ["M1 openness", "M1b CNN openness", "M4 CNN sequence", "M5 CNN sequence+openness", "M5b fusion M1b+M4"]:
    print(f"  {model:26s} R1 {mean_auprc('all bins', model, 'R1'):.3f}   R2 {mean_auprc('all bins', model, 'R2'):.3f}   R3 {mean_auprc('all bins', model, 'R3'):.3f}")

print("\nHYPOTHESIS 2: new cell type (R3, mean AUPRC over 6 held-out cell types)")
for group in ["all bins", "open bins only", "cell-specific bins"]:
    line = "  ".join(f"{m.split()[0]} {mean_auprc(group, m):.3f}" for m in
                     ["M0 base rate", "M1 openness", "M1b CNN openness", "M2 openness+motif",
                      "M3 other-cells average", "M4 CNN sequence", "M5 CNN sequence+openness", "M5b fusion M1b+M4"])
    print(f"  {group:20s} {line}")

print("\nHYPOTHESIS 3: biology inside the models")
print(f"  {is_ap1.sum()} of {len(filter_table)} informative M4 filters best match an AP-1 (JUN/FOS/ATF) motif")
for model_name, (hits, examples) in ism.items():
    print(f"  {model_name}: JUND's word in the most important stretch in {hits}/{len(examples)} top {HELD_OUT} predictions")

if alphagenome_rows:
    print("\nM6 ALPHAGENOME (chr21, R2 test pairs, mean AUPRC over available cell types; reference only)")
    print(alphagenome_table[["M6 AlphaGenome", "M1b CNN openness", "M5 CNN sequence+openness"]].mean().round(3).to_string())
