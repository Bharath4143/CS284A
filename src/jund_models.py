"""Model definitions and helpers used by project.ipynb.

Everything here is copied from (or is a small, data-file-based version of) the code in
src/jund_project_full.ipynb, so the demo uses the same models the full analysis trained.
The models themselves are trained offline by src/train_demo_models.py.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WINDOW_SIZE = 1000        # letters the model sees around each 200-letter bin
BIN_SIZE = 200
DNASE_RESOLUTION = 10     # openness is stored in steps of 10 letters
N_CHANNELS = {"sequence": 4, "openness": 1, "both": 5}
CNN_FILES = {"M1b CNN openness": ("openness", "m1b_cnn_openness.pt"),
             "M4 CNN sequence": ("sequence", "m4_cnn_sequence.pt"),
             "M5 CNN sequence+openness": ("both", "m5_cnn_sequence_openness.pt")}


class BindingCNN(nn.Module):
    """The CNN shared by M1b, M4 and M5 (notebook Section 10.1); only the number of input rows differs."""

    def __init__(self, n_input_channels, n_filters=128):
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


def make_inputs(sequence_codes, openness_steps, inputs="both"):
    """Model input (batch, channels, 1000) from letter codes (batch, 1000) and openness (batch, 100)."""
    parts = []
    if inputs in ("sequence", "both"):
        codes = torch.as_tensor(np.asarray(sequence_codes), dtype=torch.long)
        parts.append(F.one_hot(codes, num_classes=5)[:, :, :4].float().permute(0, 2, 1))   # N -> all zeros
    if inputs in ("openness", "both"):
        openness = torch.as_tensor(np.asarray(openness_steps, dtype=np.float32))
        parts.append(openness.repeat_interleave(DNASE_RESOLUTION, dim=1).unsqueeze(1))
    return torch.cat(parts, dim=1)


def reverse_complement(x):
    """The same window read from the other DNA strand."""
    if x.shape[1] == 1:
        return x.flip(dims=[2])
    other_strand = x[:, :4].flip(dims=[1, 2])
    if x.shape[1] == 4:
        return other_strand
    return torch.cat([other_strand, x[:, 4:].flip(dims=[2])], dim=1)


@torch.no_grad()
def predict_cnn(model, sequence_codes, openness_steps, inputs, chunk=512):
    """Probability of 'bound' for each window, averaged over both DNA strands."""
    model.eval()
    out = []
    for first in range(0, len(sequence_codes), chunk):
        x = make_inputs(sequence_codes[first:first + chunk], openness_steps[first:first + chunk], inputs)
        out.append(torch.sigmoid((model(x) + model(reverse_complement(x))) / 2).numpy())
    return np.concatenate(out)


def load_models(models_dir):
    """The three CNNs and the linear models (M0, M1, M2, M5b) trained by src/train_demo_models.py."""
    models_dir = Path(models_dir)
    cnns = {}
    for name, (inputs, file_name) in CNN_FILES.items():
        model = BindingCNN(N_CHANNELS[inputs])
        model.load_state_dict(torch.load(models_dir / file_name, map_location="cpu", weights_only=True))
        cnns[name] = model.eval()
    linear = json.loads((models_dir / "linear_models.json").read_text())
    return cnns, linear


def dnase_features(openness_steps):
    """M1's four openness numbers: mean / max over the bin (middle 200 letters) and over the window."""
    o = np.asarray(openness_steps, dtype=np.float32)
    middle = o[:, 40:60]
    return np.stack([middle.mean(1), middle.max(1), o.mean(1), o.max(1)], axis=1)


@torch.no_grad()
def best_motif_score(sequence_codes, pwm):
    """Best PWM match anywhere in each window, on either strand (a 1-D convolution + max)."""
    forward = torch.tensor(pwm, dtype=torch.float32)[None]
    backward = forward.flip(dims=[1, 2])
    x = make_inputs(sequence_codes, None, inputs="sequence")
    return torch.maximum(F.conv1d(x, forward).amax(dim=(1, 2)), F.conv1d(x, backward).amax(dim=(1, 2))).numpy()


def logistic_predict(params, features):
    """StandardScaler + LogisticRegression, from the saved numbers."""
    z = (features - np.array(params["mean"])) / np.array(params["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(params["coef"]) + params["intercept"])))


def to_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def jund_pwm(counts):
    """Position weight matrix log2(p / 0.25) from JASPAR letter counts (notebook Section 9.2)."""
    p = (counts + 0.25) / (counts + 0.25).sum(0)
    return np.log2(p / 0.25)


@torch.no_grad()
def mutation_importance(model, sequence_codes, openness_steps, inputs):
    """In-silico mutagenesis: drop in logit when each letter is changed (mean of the 3 alternatives)."""
    x = make_inputs(sequence_codes[None], None if openness_steps is None else openness_steps[None], inputs)
    reference = ((model(x) + model(reverse_complement(x))) / 2).item()
    current = x[0, :4].argmax(0)
    has_letter = x[0, :4].sum(0) > 0
    positions = torch.arange(WINDOW_SIZE)[has_letter].repeat_interleave(3)
    new_letter = (current[positions] + torch.tensor([1, 2, 3]).repeat(len(positions) // 3)) % 4
    variants = x.expand(len(positions), -1, -1).clone()
    rows = torch.arange(len(positions))
    variants[rows, :4, positions] = 0
    variants[rows, new_letter, positions] = 1
    drops = []
    for first in range(0, len(positions), 1000):
        v = variants[first:first + 1000]
        drops.append((reference - (model(v) + model(reverse_complement(v))) / 2).numpy())
    importance = np.zeros(WINDOW_SIZE)
    importance[has_letter.numpy()] = np.concatenate(drops).reshape(-1, 3).mean(1)
    return importance


def ranking_metrics(labels, scores):
    """AUPRC, AUROC and recall at 10% FDR (same definitions as notebook Section 11.1)."""
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order].astype(np.float64)
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    tp, fp = tp[last_of_tie], fp[last_of_tie]
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / max(tp[-1], 1e-12)
    fpr = fp / max(fp[-1], 1e-12)
    auroc_x, auroc_y = np.r_[0.0, fpr], np.r_[0.0, recall]
    return {"AUPRC": float(np.sum(np.diff(np.r_[0.0, recall]) * precision)),
            "AUROC": float(np.sum(np.diff(auroc_x) * (auroc_y[1:] + auroc_y[:-1]) / 2)),
            "recall @10% FDR": float(recall[precision >= 0.9].max()) if (precision >= 0.9).any() else 0.0,
            "prevalence": float(labels.mean())}
