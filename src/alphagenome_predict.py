"""Model M6: AlphaGenome predictions of JUND binding on chr21 (used by jund_project_full.ipynb).

Runs in its own small virtual environment (alphagenome needs newer numpy/pandas than the notebook):

    python3 -m venv project/alphagenome_env
    project/alphagenome_env/bin/pip install alphagenome
    ALPHAGENOME_API_KEY=... project/alphagenome_env/bin/python project/alphagenome_predict.py <output folder> <cell> [<cell> ...]

For each cell type it asks AlphaGenome 2 for ChIP-seq TF tracks across chr21 in 1-Mb pieces,
keeps the JUND track(s), and saves one file per cell type:
    <output folder>/alphagenome_chr21_<cell>.npz   with  values (one number per 128 letters), resolution, start
Pieces already saved are skipped, so the script can be re-run after an interruption.
"""
import os
import sys
from pathlib import Path

import numpy as np
from alphagenome.data import genome
from alphagenome.models.v2 import dna_client

CHROM = "chr21"
CHROM_LENGTH = 46_709_983                 # hg38 length of chr21
PIECE = dna_client.SEQUENCE_LENGTH_1MB


def find_condition(supported, cell):
    # Find AlphaGenome's condition id for a cell line by its name (e.g. "HepG2").
    simple = lambda s: str(s).lower().replace("-", "").replace(" ", "")
    rows = supported[supported["biosample_name"].map(simple) == simple(cell)]
    if rows.empty:
        rows = supported[supported["biosample_name"].map(simple).str.contains(simple(cell), regex=False)]
    if rows.empty:
        raise LookupError(f"no AlphaGenome condition found for {cell}")
    return rows.iloc[0]["condition"], rows.iloc[0].get("chip_tf", "unknown")


def jund_columns(track_metadata):
    # Indices of tracks whose metadata mentions JUND (prefer measured over imputed tracks).
    text = track_metadata.astype(str).apply(lambda row: " ".join(row.values), axis=1).str.upper()
    is_jund = text.str.contains(r"\bJUND\b", regex=True).values
    if "imputation_mode" in track_metadata.columns:
        observed = (track_metadata["imputation_mode"] == "observed").values
        if (is_jund & observed).any():
            return np.where(is_jund & observed)[0], "observed"
    return np.where(is_jund)[0], "imputed or unlabelled"


def main():
    out_dir = Path(sys.argv[1])
    cells = sys.argv[2:]
    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    if not api_key:
        sys.exit("ALPHAGENOME_API_KEY is not set")
    out_dir.mkdir(parents=True, exist_ok=True)
    model = dna_client.create(api_key)
    supported = model.supported_conditions()

    for cell in cells:
        target = out_dir / f"alphagenome_chr21_{cell}.npz"
        if target.exists():
            print(f"{cell}: already done")
            continue
        try:
            condition, chip_mode = find_condition(supported, cell)
        except LookupError as error:
            print(f"{cell}: skipped ({error})")
            continue
        pieces, resolution, kind = [], None, None
        # 1-Mb pieces; the last one is shifted left so it ends exactly at the chromosome end
        starts = list(range(0, CHROM_LENGTH - PIECE, PIECE))
        starts.append((CHROM_LENGTH - PIECE) // 128 * 128)    # multiple of 128 so the 128-letter steps line up
        for start in starts:
            piece_file = out_dir / f"alphagenome_chr21_{cell}_{start}.npy"
            if piece_file.exists():
                pieces.append(np.load(piece_file))
                continue
            output = model.predict_interval(
                interval=genome.Interval(CHROM, start, start + PIECE),
                requested_outputs=[dna_client.OutputType.CHIP_TF],
                condition=condition,
            )
            tracks = output.chip_tf
            columns, kind = jund_columns(tracks.metadata)
            if len(columns) == 0:
                print(f"{cell}: no JUND track for condition {condition}; skipped")
                break
            resolution = tracks.resolution
            values = tracks.values[:, columns].mean(axis=1).astype(np.float32)   # one number per `resolution` letters
            if start == starts[-1] and len(starts) > 1:                        # drop the part already covered
                already_covered = starts[-2] + PIECE - start
                values = values[already_covered // resolution:]
            np.save(piece_file, values)
            pieces.append(values)
            print(f"{cell}: {start / 1e6:.0f}-{(start + PIECE) / 1e6:.0f} Mb done ({kind} JUND track)", flush=True)
        else:
            np.savez(target, values=np.concatenate(pieces), resolution=resolution or 128, start=0,
                     condition=condition, track_kind=str(kind))
            for f in out_dir.glob(f"alphagenome_chr21_{cell}_*.npy"):
                f.unlink()
            print(f"{cell}: saved {target}")


if __name__ == "__main__":
    main()
