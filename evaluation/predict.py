#!/usr/bin/env python3
"""Predict the nine in vivo PK endpoints for structures with no measured values.

Every seed checkpoint in --ckpt_dir is run over the same molecules and the
per-seed mean and standard deviation are written out, matching how the paper
reports its numbers.

Use evaluate_external.py instead when the input already carries measured
endpoints and the metrics are what is wanted; this script never scores.

Predictions stay in the space the model was trained in. See "Schema" in the
README: AUC and Cmax are dose-normalised log10, CL, Vss and both half-lives are
log10, and F is a base-10 logit, so F as a fraction is 10**y / (1 + 10**y).

Usage:
    python evaluation/predict.py --ckpt_dir adopted_model_finetuned \
        --data compounds.csv --out predictions.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# model.pt pickles the whole object, so the custom encoder classes must be
# importable for torch.load to succeed.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fusion"))

from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from lightning.pytorch import Trainer

TARGET_COLS = ["AUC_iv", "AUC_po", "Cmax_iv", "Cmax_po",
               "CL", "Vss", "t12_iv", "t12_po", "F"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt_dir", type=Path, required=True,
                    help="Directory holding seed_N/model.pt")
    ap.add_argument("--data", type=Path, required=True,
                    help="CSV with a SMILES column; labels are not needed")
    ap.add_argument("--out", type=Path, required=True, help="Output CSV")
    ap.add_argument("--smiles_column", default="SMILES")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--gpus", type=int, default=0,
                    help="0 runs on CPU, which is enough for a few thousand molecules")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    if args.smiles_column not in df.columns:
        sys.exit(f"column {args.smiles_column!r} not in {args.data} "
                 f"(found: {', '.join(df.columns)})")
    smis = df[args.smiles_column].astype(str).tolist()

    # Datapoints carry a NaN label block because the model's output transform
    # expects nine columns; the values are never read during prediction.
    blank = np.full(len(TARGET_COLS), np.nan)
    dps = []
    bad = []
    for i, s in enumerate(smis):
        try:
            dps.append(MoleculeDatapoint.from_smi(s, y=blank.copy()))
        except Exception:
            bad.append((i, s))
    if bad:
        print(f"{len(bad)} SMILES could not be parsed and are dropped:")
        for i, s in bad[:10]:
            print(f"  row {i}: {s}")
    if not dps:
        sys.exit("No parsable structure in the input.")
    keep = [i for i in range(len(smis)) if i not in {b[0] for b in bad}]

    loader = build_dataloader(
        MoleculeDataset(dps, SimpleMoleculeMolGraphFeaturizer()),
        num_workers=0, batch_size=args.batch_size, shuffle=False)

    per_seed = []
    for seed in args.seeds:
        ckpt = args.ckpt_dir / f"seed_{seed}" / "model.pt"
        if not ckpt.exists():
            print(f"[seed {seed}] not found: {ckpt}, skipping")
            continue
        model = torch.load(ckpt, map_location="cpu", weights_only=False).eval()
        # devices is a count, so it must be at least 1 even on CPU.
        trainer = Trainer(logger=False,
                          devices=args.gpus if args.gpus > 0 else 1,
                          accelerator="gpu" if args.gpus > 0 else "cpu",
                          enable_progress_bar=False)
        preds = torch.vstack(trainer.predict(model, loader)).numpy(force=True)
        per_seed.append(preds)
        print(f"[seed {seed}] {len(preds):,} molecules")
        del model, trainer

    if not per_seed:
        sys.exit("No checkpoint was run.")

    stack = np.stack(per_seed)                       # (n_seeds, n_mols, 9)
    out = pd.DataFrame({args.smiles_column: [smis[i] for i in keep]})
    for j, name in enumerate(TARGET_COLS):
        out[name] = stack[:, :, j].mean(axis=0)
        out[f"{name}_sd"] = stack[:, :, j].std(axis=0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\n{len(out):,} rows over {len(per_seed)} seeds written to {args.out}")


if __name__ == "__main__":
    main()
