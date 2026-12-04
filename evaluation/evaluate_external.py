#!/usr/bin/env python3
"""Score trained checkpoints on the external validation set.

Metrics are computed by the same functions, in the same order, as the final
evaluation in finetune.py, so external and internal numbers can be read on the
same basis. Nothing is trained here. Per-molecule predictions are written out so
that post-hoc measures such as fold error need no re-run.

Usage:
    python evaluation/evaluate_external.py --ckpt_dir outputs/finetune/attention \
        --out outputs/external/attention --gpus 1
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# model.pt pickles the whole object, so the custom encoder classes must be
# importable for torch.load to succeed.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fusion"))

from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score

from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from lightning.pytorch import Trainer

TARGET_COLS = ["AUC_iv", "AUC_po", "Cmax_iv", "Cmax_po",
               "CL", "Vss", "t12_iv", "t12_po", "F"]

# Empty: labels are already in the training space (log10 / logit).
LOG10_TARGETS = ()

DEFAULT_DATA = Path("data/external/external.csv")


def to_datapoints(df):
    """Move CSV labels into datapoints unchanged."""
    points = []
    for _, row in df.iterrows():
        vals = row[TARGET_COLS].values.astype(float)
        for i, col in enumerate(TARGET_COLS):
            if col in LOG10_TARGETS:
                v = vals[i]
                vals[i] = np.log10(v) if (not np.isnan(v) and v > 0) else np.nan
        points.append(MoleculeDatapoint.from_smi(row["SMILES"], vals))
    return points


def score(preds, targets, species_groups):
    """Compute metrics in the same order as the final evaluation in finetune.py."""
    m = {}
    for sp, mask in species_groups.items():
        for idx, name in enumerate(TARGET_COLS):
            valid = (~np.isnan(targets[:, idx])) & mask
            kr, k2, kc = f"{sp}/{name}_rmse", f"{sp}/{name}_r2", f"{sp}/{name}_r"
            if valid.sum() < 2:
                m[kr] = m[k2] = m[kc] = float("nan")
                continue
            y, p = targets[valid, idx], preds[valid, idx]
            if name in LOG10_TARGETS:
                p = 10 ** np.clip(p, -5.0, 5.0)
            m[kr] = float(np.sqrt(mean_squared_error(y, p)))
            m[k2] = float(r2_score(y, p))
            m[kc] = float(pearsonr(y, p)[0])
        m[f"{sp}/mean_r2"] = float(np.nanmean([m[f"{sp}/{t}_r2"] for t in TARGET_COLS]))
        m[f"{sp}/mean_rmse"] = float(np.nanmean([m[f"{sp}/{t}_rmse"] for t in TARGET_COLS]))
    return m


def save_predictions(out_dir, seed, df, preds):
    """Write per-molecule predictions so post-hoc measures need no re-run."""
    d = out_dir / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (_, row) in enumerate(df.iterrows()):
        for j, name in enumerate(TARGET_COLS):
            y = row[name]
            if pd.isna(y):
                continue
            rows.append({"SMILES": row["SMILES"], "species": row["species"],
                         "target": name, "y_true": float(y),
                         "y_pred": float(preds[i, j]), "seed": seed})
    pd.DataFrame(rows).to_csv(d / "test_preds.csv", index=False)
    return len(rows)


def write_report(out_dir, args, df, mean, std, n_seeds, species_groups):
    """Write final_results.txt in the same format as the training script."""
    lines = ["In vivo PK — external evaluation (inference only)",
             f"Checkpoints: {args.ckpt_dir}",
             f"External set: {args.data}",
             f"Seeds: {n_seeds}",
             "=" * 80, ""]
    for sp in ("all", "rat", "mouse"):
        lines.append(f"[Species={sp}, n={int(species_groups[sp].sum())}]")
        lines.append("Target          RMSE Mean  RMSE Std   R² Mean    R² Std   r Mean")
        lines.append("-" * 62)
        for t in TARGET_COLS:
            lines.append(f"{t:<15s}{mean[f'{sp}/{t}_rmse']:10.4f}{std[f'{sp}/{t}_rmse']:10.4f}"
                         f"{mean[f'{sp}/{t}_r2']:10.4f}{std[f'{sp}/{t}_r2']:10.4f}"
                         f"{mean[f'{sp}/{t}_r']:9.4f}")
        lines.append("-" * 62)
        lines.append(f"{'MEAN':<15s}{mean[f'{sp}/mean_rmse']:10.4f}{'':10s}"
                     f"{mean[f'{sp}/mean_r2']:10.4f}")
        lines.append("")
    (out_dir / "final_results.txt").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True,
                    help="Training run directory holding seed_N/model.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()

    ckpt_dir, out_dir = Path(args.ckpt_dir), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    targets = df[TARGET_COLS].values.astype(float)
    species_groups = {"all": np.ones(len(df), dtype=bool),
                      "rat": (df["species"].values == "rat"),
                      "mouse": (df["species"].values == "mouse")}
    print(f"external set: {len(df):,} compounds  (rat {species_groups['rat'].sum()}, "
          f"mouse {species_groups['mouse'].sum()})")

    loader = build_dataloader(
        MoleculeDataset(to_datapoints(df), SimpleMoleculeMolGraphFeaturizer()),
        num_workers=4, batch_size=args.batch_size, shuffle=False)

    per_seed = []
    for seed in args.seeds:
        ckpt = ckpt_dir / f"seed_{seed}" / "model.pt"
        if not ckpt.exists():
            print(f"[seed {seed}] checkpoint not found: {ckpt}, skipping")
            continue
        t0 = time.time()
        model = torch.load(ckpt, map_location="cpu", weights_only=False).eval()
        # devices is a count, so it must be at least 1; passing 0 for CPU raises
        # a Lightning MisconfigurationException.
        trainer = Trainer(logger=False,
                          devices=args.gpus if args.gpus > 0 else 1,
                          accelerator="gpu" if args.gpus > 0 else "cpu",
                          enable_progress_bar=False)
        preds = torch.vstack(trainer.predict(model, loader)).numpy(force=True)
        m = score(preds, targets, species_groups)
        n = save_predictions(out_dir, seed, df, preds)
        per_seed.append(m)
        print(f"[seed {seed}] {time.time()-t0:.0f}s  {n:,} predictions written  "
              f"rat R²={m['rat/mean_r2']:.4f}  mouse R²={m['mouse/mean_r2']:.4f}")
        del model, trainer
        torch.cuda.empty_cache()

    if not per_seed:
        sys.exit("No seed was evaluated.")

    keys = list(per_seed[0])
    mean = {k: float(np.nanmean([s[k] for s in per_seed])) for k in keys}
    std = {k: float(np.nanstd([s[k] for s in per_seed])) for k in keys}
    (out_dir / "results_dict.json").write_text(
        json.dumps({"mean": mean, "std": std, "n_seeds": len(per_seed),
                    "ckpt_dir": str(ckpt_dir), "data": args.data}, indent=2))
    write_report(out_dir, args, df, mean, std, len(per_seed), species_groups)

    for sp in ("rat", "mouse"):
        print(f"\n[{sp}] n={int(species_groups[sp].sum())}  "
              f"mean R²={mean[f'{sp}/mean_r2']:.4f}±{std[f'{sp}/mean_r2']:.4f}")
        for t in TARGET_COLS:
            n_t = int(((~np.isnan(targets[:, TARGET_COLS.index(t)]))
                       & species_groups[sp]).sum())
            print(f"  {t:<9s} n={n_t:4d}  R²={mean[f'{sp}/{t}_r2']:7.4f}"
                  f"±{std[f'{sp}/{t}_r2']:.4f}  RMSE={mean[f'{sp}/{t}_rmse']:.4f}")
    print(f"\nwritten: {out_dir}")


if __name__ == "__main__":
    main()
