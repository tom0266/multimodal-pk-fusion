#!/usr/bin/env python3
"""Extract the per-molecule modality attention weights (alpha) of a fusion model.

``AttentionFusion.forward`` is monkeypatched so that the softmax output is
captured on the way through. Nothing is trained: the model runs forward only,
and all seeds are averaged so that no single seed is cherry-picked.

Usage:
    python evaluation/extract_attention.py \
        --ckpt_dir outputs/finetune/attention \
        --test     data/internal/test.csv \
        --out      analysis/attention_alpha.csv \
        --modalities ADMET-Pred Mol-Desc \
        --gpu 0
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fusion"))

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt_dir", required=True)
ap.add_argument("--data", required=True,
                help="CSV with a SMILES column; measured endpoints are not needed")
ap.add_argument("--out", required=True)
ap.add_argument("--gpu", type=int, default=0, help="CUDA device index; -1 runs on CPU")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--modalities", nargs="+", default=None,
                help="Modality names in encoder order. Defaults to the adopted two-modality set.")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

from fusion_pretrain import AttentionFusion            # noqa: E402
from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader  # noqa: E402
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer   # noqa: E402
from lightning.pytorch import Trainer                    # noqa: E402

# Matches the ``modalities`` order recorded in encoder_config.json. Fusion models
# with a different number of encoders (the leave-one-out arms, for example) pass
# --modalities; a mismatch between the name count and the encoder count stops the
# run rather than silently truncating.
MODALITY_ORDER = args.modalities or ["ADMET-Pred", "Mol-Desc"]
TARGETS = ["AUC_iv", "AUC_po", "Cmax_iv", "Cmax_po", "CL", "Vss",
           "t12_iv", "t12_po", "F"]

_orig = AttentionFusion.forward


def _patched(self, H_list):
    H = torch.stack(H_list, dim=1)
    w = torch.softmax(self.attn_proj(torch.tanh(self.query(H))), dim=1)   # (B, N, 1)
    self._captured_weights.append(w.squeeze(-1).detach().cpu())
    return self.proj((w * H).sum(dim=1))


AttentionFusion.forward = _patched

df = pd.read_csv(args.data)
# The targets play no part in attention extraction; a NaN block stands in when
# the input carries no measured endpoints.
if all(t in df.columns for t in TARGETS):
    y = df[TARGETS].values.astype(float)
else:
    y = np.full((len(df), len(TARGETS)), np.nan)
ds = MoleculeDataset(
    [MoleculeDatapoint.from_smi(s, y=y[i]) for i, s in enumerate(df["SMILES"])],
    SimpleMoleculeMolGraphFeaturizer())
loader = build_dataloader(ds, num_workers=0, batch_size=64, shuffle=False)
print(f"Input: {len(df):,} molecules")

per_seed = []
for seed in args.seeds:
    p = os.path.join(args.ckpt_dir, f"seed_{seed}", "model.pt")
    if not os.path.exists(p):
        print(f"  seed {seed}: checkpoint not found, skipping"); continue
    m = torch.load(p, map_location="cpu", weights_only=False).eval()
    m.message_passing.fusion._captured_weights = []
    Trainer(logger=False, devices=1,
            accelerator="gpu" if args.gpu >= 0 else "cpu",
            enable_progress_bar=False).predict(m, loader)
    w = torch.cat(m.message_passing.fusion._captured_weights, dim=0).numpy()
    assert w.shape[0] == len(df), f"seed{seed}: {w.shape[0]} vs {len(df)}"
    per_seed.append(w)
    print(f"  seed {seed} done {w.shape}")
    del m
    torch.cuda.empty_cache()

if not per_seed:
    sys.exit("No seed produced attention weights.")

wm = np.mean(per_seed, axis=0)
if wm.shape[1] != len(MODALITY_ORDER):
    sys.exit(f"Encoder count is {wm.shape[1]} but {len(MODALITY_ORDER)} names were given "
             f"({MODALITY_ORDER}). Pass --modalities to match.")
cols = ["SMILES"] + [c for c in ("species",) if c in df.columns]
out = df[cols].copy()
if "ID" in df.columns:
    out.insert(0, "ID", df["ID"])
for i, n in enumerate(MODALITY_ORDER):
    out[f"alpha_{n}"] = wm[:, i]
out_dir = os.path.dirname(args.out)
if out_dir:
    os.makedirs(out_dir, exist_ok=True)
out.to_csv(args.out, index=False)

print(f"\nWrote {args.out}  (mean of {len(per_seed)} seeds)")
for n in MODALITY_ORDER:
    s = out[f"alpha_{n}"]
    print(f"  {n:11s} mean={s.mean():.4f}  sd={s.std(ddof=0):.4f}")
print(f"  Sum check: {out[[f'alpha_{n}' for n in MODALITY_ORDER]].sum(axis=1).mean():.6f}")
