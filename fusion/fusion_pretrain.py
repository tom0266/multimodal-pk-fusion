"""Fusion pre-training over frozen single-modality encoders.

Three fusion operators are available: attention and gated fusion, which learn a
per-molecule weight for each modality, and a concatenation MLP. Training is dense
multi-task reconstruction of the modality target blocks, with optional
representation-level mixup and stochastic weight averaging.

Self-contained: every dependency is inlined so the file runs on its own.
"""

import argparse
import json
import warnings
warnings.filterwarnings("ignore")
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, StochasticWeightAveraging
from lightning.pytorch.loggers import WandbLogger
from lightning.fabric.utilities.data import AttributeDict

from chemprop.data import Datum, build_dataloader
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation

from rdkit.Chem import MolFromSmiles


# ══════════════════════════════════════════════════════════════════════
#  Helper Functions
# ══════════════════════════════════════════════════════════════════════

def standard_scale(x, mean, var):
    mean, var = mean.to(x.device), var.to(x.device)
    x = torch.where(torch.isnan(x), mean, x)
    scaled = (x - mean) / torch.sqrt(var + 1e-6)
    return torch.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)


class WinsorizeStdevN(nn.Module):
    def __init__(self, n: float = 6.0):
        super().__init__()
        self.n = n

    def forward(self, x):
        return torch.clamp(x, min=-self.n, max=self.n)


# ══════════════════════════════════════════════════════════════════════
#  Dataset
# ══════════════════════════════════════════════════════════════════════

class MultiModalDataset(torch.utils.data.Dataset):
    """
    Modalities merged on SMILES.
    targets = [flags..., modality_1 targets, modality_2 targets, ...]
    """
    def __init__(self, smiles, targets):
        self.smiles = smiles
        self.targets = targets
        self.featurizer = SimpleMoleculeMolGraphFeaturizer()

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        mg = self.featurizer(MolFromSmiles(self.smiles[idx]))
        return Datum(mg, None, None, self.targets[idx], 1.0, None, None)


# ══════════════════════════════════════════════════════════════════════
#  Fusion Modules (Encoder Wrapper + Attention / Gated)
# ══════════════════════════════════════════════════════════════════════

class FusionEncoder(nn.Module):
    """
    Wraps N BondMP encoders, mean aggregation and the fusion operator, and
    returns a graph-level representation of shape (B, fusion_dim).

    Downstream code calls mp(bmg, V_d) then agg(H_v, batch), so forward returns
    the graph-level output directly and agg is an identity.
    """
    def __init__(self, encoders, aggs, fusion, d_h, depth, fusion_dim):
        super().__init__()
        self.encoders = encoders  # nn.ModuleList of BondMP
        self.aggs = aggs          # nn.ModuleList of MeanAgg
        self.fusion = fusion      # nn.Sequential or AttentionFusion / GatedFusion
        self.d_h = d_h
        self.depth = depth
        self.fusion_dim = fusion_dim

        # attributes expected by chemprop's MPNN
        self.hparams = AttributeDict(
            d_h=fusion_dim,
            depth=depth,
            cls=self.__class__,
        )
        self.V_d_transform = nn.Identity()
        self.graph_transform = nn.Identity()

    def forward(self, bmg, V_d=None):
        """
        Returns: (B, fusion_dim) — graph-level fused representation.
        The aggregation step passes this through unchanged.
        """
        H_list = []
        for mp, agg in zip(self.encoders, self.aggs):
            H_v = mp(bmg, V_d)
            H = agg(H_v, bmg.batch)
            H_list.append(H)
        # concat_mlp takes the concatenated vector
        # attention and gated fusion take the list of encoder outputs
        if isinstance(self.fusion, nn.Sequential):
            return self.fusion(torch.cat(H_list, dim=-1))
        else:
            return self.fusion(H_list)

    @property
    def output_dim(self):
        return self.fusion_dim


class IdentityAggregation(nn.Module):
    """FusionEncoder already returns a graph-level output, so aggregation is an identity."""
    dim = 0

    def __init__(self):
        super().__init__()
        self.hparams = AttributeDict(cls=self.__class__)

    def forward(self, H, batch):
        return H


class AttentionFusion(nn.Module):
    """
    Weighted sum of the encoder outputs under a learnable query attention, then an MLP.
    H_list (list of (B, d_h)) → (B, fusion_dim)
    """
    def __init__(self, d_h: int, fusion_dim: int, dropout: float = 0.1):
        super().__init__()
        self.query = nn.Linear(d_h, d_h)
        self.attn_proj = nn.Linear(d_h, 1)
        self.proj = nn.Sequential(
            nn.Linear(d_h, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
        )

    def forward(self, H_list):
        H_stack = torch.stack(H_list, dim=1)          # (B, N, d_h)
        scores = self.attn_proj(torch.tanh(self.query(H_stack)))  # (B, N, 1)
        weights = torch.softmax(scores, dim=1)         # (B, N, 1)
        H_att = (weights * H_stack).sum(dim=1)         # (B, d_h)
        return self.proj(H_att)                        # (B, fusion_dim)


class GatedFusion(nn.Module):
    """
    Weighted sum of the encoder outputs under an input-dependent sigmoid gate, then an MLP.
    H_list (list of (B, d_h)) → (B, fusion_dim)
    """
    def __init__(self, d_h: int, n_encoders: int, fusion_dim: int, dropout: float = 0.1):
        super().__init__()
        self.gates = nn.ModuleList([nn.Linear(d_h, 1) for _ in range(n_encoders)])
        self.proj = nn.Sequential(
            nn.Linear(d_h, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
        )

    def forward(self, H_list):
        gate_vals = [torch.sigmoid(gate(H)) for gate, H in zip(self.gates, H_list)]
        H_gated = sum(g * H for g, H in zip(gate_vals, H_list))  # (B, d_h)
        return self.proj(H_gated)                                  # (B, fusion_dim)


def load_fusion_encoder(config: dict, state_dict: dict):
    """
    Rebuild a FusionEncoder from the encoder_config.json written at the end of
    fusion pre-training and the matching state dict. Called by
    finetuning/encoder_loader.py and the evaluation scripts.

    config["fusion_type"] selects the operator:
      - "attention_fusion": AttentionFusion
      - "gated_fusion":     GatedFusion
      - anything else:      concat + MLP (the default, kept for older
                            checkpoints that predate the named operators)

    Returns: (FusionEncoder, IdentityAggregation, fusion_dim)
    """
    d_h = config["d_h"]
    depth = config["depth"]
    fusion_dim = config.get("fusion_dim", d_h)
    n_encoders = config.get("n_encoders", 3)
    fusion_type = config.get("fusion_type", "concat_mlp")
    dropout = config.get("dropout", 0.1)

    encoders = nn.ModuleList([BondMessagePassing(d_h=d_h, depth=depth) for _ in range(n_encoders)])
    aggs = nn.ModuleList([MeanAggregation() for _ in range(n_encoders)])

    if fusion_type == "attention_fusion":
        fusion = AttentionFusion(d_h=d_h, fusion_dim=fusion_dim, dropout=dropout)
    elif fusion_type == "gated_fusion":
        fusion = GatedFusion(d_h=d_h, n_encoders=n_encoders, fusion_dim=fusion_dim, dropout=dropout)
    else:
        fusion = nn.Sequential(
            nn.Linear(d_h * n_encoders, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
        )

    enc = FusionEncoder(encoders, aggs, fusion, d_h, depth, fusion_dim)
    enc.load_state_dict(state_dict, strict=False)
    return enc, IdentityAggregation(), fusion_dim


# ══════════════════════════════════════════════════════════════════════
#  Modality Registry & Data Loading
# ══════════════════════════════════════════════════════════════════════

D_H   = 2048
DEPTH = 6

# Registry keys are the identifiers written into encoder_config.json, so they are
# kept as-is for checkpoint compatibility. Manuscript names:
#   admet = ADMET-Pred · descriptor = Mol-Desc · pcba = BioAssay
#   cell = CellPaint · lincs = GeneExpr · pcqm4m = QuantChem
MODALITY_REGISTRY = {
    "admet": {
        "encoder_path": "checkpoints/single_admet-pred/encoder.pt",
        "data_path":    "data/admet.csv",
        "smiles_col":   "smiles",
        "loss_type":    "mse",
    },
    "cell": {
        "encoder_path": "checkpoints/single_cellpaint/encoder.pt",
        "data_path":    "data/cellpaint.csv",
        "smiles_col":   "smiles",
        "loss_type":    "mse",
    },
    "lincs": {
        "encoder_path": "checkpoints/single_geneexpr/encoder.pt",
        "data_path":    "data/geneexpr.csv",
        "smiles_col":   "canonical_smiles",
        "loss_type":    "mse",
    },
    "pcba": {
        "encoder_path": "checkpoints/single_bioassay/encoder.pt",
        "data_path":    "data/bioassay.csv",
        "smiles_col":   "smiles",
        "loss_type":    "bce",
    },
    "descriptor": {
        "encoder_path": "checkpoints/single_mol-desc/encoder.pt",
        "data_path":    "data/descriptors.csv",
        "smiles_col":   "SMILES",
        "loss_type":    "mse",
    },
    "pcqm4m": {
        "encoder_path": "checkpoints/single_quantchem/encoder.pt",
        "data_path":    "data/quantchem.csv",
        "smiles_col":   "smiles",
        "loss_type":    "mse",
    },
}


def load_single_encoder(name: str) -> nn.Module:
    enc_path = MODALITY_REGISTRY[name]["encoder_path"]
    state = torch.load(enc_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    mp = BondMessagePassing(d_h=D_H, depth=DEPTH)
    cleaned = {k.replace("message_passing.", ""): v for k, v in state.items()}
    mp.load_state_dict(cleaned, strict=False)
    return mp


def load_and_merge_data(modality_names: list, pcqm_subsample: int = 500000):
    """
    Outer-join the modality tables on the SMILES column.

    Returns all_smiles (list), merged (np.ndarray) and meta (dict).
    """
    dfs = {}
    for name in modality_names:
        cfg = MODALITY_REGISTRY[name]
        print(f">> Loading {name} ...", end=" ", flush=True)
        path = cfg["data_path"]
        df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
        smi_col = cfg["smiles_col"]
        df = df.rename(columns={smi_col: "smiles"})
        df = df.drop_duplicates(subset=["smiles"])

        if name == "pcqm4m" and pcqm_subsample > 0:
            df = df.sample(min(pcqm_subsample, len(df)), random_state=42)

        # prefix target columns to avoid collisions
        target_cols = [c for c in df.columns if c != "smiles"]
        df = df.rename(columns={c: f"{name}__{c}" for c in target_cols})
        dfs[name] = df
        print(f"{len(df)} SMILES, {len(target_cols)} targets")

    # outer join
    merged_df = dfs[modality_names[0]]
    for name in modality_names[1:]:
        merged_df = merged_df.merge(dfs[name], on="smiles", how="outer")

    # presence flag per modality
    meta = {}
    flag_cols = []
    for name in modality_names:
        first_target_col = [c for c in dfs[name].columns if c != "smiles"][0]
        flag_col = f"flag_{name}"
        merged_df.insert(1 + len(flag_cols), flag_col, (~merged_df[first_target_col].isna()).astype(float))
        flag_cols.append(flag_col)

    # record the target column indices of each modality
    non_flag_cols = [c for c in merged_df.columns if c != "smiles" and not c.startswith("flag_")]
    cumulative = len(flag_cols)
    for name in modality_names:
        target_cols_name = [c for c in merged_df.columns if c.startswith(f"{name}__")]
        n = len(target_cols_name)
        # offset of this modality within the merged array
        offset_in_full = cumulative
        # index within the full column order, flags included
        all_data_cols = flag_cols + non_flag_cols
        indices = [all_data_cols.index(c) for c in target_cols_name]
        meta[name] = {
            "n_targets": n,
            "loss_type": MODALITY_REGISTRY[name]["loss_type"],
            "flag_col_idx": flag_cols.index(f"flag_{name}"),
            "target_start": indices[0],
            "target_end": indices[-1] + 1,
        }
        cumulative += n

    all_smiles = merged_df["smiles"].tolist()
    data_cols  = flag_cols + non_flag_cols
    merged_arr = merged_df[data_cols].values.astype(np.float32)

    print(f"\nmerged: {len(all_smiles)} SMILES x {merged_arr.shape[1]} columns")
    for name in modality_names:
        n_has = int(merged_arr[:, meta[name]["flag_col_idx"]].sum())
        print(f"  {name}: {n_has} / {len(all_smiles)}")

    return all_smiles, merged_arr, meta


def build_balanced_sampler(targets: np.ndarray, meta: dict, modality_names: list):
    """WeightedRandomSampler that offsets the size imbalance between modalities."""
    N = len(targets)
    n_per_modality = np.array([
        targets[:, meta[name]["flag_col_idx"]].sum() for name in modality_names
    ], dtype=float)
    weights_per_modality = N / (len(modality_names) * (n_per_modality + 1))

    sample_weights = np.zeros(N)
    for i, name in enumerate(modality_names):
        mask = targets[:, meta[name]["flag_col_idx"]] > 0.5
        sample_weights[mask] = np.maximum(sample_weights[mask], weights_per_modality[i])
    sample_weights = np.where(sample_weights == 0, sample_weights.min() + 1e-8, sample_weights)

    return torch.utils.data.WeightedRandomSampler(
        torch.tensor(sample_weights, dtype=torch.float),
        num_samples=N, replacement=True
    )


# ══════════════════════════════════════════════════════════════════════
#  Lightning module
# ══════════════════════════════════════════════════════════════════════

class FusionV3Model(pl.LightningModule):
    """
    Fusion model trained over frozen single-modality encoders.
    """
    def __init__(self, encoder_paths, modality_names, meta,
                 d_h=2048, depth=6, fusion_dim=2048,
                 fusion_type="attention",
                 lr=1e-4,
                 loss_weights: dict = None,
                 winsorize_n: float = 6.0,
                 lambda_contrast: float = 0.0,
                 temperature: float = 0.07,
                 proj_dim: int = 256,
                 mixup_alpha: float = 0.2):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder_paths"])
        self.modality_names = modality_names
        self.meta = meta
        self.lr = lr
        self.loss_weights = loss_weights or {n: 1.0 for n in modality_names}
        self.winsorization = WinsorizeStdevN(winsorize_n)
        self.fusion_type = fusion_type
        self.lambda_contrast = lambda_contrast
        self.temperature = temperature
        self.mixup_alpha = mixup_alpha
        self.d_h = d_h
        self.depth = depth
        self.fusion_dim = fusion_dim

        # Frozen encoders
        encoders = nn.ModuleList()
        for name in modality_names:
            enc = load_single_encoder(name)
            for p in enc.parameters():
                p.requires_grad = False
            encoders.append(enc)
        n_enc = len(modality_names)

        aggs = nn.ModuleList([MeanAggregation() for _ in range(n_enc)])

        # select the fusion operator
        if fusion_type == "attention":
            fusion = AttentionFusion(d_h=d_h, fusion_dim=fusion_dim, dropout=0.1)
        elif fusion_type == "gated":
            fusion = GatedFusion(d_h=d_h, n_encoders=n_enc, fusion_dim=fusion_dim, dropout=0.1)
        elif fusion_type == "concat_mlp":
            fusion = nn.Sequential(
                nn.Linear(d_h * n_enc, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(fusion_dim, fusion_dim),
            )
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

        self.message_passing = FusionEncoder(encoders, aggs, fusion, d_h, depth, fusion_dim)
        self.agg = IdentityAggregation()

        # Prediction heads
        self.heads = nn.ModuleDict()
        for name in modality_names:
            n_t = meta[name]["n_targets"]
            self.heads[name] = nn.Sequential(
                nn.Linear(fusion_dim, fusion_dim),
                nn.ReLU(),
                nn.Linear(fusion_dim, n_t),
            )

        # Contrastive projection heads (decoupled from prediction path).
        self.proj_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_h, d_h),
                nn.ReLU(),
                nn.Linear(d_h, proj_dim),
            ) for _ in range(n_enc)
        ])

        # per-modality stats (MSE scaling)
        self.means = {}
        self.vars_ = {}

    def set_stats(self, means: dict, vars_: dict):
        self.means = means
        self.vars_ = vars_

    def forward(self, bmg, V_d=None):
        return self.message_passing(bmg, V_d)

    # ── helpers ────────────────────────────────────────────────

    def _encode_individual(self, bmg, V_d=None):
        H_list = []
        for mp, agg in zip(self.message_passing.encoders,
                           self.message_passing.aggs):
            H_v = mp(bmg, V_d)
            H = agg(H_v, bmg.batch)
            H_list.append(H)
        return H_list

    def _fuse(self, H_list):
        fusion = self.message_passing.fusion
        if isinstance(fusion, nn.Sequential):
            return fusion(torch.cat(H_list, dim=-1))
        return fusion(H_list)

    def _flag_mask(self, targets, name):
        flag_idx = self.meta[name]["flag_col_idx"]
        return targets[:, flag_idx] > 0.5

    def _get_targets(self, targets, name):
        s, e = self.meta[name]["target_start"], self.meta[name]["target_end"]
        return targets[:, s:e]

    # ── Loss ──────────────────────────────────────────────────────

    def _mse_loss_on_z(self, Z, targets, name):
        mask = self._flag_mask(targets, name)
        if not mask.any():
            return torch.tensor(0.0, device=Z.device)
        z = Z[mask]
        t = self._get_targets(targets, name)[mask]
        nan_mask = torch.isnan(t)
        means = torch.tensor(self.means.get(name, np.zeros(t.shape[1])),
                             dtype=torch.float32, device=Z.device)
        vars_ = torch.tensor(self.vars_.get(name, np.ones(t.shape[1])),
                             dtype=torch.float32, device=Z.device)
        scaled = standard_scale(t, means, vars_)
        scaled = self.winsorization(scaled)
        preds = self.heads[name](z)

        valid_mask = ~nan_mask
        if not valid_mask.any():
            return torch.tensor(0.0, device=Z.device)
        return F.mse_loss(preds[valid_mask], scaled[valid_mask])

    def _bce_loss_on_z(self, Z, targets, name):
        mask = self._flag_mask(targets, name)
        if not mask.any():
            return torch.tensor(0.0, device=Z.device)
        z = Z[mask]
        t = self._get_targets(targets, name)[mask]
        nan_mask = torch.isnan(t)
        preds = self.heads[name](z)

        valid_mask = ~nan_mask
        if not valid_mask.any():
            return torch.tensor(0.0, device=Z.device)
        return F.binary_cross_entropy_with_logits(preds[valid_mask], t[valid_mask].clamp(0, 1))

    def _regression_loss(self, Z, targets, log_per_modality=False, stage="train"):
        total = torch.tensor(0.0, device=Z.device)
        for name in self.modality_names:
            lt = self.meta[name]["loss_type"]
            w = self.loss_weights.get(name, 1.0)
            if lt == "bce":
                loss = self._bce_loss_on_z(Z, targets, name)
            else:
                loss = self._mse_loss_on_z(Z, targets, name)
            total = total + w * loss
            if log_per_modality:
                self.log(f"{stage}/{name}_loss", loss,
                         prog_bar=False, on_epoch=True, on_step=False)
        return total

    def _contrastive_loss(self, H_list, targets):
        device = H_list[0].device
        n_pairs = 0
        total_loss = torch.tensor(0.0, device=device)

        for i in range(len(self.modality_names)):
            for j in range(i + 1, len(self.modality_names)):
                flag_i = self._flag_mask(targets, self.modality_names[i])
                flag_j = self._flag_mask(targets, self.modality_names[j])
                both = flag_i & flag_j
                if both.sum().item() < 2:
                    continue
                z_i = self.proj_heads[i](H_list[i][both])
                z_j = self.proj_heads[j](H_list[j][both])
                z_i = F.normalize(z_i, dim=-1)
                z_j = F.normalize(z_j, dim=-1)
                B = z_i.size(0)
                logits = torch.mm(z_i, z_j.t()) / self.temperature
                labels = torch.arange(B, device=device)
                loss = (F.cross_entropy(logits, labels) +
                        F.cross_entropy(logits.t(), labels)) / 2
                total_loss = total_loss + loss
                n_pairs += 1

        if n_pairs == 0:
            return torch.tensor(0.0, device=device)
        return total_loss / n_pairs

    # ── Mixup ─────────────────────────────────────────────────────

    def _mixup_z(self, Z, targets):
        if self.mixup_alpha <= 0.0:
            return Z, targets, targets, 1.0
        lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
        lam = max(lam, 1.0 - lam)
        idx = torch.randperm(Z.size(0), device=Z.device)
        Z_mix = lam * Z + (1.0 - lam) * Z[idx]
        return Z_mix, targets, targets[idx], lam

    # ── Training / Validation Step ──────────────────────────────

    def _step(self, batch, stage):
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        H_list = self._encode_individual(bmg, V_d)
        Z = self._fuse(H_list)

        if stage == "train" and self.mixup_alpha > 0:
            Z_mix, t_a, t_b, lam = self._mixup_z(Z, targets)
            reg_a = self._regression_loss(Z_mix, t_a, log_per_modality=False)
            reg_b = self._regression_loss(Z_mix, t_b, log_per_modality=False)
            reg_loss = lam * reg_a + (1.0 - lam) * reg_b
        else:
            reg_loss = self._regression_loss(Z, targets,
                                             log_per_modality=True, stage=stage)

        con_loss = torch.tensor(0.0, device=Z.device)
        if stage == "train" and self.lambda_contrast > 0:
            con_loss = self._contrastive_loss(H_list, targets)
        total_loss = reg_loss + self.lambda_contrast * con_loss

        bs = targets.size(0)
        self.log(f"{stage}/reg_loss", reg_loss, batch_size=bs,
                 prog_bar=False, on_epoch=True, on_step=False)
        self.log(f"{stage}/contrast_loss", con_loss, batch_size=bs,
                 prog_bar=False, on_epoch=True, on_step=False)
        self.log(f"{stage}/total_loss", total_loss, batch_size=bs,
                 prog_bar=True, on_epoch=True,
                 on_step=(stage == "train"))
        return total_loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.parameters()), lr=self.lr
        )


# ══════════════════════════════════════════════════════════════════════
#  main
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Multi-modal fusion pre-training over frozen encoders")
    parser.add_argument("--modalities",      type=str, required=True,
                        help="Comma-separated modalities, e.g. admet,descriptor,pcba")
    parser.add_argument("--output_dir",      type=str,
                        default="outputs/fusion")
    parser.add_argument("--max_epochs",      type=int, default=50)
    parser.add_argument("--batch_size",      type=int, default=512)
    parser.add_argument("--lr",              type=float, default=1e-4)
    parser.add_argument("--fusion_dim",      type=int, default=2048)
    parser.add_argument("--gpus",            type=int, default=1)
    parser.add_argument("--pcqm_subsample",  type=int, default=500000)
    parser.add_argument("--balanced",        action="store_true")
    parser.add_argument("--no_wandb",        action="store_true")
    parser.add_argument("--loss_weights",    type=str, default="descriptor:0.3",
                        help="Per-modality loss weights, e.g. admet:1.0,descriptor:0.3,pcba:1.0")
    # Fusion operator and the contrastive term, disabled by default
    parser.add_argument("--fusion_type",     type=str, default="attention",
                        choices=["attention", "gated", "concat_mlp"])
    parser.add_argument("--lambda_contrast", type=float, default=0.0) # disabled by default
    parser.add_argument("--temperature",     type=float, default=0.07)
    parser.add_argument("--proj_dim",        type=int, default=256)
    # Regularisation
    parser.add_argument("--mixup_alpha",     type=float, default=0.2,
                        help="0 disables mixup")
    parser.add_argument("--swa",             action="store_true",
                        help="Enable stochastic weight averaging")
    parser.add_argument("--swa_start_pct",   type=float, default=0.7,
                        help="Fraction of training after which SWA starts")
    args = parser.parse_args()

    pl.seed_everything(42, workers=True)

    modality_names = [m.strip() for m in args.modalities.split(",")]
    for name in modality_names:
        if name not in MODALITY_REGISTRY:
            raise ValueError(f"unknown modality: {name}. Available: {list(MODALITY_REGISTRY.keys())}")

    loss_weights = {n: 1.0 for n in modality_names}
    if args.loss_weights:
        for item in args.loss_weights.split(","):
            k, v = item.split(":")
            if k.strip() in loss_weights:
                loss_weights[k.strip()] = float(v)

    tag = "_".join(modality_names) + f"_{args.fusion_type}"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / tag / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 60}")
    print(f"  Multi-modal fusion pre-training over frozen encoders")
    print(f"  Modalities      : {modality_names}")
    print(f"  Fusion Type     : {args.fusion_type}")
    print(f"  Lambda Contrast : {args.lambda_contrast}")
    print(f"  Mixup Alpha     : {args.mixup_alpha}")
    print(f"  SWA             : {args.swa}")
    print(f"  Output          : {out_dir}")
    print(f"{'=' * 60}")

    all_smiles, merged, meta = load_and_merge_data(
        modality_names, pcqm_subsample=args.pcqm_subsample
    )

    n_total = len(all_smiles)
    n_train = int(n_total * 0.95)
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(42)).tolist()
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    train_smiles = [all_smiles[i] for i in train_idx]
    val_smiles   = [all_smiles[i] for i in val_idx]
    train_merged = merged[train_idx]
    val_merged   = merged[val_idx]

    # Statistics come from the train fold only, so validation data does not leak.
    # Missing values are already NaN; 0 is a valid value and is preserved.
    means, vars_ = {}, {}
    for name in modality_names:
        if meta[name]["loss_type"] != "mse":
            continue
        s, e = meta[name]["target_start"], meta[name]["target_end"]
        col_data = train_merged[:, s:e].astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            means[name] = np.nanmean(col_data, axis=0)
            vars_[name] = np.nanvar(col_data, axis=0)
        means[name] = np.nan_to_num(means[name], nan=0.0)
        vars_[name] = np.nan_to_num(vars_[name], nan=1.0)
        vars_[name] = np.where(vars_[name] < 1e-8, 1.0, vars_[name])

    train_ds = MultiModalDataset(train_smiles, train_merged)
    val_ds   = MultiModalDataset(val_smiles,   val_merged)

    _ref = build_dataloader(train_ds, batch_size=1, num_workers=0, shuffle=False)

    if args.balanced:
        sampler = build_balanced_sampler(train_merged, meta, modality_names)
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler,
            num_workers=8, collate_fn=_ref.collate_fn,
        )
    else:
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=8, collate_fn=_ref.collate_fn,
        )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=4, collate_fn=_ref.collate_fn,
    )

    encoder_paths = [MODALITY_REGISTRY[n]["encoder_path"] for n in modality_names]
    model = FusionV3Model(
        encoder_paths=encoder_paths,
        modality_names=modality_names,
        meta=meta,
        d_h=D_H, depth=DEPTH,
        fusion_dim=args.fusion_dim,
        fusion_type=args.fusion_type,
        lr=args.lr,
        loss_weights=loss_weights,
        lambda_contrast=args.lambda_contrast,
        temperature=args.temperature,
        proj_dim=args.proj_dim,
        mixup_alpha=args.mixup_alpha,
    )
    model.set_stats(means, vars_)

    logger = False
    if not args.no_wandb:
        try:
            logger = WandbLogger(project="pk-multimodal-fusion",
                                 name=f"{tag}_{ts}")
        except Exception:
            logger = False

    callbacks = [
        ModelCheckpoint(monitor="val/total_loss", save_top_k=1, mode="min",
                        dirpath=out_dir / "checkpoints",
                        filename="best_{epoch:03d}"),
    ]

    if args.swa:
        swa_start_epoch = max(1, int(args.max_epochs * args.swa_start_pct))
        callbacks.append(StochasticWeightAveraging(
            swa_lrs=args.lr * 0.1,
            swa_epoch_start=swa_start_epoch,
            annealing_epochs=max(1, args.max_epochs - swa_start_epoch),
        ))
        print(f"  SWA active from epoch {swa_start_epoch}/{args.max_epochs}")

    trainer = Trainer(
        max_epochs=args.max_epochs,
        logger=logger,
        callbacks=callbacks,
        devices=args.gpus or 1,
        accelerator="gpu" if args.gpus > 0 else "cpu",
        log_every_n_steps=10,
        enable_progress_bar=True,
        precision="16-mixed",
        gradient_clip_val=1.0,
    )

    print(f"\n[training] {tag}")
    trainer.fit(model, train_loader, val_loader)

    best_ckpt = trainer.checkpoint_callback.best_model_path
    if args.swa:
        print(f"\n[SWA] best checkpoint: {best_ckpt}")
        print(f"[SWA] weights are saved in their averaged state.")
    else:
        if best_ckpt and Path(best_ckpt).exists():
            print(f"\nBest checkpoint: {best_ckpt}")
            ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["state_dict"])

    fusion_state = {}
    for k, v in model.state_dict().items():
        if k.startswith("message_passing."):
            fusion_state[k.replace("message_passing.", "")] = v
    enc_save = out_dir / "fusion_encoder.pt"
    torch.save(fusion_state, enc_save)
    print(f"fusion_encoder.pt saved: {enc_save}")

    if args.fusion_type == "attention":
        config_fusion_type = "attention_fusion"
    elif args.fusion_type == "gated":
        config_fusion_type = "gated_fusion"
    else:
        config_fusion_type = "concat_mlp"

    config = {
        "arch":        "fusion",
        "d_h":         D_H,
        "depth":       DEPTH,
        "fusion_dim":  args.fusion_dim,
        "n_encoders":  len(modality_names),
        "fusion_type": config_fusion_type,
        "modalities":  modality_names,
        "v3_meta": {
            "lambda_contrast": args.lambda_contrast,
            "temperature":     args.temperature,
            "proj_dim":        args.proj_dim,
            "mixup_alpha":     args.mixup_alpha,
            "swa":             args.swa,
            "swa_start_pct":   args.swa_start_pct if args.swa else None,
        },
    }
    cfg_path = out_dir / "encoder_config.json"
    with open(cfg_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"encoder_config.json saved: {cfg_path}")

    print(f"\nDone. To fine-tune this encoder on the PK endpoints:")
    print(f"  python finetuning/finetune.py \\")
    print(f"    --model {enc_save} \\")
    print(f"    --model_tag {tag} \\")
    print(f"    --splits_dir data/internal \\")
    print(f"    --outdir outputs/finetune/{tag} \\")
    print(f"    --n_trials 50 --n_seeds 3 --gpus 1")


if __name__ == "__main__":
    main()
