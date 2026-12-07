"""Masked pre-training of a D-MPNN encoder on Mordred descriptors (Mol-Desc).

Missing values are not zero-filled; standard_scale substitutes the column mean.
"""

from typing import Iterable
from pathlib import Path
import pandas as pd
import numpy as np

import time

import torch
from torch import distributed

# chemprop / fastprop imports
from chemprop.data import Datum
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.nn import Aggregation, ChempropMetric, MessagePassing, Predictor
from chemprop.data import build_dataloader
from chemprop.nn import BondMessagePassing, MeanAggregation, RegressionFFN, metrics

# Uses fastprop's standard_scale (pip install fastprop)
try:
    from fastprop.data import standard_scale
except ImportError:
    print(">> fastprop is not installed; falling back to the local implementation.")
    def standard_scale(x, mean, var):
        x = torch.where(torch.isnan(x), mean, x)
        scaled = (x - mean) / torch.sqrt(var + 1e-6)
        return torch.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)

from lightning import pytorch as pl
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks.model_checkpoint import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import rank_zero_info
from rdkit.Chem import MolFromSmiles

# ==========================================
# 1. Helper Classes
# ==========================================

class WinsorizeStdevN(torch.nn.Module):
    """Clip tensor values to mean +/- n standard deviations."""
    def __init__(self, n: float) -> None:
        super().__init__()
        self.n = n

    def forward(self, batch: torch.Tensor):
        return torch.clamp(batch, min=-self.n, max=self.n)

    def extra_repr(self) -> str:
        return f"n={self.n}"

class PCBADescriptorDataset(torch.utils.data.Dataset):
    """SMILES and Mordred descriptors wrapped as chemprop Datum objects."""
    def __init__(self, smiles: list[str], features: np.ndarray):
        self.smiles = smiles
        self.features = features
        self.len = len(smiles)
        self.molgraph_generator = SimpleMoleculeMolGraphFeaturizer()

    def __len__(self):
        return self.len

    def __getitem__(self, idx: int):
        mg = self.molgraph_generator(MolFromSmiles(self.smiles[idx]))
        return Datum(mg, None, None, self.features[idx], 1.0, None, None)

class MaskedDescriptorsMPNN(MPNN):
    """MPNN that reconstructs randomly masked descriptor entries."""
    def __init__(
        self,
        message_passing: MessagePassing,
        agg: Aggregation,
        predictor: Predictor,
        metrics: Iterable[ChempropMetric],
        masking_ratio: float,
        feature_means: torch.Tensor,
        feature_vars: torch.Tensor,
        winsorization_factor: int = 6,
    ):
        super().__init__(message_passing, agg, predictor, False, metrics)
        self.masking_ratio = masking_ratio
        self.register_buffer("feature_means", feature_means)
        self.register_buffer("feature_vars", feature_vars)
        self.winsorization = WinsorizeStdevN(winsorization_factor)

    def validation_step(self, batch, batch_idx=0):
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        targets = standard_scale(targets, self.feature_means, self.feature_vars)
        targets = self.winsorization(targets)
        return super().validation_step(
            (bmg, V_d, X_d, targets, weights, lt_mask, gt_mask), batch_idx
        )

    def test_step(self, batch, batch_idx=0):
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        targets = standard_scale(targets, self.feature_means, self.feature_vars)
        targets = self.winsorization(targets)
        return super().test_step(
            (bmg, V_d, X_d, targets, weights, lt_mask, gt_mask), batch_idx
        )

    def training_step(self, batch, batch_idx):
        batch_size = self.get_batch_size(batch)
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        targets = standard_scale(targets, self.feature_means, self.feature_vars)
        targets = self.winsorization(targets)
        mask = (torch.rand_like(targets) < self.masking_ratio).bool()
        Z = self.fingerprint(bmg, V_d, X_d)
        preds = self.predictor.train_step(Z)
        l = self.criterion(preds, targets, mask, weights, lt_mask, gt_mask)
        self.log(
            "train/masked_loss",
            self.criterion,
            batch_size=batch_size,
            prog_bar=True,
            on_epoch=True,
            sync_dist=distributed.is_initialized(),
        )
        return l

# ==========================================
# 2. Main Execution
# ==========================================
if __name__ == "__main__":
    # Configuration
    BATCH_SIZE = 512
    NUM_EPOCHS = 100
    PATIENCE = 50
    HIDDEN_SIZE = 2048
    DEPTH = 6

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str,
                        default='data/descriptors.parquet',
                        help='Input Parquet: SMILES + Mordred molecular descriptors')
    parser.add_argument('--output_dir', type=str,
                        default='outputs/descriptors',
                        help='Directory for checkpoints and logs')
    parser.add_argument('--no_wandb', action='store_true', help='Disable Weights & Biases logging')
    args = parser.parse_args()

    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    wandb_name = f"descriptors_{timestamp}"

    pl.seed_everything(42)

    # 1. Load data
    print(f">> Loading Mordred descriptors from {data_path}...")
    df = (pd.read_parquet(data_path) if str(data_path).endswith(".parquet")
          else pd.read_csv(data_path))
    first_col = df.columns[0]
    smiles = df[first_col].astype(str).tolist()
    features = df.drop(columns=[first_col]).values.astype(np.float32)
    # Missing values pass through to standard_scale instead of being zeroed here
    print(f">> Loaded {len(smiles)} molecules. Descriptors: {features.shape[1]}")

    n_features = features.shape[1]

    # 2. Column means and variances for scaling, ignoring NaN
    print(">> Calculating Mean and Variance for Scaling (ignoring NaNs)...")
    feature_means = np.nanmean(features, axis=0)
    feature_vars = np.nanvar(features, axis=0)

    # Guard against all-NaN columns
    feature_means = np.nan_to_num(feature_means, nan=0.0)
    feature_vars = np.nan_to_num(feature_vars, nan=0.0)

    feature_means = torch.tensor(feature_means, dtype=torch.float32)
    feature_vars = torch.tensor(feature_vars, dtype=torch.float32)

    # 3. Dataset & DataLoader
    dataset = PCBADescriptorDataset(smiles, features)

    train_dset = dataset
    val_dset = dataset
    test_dset = dataset

    print(f">> FULL DATA MODE: Train({len(train_dset)})")

    num_workers = 8
    train_dataloader = build_dataloader(train_dset, num_workers=num_workers, batch_size=BATCH_SIZE, shuffle=True)
    val_dataloader = build_dataloader(val_dset, num_workers=num_workers, batch_size=BATCH_SIZE, shuffle=False)
    test_dataloader = build_dataloader(test_dset, num_workers=num_workers, batch_size=BATCH_SIZE, shuffle=False)

    # 4. Model
    model = MaskedDescriptorsMPNN(
        message_passing=BondMessagePassing(d_h=HIDDEN_SIZE, depth=DEPTH),
        agg=MeanAggregation(),
        predictor=RegressionFFN(
            n_tasks=n_features,
            input_dim=HIDDEN_SIZE,
            hidden_dim=1024,
        ),
        metrics=[metrics.MSE()],
        masking_ratio=0.15,
        feature_means=feature_means,
        feature_vars=feature_vars,
        winsorization_factor=6,
    )
    rank_zero_info(model)

    # 5. Trainer
    wandb_logger = False
    if not args.no_wandb:
        try:
            wandb_logger = WandbLogger(
                project="pk-multimodal-pretraining",
                name=wandb_name,
                log_model=True,
                save_dir=str(output_dir),
            )
        except Exception:
            wandb_logger = False

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            mode="min",
            verbose=True,
            patience=PATIENCE,
        ),
        ModelCheckpoint(
            monitor="val_loss",
            save_top_k=2,
            mode="min",
            dirpath=output_dir / "checkpoints",
            filename="best-{epoch:02d}-{val_loss:.4f}"
        ),
    ]

    trainer = Trainer(
        max_epochs=NUM_EPOCHS,
        logger=wandb_logger,
        log_every_n_steps=1,
        enable_checkpointing=True,
        check_val_every_n_epoch=1,
        callbacks=callbacks,
    )

    if wandb_logger:
        wandb_logger.watch(model, log="all", log_freq=100)

    # 6. Train
    print(">> Starting Training (Mordred descriptor pre-training)...")
    start_time = time.time()
    trainer.fit(model, train_dataloader, val_dataloader)
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f">> Training finished in {elapsed_time/3600:.2f} hours ({elapsed_time:.2f} seconds)")

    # 7. Test and save
    ckpt_path = trainer.checkpoint_callback.best_model_path
    if ckpt_path:
        print(f">> Reloading best model from: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=model.device, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])

        print(">> Testing...")
        trainer.test(model, test_dataloader)

        safe_save_path = output_dir / "best_model.pt"
        torch.save(model.state_dict(), safe_save_path)
        print(f">> Saved best model state_dict to {safe_save_path}")

        # Encoder alone, for downstream fine-tuning
        encoder_save_path = output_dir / "encoder.pt"
        torch.save(model.message_passing.state_dict(), encoder_save_path)
        print(f">> Saved encoder weights to {encoder_save_path}")
    else:
        print(">> No checkpoint found (Training might have failed).")

    if wandb_logger:
        import wandb
        wandb.finish()
