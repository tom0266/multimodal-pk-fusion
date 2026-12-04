"""Masked pre-training of a D-MPNN encoder on PCBA bioassay labels (BioAssay).

15% of the 128 binary targets are masked at random and recovered under a masked
BCE-with-logits loss.
"""

from typing import Iterable
from pathlib import Path
import pandas as pd
import numpy as np
import time
import datetime

import torch
import torch.nn as nn
from torch import distributed

# chemprop imports
from chemprop.data import Datum
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.nn import Aggregation, ChempropMetric, MessagePassing, Predictor
from chemprop.data import build_dataloader
from chemprop.nn import BondMessagePassing, MeanAggregation, RegressionFFN, metrics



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

class PCBAMaskedDataset(torch.utils.data.Dataset):
    """SMILES with 128 binary targets, which serve as both input and target."""
    def __init__(self, smiles: list[str], targets: np.ndarray):
        self.smiles = smiles
        self.targets = targets # Shape: (N, 128)
        self.len = len(smiles)
        self.molgraph_generator = SimpleMoleculeMolGraphFeaturizer()

    def __len__(self):
        return self.len

    def __getitem__(self, idx: int):
        mg = self.molgraph_generator(MolFromSmiles(self.smiles[idx]))
        target_vec = self.targets[idx]
        return Datum(mg, None, None, target_vec, 1.0, None, None)

class MaskedBinaryMPNN(MPNN):
    """MPNN that recovers randomly masked binary targets under a masked BCE loss."""
    def __init__(
        self,
        message_passing: MessagePassing,
        agg: Aggregation,
        predictor: Predictor,
        metrics: Iterable[ChempropMetric],
        masking_ratio: float = 0.15,
    ):
        super().__init__(message_passing, agg, predictor, False, metrics)
        self.masking_ratio = masking_ratio
        
        # Binary Classification Loss
        self.loss_fn = nn.BCEWithLogitsLoss(reduction='none')

    def training_step(self, batch, batch_idx):
        batch_size = self.get_batch_size(batch)
        # bmg, V_d, X_d, targets, weights, lt_mask, gt_mask
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        
        # --- Output Masking Logic (Vectorized 15% of Valid Targets) ---
        nan_mask = torch.isnan(targets)
        
        # 1. Generate random probabilities for all positions
        probs = torch.rand_like(targets)
        
        # 2. Force NaN positions to have probability 1.0 (so they are never selected)
        probs[nan_mask] = 1.0
        
        # 3. Calculate how many valid targets we have per row
        valid_counts = (~nan_mask).sum(dim=1).float()
        
        # 4. Calculate num of masks (15% of valid) per row (rounded)
        mask_counts = torch.round(valid_counts * self.masking_ratio).long()
        
        # 5. Get top-k smallest probabilities
        sorted_probs, sorted_indices = torch.sort(probs, dim=1)
        
        # 6. Create boolean mask
        col_indices = torch.arange(targets.size(1), device=targets.device).unsqueeze(0).expand_as(targets)
        mask_sorted = col_indices < mask_counts.unsqueeze(1)
        
        # 7. Scatter back to original shape
        mask = torch.zeros_like(targets, dtype=torch.bool)
        mask.scatter_(1, sorted_indices, mask_sorted)
        
        # 4. Forward (SMILES Only)
        Z = self.fingerprint(bmg, V_d, None) 
        preds = self.predictor.train_step(Z)
        
        # 5. Loss Calculation (Masked BCE)
        # Drop NaN targets before computing the loss
        clean_targets = torch.nan_to_num(targets, nan=0.0)
        
        loss_matrix = self.loss_fn(preds, clean_targets)
        
        # Loss is computed on the masked entries only
        masked_loss = loss_matrix * mask
        
        valid_count = mask.sum()
        if valid_count > 0:
            loss = masked_loss.sum() / valid_count
        else:
            loss = torch.tensor(0.0, device=preds.device, requires_grad=True)

        self.log(
            "train/masked_bce_loss",
            loss,
            batch_size=batch_size,
            prog_bar=True,
            on_epoch=True,
            sync_dist=distributed.is_initialized(),
        )
        return loss

    def validation_step(self, batch, batch_idx=0):
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        
        # Validation and test reconstruct the full target vector, unmasked
        Z = self.fingerprint(bmg, V_d, None)
        preds = self.predictor.train_step(Z)
        
        clean_targets = torch.nan_to_num(targets, nan=0.0)
        loss_matrix = self.loss_fn(preds, clean_targets)
        
        # Averaged over non-NaN targets only
        nan_mask = torch.isnan(targets)
        valid_mask = ~nan_mask
        
        masked_loss = loss_matrix * valid_mask
        valid_count = valid_mask.sum()
        
        loss = masked_loss.sum() / (valid_count + 1e-6)

        self.log("val_loss", loss, batch_size=self.get_batch_size(batch), prog_bar=True, on_epoch=True, sync_dist=distributed.is_initialized())
        return loss
    
    def test_step(self, batch, batch_idx=0):
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        
        # Validation and test reconstruct the full target vector, unmasked
        Z = self.fingerprint(bmg, V_d, None)
        preds = self.predictor.train_step(Z)
        
        clean_targets = torch.nan_to_num(targets, nan=0.0)
        loss_matrix = self.loss_fn(preds, clean_targets)
        
        # Averaged over non-NaN targets only
        nan_mask = torch.isnan(targets)
        valid_mask = ~nan_mask
        
        masked_loss = loss_matrix * valid_mask
        valid_count = valid_mask.sum()
        
        loss = masked_loss.sum() / (valid_count + 1e-6)

        self.log("test_loss", loss, batch_size=self.get_batch_size(batch), prog_bar=True, on_epoch=True, sync_dist=distributed.is_initialized())
        return loss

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
    parser.add_argument('--data_path', type=str, default='data/bioassay.csv', help='Input CSV: SMILES + PCBA bioassay activity labels')
    parser.add_argument('--output_dir', type=str, default='outputs/bioassay', help='Directory for checkpoints and logs')
    parser.add_argument('--no_wandb', action='store_true', help='Disable Weights & Biases logging')

    args = parser.parse_args()

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    
    wandb_name = f"bioassay_{timestamp}"

    pl.seed_everything(42)

    # 1. Load data
    print(f">> Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    first_col = df.columns[0]
    smiles = df[first_col].tolist()
    targets = df.drop(columns=[first_col]).values.astype(np.float32)
    
    n_targets = targets.shape[1]
    print(f">> Loaded {len(smiles)} molecules. Targets: {n_targets} (with NaNs)")

    # 2. Dataset & DataLoader
    # Chemprop Datum: (mg, V_d, X_d, targets...)
    
    dataset = PCBAMaskedDataset(smiles, targets)
    
    train_dset = dataset
    val_dset = dataset 
    test_dset = dataset

    print(f">> FULL DATA MODE: Train({len(train_dset)})")

    num_workers = 8
    train_dataloader = build_dataloader(
        train_dset,
        num_workers=num_workers,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_dataloader = build_dataloader(
        val_dset,
        num_workers=num_workers,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_dataloader = build_dataloader(
        test_dset,
        num_workers=num_workers,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # 3. Model
    # Predictor Input Dim: Hidden(2048) Only (No X_d Concat)
    predictor_input_dim = HIDDEN_SIZE 
    
    model = MaskedBinaryMPNN(
        message_passing=BondMessagePassing(d_h=HIDDEN_SIZE, depth=DEPTH),
        agg=MeanAggregation(),
        predictor=RegressionFFN(
            n_tasks=n_targets, # 128
            input_dim=predictor_input_dim, 
            hidden_dim=1024,
        ),
        metrics=[metrics.BCELoss()], 
        masking_ratio=0.15,
    )
    rank_zero_info(model)

    # 4. Trainer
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
            save_top_k=1,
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

    # WandB Watch
    if wandb_logger:
        wandb_logger.watch(model, log="all", log_freq=100)

    # 5. Train
    print(">> Starting Training (PCBA 128-target masked pre-training)...")
    start_time = time.time()
    trainer.fit(model, train_dataloader, val_dataloader)
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f">> Training finished in {elapsed_time/3600:.2f} hours ({elapsed_time:.2f} seconds)")
    
    # 6. Test
    ckpt_path = trainer.checkpoint_callback.best_model_path
    if ckpt_path:
        print(f">> Reloading best model from: {ckpt_path}")
        # Pass metrics explicitly
        # Load the state dict directly, working around a chemprop load_from_checkpoint bug
        checkpoint = torch.load(ckpt_path, map_location=model.device, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        
        print(">> Testing...")
        results = trainer.test(model, test_dataloader)
        print(">> Final Test Results:", results)
        
        safe_save_path = output_dir / "best_model.pt"
        torch.save(model.state_dict(), safe_save_path)
        print(f">> Saved best model state_dict to {safe_save_path}")
        
        encoder_save_path = output_dir / "encoder.pt"
        torch.save(model.message_passing.state_dict(), encoder_save_path)
        print(f">> Saved encoder weights to {encoder_save_path}")
        
    else:
        print(">> No checkpoint found.")
    
    if wandb_logger:
        import wandb
        wandb.finish()
