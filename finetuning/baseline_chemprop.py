"""Chemprop D-MPNN trained from scratch, as a no-pre-training baseline.

Same protocol as finetune.py: 5-fold CV with an Optuna TPE search, then a final
evaluation over 3 seeds, so the rows are directly comparable.

Usage:
    python finetuning/baseline_chemprop.py --splits_dir data/internal \
        --outdir outputs/baseline_scratch --n_trials 50 --n_seeds 3 --gpus 1
"""

import argparse
import gc
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
warnings.filterwarnings("ignore")

import optuna
from optuna.samplers import TPESampler
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr

from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.nn import BondMessagePassing, RegressionFFN, UnscaleTransform
from chemprop.nn.agg import MeanAggregation, SumAggregation, NormAggregation
from lightning import pytorch as pl
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

ALL_TARGET_COLS = ["AUC_iv", "AUC_po", "Cmax_iv", "Cmax_po", "CL", "Vss", "t12_iv", "t12_po", "F"]
# Targets are already stored in log10 space, so no further transform is applied
# and predictions are scored in the same space.
LOG10_TARGETS = ()
_AGG_MAP = {"mean": MeanAggregation, "sum": SumAggregation, "norm": NormAggregation}


# ─────────────────────────────────────────────
# Step 1. Load the pre-made 5-fold CV splits
# ─────────────────────────────────────────────

def load_cv_folds(splits_dir: str, n_folds: int = 5):
    """Load splits_dir/cv5_folds/fold_{i}/{train,val}.csv."""
    cv_root = Path(splits_dir) / "cv5_folds"
    folds = []
    for i in range(n_folds):
        tr = pd.read_csv(cv_root / f"fold_{i}" / "train.csv")
        vl = pd.read_csv(cv_root / f"fold_{i}" / "val.csv")
        if "ID" in tr.columns:
            tr = tr.drop(columns=["ID"])
        if "ID" in vl.columns:
            vl = vl.drop(columns=["ID"])
        folds.append((tr, vl))
    return folds


# ─────────────────────────────────────────────
# Step 2. Dataloaders
# ─────────────────────────────────────────────

def _to_datapoints(df: pd.DataFrame, target_cols: list):
    points = []
    for _, row in df.iterrows():
        vals = row[target_cols].values.astype(float)
        for i, col in enumerate(target_cols):
            if col in LOG10_TARGETS:
                v = vals[i]
                vals[i] = np.log10(v) if (not np.isnan(v) and v > 0) else np.nan
        points.append(MoleculeDatapoint.from_smi(row["SMILES"], vals))
    return points


def build_loaders(train_df, val_df, target_cols, batch_size, num_workers=4):
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    train_ds = MoleculeDataset(_to_datapoints(train_df, target_cols), featurizer)
    val_ds = MoleculeDataset(_to_datapoints(val_df, target_cols), featurizer)

    scaler = train_ds.normalize_targets()
    val_ds.normalize_targets(scaler)
    out_tf = UnscaleTransform.from_standard_scaler(scaler) if scaler else torch.nn.Identity()

    train_loader = build_dataloader(train_ds, num_workers=num_workers,
                                    batch_size=batch_size, shuffle=True)
    val_loader = build_dataloader(val_ds, num_workers=num_workers,
                                  batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, out_tf


def build_test_loader(test_df, target_cols, batch_size, num_workers=4):
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    test_ds = MoleculeDataset(_to_datapoints(test_df, target_cols), featurizer)
    return build_dataloader(test_ds, num_workers=num_workers,
                            batch_size=batch_size, shuffle=False)


# ─────────────────────────────────────────────
# Step 3. Model
# ─────────────────────────────────────────────

def build_model(hp: dict, n_tasks: int, output_transform) -> MPNN:
    agg_cls = _AGG_MAP.get(hp.get("aggregation", "mean"), MeanAggregation)
    mp = BondMessagePassing(
        d_h=hp["message_hidden_dim"],
        depth=hp["depth"],
        dropout=hp["dropout"],
        activation=hp.get("activation", "relu"),
    )
    agg = agg_cls()
    ffn = RegressionFFN(
        n_tasks=n_tasks,
        input_dim=hp["message_hidden_dim"],
        hidden_dim=hp["ffn_hidden_dim"],
        n_layers=hp["ffn_num_layers"],
        dropout=hp["dropout"],
        activation=hp.get("activation", "relu"),
        output_transform=output_transform,
    )
    max_lr = hp["max_lr"]
    return MPNN(
        mp, agg, ffn,
        warmup_epochs=hp["warmup_epochs"],
        init_lr=max_lr * hp["init_lr_ratio"],
        max_lr=max_lr,
        final_lr=max_lr * hp["final_lr_ratio"],
    )


# ─────────────────────────────────────────────
# Per-molecule predictions, kept so that metrics can be recomputed
# ─────────────────────────────────────────────

def save_test_predictions(test_df, preds, target_cols, seed, out_path):
    """Write test-set predictions as long-format CSV.

    Values are in the same space as the metrics, so final_results.txt can be
    reproduced from this file without retraining. Only observed labels are kept.

    Columns: SMILES, species, target, y_true, y_pred, seed
    """
    y_raw = test_df[target_cols].values.astype(float)
    smiles = test_df["SMILES"].values
    species = (test_df["species"].values if "species" in test_df.columns
               else np.full(len(test_df), "all"))
    blocks = []
    for idx, name in enumerate(target_cols):
        valid = ~np.isnan(y_raw[:, idx])
        if not valid.any():
            continue
        y_pred = preds[valid, idx]
        if name in LOG10_TARGETS:
            y_pred = 10 ** np.clip(y_pred, -5.0, 5.0)
        blocks.append(pd.DataFrame({
            "SMILES":  smiles[valid],
            "species": species[valid],
            "target":  name,
            "y_true":  y_raw[valid, idx],
            "y_pred":  y_pred,
            "seed":    seed,
        }))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(blocks, ignore_index=True).to_csv(out_path, index=False)
    print(f"  predictions written: {out_path}")


# ─────────────────────────────────────────────
# Step 4. Per-species mean R-squared
# ─────────────────────────────────────────────

def predict_and_metric(model, loader, df, target_cols, gpus, species=None):
    trainer = Trainer(logger=False, devices=gpus or 1,
                      accelerator="gpu" if gpus > 0 else "cpu",
                      enable_progress_bar=False)
    preds = torch.vstack(trainer.predict(model, loader)).numpy(force=True)

    targets_raw = df[target_cols].values.astype(float)
    sp_mask = (df["species"].values == species) if (species and "species" in df.columns) \
              else np.ones(len(df), dtype=bool)

    r2_list = []
    for t_idx, name in enumerate(target_cols):
        valid = (~np.isnan(targets_raw[:, t_idx])) & sp_mask
        if valid.sum() < 2:
            continue
        y_true = targets_raw[valid, t_idx]
        y_pred = preds[valid, t_idx]
        if name in LOG10_TARGETS:
            y_pred = 10 ** np.clip(y_pred, -5.0, 5.0)
        r2_list.append(r2_score(y_true, y_pred))
    return float(np.nanmean(r2_list)) if r2_list else float("nan")


# ─────────────────────────────────────────────
# Step 5. Optuna objective (5-fold CV)
# ─────────────────────────────────────────────

def make_objective(cv_folds, target_cols, hpo_epochs, patience, gpus, tmp_root, num_workers=4):
    def objective(trial: optuna.Trial) -> float:
        _dropout_choices = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
        hp = {
            "depth":              trial.suggest_categorical("depth", [2, 3, 4, 5]),
            "message_hidden_dim": trial.suggest_categorical("message_hidden_dim", [300, 600, 900, 1200, 1500]),
            "ffn_hidden_dim":     trial.suggest_categorical("ffn_hidden_dim", [300, 600, 900, 1200, 1500, 1800, 2100]),
            "ffn_num_layers":     trial.suggest_categorical("ffn_num_layers", [1, 2, 3]),
            "dropout":            trial.suggest_categorical("dropout", _dropout_choices),
            "activation":         trial.suggest_categorical("activation", ["relu", "leakyrelu", "tanh", "elu", "prelu"]),
            "max_lr":             trial.suggest_float("max_lr", 1e-4, 1e-2, log=True),
            "init_lr_ratio":      trial.suggest_float("init_lr_ratio", 0.01, 1.0, log=True),
            "final_lr_ratio":     trial.suggest_float("final_lr_ratio", 0.001, 0.1, log=True),
            "warmup_epochs":      trial.suggest_categorical("warmup_epochs", [0, 2, 5, 10]),
            "batch_size":         trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
            "aggregation":        trial.suggest_categorical("aggregation", ["mean", "sum", "norm"]),
        }

        fold_scores = []
        for fold_idx, (fold_train, fold_val) in enumerate(cv_folds):

            trial_ckpt = tmp_root / f"trial_{trial.number}_fold_{fold_idx}"
            try:
                pl.seed_everything(42 + fold_idx, workers=True)
                train_loader, val_loader, out_tf = build_loaders(
                    fold_train, fold_val, target_cols, hp["batch_size"],
                    num_workers=num_workers,
                )
                model = build_model(hp, len(target_cols), out_tf)

                callbacks = [
                    EarlyStopping(monitor="val_loss", patience=patience, mode="min", verbose=False),
                    ModelCheckpoint(monitor="val_loss", save_top_k=1, mode="min",
                                    dirpath=trial_ckpt),
                ]
                trainer = Trainer(
                    max_epochs=hpo_epochs,
                    callbacks=callbacks,
                    devices=gpus or 1,
                    accelerator="gpu" if gpus > 0 else "cpu",
                    logger=False,
                    check_val_every_n_epoch=1,
                    enable_progress_bar=False,
                    gradient_clip_val=1.0,
                )
                trainer.fit(model, train_loader, val_loader)

                best_ckpt = trainer.checkpoint_callback.best_model_path
                if best_ckpt:
                    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
                    model.load_state_dict(ckpt["state_dict"])

                rat_r2   = predict_and_metric(model, val_loader, fold_val, target_cols, gpus, species="rat")
                mouse_r2 = predict_and_metric(model, val_loader, fold_val, target_cols, gpus, species="mouse")
                fold_scores.append((rat_r2 + mouse_r2) / 2)

            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                raise optuna.TrialPruned("CUDA OOM")
            finally:
                shutil.rmtree(trial_ckpt, ignore_errors=True)
                gc.collect()
                torch.cuda.empty_cache()

        cv_mean = float(np.nanmean(fold_scores)) if fold_scores else float("nan")
        print(f"  Trial {trial.number}: fold scores={[round(s,4) for s in fold_scores]}  CV mean={cv_mean:.4f}")
        return cv_mean

    return objective


# ─────────────────────────────────────────────
# Step 6. Final 3-seed Evaluation
# ─────────────────────────────────────────────

def final_evaluation(best_hp: dict, splits_dir: str, output_dir: Path,
                     target_cols: list, n_seeds: int, max_epochs: int,
                     patience: int, gpus: int, num_workers: int = 4):
    splits_dir = Path(splits_dir)
    test_df = pd.read_csv(splits_dir / "test.csv")
    if "ID" in test_df.columns:
        test_df = test_df.drop(columns=["ID"])
    test_targets_raw = test_df[target_cols].values.astype(float)

    if "species" in test_df.columns:
        sp = test_df["species"].values
        species_groups = {
            "all":   np.ones(len(test_df), dtype=bool),
            "rat":   (sp == "rat"),
            "mouse": (sp == "mouse"),
        }
    else:
        species_groups = {"all": np.ones(len(test_df), dtype=bool)}

    seed_metrics_list = []
    for seed in range(1, n_seeds + 1):
        print(f"\n--- Final seed {seed}/{n_seeds} ---")
        pl.seed_everything(seed, workers=True)

        tr = pd.read_csv(splits_dir / f"seed_{seed}" / "train.csv")
        vl = pd.read_csv(splits_dir / f"seed_{seed}" / "val.csv")
        for df in [tr, vl]:
            if "ID" in df.columns:
                df.drop(columns=["ID"], inplace=True)

        train_loader, val_loader, out_tf = build_loaders(
            tr, vl, target_cols, best_hp["batch_size"], num_workers=num_workers,
        )
        test_loader = build_test_loader(test_df, target_cols, best_hp["batch_size"],
                                        num_workers=num_workers)

        model = build_model(best_hp, len(target_cols), out_tf)

        seed_dir = output_dir / f"seed_{seed}"
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=patience, mode="min", verbose=False),
            ModelCheckpoint(monitor="val_loss", save_top_k=1, mode="min",
                            dirpath=seed_dir / "ckpt"),
        ]
        trainer = Trainer(
            max_epochs=max_epochs,
            callbacks=callbacks,
            devices=gpus or 1,
            accelerator="gpu" if gpus > 0 else "cpu",
            logger=False,
            check_val_every_n_epoch=1,
            enable_progress_bar=False,
            gradient_clip_val=1.0,
        )
        trainer.fit(model, train_loader, val_loader)

        best_ckpt = trainer.checkpoint_callback.best_model_path
        if best_ckpt:
            ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["state_dict"])

        torch.save(model, seed_dir / "model.pt")
        torch.save({
            "target_cols": target_cols,
            "log10_targets": list(LOG10_TARGETS),
            "best_hp": best_hp,
        }, seed_dir / "metadata.pt")

        pred_trainer = Trainer(logger=False, devices=gpus or 1,
                               accelerator="gpu" if gpus > 0 else "cpu",
                               enable_progress_bar=False)
        preds = torch.vstack(pred_trainer.predict(model, test_loader)).numpy(force=True)

        save_test_predictions(test_df, preds, target_cols, seed,
                              seed_dir / "test_preds.csv")


        metrics = {}
        for sp_name, sp_mask in species_groups.items():
            for idx, name in enumerate(target_cols):
                valid = (~np.isnan(test_targets_raw[:, idx])) & sp_mask
                k_rmse = f"{sp_name}/{name}_rmse"
                k_r2 = f"{sp_name}/{name}_r2"
                k_r = f"{sp_name}/{name}_r"
                if valid.sum() < 2:
                    metrics[k_rmse] = float("nan")
                    metrics[k_r2] = float("nan")
                    metrics[k_r] = float("nan")
                    continue
                y_true = test_targets_raw[valid, idx]
                y_pred = preds[valid, idx]
                if name in LOG10_TARGETS:
                    y_pred = 10 ** np.clip(y_pred, -5.0, 5.0)
                metrics[k_rmse] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
                metrics[k_r2] = float(r2_score(y_true, y_pred))
                metrics[k_r] = float(pearsonr(y_true, y_pred)[0])
            metrics[f"{sp_name}/mean_rmse"] = float(np.nanmean([metrics[f"{sp_name}/{t}_rmse"] for t in target_cols]))
            metrics[f"{sp_name}/mean_r2"] = float(np.nanmean([metrics[f"{sp_name}/{t}_r2"] for t in target_cols]))
            metrics[f"{sp_name}/mean_r"] = float(np.nanmean([metrics[f"{sp_name}/{t}_r"] for t in target_cols]))
        seed_metrics_list.append(metrics)

        print(f"  [all]   R²={metrics['all/mean_r2']:.4f}  RMSE={metrics['all/mean_rmse']:.4f}")
        if "rat" in species_groups:
            print(f"  [rat]   R²={metrics['rat/mean_r2']:.4f}  RMSE={metrics['rat/mean_rmse']:.4f}")
        if "mouse" in species_groups:
            print(f"  [mouse] R²={metrics['mouse/mean_r2']:.4f}  RMSE={metrics['mouse/mean_rmse']:.4f}")

        del model, trainer, pred_trainer
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(seed_dir / "ckpt", ignore_errors=True)

    all_keys = list(seed_metrics_list[0].keys())
    task_mean = {k: float(np.nanmean([s[k] for s in seed_metrics_list])) for k in all_keys}
    task_std = {k: float(np.nanstd([s[k] for s in seed_metrics_list])) for k in all_keys}
    species_list = list(species_groups.keys())

    for sp in species_list:
        n_sp = int(species_groups[sp].sum())
        print(f"\n{'='*70}")
        print(f"  [Baseline 5-fold CV HPO — {n_seeds}-Seed]  Species={sp}  (n={n_sp})")
        print(f"  {'Target':<12} {'RMSE Mean':>10} {'RMSE Std':>9} {'R² Mean':>9} {'R² Std':>9} {'r Mean':>8}")
        print(f"  {'-'*62}")
        for t in target_cols:
            print(f"  {t:<12} "
                  f"{task_mean[f'{sp}/{t}_rmse']:>10.4f} {task_std[f'{sp}/{t}_rmse']:>9.4f} "
                  f"{task_mean[f'{sp}/{t}_r2']:>9.4f} {task_std[f'{sp}/{t}_r2']:>9.4f} "
                  f"{task_mean[f'{sp}/{t}_r']:>8.4f}")
        print(f"  {'Mean':<12} "
              f"{task_mean[f'{sp}/mean_rmse']:>10.4f} {task_std[f'{sp}/mean_rmse']:>9.4f} "
              f"{task_mean[f'{sp}/mean_r2']:>9.4f} {task_std[f'{sp}/mean_r2']:>9.4f} "
              f"{task_mean[f'{sp}/mean_r']:>8.4f}")

    with open(output_dir / "final_results.txt", "w") as f:
        f.write("In vivo PK baseline results (Optuna TPE + 5-fold CV)\n")
        f.write(f"Best HP: {json.dumps({k: round(v,6) if isinstance(v,float) else v for k,v in best_hp.items()})}\n")
        f.write(f"Splits dir: {splits_dir}\n")
        f.write(f"Seeds: {n_seeds}\n")
        f.write("=" * 80 + "\n\n")
        for sp in species_list:
            n_sp = int(species_groups[sp].sum())
            f.write(f"[Species={sp}, n={n_sp}]\n")
            f.write(f"{'Target':<14} {'RMSE Mean':>10} {'RMSE Std':>9} {'R² Mean':>9} {'R² Std':>9} {'r Mean':>8}\n")
            f.write("-" * 62 + "\n")
            for t in target_cols:
                f.write(f"{t:<14} "
                        f"{task_mean[f'{sp}/{t}_rmse']:>10.4f} {task_std[f'{sp}/{t}_rmse']:>9.4f} "
                        f"{task_mean[f'{sp}/{t}_r2']:>9.4f} {task_std[f'{sp}/{t}_r2']:>9.4f} "
                        f"{task_mean[f'{sp}/{t}_r']:>8.4f}\n")
            f.write("-" * 62 + "\n")
            f.write(f"{'Mean':<14} "
                    f"{task_mean[f'{sp}/mean_rmse']:>10.4f} {task_std[f'{sp}/mean_rmse']:>9.4f} "
                    f"{task_mean[f'{sp}/mean_r2']:>9.4f} {task_std[f'{sp}/mean_r2']:>9.4f} "
                    f"{task_mean[f'{sp}/mean_r']:>8.4f}\n\n")

    results_mean, results_std = {}, {}
    for sp in species_list:
        results_mean[sp] = {}
        results_std[sp] = {}
        for t in target_cols:
            results_mean[sp][t] = {"test_rmse": task_mean[f"{sp}/{t}_rmse"], "test_r2": task_mean[f"{sp}/{t}_r2"]}
            results_std[sp][t] = {"test_rmse": task_std[f"{sp}/{t}_rmse"], "test_r2": task_std[f"{sp}/{t}_r2"]}
        results_mean[sp]["mean_all"] = {"test_rmse": task_mean[f"{sp}/mean_rmse"], "test_r2": task_mean[f"{sp}/mean_r2"]}
        results_std[sp]["mean_all"] = {"test_rmse": task_std[f"{sp}/mean_rmse"], "test_r2": task_std[f"{sp}/mean_r2"]}
    with open(output_dir / "results_dict.json", "w") as f:
        json.dump({"mean": results_mean, "std": results_std, "best_hp": best_hp}, f, indent=2)

    csv_row = {"config": "baseline_chemprop_5cv_hpo", "n_seeds": n_seeds}
    for sp in species_list:
        for t in target_cols:
            csv_row[f"{sp}_{t}_rmse_mean"] = round(task_mean[f"{sp}/{t}_rmse"], 4)
            csv_row[f"{sp}_{t}_rmse_std"] = round(task_std[f"{sp}/{t}_rmse"], 4)
            csv_row[f"{sp}_{t}_r2_mean"] = round(task_mean[f"{sp}/{t}_r2"], 4)
            csv_row[f"{sp}_{t}_r2_std"] = round(task_std[f"{sp}/{t}_r2"], 4)
        csv_row[f"{sp}_mean_rmse_mean"] = round(task_mean[f"{sp}/mean_rmse"], 4)
        csv_row[f"{sp}_mean_rmse_std"] = round(task_std[f"{sp}/mean_rmse"], 4)
        csv_row[f"{sp}_mean_r2_mean"] = round(task_mean[f"{sp}/mean_r2"], 4)
        csv_row[f"{sp}_mean_r2_std"] = round(task_std[f"{sp}/mean_r2"], 4)
    pd.DataFrame([csv_row]).to_csv(output_dir / "pk_results.csv", index=False)

    print(f"\nresults written: {output_dir}/final_results.txt")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Baseline Optuna HPO (5-fold CV)")
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--hpo_epochs", type=int, default=50)
    parser.add_argument("--final_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--n_seeds", type=int, default=3)
    parser.add_argument("--splits_dir", type=str,
                        default="data/internal")
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--optuna_seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--skip_hpo", action="store_true")
    args = parser.parse_args()

    target_cols = ALL_TARGET_COLS
    output_dir = Path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = output_dir / "_trial_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    study_db = output_dir / "optuna_study.db"
    storage = f"sqlite:///{study_db}"
    study_name = "baseline_chemprop"

    print("=" * 70)
    print("  Baseline Optuna HPO (5-fold CV)")
    print(f"  n_trials     : {args.n_trials}  (×{args.n_folds} folds = {args.n_trials * args.n_folds} total trainings)")
    print(f"  hpo_epochs   : {args.hpo_epochs}  /  final_epochs: {args.final_epochs}")
    print(f"  splits_dir   : {args.splits_dir}")
    print(f"  outdir       : {output_dir}")
    print("=" * 70)

    if args.skip_hpo and study_db.exists():
        print(f"\n[HPO skipped] reusing {study_db}")
        study = optuna.load_study(study_name=study_name, storage=storage)
        best_hp = study.best_params
    else:
        cv_folds = load_cv_folds(args.splits_dir, n_folds=args.n_folds)
        for i, (tr, vl) in enumerate(cv_folds):
            if "species" in vl.columns:
                sp = vl["species"].value_counts()
                print(f"  Fold {i+1}: train={len(tr)}, val={len(vl)} "
                      f"(rat={sp.get('rat',0)}, mouse={sp.get('mouse',0)})")
            else:
                print(f"  Fold {i+1}: train={len(tr)}, val={len(vl)}")

        sampler = TPESampler(seed=args.optuna_seed, n_startup_trials=10)
        study = optuna.create_study(
            study_name=study_name,
            direction="maximize",
            sampler=sampler,
            storage=storage,
            load_if_exists=True,
        )

        objective = make_objective(
            cv_folds, target_cols,
            args.hpo_epochs, args.patience, args.gpus, tmp_root,
            num_workers=args.num_workers,
        )

        print(f"\n[Optuna] {args.n_trials} trials x {args.n_folds} folds (TPE) ...")
        study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)

        best_hp = study.best_params
        print(f"\n[Best Trial #{study.best_trial.number}]  CV (rat+mouse)/2 mean_r2 = {study.best_value:.4f}")
        for k, v in best_hp.items():
            print(f"  {k}: {v}")

    with open(output_dir / "best_params.json", "w") as f:
        json.dump(best_hp, f, indent=2)

    try:
        study.trials_dataframe().to_csv(output_dir / "trials.csv", index=False)
    except Exception as e:
        print(f"  (could not write trials.csv: {e})")

    print(f"\n[Final Eval] {args.n_seeds} seeds × combined test ...")
    final_evaluation(
        best_hp=best_hp,
        splits_dir=args.splits_dir,
        output_dir=output_dir,
        target_cols=target_cols,
        n_seeds=args.n_seeds,
        max_epochs=args.final_epochs,
        patience=args.patience,
        gpus=args.gpus,
        num_workers=args.num_workers,
    )

    shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
