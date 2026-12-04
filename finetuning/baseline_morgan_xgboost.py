"""Morgan fingerprint + XGBoost, as a no-representation-learning baseline.

Uses the same splits, objective ((rat R2 + mouse R2) / 2), per-species evaluation
and output format as finetune.py, so the rows are directly comparable. One
independent regressor per endpoint, since XGBoost has no shared representation;
missing labels are excluded from that endpoint only. Runs on CPU.

Usage:
    python finetuning/baseline_morgan_xgboost.py --splits_dir data/internal \
        --outdir outputs/baseline_xgb --n_trials 50 --n_seeds 3
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

import optuna
from optuna.samplers import TPESampler
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr
from xgboost import XGBRegressor

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


ALL_TARGET_COLS = ["AUC_iv", "AUC_po", "Cmax_iv", "Cmax_po", "CL", "Vss", "t12_iv", "t12_po", "F"]
# Targets are already stored in log10 space, so no further transform is applied
# and predictions are scored in the same space.
LOG10_TARGETS = ()


# ─────────────────────────────────────────────
# Step 1. Morgan fingerprint featurisation, cached
# ─────────────────────────────────────────────

_FP_CACHE = {}


def smiles_to_morgan(smiles, radius: int, n_bits: int) -> np.ndarray:
    key = (smiles, radius, n_bits)
    cached = _FP_CACHE.get(key)
    if cached is not None:
        return cached
    arr = np.zeros((n_bits,), dtype=np.float32)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        DataStructs.ConvertToNumpyArray(fp, arr)
    _FP_CACHE[key] = arr
    return arr


def transform_targets(df: pd.DataFrame) -> np.ndarray:
    """Apply the LOG10_TARGETS transform, if any. No standardisation: XGBoost is
    scale-invariant and R-squared is computed in the label space."""
    Y = df[ALL_TARGET_COLS].values.astype(float).copy()
    for i, col in enumerate(ALL_TARGET_COLS):
        if col in LOG10_TARGETS:
            v = Y[:, i]
            pos = (~np.isnan(v)) & (v > 0)
            Y[:, i] = np.where(pos, np.log10(np.where(pos, v, 1.0)), np.nan)
    return Y


def featurize_df(df: pd.DataFrame, radius: int, n_bits: int):
    X = np.vstack([smiles_to_morgan(s, radius, n_bits) for s in df["SMILES"].values])
    Y = transform_targets(df)
    return X, Y


# ─────────────────────────────────────────────
# Step 2. Load the pre-made 5-fold CV splits
# ─────────────────────────────────────────────

def load_cv_folds(splits_dir: str, n_folds: int = 5):
    cv_root = Path(splits_dir) / "cv5_folds"
    folds = []
    for i in range(n_folds):
        tr = pd.read_csv(cv_root / f"fold_{i}" / "train.csv")
        vl = pd.read_csv(cv_root / f"fold_{i}" / "val.csv")
        for df in (tr, vl):
            if "ID" in df.columns:
                df.drop(columns=["ID"], inplace=True)
        folds.append((tr, vl))
    return folds


# ─────────────────────────────────────────────
# Step 3. One XGBoost per endpoint, then per-species mean R-squared
# ─────────────────────────────────────────────

def train_target_models(X_tr, Y_tr, X_vl, Y_vl, hp: dict,
                        max_est: int, esr: int, n_jobs: int, seed: int):
    """One independent XGBRegressor per endpoint, excluding missing labels.

    The number of trees is set by early stopping when validation labels suffice.
    """
    models = {}
    for idx, name in enumerate(ALL_TARGET_COLS):
        tr_m = ~np.isnan(Y_tr[:, idx])
        vl_m = ~np.isnan(Y_vl[:, idx])
        if tr_m.sum() < 2:
            models[name] = None
            continue
        use_es = vl_m.sum() >= 2
        xgb_kwargs = dict(
            n_estimators=max_est,
            max_depth=hp["max_depth"],
            learning_rate=hp["learning_rate"],
            subsample=hp["subsample"],
            colsample_bytree=hp["colsample_bytree"],
            min_child_weight=hp["min_child_weight"],
            reg_alpha=hp["reg_alpha"],
            reg_lambda=hp["reg_lambda"],
            gamma=hp["gamma"],
            tree_method="hist",
            n_jobs=n_jobs,
            random_state=seed,
        )
        if use_es:
            xgb_kwargs["eval_metric"] = "rmse"
            xgb_kwargs["early_stopping_rounds"] = esr
        model = XGBRegressor(**xgb_kwargs)
        if use_es:
            model.fit(X_tr[tr_m], Y_tr[tr_m, idx],
                      eval_set=[(X_vl[vl_m], Y_vl[vl_m, idx])], verbose=False)
        else:
            model.fit(X_tr[tr_m], Y_tr[tr_m, idx], verbose=False)
        models[name] = model
    return models


def species_mean_r2(models: dict, X, df: pd.DataFrame, species: str) -> float:
    """Mean R-squared across endpoints, per species."""
    if species is not None and "species" in df.columns:
        sp_mask = (df["species"].values == species)
    else:
        sp_mask = np.ones(len(df), dtype=bool)
    raw = df[ALL_TARGET_COLS].values.astype(float)

    r2_list = []
    for idx, name in enumerate(ALL_TARGET_COLS):
        model = models.get(name)
        if model is None:
            continue
        valid = (~np.isnan(raw[:, idx])) & sp_mask
        if valid.sum() < 2:
            continue
        y_pred = model.predict(X[valid])
        if name in LOG10_TARGETS:
            y_pred = 10 ** np.clip(y_pred, -5.0, 5.0)
        r2_list.append(r2_score(raw[valid, idx], y_pred))
    return float(np.nanmean(r2_list)) if r2_list else float("nan")


# ─────────────────────────────────────────────
# Step 4. Optuna objective (5-fold CV)
# ─────────────────────────────────────────────

def make_objective(cv_feat: list, max_est: int, esr: int, n_jobs: int):
    def objective(trial: optuna.Trial) -> float:
        hp = {
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "gamma":            trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        }
        fold_scores = []
        for (X_tr, Y_tr, _tr_df, X_vl, Y_vl, vl_df) in cv_feat:
            models = train_target_models(X_tr, Y_tr, X_vl, Y_vl, hp,
                                         max_est, esr, n_jobs, seed=42)
            rat_r2 = species_mean_r2(models, X_vl, vl_df, "rat")
            mouse_r2 = species_mean_r2(models, X_vl, vl_df, "mouse")
            fold_scores.append((rat_r2 + mouse_r2) / 2)
        cv_mean = float(np.nanmean(fold_scores)) if fold_scores else float("nan")
        print(f"  Trial {trial.number}: fold scores={[round(s,4) for s in fold_scores]}  CV mean={cv_mean:.4f}")
        return cv_mean

    return objective


# ─────────────────────────────────────────────
# Step 5. Final 3-seed Evaluation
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
        valid = (~np.isnan(y_raw[:, idx])) & (~np.isnan(preds[:, idx]))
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


def final_evaluation(best_hp: dict, splits_dir: str, output_dir: Path,
                     n_seeds: int, max_est: int, esr: int, n_jobs: int,
                     radius: int, n_bits: int):
    splits_dir = Path(splits_dir)
    test_df = pd.read_csv(splits_dir / "test.csv")
    if "ID" in test_df.columns:
        test_df = test_df.drop(columns=["ID"])
    X_test, _ = featurize_df(test_df, radius, n_bits)
    test_targets_raw = test_df[ALL_TARGET_COLS].values.astype(float)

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
        tr = pd.read_csv(splits_dir / f"seed_{seed}" / "train.csv")
        vl = pd.read_csv(splits_dir / f"seed_{seed}" / "val.csv")
        for df in (tr, vl):
            if "ID" in df.columns:
                df.drop(columns=["ID"], inplace=True)
        X_tr, Y_tr = featurize_df(tr, radius, n_bits)
        X_vl, Y_vl = featurize_df(vl, radius, n_bits)

        models = train_target_models(X_tr, Y_tr, X_vl, Y_vl, best_hp,
                                     max_est, esr, n_jobs, seed=seed)

        # Predictions are written for later rescoring; this does not touch the
        # metric path, so it cannot affect the reported numbers.
        preds_all = np.full((len(test_df), len(ALL_TARGET_COLS)), np.nan)
        for idx, name in enumerate(ALL_TARGET_COLS):
            if models.get(name) is not None:
                preds_all[:, idx] = models[name].predict(X_test)
        save_test_predictions(test_df, preds_all, ALL_TARGET_COLS, seed,
                              output_dir / f"seed_{seed}" / "test_preds.csv")

        metrics = {}
        for sp_name, sp_mask in species_groups.items():
            for idx, name in enumerate(ALL_TARGET_COLS):
                k_rmse = f"{sp_name}/{name}_rmse"
                k_r2 = f"{sp_name}/{name}_r2"
                k_r = f"{sp_name}/{name}_r"
                valid = (~np.isnan(test_targets_raw[:, idx])) & sp_mask
                if models.get(name) is None or valid.sum() < 2:
                    metrics[k_rmse] = float("nan")
                    metrics[k_r2] = float("nan")
                    metrics[k_r] = float("nan")
                    continue
                y_true = test_targets_raw[valid, idx]
                y_pred = models[name].predict(X_test[valid])
                if name in LOG10_TARGETS:
                    y_pred = 10 ** np.clip(y_pred, -5.0, 5.0)
                metrics[k_rmse] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
                metrics[k_r2] = float(r2_score(y_true, y_pred))
                metrics[k_r] = float(pearsonr(y_true, y_pred)[0])
            metrics[f"{sp_name}/mean_rmse"] = float(np.nanmean([metrics[f"{sp_name}/{t}_rmse"] for t in ALL_TARGET_COLS]))
            metrics[f"{sp_name}/mean_r2"] = float(np.nanmean([metrics[f"{sp_name}/{t}_r2"] for t in ALL_TARGET_COLS]))
            metrics[f"{sp_name}/mean_r"] = float(np.nanmean([metrics[f"{sp_name}/{t}_r"] for t in ALL_TARGET_COLS]))
        seed_metrics_list.append(metrics)

        print(f"  [all]   R²={metrics['all/mean_r2']:.4f}  RMSE={metrics['all/mean_rmse']:.4f}")
        if "rat" in species_groups:
            print(f"  [rat]   R²={metrics['rat/mean_r2']:.4f}  RMSE={metrics['rat/mean_rmse']:.4f}")
        if "mouse" in species_groups:
            print(f"  [mouse] R²={metrics['mouse/mean_r2']:.4f}  RMSE={metrics['mouse/mean_rmse']:.4f}")

    all_keys = list(seed_metrics_list[0].keys())
    task_mean = {k: float(np.nanmean([s[k] for s in seed_metrics_list])) for k in all_keys}
    task_std = {k: float(np.nanstd([s[k] for s in seed_metrics_list])) for k in all_keys}
    species_list = list(species_groups.keys())

    for sp in species_list:
        n_sp = int(species_groups[sp].sum())
        print(f"\n{'='*70}")
        print(f"  [Morgan+XGBoost 5-fold CV HPO — {n_seeds}-Seed]  Species={sp}  (n={n_sp})")
        print(f"  {'Target':<12} {'RMSE Mean':>10} {'RMSE Std':>9} {'R² Mean':>9} {'R² Std':>9} {'r Mean':>8}")
        print(f"  {'-'*62}")
        for t in ALL_TARGET_COLS:
            print(f"  {t:<12} "
                  f"{task_mean[f'{sp}/{t}_rmse']:>10.4f} {task_std[f'{sp}/{t}_rmse']:>9.4f} "
                  f"{task_mean[f'{sp}/{t}_r2']:>9.4f} {task_std[f'{sp}/{t}_r2']:>9.4f} "
                  f"{task_mean[f'{sp}/{t}_r']:>8.4f}")
        print(f"  {'Mean':<12} "
              f"{task_mean[f'{sp}/mean_rmse']:>10.4f} {task_std[f'{sp}/mean_rmse']:>9.4f} "
              f"{task_mean[f'{sp}/mean_r2']:>9.4f} {task_std[f'{sp}/mean_r2']:>9.4f} "
              f"{task_mean[f'{sp}/mean_r']:>8.4f}")

    with open(output_dir / "final_results.txt", "w") as f:
        f.write("In vivo PK Morgan+XGBoost baseline results (Optuna TPE + 5-fold CV)\n")
        f.write(f"Best HP: {json.dumps({k: round(v,6) if isinstance(v,float) else v for k,v in best_hp.items()})}\n")
        f.write(f"Splits dir: {splits_dir}\n")
        f.write(f"Seeds: {n_seeds}\n")
        f.write("=" * 80 + "\n\n")
        for sp in species_list:
            n_sp = int(species_groups[sp].sum())
            f.write(f"[Species={sp}, n={n_sp}]\n")
            f.write(f"{'Target':<14} {'RMSE Mean':>10} {'RMSE Std':>9} {'R² Mean':>9} {'R² Std':>9} {'r Mean':>8}\n")
            f.write("-" * 62 + "\n")
            for t in ALL_TARGET_COLS:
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
        results_mean[sp], results_std[sp] = {}, {}
        for t in ALL_TARGET_COLS:
            results_mean[sp][t] = {"test_rmse": task_mean[f"{sp}/{t}_rmse"], "test_r2": task_mean[f"{sp}/{t}_r2"]}
            results_std[sp][t] = {"test_rmse": task_std[f"{sp}/{t}_rmse"], "test_r2": task_std[f"{sp}/{t}_r2"]}
        results_mean[sp]["mean_all"] = {"test_rmse": task_mean[f"{sp}/mean_rmse"], "test_r2": task_mean[f"{sp}/mean_r2"]}
        results_std[sp]["mean_all"] = {"test_rmse": task_std[f"{sp}/mean_rmse"], "test_r2": task_std[f"{sp}/mean_r2"]}
    with open(output_dir / "results_dict.json", "w") as f:
        json.dump({"mean": results_mean, "std": results_std, "best_hp": best_hp}, f, indent=2)

    csv_row = {"config": "morgan_xgboost_5cv_hpopt", "n_seeds": n_seeds}
    for sp in species_list:
        for t in ALL_TARGET_COLS:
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
    parser = argparse.ArgumentParser(description="Morgan+XGBoost baseline Optuna HPO (5-fold CV)")
    parser.add_argument("--model_tag", type=str, default="morgan_xgboost")
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--n_seeds", type=int, default=3)
    parser.add_argument("--splits_dir", type=str,
                        default="data/internal")
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--morgan_radius", type=int, default=2)
    parser.add_argument("--morgan_bits", type=int, default=2048)
    parser.add_argument("--max_estimators", type=int, default=2000,
                        help="Upper bound on the number of trees; early stopping picks the actual count")
    parser.add_argument("--early_stopping_rounds", type=int, default=50)
    parser.add_argument("--n_jobs", type=int, default=16,
                        help="Number of CPU threads for XGBoost")
    parser.add_argument("--optuna_seed", type=int, default=42)
    parser.add_argument("--skip_hpo", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)

    study_db = output_dir / "optuna_study.db"
    storage = f"sqlite:///{study_db}"

    print("=" * 70)
    print("  Morgan+XGBoost Baseline — Optuna HPO (5-fold CV)")
    print(f"  Model tag    : {args.model_tag}")
    print(f"  Fingerprint  : Morgan radius={args.morgan_radius}, bits={args.morgan_bits}")
    print(f"  n_trials     : {args.n_trials}  (×{args.n_folds} folds × 9 targets)")
    print(f"  max_est/ESR  : {args.max_estimators} / {args.early_stopping_rounds}")
    print(f"  n_jobs       : {args.n_jobs}")
    print(f"  splits_dir   : {args.splits_dir}")
    print(f"  outdir       : {output_dir}")
    print("=" * 70)

    if args.skip_hpo and study_db.exists():
        print(f"\n[HPO skipped] reusing {study_db}")
        study = optuna.load_study(study_name=args.model_tag, storage=storage)
        best_hp = study.best_params
    else:
        cv_folds = load_cv_folds(args.splits_dir, n_folds=args.n_folds)
        cv_feat = []
        for i, (tr, vl) in enumerate(cv_folds):
            X_tr, Y_tr = featurize_df(tr, args.morgan_radius, args.morgan_bits)
            X_vl, Y_vl = featurize_df(vl, args.morgan_radius, args.morgan_bits)
            cv_feat.append((X_tr, Y_tr, tr, X_vl, Y_vl, vl))
            if "species" in vl.columns:
                spc = vl["species"].value_counts()
                print(f"  Fold {i+1}: train={len(tr)}, val={len(vl)} "
                      f"(rat={spc.get('rat',0)}, mouse={spc.get('mouse',0)})")
            else:
                print(f"  Fold {i+1}: train={len(tr)}, val={len(vl)}")

        sampler = TPESampler(seed=args.optuna_seed, n_startup_trials=10)
        study = optuna.create_study(
            study_name=args.model_tag,
            direction="maximize",
            sampler=sampler,
            storage=storage,
            load_if_exists=True,
        )

        # Warm-start the TPE search with a standard XGBoost configuration
        if len(study.trials) == 0:
            study.enqueue_trial({
                "max_depth":        6,
                "learning_rate":    0.05,
                "subsample":        0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 3,
                "reg_alpha":        1e-4,
                "reg_lambda":       1.0,
                "gamma":            1e-4,
            })

        objective = make_objective(cv_feat, args.max_estimators,
                                   args.early_stopping_rounds, args.n_jobs)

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

    print(f"\n[Final Eval] {args.n_seeds} seeds × held-out test ...")
    final_evaluation(
        best_hp=best_hp,
        splits_dir=args.splits_dir,
        output_dir=output_dir,
        n_seeds=args.n_seeds,
        max_est=args.max_estimators,
        esr=args.early_stopping_rounds,
        n_jobs=args.n_jobs,
        radius=args.morgan_radius,
        n_bits=args.morgan_bits,
    )


if __name__ == "__main__":
    main()
