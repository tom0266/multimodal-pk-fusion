"""Build the internal training set from the restricted source workbook.

Rules come from transforms.py. The split of the previous release is inherited
rather than redrawn, so that leakage does not have to be re-verified; the 14
compounds that salt standardisation merges across splits are assigned to a
single split with priority test > val > train.

Output: data/internal/{test.csv, seed_{1,2,3}/{train,val}.csv,
        cv5_folds/fold_{0..4}/{train,val}.csv}
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from transforms import (TARGETS, transform_value, standardize_smiles, build_wide,
                    apply_mw_filter, select_one_species)

# Defaults; override on the command line.
XLSX = Path("data/raw/In-vivo-PK.xlsx")          # restricted source workbook
OLD = Path("data/legacy_split")                  # previous split, reused for fold assignment
OUT = Path("data/internal")

# (route, source column, target)
MAP = [("iv", "AUC (ug.h/mL)", "AUC_iv"), ("po", "AUC (ug.h/mL)", "AUC_po"),
       ("iv", "Cmax (ug/mL)", "Cmax_iv"), ("po", "Cmax (ug/mL)", "Cmax_po"),
       ("iv", "CL (mL/min/kg)", "CL"), ("iv", "Vss (L/kg)", "Vss"),
       ("iv", "T1/2 (h)", "t12_iv"), ("po", "T1/2 (h)", "t12_po"),
       ("po", "F (%)", "F")]


def main():
    global XLSX, OLD, OUT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=XLSX,
                        help="source workbook (restricted)")
    parser.add_argument("--legacy_split", type=Path, default=OLD,
                        help="split of the previous release, inherited rather than redrawn")
    parser.add_argument("--outdir", type=Path, default=OUT,
                        help="where the built splits are written")
    args = parser.parse_args()
    XLSX, OLD, OUT = args.raw, args.legacy_split, args.outdir

    log = []
    def P(s):
        print(s); log.append(str(s))

    x = pd.read_excel(XLSX, sheet_name="In vivo PK data (final)")
    x["route"] = x["Route (iv/po)"].astype(str).str.strip().str.lower()
    x["species"] = x["Animal sp."].astype(str).str.strip().str.lower()
    x["dose"] = pd.to_numeric(x["Dose (mg/kg)"], errors="coerce")
    P(f"[1] source workbook: {len(x)} rows")

    # standardise structures
    uniq = x["SMILES"].dropna().unique()
    std_map = {s: standardize_smiles(s) for s in uniq}
    x["std_smiles"] = x["SMILES"].map(std_map)
    n_fail = x["std_smiles"].isna().sum()
    n_salt = sum(1 for s, p in std_map.items() if p and "." in str(s))
    x = x.dropna(subset=["std_smiles", "species"])
    P(f"[2] standardisation: dropped {n_fail} rows that failed | {n_salt} structures desalted")
    P(f"    unique SMILES {len(uniq)} -> {x['std_smiles'].nunique()} after standardisation")

    # per-record transform
    recs = []
    for route, col, tgt in MAP:
        sub = x[(x["route"] == route) & x[col].notna()]
        vals = [transform_value(tgt, pd.to_numeric(v, errors="coerce"), d)
                for v, d in zip(sub[col], sub["dose"])]
        recs.append(pd.DataFrame({"std_smiles": sub["std_smiles"].values,
                                  "species": sub["species"].values,
                                  "target": tgt, "value": vals}))
    R = pd.concat(recs, ignore_index=True)
    P(f"[3] transform: {R['value'].notna().sum()} valid records")

    # aggregate replicates
    wide = build_wide(R)
    P(f"[4] geometric-mean aggregation -> {len(wide)} structure-species rows")

    # one row per structure, rat preferred
    wide, n_both = select_one_species(wide)
    P(f"[5] one row per structure: {n_both} measured in both species -> {len(wide)} rows")

    # molecular-weight filter
    wide, n_mw = apply_mw_filter(wide)
    P(f"[6] dropped {n_mw} above 750 Da -> {len(wide)} rows")

    # inherit the previous split
    old = []
    for name, f in [("test", "test.csv"), ("train", "seed_1/train.csv"), ("val", "seed_1/val.csv")]:
        d = pd.read_csv(OLD / f)[["SMILES", "species"]]
        d["split_seed1"] = name
        old.append(d)
    old = pd.concat(old, ignore_index=True)
    old["std_smiles"] = old["SMILES"].map(lambda s: std_map.get(s) or standardize_smiles(s))
    prio = {"test": 0, "val": 1, "train": 2}
    old["p"] = old["split_seed1"].map(prio)
    resolved = (old.dropna(subset=["std_smiles"]).sort_values("p")
                   .drop_duplicates("std_smiles", keep="first"))
    n_span = int((old.dropna(subset=["std_smiles"])
                    .groupby("std_smiles")["split_seed1"].nunique() > 1).sum())
    wide = wide.merge(resolved[["std_smiles", "split_seed1"]], on="std_smiles", how="left")
    P(f"[7] inherited split: {n_span} compounds spanning splits assigned by test>val>train")
    P(f"    {wide['split_seed1'].isna().sum()} unmatched rows assigned to train")
    wide["split_seed1"] = wide["split_seed1"].fillna("train")

    # reassign val for seeds 2 and 3 from the previous per-seed lists
    seed_split = {1: wide["split_seed1"].copy()}
    for sd in (2, 3):
        tr = pd.read_csv(OLD / f"seed_{sd}/train.csv")[["SMILES"]]
        vl = pd.read_csv(OLD / f"seed_{sd}/val.csv")[["SMILES"]]
        tr["s"] = "train"; vl["s"] = "val"
        o = pd.concat([vl, tr], ignore_index=True)   # val first
        o["std_smiles"] = o["SMILES"].map(lambda s: std_map.get(s) or standardize_smiles(s))
        o = o.dropna(subset=["std_smiles"]).drop_duplicates("std_smiles", keep="first")
        m = wide.merge(o[["std_smiles", "s"]], on="std_smiles", how="left")
        col = np.where(wide["split_seed1"] == "test", "test", m["s"].fillna("train"))
        seed_split[sd] = pd.Series(col, index=wide.index)

    # write
    OUT.mkdir(parents=True, exist_ok=True)
    wide["ID"] = [f"int_{sp}_{i:05d}" for i, sp in enumerate(wide["species"])]
    cols = ["std_smiles"] + TARGETS + ["ID", "species"]
    out = wide[cols].rename(columns={"std_smiles": "SMILES"})

    test = out[seed_split[1] == "test"].reset_index(drop=True)
    test.to_csv(OUT / "test.csv", index=False)
    P(f"\n[8] writing - test {len(test)} rows")
    for sd in (1, 2, 3):
        d = OUT / f"seed_{sd}"; d.mkdir(exist_ok=True)
        tr = out[seed_split[sd] == "train"].reset_index(drop=True)
        vl = out[seed_split[sd] == "val"].reset_index(drop=True)
        tr.to_csv(d / "train.csv", index=False); vl.to_csv(d / "val.csv", index=False)
        P(f"    seed_{sd}: train {len(tr)} / val {len(vl)}")

    # cv5_folds: KFold(seed=42) over the train+val pool
    from sklearn.model_selection import KFold
    pool = out[seed_split[1] != "test"].reset_index(drop=True)
    cv = OUT / "cv5_folds"; cv.mkdir(exist_ok=True)
    for i, (tr_i, vl_i) in enumerate(KFold(5, shuffle=True, random_state=42).split(pool)):
        d = cv / f"fold_{i}"; d.mkdir(exist_ok=True)
        pool.iloc[tr_i].to_csv(d / "train.csv", index=False)
        pool.iloc[vl_i].to_csv(d / "val.csv", index=False)
    P(f"    cv5_folds: {len(pool)} rows -> 5 folds")

    # checks
    P("\n[9] checks")
    P(f"    salts remaining: {sum('.' in s for s in out['SMILES'])} (expected 0)")
    P(f"    test/train overlap: {len(set(test['SMILES']) & set(out[seed_split[1]=='train']['SMILES']))} (expected 0)")
    P(f"    {'target':9s} {'n':>6s} {'min':>8s} {'median':>8s} {'max':>8s}")
    for t in TARGETS:
        v = out[t].dropna()
        P(f"    {t:9s} {len(v):>6d} {v.min():>8.3f} {v.median():>8.3f} {v.max():>8.3f}")
    log_dir = OUT.parent.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "build_internal.log").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main()
