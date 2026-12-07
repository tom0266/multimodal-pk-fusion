"""Build the external test set from the bibliographic export.

Transforms, aggregation and standardisation are exactly those of transforms.py,
identical to the internal set. Route and species are parsed from the file names;
units are declared per row and a row whose unit differs from the expected one
aborts the run rather than being silently miscomputed.

Output: data/external/external.csv
"""
import argparse
import re
import sys
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).parent))
from transforms import (TARGETS, transform_value, standardize_smiles, build_wide,
                    apply_mw_filter, select_one_species)

# Defaults; override on the command line.
RAW = Path("data/raw/external")           # bibliographic export, not redistributable
INT = Path("data/internal")               # internal set, for the Tanimoto comparison
OUT = Path("data/external")

# filename prefix -> (target, expected unit)
FILE2TGT = {"IV_AUC": ("AUC_iv", "ug*h/mL"), "PO_AUC": ("AUC_po", "ug*h/mL"),
            "IV_Cmax": ("Cmax_iv", "ug/mL"), "PO_Cmax": ("Cmax_po", "ug/mL"),
            "IV_CL": ("CL", "mL/min/kg"), "IV_Vss": ("Vss", "L/kg"),
            "IV_t1_2": ("t12_iv", "h"), "PO_t1_2": ("t12_po", "h"),
            "PO_F": ("F", "%")}
# Tmax is not one of the nine endpoints and is not read.
DOSE_NORM_TGT = {"AUC_iv", "AUC_po", "Cmax_iv", "Cmax_po"}

IUPAC_HINT = re.compile(r"[\[\]]|\d+[,\-]\d|"
    r"(?:yl\b|yl[- ]|oxo|amino|methyl|ethyl|phenyl|carbox|hydroxy|amide|carbonitrile|"
    r"pyridin|pyrimidin|piperidin|piperazin|azol|indol|benzo|chloro|fluoro|bromo|sulfon|"
    r"acetyl|tetrahydro|dihydro|morpholin|quinolin|triazin|naphthalen|propan|butan)", re.I)


def name_class(n):
    """Classify a compound name as trivial, development code, or IUPAC."""
    s = str(n).strip()
    if s in ("", "nan"):
        return "unknown"
    has_digit = bool(re.search(r"\d", s))
    systematic = bool(IUPAC_HINT.search(s))
    if len(s) >= 25 and systematic:
        return "iupac"
    if has_digit:
        return "code"
    if systematic and len(s) >= 15:
        return "iupac"
    return "trivial"


def endpoint_filter(df, tgt):
    """Keep terminal-elimination half-lives only."""
    if tgt not in ("t12_iv", "t12_po"):
        return df, 0
    op = df["orig Parameter"].astype(str)
    drop = op.str.contains("appearance|alpha|beta|distribution", case=False, na=False)
    return df[~drop], int(drop.sum())


def main():
    global RAW, INT, OUT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW,
                        help="bibliographic export directory (not redistributable)")
    parser.add_argument("--internal", type=Path, default=INT,
                        help="internal set, used for the Tanimoto comparison")
    parser.add_argument("--outdir", type=Path, default=OUT,
                        help="where the built external set is written")
    args = parser.parse_args()
    RAW, INT, OUT = args.raw, args.internal, args.outdir

    log = []
    def P(s):
        print(s); log.append(str(s))

    P(f"source: {RAW}")
    recs, names, n_ep, unit_bad = [], {}, 0, []

    for f in sorted(glob.glob(str(RAW / "*.csv"))):
        stem = Path(f).stem                      # e.g. IV_AUC_rat
        m = re.match(r"^(.*)_(rat|mouse)$", stem)
        if not m:
            P(f"  [skip] filename does not match the expected pattern: {stem}")
            continue
        prefix, sp = m.group(1), m.group(2)      # route and species come from the filename
        if prefix not in FILE2TGT:
            continue                              # endpoint not used
        tgt, want_unit = FILE2TGT[prefix]

        d = pd.read_csv(f, encoding="utf-8-sig")
        d, nd = endpoint_filter(d, tgt); n_ep += nd

        # record unit mismatches instead of miscomputing silently
        u = d["unit"].astype(str).str.strip()
        bad = u[(u != want_unit) & (u != "nan")].unique()
        if len(bad):
            unit_bad.append((stem, want_unit, list(bad)))
        if tgt in DOSE_NORM_TGT:
            du = d["dose_unit"].astype(str).str.strip()
            dbad = du[(du != "mg/kg") & (du != "nan")].unique()
            if len(dbad):
                unit_bad.append((stem + " [dose]", "mg/kg", list(dbad)))

        std = d["SMILES"].map(standardize_smiles)
        dose = pd.to_numeric(d["dose"], errors="coerce")
        val = [transform_value(tgt, pd.to_numeric(v, errors="coerce"), dz)
               for v, dz in zip(d["value"], dose)]
        recs.append(pd.DataFrame({"std_smiles": std.values, "species": sp,
                                  "target": tgt, "value": val}))
        for s, n in zip(std.values, d["Name"].values):
            if s and pd.notna(n) and s not in names:
                names[s] = n

    if unit_bad:
        P("\n[!] unexpected units:")
        for stem, want, got in unit_bad:
            P(f"    {stem}: expected {want}, found {got}")
        raise SystemExit("aborted on unit mismatch")

    R = pd.concat(recs, ignore_index=True).dropna(subset=["std_smiles"])
    P(f"[1] source CSVs -> {R['value'].notna().sum()} valid records "
      f"({n_ep} half-life records excluded), units verified")

    wide = build_wide(R)
    P(f"[2] geometric-mean aggregation -> {len(wide)} structure-species rows")

    wide, n_both = select_one_species(wide)
    P(f"[3] one row per structure: {n_both} measured in both species -> {len(wide)} rows")

    wide, n_mw = apply_mw_filter(wide)
    P(f"[4] dropped {n_mw} above 750 Da -> {len(wide)} rows")

    intern = pd.concat([pd.read_csv(INT / "seed_1/train.csv"), pd.read_csv(INT / "seed_1/val.csv"),
                        pd.read_csv(INT / "test.csv")], ignore_index=True)
    iset = set(intern["SMILES"])
    dup = wide["std_smiles"].isin(iset)
    wide = wide[~dup].reset_index(drop=True)
    P(f"[5] removed {int(dup.sum())} structures also present internally -> {len(wide)} rows")

    wide["name"] = wide["std_smiles"].map(names)
    wide["name_class"] = wide["name"].map(name_class)
    def fp(s):
        m = Chem.MolFromSmiles(str(s))
        return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None
    fk = [x for x in (fp(s) for s in intern["SMILES"]) if x is not None]
    wide["tanimoto_to_internal"] = [max(DataStructs.BulkTanimotoSimilarity(q, fk)) if q else np.nan
                                    for q in (fp(s) for s in wide["std_smiles"])]
    P(f"[6] name_class {wide['name_class'].value_counts().to_dict()}")
    P(f"    median Tanimoto to internal {wide['tanimoto_to_internal'].median():.3f}")

    wide["ID"] = [f"ext_{sp}_{i:05d}" for i, sp in enumerate(wide["species"])]
    out = wide[["std_smiles"] + TARGETS + ["ID", "species", "name", "name_class",
                                           "tanimoto_to_internal"]].rename(columns={"std_smiles": "SMILES"})
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "external.csv", index=False)

    P(f"\n[7] wrote {len(out)} rows (rat {int((out.species=='rat').sum())}, "
      f"mouse {int((out.species=='mouse').sum())}) → {OUT/'external.csv'}")

    P("\n[8] checks")
    P(f"    salts remaining: {sum('.' in s for s in out['SMILES'])} (expected 0)")
    P(f"    overlap with internal: {len(set(out['SMILES']) & iset)} (expected 0)")
    P(f"\n    {'target':9s} {'n':>6s} {'min':>8s} {'median':>8s} {'max':>8s}  {'within internal?':>17s}")
    for t in TARGETS:
        v = out[t].dropna(); iv = intern[t].dropna()
        if len(v) == 0:
            P(f"    {t:9s} {0:>6d}   (no labels)"); continue
        inside = "yes" if (v.min() >= iv.min() - 1e-9 and v.max() <= iv.max() + 1e-9) else "partly outside"
        P(f"    {t:9s} {len(v):>6d} {v.min():>8.3f} {v.median():>8.3f} {v.max():>8.3f}  {inside:>17s}")

    log_dir = OUT.parent.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "build_external.log").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main()
