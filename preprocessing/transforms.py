"""Preprocessing rules shared by the internal and external PK datasets.

Both datasets pass through exactly these rules, so this module is the single source.

Following Obrezanova et al. 2022 (Mol Pharm) sections 2.1.2-2.1.3: per-target
floors, exclusion above 750 Da, and dose normalisation. Replicates are aggregated
as a geometric mean, the field standard for PK parameters. Structures are
standardised with Cleanup + FragmentParent, which strips salts and counterions
but does not neutralise, so 175 of the final 12,244 structures (1.43%) keep a
net charge.

Two deliberate departures from that paper:
  [D1] t12 is log10-transformed where the paper applies no transformation. The
       reason is reproducibility (seed sd 0.057 -> 0.012), not accuracy.
  [D2] F is normalised by the definition of bioavailability (fraction = F/100)
       rather than by the dataset maximum, and records above 100% are dropped,
       since absolute bioavailability cannot exceed unity. The logit and its
       lower clip of 0.01 follow the paper; the upper clip of 0.99 is a
       symmetric epsilon guard.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

TARGETS = ["AUC_iv", "AUC_po", "Cmax_iv", "Cmax_po", "CL", "Vss", "t12_iv", "t12_po", "F"]

# Floors from Obrezanova section 2.1.3, in log space
AMIN = {"AUC_iv": -4.0, "AUC_po": -4.0, "Cmax_iv": -4.0, "Cmax_po": -5.0,
        "CL": -0.5, "Vss": -2.0}
DOSE_NORM = {"AUC_iv", "AUC_po", "Cmax_iv", "Cmax_po"}   # divided by dose
LOG10_ONLY = {"t12_iv", "t12_po"}                        # log10 only, no floor
MW_MAX = 750.0                                            # §2.1.2
F_MAX = 100.0                                             # [D2] definition of bioavailability
F_CLIP_LO, F_CLIP_HI = 0.01, 0.99                         # lower clip from the paper, upper is a symmetric guard
SPECIES_PRIORITY = ["rat", "mouse"]                       # rat wins when a structure has both


# ────────────────────────── structure standardisation ──────────────────────────
def standardize_smiles(smi):
    """Canonical SMILES of the parent molecule, with salts and counterions removed."""
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        m = rdMolStandardize.Cleanup(m)
        m = rdMolStandardize.FragmentParent(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def mol_weight(smi):
    m = Chem.MolFromSmiles(str(smi))
    return Descriptors.MolWt(m) if m is not None else np.nan


# ────────────────────────── target transforms ──────────────────────────
def transform_value(target, raw, dose=None):
    """Convert one record to the training space.

    Boundary handling:
      raw < 0         -> NaN, physically impossible
      raw == 0        -> the floor, which section 2.1.3 introduces precisely
                         "to be able to include zero values in the analysis".
                         Targets without a floor (t12) become NaN.
      dose missing/0  -> NaN, for the dose-normalised targets
      F > 100%        -> NaN, absolute bioavailability cannot exceed unity
      F               -> clipped to [0.01, 0.99], then logit
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return np.nan
    if raw < 0:
        return np.nan
    amin = AMIN.get(target)

    if target == "F":
        if raw > F_MAX:                     # [D2] absolute F cannot exceed 100%
            return np.nan
        p = min(max(raw / F_MAX, F_CLIP_LO), F_CLIP_HI)
        return float(np.log10(p / (1 - p)))

    if target in DOSE_NORM:
        if dose is None or (isinstance(dose, float) and np.isnan(dose)) or dose <= 0:
            return np.nan
        if raw == 0:
            return float(amin) if amin is not None else np.nan
        v = np.log10(raw / dose)
    else:                                   # CL, Vss, t12
        if raw == 0:
            return float(amin) if amin is not None else np.nan
        v = np.log10(raw)
    return float(max(v, amin)) if amin is not None else float(v)


def aggregate_geometric(values):
    """Arithmetic mean in log space, i.e. the geometric mean of the raw values."""
    v = [x for x in values if x is not None and not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan


def build_wide(records):
    """Pivot long records into one row per structure and species, aggregating replicates."""
    piv = (records.dropna(subset=["value"])
                  .groupby(["std_smiles", "species", "target"])["value"]
                  .apply(lambda s: aggregate_geometric(s.values))
                  .unstack("target"))
    for t in TARGETS:
        if t not in piv.columns:
            piv[t] = np.nan
    return piv[TARGETS].reset_index()


def select_one_species(df, smiles_col="std_smiles"):
    """Keep one row per structure, preferring rat.

    The model does not take species as an input, so the same structure under two
    species would give contradictory supervision.
    """
    order = {s: i for i, s in enumerate(SPECIES_PRIORITY)}
    d = df.copy()
    d["_p"] = d["species"].map(order).fillna(99)
    n_both = int((d.groupby(smiles_col)["species"].nunique() > 1).sum())
    d = d.sort_values("_p").drop_duplicates(smiles_col, keep="first").drop(columns="_p")
    return d.reset_index(drop=True), n_both


def apply_mw_filter(df, smiles_col="std_smiles"):
    """Drop structures above 750 Da (section 2.1.2)."""
    mw = df[smiles_col].apply(mol_weight)
    keep = mw <= MW_MAX
    return df[keep].reset_index(drop=True), int((~keep).sum())
