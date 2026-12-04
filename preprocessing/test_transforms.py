"""Boundary-condition unit tests for transform_value."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from transforms import transform_value

CASES = [
    # (target, raw, dose, expected, description)
    ("CL",      0.0,   None, -0.5,   "zero maps to the floor, so it is kept"),
    ("CL",      -1.0,  None, np.nan, "negative is impossible"),
    ("CL",      np.nan,None, np.nan, "missing"),
    ("CL",      0.1,   None, -0.5,   "below the floor is clamped to it"),
    ("CL",      10.0,  None, 1.0,    "ordinary value"),
    ("Vss",     0.0,   None, -2.0,   "0 → floor"),
    ("t12_iv",  0.0,   None, np.nan, "no floor, so zero cannot be logged"),
    ("t12_iv",  10.0,  None, 1.0,    "ordinary value"),
    ("AUC_iv",  100.0, 10.0, 1.0,    "dose-normalised"),
    ("AUC_iv",  100.0, None, np.nan, "dose missing"),
    ("AUC_iv",  100.0, 0.0,  np.nan, "dose 0 → NaN"),
    ("AUC_iv",  0.0,   10.0, -4.0,   "0 → floor"),
    ("Cmax_po", 0.0,   10.0, -5.0,   "Cmax_po floor is -5"),
    ("F",       0.0,   None, -1.9956,"F=0 clips to the lower bound rather than being dropped"),
    ("F",       1.0,   None, -1.9956,"F=1% sits exactly on the lower bound"),
    ("F",       50.0,  None,  0.0000,"[D2] a fraction of 0.5 is logit 0"),
    ("F",       10.0,  None, -0.9542,"ordinary value"),
    ("F",       99.0,  None,  1.9956,"F=99% clips to the upper bound"),
    ("F",       100.0, None,  1.9956,"F=100%, complete absorption"),
    ("F",       100.1, None, np.nan, "[D2] above 100% is outside the domain of absolute F"),
    ("F",       160.0, None, np.nan, "[D2] the old normalisation ceiling is now excluded too"),
    ("F",       2014.6,None, np.nan, "[D2] largest outlier in the source data"),
    ("F",       -1.0,  None, np.nan, "negative is impossible"),
]

if __name__ == "__main__":
    ok = fail = 0
    print(f"{'target':8s} {'raw':>8s} {'dose':>6s} {'expected':>9s} {'actual':>9s}  description")
    for tgt, raw, dose, exp, desc in CASES:
        got = transform_value(tgt, raw, dose)
        good = (np.isnan(exp) and np.isnan(got)) or (not np.isnan(exp) and abs(got - exp) < 1e-3)
        ok, fail = (ok + 1, fail) if good else (ok, fail + 1)
        mark = "✓" if good else "✗ FAIL"
        ds = "—" if dose is None else f"{dose:.1f}"
        print(f"{tgt:8s} {raw:>8.2f} {ds:>6s} {exp:>9.4f} {got:>9.4f}  {mark} {desc}")
    print(f"\npassed {ok} / failed {fail}")
    sys.exit(1 if fail else 0)
