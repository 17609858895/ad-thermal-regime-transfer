"""Deployment v1 (protocol/DEPLOYMENT_v1_recovery.md): recover unreported temperatures with the locked procedure.

Imports scripts/11_locked_nested_loso.py unchanged (AGG) and runs its one_fold() once, with all 288 labelled samples as
training data and the unlabelled samples appended as the held-out unit "UNREPORTED" (their y is a placeholder that only
enters the unused coverage columns).
Usage: python -E -P scripts/17_recover_unreported_locked.py
"""
import sys
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = [sys.argv[0], "AGG"]
spec = importlib.util.spec_from_file_location("locked", HERE / "11_locked_nested_loso.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

import numpy as np
import pandas as pd

OUT = L.RES / "recovery_locked"
OUT.mkdir(parents=True, exist_ok=True)
UNIT = "UNREPORTED"

unl = ~L.ok
Xu = L.X_all.values[unl].astype(float)
mu = L.meta.loc[unl].reset_index(drop=True)
n_lab = len(L.y)
# append the unlabelled samples as one held-out unit; training rows are untouched
L.X = np.vstack([L.X, Xu])
L.y = np.r_[L.y, np.full(len(Xu), 35.0)]                 # placeholder, never used for fitting
L.g = np.r_[L.g, mu["study"].values]
L.samples = np.r_[L.samples, mu["sample"].values]
L.g_out = np.r_[L.g_out, np.full(len(Xu), UNIT, dtype=object)]
L.g_in = np.r_[L.g_in, np.full(len(Xu), UNIT, dtype=object)]
assert (L.g_out == UNIT).sum() == len(Xu) and (L.g_out[:n_lab] != UNIT).all()

pred, rows, fold, inner = L.one_fold(UNIT)
sets = pd.DataFrame([r for r in rows if r["alpha"] == L.ALPHA]).explode(
    ["study", "sample", "y", "covered", "size", "nseg", "set_str"])
sets = sets[["variant", "sample", "size", "nseg", "set_str"]]
sel_variant = fold[f"sel_a{L.ALPHA:.2f}"]


def regime_of(set_str):
    segs = [tuple(map(float, s.split("-"))) for s in set_str.split("; ") if s]
    lo = any(a <= L.T_HI for a, b in segs)
    hi = any(b > L.T_HI for a, b in segs)
    return "Thermophilic" if hi and not lo else ("Mesophilic/psychrophilic" if lo and not hi else "Both regimes")


wide = pred[["sample", "study", "point_sel", "config_sel", "p_thermo_2"]].copy()
for v, tag in [("MIX2-H", "MIX2H"), ("INT", "INT"), ("SEL", "SEL")]:
    s = sets[sets.variant == v].set_index("sample")
    wide[f"set90_{tag}"] = wide["sample"].map(s["set_str"])
    wide[f"width_{tag}"] = wide["sample"].map(s["size"]).astype(float)
    wide[f"set_regime_{tag}"] = wide[f"set90_{tag}"].map(regime_of)
wide["SEL_variant"] = sel_variant
lit = {"Calusinska_2016": "Mesophilic", "Ruiz-Sanchez_2018": "Mesophilic"}
wide["independent_label"] = wide["study"].map(lit).fillna("none")
wide = wide.merge(mu[["sample", "country", "reactor", "temp_regime"]].rename(columns={"temp_regime": "reported_text"}),
                  on="sample", how="left")
wide.to_csv(OUT / "recovered_temperatures_locked.csv", index=False)
pd.Series(fold).to_csv(OUT / "deployment_fold_choices.csv")

chk = wide[wide.independent_label != "none"]
summary = dict(n_unreported=len(wide), n_checked=len(chk), point_config=fold["config_sel"], SEL_variant=sel_variant,
               gate_correct=int((chk.p_thermo_2 < 0.5).sum()),
               set_meso_only_MIX2H=int((chk.set_regime_MIX2H == "Mesophilic/psychrophilic").sum()),
               set_includes_meso_MIX2H=int((chk.set_regime_MIX2H != "Thermophilic").sum()),
               mean_width_MIX2H=float(wide.width_MIX2H.mean()), mean_width_INT=float(wide.width_INT.mean()))
pd.Series(summary).to_csv(OUT / "recovery_summary.csv")

# labelled samples outside their locked LOSO MIX2-H set
P = pd.read_csv(L.RES / "locked_v1_AGG" / "per_sample_sets_alpha010.csv")
out = P[(P.variant == "MIX2-H") & (~P.covered.astype(bool))][["sample", "study", "y", "set_str", "size"]]
out.to_csv(OUT / "labelled_outside_MIX2H_set.csv", index=False)

pd.set_option("display.width", 250)
print(pd.Series(summary).to_string())
print(wide[["sample", "p_thermo_2", "point_sel", "set90_MIX2H", "set_regime_MIX2H", "set90_SEL", "independent_label"]]
      .round(3).to_string(index=False))
print(f"\nlabelled outside locked MIX2-H LOSO set: {len(out)} of {(P.variant == 'MIX2-H').sum()}")
print(out.groupby("study").size().sort_values(ascending=False).to_string())
