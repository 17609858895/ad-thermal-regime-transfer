"""Fig. S10 | Study fingerprint does not explain transfer loss (negative result).

a per-feature study fingerprint (R2_study - R2_temp) against the univariate transfer gap (random 5-fold R2 minus
leave-one-study-out R2) for 516 features, coloured by view; b per-view medians of the two quantities; c within-view
Spearman correlation with a feature-bootstrap 95% interval. Source: scripts/12_fingerprint_vs_signal.py
(results/fingerprint/).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, rankdata
import figkit_ad as K

STEM = "FigS10_study_fingerprint"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
FP = pd.read_csv(os.path.join(K.RES, "fingerprint", "feature_fingerprint.csv"))
VS = pd.read_csv(os.path.join(K.RES, "fingerprint", "view_summary.csv"))
VCOL = {"ARC": K.ROLE["ARC"], "ARCRAW": K.ROLE["ARC"], "FUN": K.ROLE["FUN"], "DIV": K.ROLE["DIV"],
        "FAM": K.ROLE["FAM"], "MAG": K.ROLE["MAG"]}
VNAME = {"ARC": "Archaea (CLR)", "ARCRAW": "Archaea (log %)", "FUN": "Functions", "DIV": "Diversity",
         "FAM": "MAG families", "MAG": "MAGs"}
ORDER = ["MAG", "FAM", "FUN", "ARC", "ARCRAW", "DIV"]          # plotting order (largest view first, at the back)
RHO, PVAL = spearmanr(FP.excess, FP.gap)


def _mfc(v):
    return "white" if v == "ARCRAW" else VCOL[v]


# ---------------------------------------------------------------- a: fingerprint vs transfer gap
def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    for v in ORDER:
        d = FP[FP.view == v]
        small = v == "MAG"
        ax.scatter(d.excess, d.gap, s=20 if small else 46, c=_mfc(v), edgecolors=K.edge(VCOL[v]),
                   linewidths=0.5 if small else 0.9, alpha=0.75 if small else 1.0, zorder=2 if small else 3,
                   label=f"{VNAME[v]} ({len(d)})")
    ax.text(0.98, 0.97, f"Spearman ρ = {RHO:.2f}\nP = {PVAL:.2f}, n = {len(FP)}", transform=ax.transAxes,
            ha="right", va="top")
    ax.set_xlim(-0.12, 0.95)
    ax.set_ylim(0, 0.92)
    ax.set_xlabel("Study fingerprint (R$^2_{study}$ − R$^2_{temp}$)")
    ax.set_ylabel("Transfer gap (random − withheld-study R$^2$)")
    hs = [Line2D([], [], marker="o", ls="none", ms=7.5, mfc=_mfc(v), mec=K.edge(VCOL[v]), mew=0.9,
                 label=f"{VNAME[v]} ({(FP.view == v).sum()})") for v in ["ARC", "ARCRAW", "FUN", "DIV", "FAM", "MAG"]]
    ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.2,
              columnspacing=0.9, labelspacing=0.35)
    K.style(ax)


# ---------------------------------------------------------------- b: per-view medians
def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    d = VS.set_index("view").loc[["DIV", "FUN", "ARC", "FAM", "ARCRAW", "MAG"]][::-1]
    y = np.arange(len(d))
    for yi, (v, r) in zip(y, d.iterrows()):
        ax.plot([r.median_gap, r.median_excess], [yi, yi], color=K.LIGHT, lw=2.4, zorder=1, solid_capstyle="round")
        ax.plot(r.median_excess, yi, "o", ms=9, mfc=_mfc(v), mec=K.edge(VCOL[v]), mew=1.0, zorder=3)
        ax.plot(r.median_gap, yi, "D", ms=8, mfc=_mfc(v), mec=K.edge(VCOL[v]), mew=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([VNAME[v] for v in d.index])
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlim(0.15, 0.5)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Median across features")
    hs = [Line2D([], [], marker="o", ls="none", ms=9, mfc=K.MUTED, mec=K.INK, mew=1.0, label="Fingerprint"),
          Line2D([], [], marker="D", ls="none", ms=8, mfc=K.MUTED, mec=K.INK, mew=1.0, label="Transfer gap")]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.2,
              columnspacing=1.0)
    K.style(ax)


# ---------------------------------------------------------------- c: within-view correlation
def _boot_rho(x, y, n=2000, seed=0):
    """Feature-bootstrap percentile interval of Spearman rho (vectorised; no BLAS calls)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    rx, ry = rankdata(x[idx], axis=1), rankdata(y[idx], axis=1)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    den = np.sqrt((rx * rx).sum(1) * (ry * ry).sum(1))
    r = np.where(den > 0, (rx * ry).sum(1) / np.where(den > 0, den, 1), np.nan)
    return np.nanpercentile(r, [2.5, 97.5])


def _rho_table():
    rows = []
    for v in ["DIV", "FUN", "ARC", "FAM", "ARCRAW", "MAG"]:
        d = FP[FP.view == v]
        lo, hi = _boot_rho(d.excess.values, d.gap.values)
        rows.append(dict(view=v, rho=spearmanr(d.excess, d.gap).statistic, lo=lo, hi=hi, n=len(d)))
    lo, hi = _boot_rho(FP.excess.values, FP.gap.values)
    rows.append(dict(view="ALL", rho=RHO, lo=lo, hi=hi, n=len(FP)))
    return pd.DataFrame(rows)


RT = _rho_table()


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    d = RT[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    for yi, r in zip(y, d.itertuples()):
        col = K.INK if r.view == "ALL" else VCOL[r.view]
        mfc = K.MUTED if r.view == "ALL" else _mfc(r.view)
        ax.hlines(yi, max(r.lo, -1), min(r.hi, 1), color=K.edge(col) if r.view != "ALL" else K.INK, lw=1.8, zorder=2)
        ax.plot(r.rho, yi, "o", ms=9, mfc=mfc, mec=K.edge(col) if r.view != "ALL" else K.INK, mew=1.0, zorder=3)
        ax.text(1.06, yi, f"{r.n}", va="center", ha="left", transform=ax.get_yaxis_transform())
    ax.text(1.06, len(d) - 0.35, "n", va="bottom", ha="left", transform=ax.get_yaxis_transform())
    ax.axvline(0, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.axhline(0.5, color=K.LIGHT, lw=1.0, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(["All features" if v == "ALL" else VNAME[v] for v in d.view])
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("Spearman ρ (fingerprint vs gap)")
    K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c}
SIZES = {"a": (6.8, 6.4), "b": (5.6, 3.6), "c": (5.6, 3.8)}


def main():
    K.setup()
    fig = plt.figure(figsize=(13.0, 7.6))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 1.05], hspace=0.2, wspace=0.6,
                          left=0.035, right=0.99, top=0.985, bottom=0.01)
    K.draw_panel(fig, gs[:, :6], "a", draw_a)
    K.draw_panel(fig, gs[0, 6:], "b", draw_b)
    K.draw_panel(fig, gs[1, 6:], "c", draw_c)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS10.py",
                       "Source: results/fingerprint/ (scripts/12_fingerprint_vs_signal.py). Panel c intervals are "
                       "feature-bootstrap 95% percentile intervals (resampling features within a view).")
    RT.to_csv(os.path.join(OUT, STEM + "_within_view_rho.csv"), index=False)
    print("Fig. S10 written to", OUT, f"rho={RHO:.3f}")


if __name__ == "__main__":
    main()
