"""Fig. S4 | MAG-level sensitivity of the thermometer (locked nested leave-one-study-out).

a held-out-study R² of each point configuration (C0-C3) and of the inner-selected model for three feature sets
(all aggregated views, + 395 MAG abundances, 12 archaeal genera); b coverage vs mean set width over alpha
(0.05-0.30) for the interval (INT) and heteroscedastic regime-mixture (MIX2-H) sets; c per-sample absolute error with
and without MAG features; d per-study change in MAE when MAG features are added (37 withheld studies).
All numbers come from results/locked_v1_{AGG,THERMO,ARC16S}; no model is refitted here.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import figkit_ad as K

STEM = "FigS4_MAG_sensitivity"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
KEYS = ["AGG", "THERMO", "ARC16S"]
LOCK = {k: os.path.join(K.RES, f"locked_v1_{k}") for k in KEYS}
FSET_COL = {"AGG": K.PAL[2], "THERMO": K.ROLE["MAG"], "ARC16S": K.ROLE["ARC"]}   # same as Fig. 3d
FSET_LAB = {"AGG": "All groups (121)", "THERMO": "+ MAGs (516)", "ARC16S": "12 genera (24)"}
CONF = ["C0_default", "C1_reg", "C2_strong", "C3_extra", "sel"]
CONF_LAB = {"C0_default": "Default", "C1_reg": "Regularised", "C2_strong": "Strongly regularised",
            "C3_extra": "Extra-trees splits", "sel": "Inner-selected"}
ALPHA = 0.10

GAP = {k: pd.read_csv(os.path.join(LOCK[k], "point_model_gap.csv")).set_index("config") for k in KEYS}
CURVE = {k: pd.read_csv(os.path.join(LOCK[k], "coverage_size_curve.csv")) for k in KEYS}
PRED = {k: pd.read_csv(os.path.join(LOCK[k], "loso_predictions.csv")) for k in KEYS}
M = PRED["AGG"].merge(PRED["THERMO"], on=["sample", "study", "y"], suffixes=("_a", "_t"))
M["ea"] = (M.point_sel_a - M.y).abs()
M["et"] = (M.point_sel_t - M.y).abs()


def regime_of(y):
    return np.where(y > 45, "Thermophilic", np.where(y <= 25, "Psychrophilic", "Mesophilic"))


# ---------------------------------------------------------------- a: R² by point configuration
def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    rows = np.arange(len(CONF))[::-1]
    off = {"AGG": 0.24, "THERMO": 0.0, "ARC16S": -0.24}
    for k in KEYS:
        c = FSET_COL[k]
        g = GAP[k]
        for yi, cf in zip(rows, CONF):
            r = g.loc[cf]
            y = yi + off[k]
            ax.plot([r.R2_CI_lo, r.R2_CI_hi], [y, y], color=K.edge(c), lw=1.8, zorder=2)
            ax.plot(r.outer_R2, y, "D" if cf == "sel" else "o", ms=9 if cf == "sel" else 7.5, mfc=c,
                    mec=K.edge(c), mew=1.0, zorder=3)
    ax.axhspan(-0.5, 0.5, color=K.LIGHT, alpha=0.35, lw=0, zorder=0)
    ax.set_yticks(rows)
    ax.set_yticklabels([CONF_LAB[c] for c in CONF])
    ax.set_ylim(-0.55, len(CONF) - 0.45)
    ax.set_xlim(0.38, 0.84)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("R² in withheld studies")
    K.style(ax)
    handles = [Line2D([], [], marker="o", ls="-", lw=1.8, ms=7.5, color=K.edge(FSET_COL[k]), mfc=FSET_COL[k],
                      mec=K.edge(FSET_COL[k]), label=FSET_LAB[k]) for k in KEYS]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, handlelength=1.4,
              handletextpad=0.4, columnspacing=1.0, borderaxespad=0.1)


# ---------------------------------------------------------------- b: coverage-width curves
def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    for k in KEYS:
        c = FSET_COL[k]
        for v, ls, m in [("INT", (0, (4, 2)), "s"), ("MIX2-H", "-", "o")]:
            d = CURVE[k][CURVE[k].variant == v].sort_values("alpha")
            ax.plot(d.mean_size_C, d.coverage, ls=ls, color=K.edge(c), lw=1.5, zorder=2)
            ax.plot(d.mean_size_C, d.coverage, m, ls="none", ms=5.5, mfc=c if v == "MIX2-H" else "white",
                    mec=K.edge(c), mew=1.0, zorder=3)
            a = d[np.isclose(d.alpha, ALPHA)]
            ax.plot(a.mean_size_C, a.coverage, m, ms=10, mfc=c if v == "MIX2-H" else "white", mec=K.INK,
                    mew=1.3, zorder=4)
    ax.axhline(0.90, color=K.MUTED, ls=(0, (2, 2)), lw=1.0, zorder=0)
    ax.text(5.6, 0.894, "nominal 0.90", color=K.MUTED, va="top", ha="left")
    ax.set_xlim(5, 32)
    ax.set_ylim(0.62, 1.0)
    ax.set_xticks([10, 20, 30])
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Mean set width (°C)")
    ax.set_ylabel("Coverage")
    K.style(ax)
    handles = [Line2D([], [], marker="s", ls=(0, (4, 2)), lw=1.5, ms=6.5, color=K.INK, mfc="white", mec=K.INK,
                      label="Interval"),
               Line2D([], [], marker="o", ls="-", lw=1.5, ms=6.5, color=K.INK, mfc=K.MUTED, mec=K.INK,
                      label="Two-regime, scaled")]
    leg = ax.legend(handles=handles, loc="lower right", handlelength=2.0, handletextpad=0.4, labelspacing=0.3,
                    borderaxespad=0.2)
    ax.add_artist(leg)
    fh = [Patch(facecolor=FSET_COL[k], edgecolor=K.edge(FSET_COL[k]), label=FSET_LAB[k]) for k in KEYS]
    ax.legend(handles=fh, loc="upper left", handlelength=1.0, handletextpad=0.4, labelspacing=0.25,
              borderaxespad=0.1)


# ---------------------------------------------------------------- c: per-sample absolute error
def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    reg = regime_of(M.y.values)
    for r in ["Psychrophilic", "Mesophilic", "Thermophilic"]:
        m = reg == r
        c = K.ROLE[r]
        ax.scatter(M.ea[m], M.et[m], s=26, facecolor=c, edgecolor=K.edge(c), lw=0.6, zorder=3, label=K.regime_label(r))
    ax.plot([0, 32], [0, 32], color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    better = (M.et < M.ea).mean()
    ax.text(0.97, 0.04, f"MAE {M.ea.mean():.2f} → {M.et.mean():.2f} °C\nlower with MAGs: {better:.0%}",
            transform=ax.transAxes, ha="right", va="bottom", linespacing=1.35)
    ax.set_xlim(-0.5, 30)
    ax.set_ylim(-0.5, 30)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel("|Error|, 121 features (°C)")
    ax.set_ylabel("|Error|, + MAGs (°C)")
    ax.legend(loc="upper left", handletextpad=0.1, labelspacing=0.25, borderaxespad=0.1, markerscale=1.3)
    K.style(ax)


# ---------------------------------------------------------------- d: per-study MAE change
def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    s = M.groupby("study")[["ea", "et"]].mean()
    s["d"] = s.et - s.ea
    s = s.sort_values("d")
    x = np.arange(len(s))
    cols = [FSET_COL["THERMO"] if v < 0 else FSET_COL["AGG"] for v in s.d]
    ax.bar(x, s.d, width=0.72, color=cols, edgecolor=[K.edge(c) for c in cols], lw=0.7, zorder=2)
    ax.axhline(0, color=K.INK, lw=1.0, zorder=3)
    n_neg = int((s.d < 0).sum())
    ax.text(0.02, 0.96, f"{n_neg} of {len(s)} studies lower with MAGs", transform=ax.transAxes, ha="left",
            va="top")
    ax.set_xlim(-0.8, len(s) - 0.2)
    ax.set_ylim(-4, 4)
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xticks([])
    ax.set_xlabel("Withheld study (ordered)")
    ax.set_ylabel("ΔMAE, + MAGs (°C)")
    K.style(ax)
    ax.spines["bottom"].set_visible(False)
    handles = [Patch(facecolor=FSET_COL["THERMO"], edgecolor=K.edge(FSET_COL["THERMO"]), label="Lower with MAGs"),
               Patch(facecolor=FSET_COL["AGG"], edgecolor=K.edge(FSET_COL["AGG"]), label="Higher with MAGs")]
    ax.legend(handles=handles, loc="lower right", handlelength=1.0, handletextpad=0.4, labelspacing=0.25,
              borderaxespad=0.1)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d}
SIZES = {"a": (7.4, 4.8), "b": (5.4, 4.8), "c": (5.0, 4.8), "d": (7.6, 4.8)}


def main():
    K.setup()
    fig = plt.figure(figsize=(13.0, 10.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.16, left=0.035, right=0.99, top=0.985,
                          bottom=0.01)
    r1 = gs[0].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.24)
    r2 = gs[1].subgridspec(1, 2, width_ratios=[0.95, 1.4], wspace=0.24)
    K.draw_panel(fig, r1[0], "a", draw_a)
    K.draw_panel(fig, r1[1], "b", draw_b)
    K.draw_panel(fig, r2[0], "c", draw_c)
    K.draw_panel(fig, r2[1], "d", draw_d)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS4.py",
                       "All panels read the locked nested leave-one-study-out runs (results/locked_v1_AGG, "
                       "results/locked_v1_THERMO, results/locked_v1_ARC16S). R² intervals: study-bootstrap 95% "
                       "intervals stored in point_model_gap.csv.")
    print("Fig. S4 written to", OUT)


if __name__ == "__main__":
    main()
