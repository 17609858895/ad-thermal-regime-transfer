"""Fig. S7 | The psychrophilic boundary (locked nested leave-one-study-out, all aggregated views).

a residual (predicted - observed) against observed temperature; samples at <= 25 C lie on the line set by the lowest
prediction the model makes; b confusion matrix of the three-regime gate (<= 25, 25-45, > 45 C) on held-out studies;
c coverage of the 90 % sets for samples at <= 25 C and > 25 C, by set variant; d held-out studies that contain
<= 25 C samples: their own <= 25 C samples and the <= 25 C samples left for training when each is held out.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import figkit_ad as K

STEM = "FigS7_psychrophilic_boundary"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
R0 = os.path.join(K.RES, "locked_v1_AGG")
PRED = pd.read_csv(os.path.join(R0, "loso_predictions.csv"))
SUMM = pd.read_csv(os.path.join(R0, "conformal_summary_alpha010.csv")).set_index("variant")
REG = ["Psychrophilic", "Mesophilic", "Thermophilic"]
REG_LAB = {"Psychrophilic": "≤ 25 °C", "Mesophilic": "25–45 °C", "Thermophilic": "> 45 °C"}
VAR_ORDER = ["INT-rnd", "MIX2-rnd", "INT", "INT-H", "MIX2", "MIX2-H", "MIX3", "MIX3-H", "SEL"]
VAR_LAB = {"INT-rnd": "Interval, by sample", "MIX2-rnd": "Two-regime, by sample", "INT": "Interval", "INT-H": "Interval, scaled", "MIX2": "Two-regime",
           "MIX2-H": "Two-regime, scaled", "MIX3": "Three-regime", "MIX3-H": "Three-regime, scaled", "SEL": "Selected per fold"}


def regime_of(y):
    return np.where(y > 45, "Thermophilic", np.where(y <= 25, "Psychrophilic", "Mesophilic"))


# ---------------------------------------------------------------- a: residual vs observed
def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    y, p = PRED.y.values, PRED.point_sel.values
    reg = regime_of(y)
    floor = p.min()
    ax.axvspan(9, 25, color=K.ROLE["Psychrophilic"], alpha=0.10, lw=0, zorder=0)
    xx = np.array([9, 72])
    ax.plot(xx, floor - xx, color=K.MUTED, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0, color=K.INK, lw=1.0, zorder=1)
    for r in REG:
        m = reg == r
        c = K.ROLE[r]
        ax.scatter(y[m], p[m] - y[m], s=28, facecolor=c, edgecolor=K.edge(c), lw=0.7, zorder=3, label=REG_LAB[r])
    ax.text(57.0, -21.5, f"lowest prediction\n{floor:.1f} °C", color=K.MUTED, ha="left", va="center",
            linespacing=1.2)
    ax.set_xlim(9, 72)
    ax.set_ylim(-30, 25)
    ax.set_xticks([10, 25, 45, 70])
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_xlabel("Reported temperature (°C)")
    ax.set_ylabel("Predicted − reported (°C)")
    ax.legend(loc="lower left", handletextpad=0.1, labelspacing=0.25, borderaxespad=0.1, markerscale=1.3)
    K.style(ax)


# ---------------------------------------------------------------- b: three-regime confusion matrix
def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    obs = pd.Categorical(regime_of(PRED.y.values), categories=REG)
    prd = pd.Categorical(np.array(REG)[PRED[["p_low_3", "p_meso_3", "p_thermo_3"]].values.argmax(1)],
                         categories=REG)
    cm = pd.crosstab(obs, prd, dropna=False).reindex(index=REG, columns=REG, fill_value=0).values
    frac = cm / cm.sum(1, keepdims=True)
    ax.imshow(frac, cmap=K.SEQ_PURPLE, vmin=0, vmax=1.0, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{frac[i, j]:.0%}", ha="center", va="center", linespacing=1.15,
                    color=K.INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels([REG_LAB[r] for r in REG])
    ax.set_yticks(range(3))
    ax.set_yticklabels([REG_LAB[r] for r in REG])
    acc = np.trace(cm) / cm.sum()
    ax.set_xlabel(f"Predicted regime (accuracy {acc:.2f})")
    ax.set_ylabel("Reported")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


# ---------------------------------------------------------------- c: coverage by temperature band
def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    rows = np.arange(len(VAR_ORDER))[::-1]
    lo_c, hi_c = K.ROLE["Psychrophilic"], K.ROLE["Mesophilic"]
    for yi, v in zip(rows, VAR_ORDER):
        a, b = SUMM.loc[v, "coverage_y_le25"], SUMM.loc[v, "coverage_y_gt25"]
        ax.plot([a, b], [yi, yi], color=K.LIGHT, lw=2.4, zorder=1, solid_capstyle="round")
        ax.plot(b, yi, "o", ms=8.5, mfc=hi_c, mec=K.edge(hi_c), mew=0.9, zorder=3)
        ax.plot(a, yi, "o", ms=8.5, mfc=lo_c, mec=K.edge(lo_c), mew=0.9, zorder=3)
    ax.axvline(0.90, color=K.MUTED, lw=1.0, ls=(0, (2, 2)), zorder=0)
    ax.set_yticks(rows)
    ax.set_yticklabels([VAR_LAB.get(v, v) for v in VAR_ORDER])
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
    ax.set_ylim(-0.6, len(VAR_ORDER) - 0.4)
    ax.set_xlabel("Coverage of 90% sets")
    K.style(ax)
    handles = [Line2D([], [], marker="o", ls="", ms=8.5, mfc=lo_c, mec=K.edge(lo_c), label="≤ 25 °C (n = 36)"),
               Line2D([], [], marker="o", ls="", ms=8.5, mfc=hi_c, mec=K.edge(hi_c), label="> 25 °C (n = 252)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, handletextpad=0.2,
              columnspacing=1.0, borderaxespad=0.1)


# ---------------------------------------------------------------- d: training support for <= 25 C
def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    low = PRED[PRED.y <= 25]
    n_total = len(low)
    per = low.groupby("study").size().sort_values()
    rows = np.arange(len(per))
    c = K.ROLE["Psychrophilic"]
    test = per.values
    train = n_total - test
    ax.barh(rows + 0.19, train, height=0.36, color=c, edgecolor=K.edge(c), lw=0.8, zorder=2,
            label="Left for training")
    ax.barh(rows - 0.19, test, height=0.36, color="white", edgecolor=K.edge(c), lw=1.2, hatch="////", zorder=2,
            label="In withheld study")
    for yi, a, b in zip(rows, train, test):
        ax.text(a + 0.6, yi + 0.19, str(a), va="center", ha="left")
        ax.text(b + 0.6, yi - 0.19, str(b), va="center", ha="left")
    ax.set_yticks(rows)
    ax.set_yticklabels([s.replace("_", " ") for s in per.index])
    ax.set_xlim(0, 40)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_ylim(-0.6, len(per) - 0.3)
    ax.set_xlabel("Samples at ≤ 25 °C")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.32), ncol=2, handlelength=1.2, handletextpad=0.4,
              columnspacing=1.0, borderaxespad=0.1)
    K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d}
SIZES = {"a": (7.6, 4.6), "b": (5.0, 4.6), "c": (6.4, 5.2), "d": (6.0, 3.6)}


def main():
    K.setup()
    fig = plt.figure(figsize=(13.0, 10.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.16, left=0.035, right=0.99, top=0.985,
                          bottom=0.01)
    r1 = gs[0].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.22)
    r2 = gs[1].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.26)
    K.draw_panel(fig, r1[0], "a", draw_a)
    K.draw_panel(fig, r1[1], "b", draw_b)
    K.draw_panel(fig, r2[0], "c", draw_c)
    K.draw_panel(fig, r2[1], "d", draw_d)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS7.py",
                       "All panels read the locked nested leave-one-study-out run with all aggregated views "
                       "(results/locked_v1_AGG): point_sel and three-regime gate probabilities from "
                       "loso_predictions.csv, coverage from conformal_summary_alpha010.csv.")
    print("Fig. S7 written to", OUT)


if __name__ == "__main__":
    main()
