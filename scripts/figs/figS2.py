"""Fig. S2 | Full transferability scan.

a, b score of every process variable x learner x feature set under random 5-fold (a) and leave-one-study-out (b)
validation (R² for continuous variables, balanced accuracy for classes; colour, skill above baseline as in Fig. 2c);
c transfer loss (random minus leave-one-study-out skill) by feature set across variables and learners.
Source: results/00_quick_scan/quick_scan.csv (exploratory scan, scripts/02_quick_scan.py).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import figkit_ad as K

STEM = "FigS2_variable_scan"
OUT = os.path.join(K.FIGDIR, "SI", STEM)

QS = pd.read_csv(os.path.join(K.RES, "00_quick_scan", "quick_scan.csv"))
QS = pd.concat([QS[QS.cv == "random"],
                pd.read_csv(os.path.join(K.RES, "00_quick_scan", "scan_leave_one_study_out.csv")).assign(cv="LSO")])
QS = pd.concat([QS, pd.read_csv(os.path.join(K.RES, "00_quick_scan", "two_class_regime.csv")).replace({"cv": {"LOSO": "LSO"}})])
QS["score"] = np.where(QS["R2"].notna(), QS["R2"], QS["BAcc"])
TARGETS = [("temp_C", "Temperature", "reg", None), ("log_HRT", "HRT", "reg", None), ("pH", "pH", "reg", None),
           ("NH4_gL", "Ammonium", "reg", None), ("regime2", "Thermal regime", "clf", 1 / 2),
           ("scale", "Scale", "clf", 1 / 2), ("reactor", "Reactor type", "clf", 1 / 3),
           ("feed6", "Feedstock", "clf", 1 / 6)]
VIEWS = [("ARC", "Archaea"), ("FUN", "Function"), ("FAM", "Families"), ("DIV", "Diversity"),
         ("ARC+FUN+DIV", "No families"), ("ALL(+FAM)", "All four"), ("ALL(+MAG)", "+ MAGs")]
MODEL_NAME = {"Ridge": "Ridge", "Logit": "Logistic", "RF": "Random forest", "ET": "Extra trees", "LGBM": "LightGBM"}
CMAP = LinearSegmentedColormap.from_list("pal_blue_white_purple", [K.PAL[1], "#FFFFFF", K.PAL[7]])
NORM = TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=0.8)


def skill(v, kind, chance):
    return v if kind == "reg" else (v - chance) / (1 - chance)


def rows():
    out = []
    for t, name, kind, chance in TARGETS:
        models = [m for m in ["Ridge", "Logit", "RF", "ET", "LGBM"] if ((QS.target == t) & (QS.model == m)).any()]
        for m in models:
            out.append((t, name, kind, chance, m))
    return out


ROWS = rows()


def matrix(cv):
    V = np.full((len(ROWS), len(VIEWS)), np.nan)
    for i, (t, _, _, _, m) in enumerate(ROWS):
        for j, (v, _) in enumerate(VIEWS):
            d = QS[(QS.target == t) & (QS.model == m) & (QS.features == v) & (QS.cv == cv)]
            if len(d):
                V[i, j] = d["score"].iloc[0]
    S = np.array([[skill(V[i, j], ROWS[i][2], ROWS[i][3]) for j in range(len(VIEWS))] for i in range(len(ROWS))])
    return V, S


def _heat(fig, ss, cv, labels):
    g = ss.subgridspec(2, 1, height_ratios=[16, 0.28], hspace=0.07)
    ax = fig.add_subplot(g[0])
    V, S = matrix(cv)
    im = ax.imshow(np.clip(S, -0.5, 0.8), cmap=CMAP, norm=NORM, aspect="auto", interpolation="nearest")
    for i in range(len(ROWS)):
        for j in range(len(VIEWS)):
            if np.isfinite(V[i, j]):
                ax.text(j, i, (f"{V[i, j]:.1f}" if V[i, j] <= -10 else f"{V[i, j]:.2f}").replace("-", "−"), ha="center", va="center", fontsize=K.DENSE,
                        gid="dense")
    for j in range(1, len(VIEWS)):
        ax.axvline(j - 0.5, color="white", lw=1.0)
    for i in range(1, len(ROWS)):
        same = ROWS[i][0] == ROWS[i - 1][0]
        ax.axhline(i - 0.5, color="white" if same else K.INK, lw=1.0 if same else 1.3)
    ax.set_xticks(range(len(VIEWS)))
    ax.set_xticklabels([n for _, n in VIEWS], rotation=90, ha="center", va="bottom")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([MODEL_NAME[r[4]] for r in ROWS] if labels else [])
    K.style(ax)
    for s in ["left", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, top=False, labeltop=True, bottom=False, labelbottom=False)
    ax.tick_params(axis="y", length=0)
    if labels:                                   # variable names as a bracketed outer label
        tr = ax.get_yaxis_transform()
        for t, name, kind, chance in TARGETS:
            idx = [i for i, r in enumerate(ROWS) if r[0] == t]
            y0, y1 = min(idx) - 0.38, max(idx) + 0.38
            ax.plot([-0.415, -0.44, -0.44, -0.415], [y0, y0, y1, y1], color=K.INK, lw=1.1, transform=tr,
                    clip_on=False)
            ax.text(-0.455, (y0 + y1) / 2, name.replace(" ", "\n"), ha="right", va="center", ma="center", rotation=90, transform=tr)
    cax = fig.add_subplot(g[1])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([-0.5, 0, 0.4, 0.8])
    cb.set_ticklabels(["−0.5", "0", "0.4", "0.8"])
    cb.outline.set_linewidth(0.8)
    cax.tick_params(length=4, width=1.0)
    cax.set_xlabel("Skill above baseline", labelpad=4)
    return ax


def draw_a(fig, ss):
    _heat(fig, ss, "random", labels=True)


def draw_b(fig, ss):
    _heat(fig, ss, "LSO", labels=False)


DRAW = {"a": draw_a, "b": draw_b}
SIZES = {"a": (5.2, 10.4), "b": (4.3, 10.4)}


def main():
    K.setup()
    fig = plt.figure(figsize=(9.3, 10.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.95, 3.8], wspace=0.05, left=0.035, right=0.99, top=0.985,
                          bottom=0.02)
    K.draw_panel(fig, gs[0, 0], "a", draw_a)
    K.draw_panel(fig, gs[0, 1], "b", draw_b)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS2.py",
                       "Scan of scripts/02_quick_scan.py (random split) and 02b_scan_leave_one_study_out.py (one study per fold). Classification skill "
                       "rescales balanced accuracy so that chance is 0 and perfect is 1.")
    print("Fig. S2 written to", OUT)


if __name__ == "__main__":
    main()
