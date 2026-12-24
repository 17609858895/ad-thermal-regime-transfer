"""Fig. S5 | Regularisation does not close the train-transfer gap.

a training, inner study-grouped CV and held-out-study R² of the four LightGBM configurations (C0-C3) and the
inner-selected model (locked nested leave-one-study-out, all aggregated views); b training R² against held-out-study R²
for 25 learners (exploratory benchmark, study-bootstrap 95% intervals); c point configuration chosen by the inner
study-grouped CV in each of 37 outer folds.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figkit_ad as K

STEM = "FigS5_regularisation_gap"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
R0 = os.path.join(K.RES, "locked_v1_AGG")
GAP = pd.read_csv(os.path.join(R0, "point_model_gap.csv")).set_index("config")
FOLDS = pd.read_csv(os.path.join(R0, "fold_choices.csv"))
LEARN = pd.read_csv(os.path.join(K.RES, "reg_temp_C_AGG_tf", "learner_metrics_with_gap.csv"))
CONF = ["C0_default", "C1_reg", "C2_strong", "C3_extra"]
CONF_LAB = {"C0_default": "Default", "C1_reg": "Regularised", "C2_strong": "Strongly regularised",
            "C3_extra": "Extra-trees splits"}
CONF_COL = {"C0_default": K.PAL[2], "C1_reg": K.PAL[3], "C2_strong": K.PAL[4], "C3_extra": K.PAL[7]}
CONF_MK = {"C0_default": "o", "C1_reg": "s", "C2_strong": "^", "C3_extra": "D"}
FAMILY_COL = {"ML": K.PAL[4], "Transfer function": K.PAL[6], "Mixture": K.PAL[2]}   # as Fig. 3e


# ---------------------------------------------------------------- a: slope chart
def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    xs = [0, 1, 2]
    for cf in CONF:
        r = GAP.loc[cf]
        c = CONF_COL[cf]
        vals = [r.train_R2, r.inner_study_R2, r.outer_R2]
        ax.plot(xs, vals, color=K.edge(c), lw=1.5, zorder=2)
        ax.plot(xs, vals, CONF_MK[cf], ls="none", ms=8.5, mfc=c, mec=K.edge(c), mew=1.0, zorder=3,
                label=CONF_LAB[cf])
    sel = GAP.loc["sel"]
    ax.plot([2.22, 2.22], [sel.R2_CI_lo, sel.R2_CI_hi], color=K.INK, lw=1.6, zorder=2)
    ax.plot(2.22, sel.outer_R2, "D", ms=10, mfc="white", mec=K.INK, mew=1.5, zorder=3)
    ax.text(2.33, sel.outer_R2, f"inner-selected\n{sel.outer_R2:.2f}", ha="left", va="center", linespacing=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Training", "Inner\nstudy CV", "Withheld\nstudy"], linespacing=1.15)
    ax.set_xlim(-0.25, 2.95)
    ax.set_ylim(0.45, 1.02)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("R²")
    ax.legend(loc="lower left", handletextpad=0.3, labelspacing=0.25, borderaxespad=0.1)
    K.style(ax)


# ---------------------------------------------------------------- b: 25 learners, train vs held-out R²
def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    lo = -0.35
    for _, r in LEARN.iterrows():
        c = K.PAL[7] if r.learner == "LightGBM" else FAMILY_COL[r.family]
        ax.plot([r.train_R2, r.train_R2], [max(r.R2_lo, lo), r.R2_hi], color=K.edge(c), lw=1.1, alpha=0.8,
                zorder=2)
        ax.plot(r.train_R2, r.R2, "o", ms=8.5 if r.learner == "LightGBM" else 7, mfc=c, mec=K.edge(c), mew=0.9,
                zorder=5 if r.learner == "LightGBM" else 3)
    xx = np.array([0.55, 1.03])
    ax.plot(xx, xx, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.plot(xx, xx - 0.3, color=K.MUTED, lw=1.0, ls=(0, (1, 2)), zorder=1)
    ax.text(0.585, 0.585 - 0.3 - 0.035, "gap 0.3", color=K.MUTED, ha="left", va="top", rotation=0)
    r = LEARN[LEARN.learner == "LightGBM"].iloc[0]
    ax.annotate("LightGBM", xy=(r.train_R2, r.R2), xytext=(0.962, 0.85), ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=K.INK, lw=0.9, shrinkA=2, shrinkB=5))
    ax.set_xlim(0.55, 1.03)
    ax.set_ylim(lo, 1.0)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(["0.6", "0.7", "0.8", "0.9", "1"])
    ax.set_yticks([-0.2, 0.2, 0.6, 1.0])
    ax.set_xlabel("Training R²")
    ax.set_ylabel("R² in withheld studies")
    handles = [Line2D([], [], marker="o", ls="", ms=7, mfc=FAMILY_COL[k], mec=K.edge(FAMILY_COL[k]), label=lab_)
               for k, lab_ in [("ML", "ML"), ("Transfer function", "Transfer function"), ("Mixture", "Mixture")]]
    ax.legend(handles=handles, loc="upper left", handletextpad=0.2, labelspacing=0.25, borderaxespad=0.1)
    K.style(ax)


# ---------------------------------------------------------------- c: inner selection per fold
def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    cnt = FOLDS.config_sel.value_counts().reindex(CONF, fill_value=0)
    rows = np.arange(len(CONF))[::-1]
    for yi, cf in zip(rows, CONF):
        c = CONF_COL[cf]
        ax.barh(yi, cnt[cf], height=0.62, color=c, edgecolor=K.edge(c), lw=0.8, zorder=2)
        ax.text(cnt[cf] + 0.5, yi, str(int(cnt[cf])), va="center", ha="left")
    ax.set_yticks(rows)
    ax.set_yticklabels([CONF_LAB[c] for c in CONF])
    ax.set_xlim(0, 26)
    ax.set_xticks([0, 10, 20])
    ax.set_ylim(-0.6, len(CONF) - 0.4)
    ax.set_xlabel("Outer folds")
    K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c}
SIZES = {"a": (5.2, 4.8), "b": (4.8, 4.8), "c": (4.2, 3.4)}


def main():
    K.setup()
    fig = plt.figure(figsize=(13.0, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 0.78], wspace=0.30, left=0.035, right=0.99, top=0.97,
                          bottom=0.03)
    K.draw_panel(fig, gs[0], "a", draw_a)
    K.draw_panel(fig, gs[1], "b", draw_b)
    K.draw_panel(fig, gs[2], "c", draw_c)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS5.py",
                       "Panels a and c read the locked run (results/locked_v1_AGG: point_model_gap.csv, "
                       "fold_choices.csv). Panel b reads the exploratory 25-learner benchmark "
                       "(results/reg_temp_C_AGG_tf/learner_metrics_with_gap.csv); lower interval ends below -0.35 "
                       "are cut at the axis.")
    print("Fig. S5 written to", OUT)


if __name__ == "__main__":
    main()
