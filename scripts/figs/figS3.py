"""Fig. S3 | Regime classifier, feature sets and learner benchmark.

a ROC curves of the regime classifier with all 121 features and with 12 genera (locked nested leave-one-study-out), inset:
reliability; b R2, regime AUC and coverage of the 90% sets for three feature sets; c 25 learners and stacking variants.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve, roc_auc_score
import figkit_ad as K

STEM = "FigS3_learners"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
LOCK = {k: os.path.join(K.RES, d) for k, d in
        [("AGG", "locked_v1_AGG"), ("THERMO", "locked_v1_THERMO"), ("ARC16S", "locked_v1_ARC16S"),
         ("country", "locked_v1_AGG_out-country_in-study"), ("continent", "locked_v1_AGG_out-continent_in-country")]}
PRED = pd.read_csv(os.path.join(LOCK["AGG"], "loso_predictions.csv"))
LEARN = pd.read_csv(os.path.join(K.RES, "reg_temp_C_AGG_tf", "learner_metrics_with_gap.csv"))
ABL = pd.read_csv(os.path.join(K.RES, "reg_temp_C_AGG_tf", "ablation_stacking.csv"))
FAMILY_COL = {"ML": K.PAL[4], "Transfer function": K.PAL[6], "Mixture": K.PAL[2]}
FSET_COL = {"AGG": K.PAL[2], "THERMO": K.ROLE["MAG"], "ARC16S": K.ROLE["ARC"]}
FSET_LAB = {"AGG": "All groups (121)", "THERMO": "+ MAGs (516)", "ARC16S": "12 genera (24)"}


def regime_of(y):
    return np.where(y > 45, "Thermophilic", np.where(y <= 25, "Psychrophilic", "Mesophilic"))


def sel_row(key):
    p = pd.read_csv(os.path.join(LOCK[key], "point_model_gap.csv"))
    return p[p.config == "sel"].iloc[0]


def auc_of(key):
    return float(pd.read_csv(os.path.join(LOCK[key], "regime_gate_metrics.csv"), index_col=0).iloc[:, 0]["AUC_gate2"])


def auc_ci_by_study(key, nboot=1000, seed=0):
    d = pd.read_csv(os.path.join(LOCK[key], "loso_predictions.csv"))
    z = (d.y > 45).astype(int).values
    p = d.p_thermo_2.values
    st = d.study.values
    us = np.unique(st)
    idx = {u: np.where(st == u)[0] for u in us}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nboot):
        i = np.concatenate([idx[u] for u in rng.choice(us, len(us))])
        if 0 < z[i].sum() < len(i):
            out.append(roc_auc_score(z[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- c: gate ROC with reliability inset
def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    handles = []
    for key, lab in [("AGG", "121 features"), ("ARC16S", "12 genera")]:
        d = pd.read_csv(os.path.join(LOCK[key], "loso_predictions.csv"))
        z = (d.y > 45).astype(int)
        fpr, tpr, _ = roc_curve(z, d.p_thermo_2)
        c = FSET_COL[key]
        ax.plot(fpr, tpr, color=K.edge(c) if key == "AGG" else c, lw=2.4 if key == "AGG" else 2.0,
                ls="-" if key == "AGG" else (0, (5, 2)), zorder=3 if key == "AGG" else 4)
        handles.append(Line2D([], [], color=K.edge(c) if key == "AGG" else c, lw=2.2,
                              ls="-" if key == "AGG" else (0, (5, 2)), label=f"{lab}, AUC {auc_of(key):.3f}"))
    ax.plot([0, 1], [0, 1], color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0, 1.01)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")

    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.2), handlelength=2.0)
    K.style(ax)
    # reliability inset (all views)
    ins = ax.inset_axes([0.55, 0.19, 0.40, 0.36])
    p = PRED.p_thermo_2.values
    z = (PRED.y > 45).astype(int).values
    bins = np.linspace(0, 1, 6)
    idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    xs = [p[idx == b].mean() for b in range(len(bins) - 1) if (idx == b).sum() >= 5]
    ys = [z[idx == b].mean() for b in range(len(bins) - 1) if (idx == b).sum() >= 5]
    ins.plot([0, 1], [0, 1], color=K.MUTED, lw=0.9, ls=(0, (3, 2)))
    ins.plot(xs, ys, "-o", color=K.edge(FSET_COL["AGG"]), mfc=FSET_COL["AGG"], mec=K.edge(FSET_COL["AGG"]),
             ms=5, lw=1.3)
    ins.set_xlim(0, 1)
    ins.set_ylim(0, 1)
    ins.set_xticks([0, 1])
    ins.set_yticks([0, 1])
    ins.set_xlabel("Predicted", labelpad=1)
    ins.set_ylabel("Observed", labelpad=1)
    K.style(ins)
    ins.tick_params(length=3.5, pad=2)


# ---------------------------------------------------------------- d: feature-set ladder
def draw_b(fig, ss):
    g = ss.subgridspec(1, 3, width_ratios=[1.0, 0.85, 1.25], wspace=0.38)
    keys = ["AGG", "THERMO", "ARC16S"]
    ys = np.arange(len(keys))[::-1]
    axes = [fig.add_subplot(g[i]) for i in range(3)]
    for y, k in zip(ys, keys):
        c = FSET_COL[k]
        r = sel_row(k)
        axes[0].plot([r.R2_CI_lo, r.R2_CI_hi], [y, y], color=K.edge(c), lw=2.0, zorder=2)
        axes[0].plot(r.outer_R2, y, "o", ms=10, mfc=c, mec=K.edge(c), mew=1.0, zorder=3)
        lo, hi = auc_ci_by_study(k)
        axes[1].plot([lo, hi], [y, y], color=K.edge(c), lw=2.0, zorder=2)
        axes[1].plot(auc_of(k), y, "D", ms=9, mfc=c, mec=K.edge(c), mew=1.0, zorder=3)
        cs = pd.read_csv(os.path.join(LOCK[k], "conformal_summary_alpha010.csv")).set_index("variant")
        axes[2].plot(cs.loc["INT", "coverage"], y + 0.13, "s", ms=8.5, mfc="white", mec=K.edge(c), mew=1.5, zorder=3)
        axes[2].plot(cs.loc["MIX2-H", "coverage"], y - 0.13, "o", ms=9, mfc=c, mec=K.edge(c), mew=1.0, zorder=3)
    axes[2].axvline(0.90, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    specs = [((0.32, 0.88), [0.4, 0.8], "R²"), ((0.875, 1.012), [0.9, 1.0], "AUC"),
             ((0.84, 0.93), [0.85, 0.90], "Coverage")]
    for i, (ax, (lim, ticks, lab)) in enumerate(zip(axes, specs)):
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([(f"{t:.2f}" if lab == "Coverage" else f"{t:.1f}") for t in ticks])
        ax.set_xlabel(lab)
        ax.set_ylim(-0.6, len(keys) - 0.4)
        K.style(ax, y=(i == 0))
        if i == 0:
            ax.set_yticks(ys)
            ax.set_yticklabels([FSET_LAB[k] for k in keys])
        else:
            ax.set_yticks([])
    handles = [Line2D([], [], marker="s", ls="", ms=8.5, mfc="white", mec=K.INK, mew=1.4, label="Interval"),
               Line2D([], [], marker="o", ls="", ms=9, mfc=K.MUTED, mec=K.INK, label="Two-regime, scaled")]
    axes[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, handletextpad=0.3,
                   columnspacing=0.9)


# ---------------------------------------------------------------- e: 25 learners + stacking ablation
ABL_LAB = {"Proposed (study-OOF stack, all)": "Stack, study folds",
           "Conventional (random-OOF stack, all)": "Stack, random folds",
           "w/o transfer functions": "Stack, no transfer functions",
           "ML learners only (study-OOF)": "Stack, ML only",
           "Transfer functions only": "Stack, transfer functions",
           "Simple average (all)": "Average of 25",
           "Best single (inner study-CV)": "Best by study CV",
           "Best single (inner random-CV)": "Best by random CV"}


def draw_c(fig, ss):
    g = ss.subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.95)
    ax = fig.add_subplot(g[0])
    d = LEARN.sort_values("R2")
    y = np.arange(len(d))
    for yi, (_, r) in zip(y, d.iterrows()):
        fam = "Transfer function" if r.family == "Transfer function" else ("Mixture" if r.family == "Mixture" else "ML")
        c = K.PAL[7] if r.learner == "LightGBM" else FAMILY_COL[fam]
        ax.plot([max(r.R2_lo, -0.3), r.R2_hi], [yi, yi], color=K.edge(c), lw=1.3, zorder=2)
        ax.plot(r.R2, yi, "o", ms=7.5 if r.learner == "LightGBM" else 6, mfc=c, mec=K.edge(c), mew=0.9, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(d.learner.replace(K.LEARNER_NAME).values, fontsize=K.FONT)
    ax.set_xlim(-0.3, 0.85)
    ax.set_xticks([0, 0.4, 0.8])
    ax.set_xlabel("R² in withheld studies")
    ax.set_ylim(-0.8, len(d) - 0.2)
    K.style(ax)
    handles = [Line2D([], [], marker="o", ls="", ms=6.5, mfc=FAMILY_COL[k], mec=K.edge(FAMILY_COL[k]), label=lab)
               for k, lab in [("ML", "ML"), ("Transfer function", "Transfer function"), ("Mixture", "Mixture")]]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.2,
              labelspacing=0.25, borderaxespad=0.1)
    # ablation: ΔR² vs best single learner (LightGBM)
    bx = fig.add_subplot(g[1])
    ref = float(LEARN.loc[LEARN.learner == "LightGBM", "R2"].iloc[0])
    a = ABL[ABL.variant.isin(ABL_LAB)].copy()
    a["delta"] = a.R2 - ref
    a = a.sort_values("delta")
    yb = np.arange(len(a))
    c = K.PAL[6]
    bx.barh(yb, a.delta, height=0.62, color=c, edgecolor=K.edge(c), lw=0.8)
    bx.axvline(0, color=K.INK, lw=1.2)
    bx.set_yticks(yb)
    bx.set_yticklabels([ABL_LAB[v] for v in a.variant])
    bx.set_xlim(-0.16, 0.02)
    bx.set_xticks([-0.15, -0.1, -0.05, 0])
    bx.set_xticklabels(["−0.15", "−0.10", "−0.05", "0"])
    bx.set_xlabel("ΔR² vs LightGBM")
    bx.set_ylim(-0.7, len(a) - 0.3)
    K.style(bx)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c}
SIZES = {"a": (4.4, 5.0), "b": (6.4, 4.2), "c": (10.5, 6.4)}


def main():
    K.setup()
    fig = plt.figure(figsize=(13.0, 11.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[4.6, 6.6], hspace=0.13, left=0.035, right=0.99, top=0.985, bottom=0.01)
    r1 = gs[0].subgridspec(1, 2, width_ratios=[0.8, 1.35], wspace=0.18)
    K.draw_panel(fig, r1[0], "a", draw_a)
    K.draw_panel(fig, r1[1], "b", draw_b)
    K.draw_panel(fig, gs[1], "c", draw_c)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS3.py", "")
    print("Fig. S3 written to", OUT)


if __name__ == "__main__":
    main()
