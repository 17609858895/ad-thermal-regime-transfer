"""Fig. S6 | Thermal-regime classifiers under leave-one-study-out validation.

a balanced accuracy and ROC AUC of the 20 base learners and five ensembles (results/clf_thermo_bin_AGG/,
scripts/04_stack_conformal_clf.py; 278 mesophilic or thermophilic samples, 38 studies); b conformal class sets at
nominal 90%: sample-calibrated (random inner folds), study-calibrated and study-weighted calibration; c per-study
coverage of the class sets (point area = samples in the study).
Per-learner probabilities were not stored, so ROC curves of single learners are not drawn (plan deviation).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import figkit_ad as K

STEM = "FigS6_regime_classifiers"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
D = os.path.join(K.RES, "clf_thermo_bin_AGG")
PERF = pd.read_csv(os.path.join(D, "loso_performance.csv"))
CP = pd.read_csv(os.path.join(D, "conformal_coverage.csv")).set_index("method")
PRED = pd.read_csv(os.path.join(D, "loso_predictions.csv"))

ENS = {"sel_rnd": ("Best learner (random CV)", K.ROLE["random"]),
       "sel_grp": ("Best learner (study CV)", K.ROLE["study"]),
       "stack_rnd": ("Stack, random folds", K.ROLE["random"]),
       "stack_grp": ("Stack, study folds", K.ROLE["study"]),
       "avg_all": ("Average of 20", K.PAL[6])}
METH = [("rnd", "Sample-calibrated", K.ROLE["sample-calibrated"]),
        ("grp", "Study-calibrated", K.ROLE["study"]),
        ("grp_w", "Study-weighted", K.ROLE["study"])]


def _per_study():
    rows = []
    for m, _, _ in METH:
        cov = [isinstance(s, str) and y in s.split("|") for s, y in zip(PRED[f"set_{m}"], PRED["y"])]
        d = pd.DataFrame({"study": PRED.study, "cov": cov}).groupby("study")["cov"].agg(["mean", "size"])
        d["method"] = m
        rows.append(d.reset_index())
    return pd.concat(rows, ignore_index=True)


PS = _per_study()


# ---------------------------------------------------------------- a: learner benchmark
def draw_a(fig, ss):
    g = ss.subgridspec(1, 2, width_ratios=[1, 1], wspace=0.12)
    d = PERF.sort_values("BAcc").reset_index(drop=True)
    y = np.arange(len(d))
    names = [ENS[m][0] if m in ENS else K.LEARNER_NAME.get(m, m) for m in d.model]
    for j, (col_, xl, lim, ticks) in enumerate([("BAcc", "Balanced accuracy", (0.82, 0.925), [0.85, 0.90]),
                                                 ("AUC", "ROC AUC", (0.86, 1.0), [0.90, 0.95, 1.0])]):
        ax = fig.add_subplot(g[j])
        for yi, (m, v) in enumerate(zip(d.model, d[col_])):
            ens = m in ENS
            col = ENS[m][1] if ens else K.MUTED
            ax.hlines(yi, lim[0], v, color=K.edge(col) if ens else K.LIGHT, lw=1.6 if ens else 1.4, zorder=1)
            ax.plot(v, yi, "D" if ens else "o", ms=8 if ens else 7, mfc=col, mec=K.edge(col) if ens else K.INK,
                    mew=1.0, zorder=3)
        best = d[col_].max()
        ax.axvline(best, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_ylim(-0.7, len(d) - 0.3)
        ax.set_yticks(y)
        ax.set_yticklabels(names if j == 0 else [])
        ax.set_xlabel(xl)
        K.style(ax)
        if j == 1:
            ax.tick_params(axis="y", length=0)
        if j == 1:
            hs = [Line2D([], [], marker="o", ls="none", ms=7, mfc=K.MUTED, mec=K.INK, label="Base learner"),
                  Line2D([], [], marker="D", ls="none", ms=8, mfc=K.ROLE["random"], mec=K.edge(K.ROLE["random"]),
                         label="Random-CV ensemble"),
                  Line2D([], [], marker="D", ls="none", ms=8, mfc=K.ROLE["study"], mec=K.edge(K.ROLE["study"]),
                         label="Study-CV ensemble")]
            ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.2,
                      columnspacing=0.9, labelspacing=0.3)


# ---------------------------------------------------------------- b: conformal class-set summary
def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    metrics = [("coverage", "Coverage"), ("study_mean_coverage", "Study-mean\ncoverage"),
               ("singleton_rate", "Single-class\nsets"), ("frac_studies_below_80", "Studies with\ncoverage < 0.8")]
    x = np.arange(len(metrics))
    w = 0.26
    for j, (m, lab, col) in enumerate(METH):
        vals = [CP.loc[m, k] for k, _ in metrics]
        hatch = "///" if m == "grp_w" else None
        ax.bar(x + (j - 1) * w, vals, width=w * 0.92, color="white" if hatch else col, edgecolor=K.edge(col),
               lw=0.9, hatch=hatch, label=lab, zorder=2)
    ax.hlines(0.9, -0.45, 1.45, color=K.INK, lw=1.0, ls=(0, (4, 3)), zorder=3)
    ax.text(1.47, 0.9, "0.90", va="center", ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in metrics])
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Fraction")
    ax.set_xlim(-0.55, len(metrics) - 0.45)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=0.9,
              labelspacing=0.3)
    K.style(ax)


# ---------------------------------------------------------------- c: per-study coverage
def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    rng = np.random.default_rng(3)
    for j, (m, lab, col) in enumerate(METH):
        d = PS[PS.method == m]
        jit = rng.uniform(-0.22, 0.22, len(d))
        hatch = m == "grp_w"
        ax.scatter(j + jit, d["mean"], s=14 + 5.5 * d["size"], c="white" if hatch else col,
                   edgecolors=K.edge(col), linewidths=0.9, zorder=3)
        med = d["mean"].median()
        ax.hlines(med, j - 0.32, j + 0.32, color=K.INK, lw=2.0, zorder=4)
    ax.axhline(0.9, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.set_xticks(range(len(METH)))
    nb = [(PS[PS.method == m]["mean"] < 0.8).sum() for m, _, _ in METH]
    ax.set_xticklabels([f"{l}\n{b}/{PS.study.nunique()} < 0.8" for (_, l, _), b in zip(METH, nb)])
    ax.set_xlim(-0.55, len(METH) - 0.45)
    ax.set_ylim(-0.04, 1.06)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Study coverage")
    K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c}
SIZES = {"a": (6.8, 8.0), "b": (6.0, 3.9), "c": (6.0, 4.2)}


def main():
    K.setup()
    fig = plt.figure(figsize=(13.0, 9.0))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 1.08], hspace=0.16, wspace=0.6,
                          left=0.035, right=0.99, top=0.985, bottom=0.01)
    K.draw_panel(fig, gs[:, :6], "a", draw_a)
    K.draw_panel(fig, gs[0, 6:], "b", draw_b)
    K.draw_panel(fig, gs[1, 6:], "c", draw_c)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS6.py",
                       "Source: results/clf_thermo_bin_AGG/ (scripts/04_stack_conformal_clf.py). Class sets use the "
                       "stacked probabilities with the matching inner-CV scheme; empty sets count as not covered.")
    PS.to_csv(os.path.join(OUT, STEM + "_per_study_coverage.csv"), index=False)
    print("Fig. S6 written to", OUT)
    print(PS.groupby("method")["mean"].agg(["median", lambda s: (s < 0.8).sum(), "size"]))


if __name__ == "__main__":
    main()
