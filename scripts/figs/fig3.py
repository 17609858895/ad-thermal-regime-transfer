"""Fig. 3 | The transferable signal is the thermal regime, not the temperature value.

a model layout (feature groups -> temperature model / regime classifier with regime-specific models -> calibration -> set);
b observed vs predicted temperature (locked nested leave-one-study-out) with residual densities; c correlation between
observed and predicted temperature over the full range and inside each regime; d temperature R2 and mean absolute error of the regression model
and of a two-value rule (called regime -> training median of that regime) at three held-out levels; e regime AUC and balanced
accuracy of five classifiers at the same levels.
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

STEM = "Fig3_thermometer"
OUT = os.path.join(K.FIGDIR, STEM)
LOCK = {k: os.path.join(K.RES, d) for k, d in
        [("AGG", "locked_v1_AGG"), ("THERMO", "locked_v1_THERMO"), ("ARC16S", "locked_v1_ARC16S"),
         ("country", "locked_v1_AGG_out-country_in-study"), ("continent", "locked_v1_AGG_out-continent_in-country")]}
PRED = pd.read_csv(os.path.join(LOCK["AGG"], "loso_predictions.csv"))
WITHIN = pd.read_csv(os.path.join(K.RES, "within_regime", "within_regime_skill.csv"))
CLF = pd.read_csv(os.path.join(K.RES, "model_by_level", "regime_classifiers.csv"))
TMP = pd.read_csv(os.path.join(K.RES, "model_by_level", "temperature_predictors.csv"))
RATIO = pd.read_csv(os.path.join(K.RES, "genus_ratio_rule", "internal_rules.csv"))
FSET_COL = {"AGG": K.PAL[2], "THERMO": K.ROLE["MAG"], "ARC16S": K.ROLE["ARC"]}
FSET_LAB = {"AGG": "All views (121)", "THERMO": "+ MAGs (516)", "ARC16S": "12 genera (24)"}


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


# ---------------------------------------------------------------- a: architecture strip
def _views(ax, cx, cy):
    for i, key in enumerate(["DIV", "FAM", "FUN", "ARC"]):
        ax.add_patch(FancyBboxPatch((cx - 2.0 + i * 0.35, cy - 1.7 + i * 0.75), 3.2, 1.5,
                                    boxstyle="round,pad=0.02,rounding_size=0.25", facecolor=K.ROLE[key],
                                    edgecolor=K.INK, lw=0.9, zorder=2 + i))
        for j in range(5):
            y0 = cy - 1.45 + i * 0.75
            ax.plot([cx - 1.75 + i * 0.35 + j * 0.55] * 2, [y0, y0 + 0.35 + 0.15 * ((i + j) % 4)], color=K.INK,
                    lw=1.3, zorder=2 + i, solid_capstyle="round")


def _trees(ax, cx, cy):
    for k, dx in enumerate([-1.6, 0, 1.6]):
        x0, y0 = cx + dx, cy + 1.2
        kids = [(x0 - 0.5, y0 - 1.1), (x0 + 0.5, y0 - 1.1)]
        leaves = [(x0 - 0.75, y0 - 2.2), (x0 - 0.25, y0 - 2.2), (x0 + 0.25, y0 - 2.2), (x0 + 0.75, y0 - 2.2)]
        for (kx, ky) in kids:
            ax.plot([x0, kx], [y0, ky], color=K.INK, lw=1.0, zorder=2)
        for j, (lx, ly) in enumerate(leaves):
            ax.plot([kids[j // 2][0], lx], [kids[j // 2][1], ly], color=K.INK, lw=1.0, zorder=2)
        for (px, py) in [(x0, y0)] + kids + leaves:
            ax.add_patch(Circle((px, py), 0.22, facecolor=K.PAL[4], edgecolor=K.INK, lw=0.8, zorder=3))


def _interval(ax, cx, cy):
    ax.plot([cx - 2.2, cx + 2.2], [cy - 0.8, cy - 0.8], color=K.INK, lw=1.0)
    ax.add_patch(Rectangle((cx - 1.3, cy - 0.15), 2.6, 0.55, facecolor=K.ROLE["INT"], edgecolor=K.INK, lw=0.9))
    ax.plot([cx, cx], [cy - 0.35, cy + 0.6], color=K.INK, lw=1.6)


def _gate(ax, cx, cy):
    x = np.linspace(-2.0, 2.0, 100)
    yv = 1 / (1 + np.exp(-3.2 * x))
    ax.plot(cx + x, cy - 1.0 + 2.0 * yv, color=K.INK, lw=1.4, zorder=2)
    ax.plot([cx - 2.2, cx + 2.2], [cy - 1.1, cy - 1.1], color=K.INK, lw=1.0)
    ax.add_patch(Circle((cx - 2.0, cy - 0.95), 0.33, facecolor=K.ROLE["Mesophilic"], edgecolor=K.INK, lw=0.9, zorder=3))
    ax.add_patch(Circle((cx + 2.0, cy + 0.95), 0.33, facecolor=K.ROLE["Thermophilic"], edgecolor=K.INK, lw=0.9,
                        zorder=3))


def _experts(ax, cx, cy):
    x = np.linspace(-2.2, 2.2, 200)
    for mu, sd, col, h in [(-0.8, 0.5, K.ROLE["Mesophilic"], 2.4), (1.05, 0.38, K.ROLE["Thermophilic"], 1.8)]:
        yv = np.exp(-0.5 * ((x - mu) / sd) ** 2) * h
        ax.fill_between(cx + x, cy - 1.2, cy - 1.2 + yv, color=col, lw=0, zorder=2)
        ax.plot(cx + x, cy - 1.2 + yv, color=K.edge(col), lw=1.0, zorder=3)
    ax.plot([cx - 2.2, cx + 2.2], [cy - 1.2] * 2, color=K.INK, lw=1.0, zorder=3)


def _mixture(ax, cx, cy, thr=None):
    x = np.linspace(-2.2, 2.2, 300)
    yv = (np.exp(-0.5 * ((x + 0.7) / 0.45) ** 2) + 0.75 * np.exp(-0.5 * ((x - 1.1) / 0.35) ** 2)) * 2.0
    base = cy - 1.2
    if thr is None:
        ax.fill_between(cx + x, base, base + yv, color=K.ROLE["MIX2-H"], lw=0, zorder=2)
    else:
        ax.fill_between(cx + x, base, base + yv, where=yv > thr, color=K.ROLE["MIX2-H"], lw=0, zorder=2)
        ax.plot([cx - 2.2, cx + 2.2], [base + thr] * 2, color=K.MUTED, lw=0.9, ls=(0, (3, 2)), zorder=3)
    ax.plot(cx + x, base + yv, color=K.INK, lw=1.0, zorder=3)
    ax.plot([cx - 2.2, cx + 2.2], [base] * 2, color=K.INK, lw=1.0, zorder=3)


def _calibration(ax, cx, cy):
    rng = np.random.default_rng(2)
    for k, dx in enumerate([-1.7, 0, 1.7]):
        ax.add_patch(FancyBboxPatch((cx + dx - 0.7, cy - 1.3), 1.4, 2.6, boxstyle="round,pad=0,rounding_size=0.25",
                                    facecolor=K.ROLE["study"], edgecolor=K.edge(K.ROLE["study"]), lw=1.0, zorder=2))
        for j in range(4):
            ax.add_patch(Circle((cx + dx + (j % 2 - 0.5) * 0.6, cy - 0.85 + j * 0.55 + rng.uniform(-0.1, 0.1)), 0.18,
                                facecolor="white", edgecolor=K.INK, lw=0.8, zorder=3))
    ax.plot([cx - 2.6, cx + 2.6], [cy + 0.75, cy + 0.75], color=K.INK, lw=1.2, ls=(0, (4, 2)), zorder=4)


STAGES_A = {"views": (4.0, 0.0, _views, "Feature groups"),
            "trees": (15.0, 3.2, _trees, "Temperature\nmodel"),
            "interval": (34.0, 3.2, _interval, "Interval"),
            "gate": (15.0, -3.4, _gate, "Regime\nclassifier"),
            "experts": (24.5, -3.4, _experts, "Regime-specific\nmodels"),
            "mixture": (34.0, -3.4, lambda a, x, y: _mixture(a, x, y), "Two-regime\ndensity"),
            "calib": (45.5, 0.0, _calibration, "Calibration by\nstudy or country"),
            "set": (56.5, 0.0, lambda a, x, y: _mixture(a, x, y, thr=0.55), "Prediction\nset")}


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    for key, (x, y, fn, lab) in STAGES_A.items():
        fn(ax, x, y)
        ax.text(x, y - 2.0, lab, ha="center", va="top", linespacing=1.1)
    arrow = dict(arrowstyle="-|>", mutation_scale=13, color=K.INK, lw=1.4)
    pairs = [((6.6, 0.8), (12.0, 3.0)), ((6.6, -0.8), (12.0, -3.2)), ((18.3, 3.2), (31.0, 3.2)),
             ((17.6, -3.4), (21.6, -3.4)), ((27.4, -3.4), (31.1, -3.4)), ((36.9, 3.0), (42.0, 0.9)),
             ((36.9, -3.2), (42.0, -0.9)), ((48.8, 0.0), (53.6, 0.0))]
    for a, b in pairs:
        ax.add_patch(FancyArrowPatch(a, b, **arrow))
    ax.set_xlim(0.8, 59.6)
    ax.set_ylim(-7.4, 5.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_gid("fixed_aspect")


# ---------------------------------------------------------------- b: observed vs predicted
def draw_b(fig, ss):
    g = ss.subgridspec(1, 2, width_ratios=[5.0, 1.0], wspace=0.05)
    ax = fig.add_subplot(g[0])
    y, p = PRED.y.values, PRED.point_sel.values
    reg = regime_of(y)
    for r in ["Psychrophilic", "Mesophilic", "Thermophilic"]:
        m = reg == r
        c = K.ROLE[r]
        ax.scatter(y[m], p[m], s=30, facecolor=c, edgecolor=K.edge(c), lw=0.7, zorder=3, label=r)
    ax.plot([5, 70], [5, 70], color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    row = sel_row("AGG")
    ax.text(0.97, 0.03, f"R² = {row.outer_R2:.2f}\n[{row.R2_CI_lo:.2f}, {row.R2_CI_hi:.2f}]\n"
                        f"MAE = {row.outer_MAE:.1f} °C", transform=ax.transAxes, ha="right", va="bottom",
            linespacing=1.35)
    ax.text(0.04, 0.97, "288 samples\n37 withheld studies", transform=ax.transAxes, ha="left", va="top",
            linespacing=1.25)
    ax.set_xlim(5, 70)
    ax.set_ylim(5, 70)
    ax.set_xticks([10, 30, 50, 70])
    ax.set_yticks([10, 30, 50, 70])
    ax.set_xlabel("Reported temperature (°C)")
    ax.set_ylabel("Predicted temperature (°C)")
    K.style(ax)
    # side panel: residual densities by regime
    sx = fig.add_subplot(g[1])
    res = p - y
    grid = np.linspace(-30, 30, 300)
    for r in ["Psychrophilic", "Mesophilic", "Thermophilic"]:
        m = reg == r
        c = K.ROLE[r]
        dens = gaussian_kde(res[m], bw_method=0.35)(grid)
        sx.fill_betweenx(grid, 0, dens, color=c, alpha=0.55, lw=0)
        sx.plot(dens, grid, color=K.edge(c), lw=1.1)
    sx.axhline(0, color=K.MUTED, lw=0.9, ls=(0, (4, 3)))
    sx.set_ylim(-30, 30)
    sx.set_yticks([-20, 0, 20])
    sx.set_xticks([])
    sx.yaxis.tick_right()
    sx.yaxis.set_label_position("right")
    sx.set_ylabel("Residual (°C)")
    for s_ in ["top", "left", "bottom"]:
        sx.spines[s_].set_visible(False)
    sx.spines["right"].set_color(K.INK)
    sx.spines["right"].set_linewidth(1.3)
    sx.tick_params(axis="y", direction="out", length=5.5, width=1.3, right=True, left=False, labelright=True,
                   labelleft=False)


# ---------------------------------------------------------------- c: correlation inside regimes
RANGES = [("All", "All samples"), ("<=25 C", "≤25 °C"), ("25-45 C", "25–45 °C"), (">45 C", ">45 °C")]
FEAT = [("All features", K.PAL[2], "o", 0.15), ("12 genera", K.ROLE["ARC"], "D", -0.15)]


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    n = {}
    for f, c, mk, dy in FEAT:
        d = WITHIN[WITHIN.features == f].set_index("range")
        for i, (key, lab) in enumerate(RANGES):
            r = d.loc[key]
            y = len(RANGES) - 1 - i + dy
            ax.plot([r.r_lo, r.r_hi], [y, y], color=K.edge(c), lw=2.0, zorder=2)
            ax.plot(r.r, y, mk, ms=9.5, mfc=c, mec=K.edge(c), mew=1.0, zorder=3)
            n[key] = int(r.n)
    ax.axvline(0, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.axhline(2.5, color=K.LIGHT, lw=1.2, zorder=0)
    ax.set_yticks(range(len(RANGES))[::-1])
    ax.set_yticklabels([f"{lab}\n(n = {n[k]})" for k, lab in RANGES], linespacing=1.15)
    ax.set_ylim(-0.6, len(RANGES) - 0.4)
    ax.set_xlim(-0.5, 1.0)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_xticklabels(["−0.5", "0", "0.5", "1.0"])
    ax.set_xlabel("Correlation, reported vs predicted")
    h = [Line2D([], [], marker=mk, ls="", ms=9.5, mfc=c, mec=K.edge(c), label=lab)
         for (f, c, mk, _), lab in zip(FEAT, ["121 features", "12 genera"])]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0)
    K.style(ax)


# ---------------------------------------------------------------- d: regression vs two-value rule
LEVELS = [("study", "New\nstudy"), ("country", "New\ncountry"), ("continent", "New\ncontinent")]
PREDICTORS = [("All features", "LightGBM", "Boosted trees, 121 features", K.PAL[2], "o"),
              ("12 genera", "LightGBM", "Boosted trees, 12 genera", K.ROLE["ARC"], "D"),
              ("12 genera, CLR", "Regime median, Logistic", "Two-value rule, 12 genera", K.PAL[6], "s")]


def draw_d(fig, ss):
    gd = ss.subgridspec(2, 1, hspace=0.16)
    ax, bx = fig.add_subplot(gd[0]), fig.add_subplot(gd[1])
    t = TMP.set_index(["level", "features", "model"])
    for lv, run in [("study", "AGG"), ("country", "AGG_out-country_in-study"), ("continent", "AGG_out-continent_in-country")]:
        g = pd.read_csv(os.path.join(K.RES, "locked_v1_" + run, "point_model_gap.csv")).iloc[-1]   # configuration selected in every fold
        t.loc[(lv, "All features", "LightGBM"), ["R2", "R2_lo", "R2_hi", "MAE"]] = [g.outer_R2, g.R2_CI_lo, g.R2_CI_hi, g.outer_MAE]
    g = pd.read_csv(os.path.join(K.RES, "locked_v1_ARC16S", "point_model_gap.csv")).iloc[-1]   # nested evaluation, 12 genera
    t.loc[("study", "12 genera", "LightGBM"), ["R2", "R2_lo", "R2_hi", "MAE"]] = [g.outer_R2, g.R2_CI_lo, g.R2_CI_hi, g.outer_MAE]
    for j, (f, m, lab, c, mk) in enumerate(PREDICTORS):
        x = np.arange(3) + (j - 1) * 0.2
        r = [t.loc[(lv, f, m)] for lv, _ in LEVELS]
        ax.vlines(x, [q.R2_lo for q in r], [q.R2_hi for q in r], color=K.edge(c), lw=2.0, zorder=2)
        ax.plot(x, [q.R2 for q in r], mk, ms=9.5, mfc=c, mec=K.edge(c), mew=1.0, zorder=3, label=lab)
        bx.plot(x, [q.MAE for q in r], mk, ms=9.5, mfc=c, mec=K.edge(c), mew=1.0, zorder=3)
    for a in (ax, bx):
        a.set_xticks(range(3))
        a.set_xlim(-0.5, 2.5)
    ax.set_xticklabels([])
    bx.set_xticklabels([l for _, l in LEVELS])
    bx.set_ylim(0, 8)
    bx.set_yticks([0, 4, 8])
    bx.set_ylabel("MAE (°C)")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Temperature R²")
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=1, handletextpad=0.3, labelspacing=0.3)
    fig.align_ylabels([ax, bx])
    K.style(ax)
    K.style(bx)


# ---------------------------------------------------------------- e: five regime classifiers by held-out level
CLASSIFIERS = [("clf", "All features", "Boosted trees, balanced", "Boosted trees, 121 features", K.PAL[2], "o", "-"),
               ("clf", "All features", "Logistic", "Logistic, 121 features", K.PAL[6], "s", "-"),
               ("clf", "12 genera", "Boosted trees, balanced", "Boosted trees, 12 genera", K.PAL[3], "D", "-"),
               ("clf", "12 genera, CLR", "Logistic", "Logistic, 12 genera", K.ROLE["ARC"], "^", "-"),
               ("ratio", "ratio_fixed", "", r"$\it{Methanothermobacter}$/$\it{Methanothrix}$ ratio", K.PAL[0], "v", "-")]


def draw_e(fig, ss):
    g = ss.subgridspec(1, 2, wspace=0.42)
    axes = [fig.add_subplot(g[i]) for i in range(2)]
    c1 = CLF.set_index(["level", "features", "model"])
    c2 = RATIO.set_index(["level", "rule"])
    for ax, col, lab, lim, ticks in [(axes[0], "AUC", "Regime AUC", (0.68, 1.005), [0.7, 0.8, 0.9, 1.0]),
                                     (axes[1], "BAcc", "Regime balanced accuracy", (0.5, 1.005), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])]:
        for j, (kind, f, m, name, c, mk, ls) in enumerate(CLASSIFIERS):
            x = np.arange(3) + (j - 2) * 0.13
            r = [c1.loc[(lv, f, m)] if kind == "clf" else c2.loc[(lv, f)] for lv, _ in LEVELS]
            ax.vlines(x, [q[col + "_lo"] for q in r], [q[col + "_hi"] for q in r], color=K.edge(c), lw=1.5, zorder=2)
            ax.plot(x, [q[col] for q in r], ls=ls, color=K.edge(c), lw=1.2, zorder=2)
            ax.plot(x, [q[col] for q in r], mk, ms=8.5, mfc=c, mec=K.edge(c), mew=1.0, zorder=3, label=name)
        ax.set_xticks(range(3))
        ax.set_xticklabels([l for _, l in LEVELS])
        ax.set_xlim(-0.45, 2.45)
        ax.set_ylim(*lim)
        ax.set_yticks(ticks)
        ax.set_ylabel(lab)
        K.style(ax)
    h, l = axes[0].get_legend_handles_labels()
    axes[0].legend(h, l, loc="lower left", bbox_to_anchor=(-0.12, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.2,
                   labelspacing=0.3)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d, "e": draw_e}
SIZES = {"a": (13.0, 3.2), "b": (6.2, 4.8), "c": (5.6, 4.6), "d": (4.6, 5.0), "e": (8.4, 5.0)}


def main():
    K.setup()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
                         "mathtext.default": "regular"})
    fig = plt.figure(figsize=(13.0, 12.8))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.9, 4.5, 4.9], hspace=0.13, left=0.035, right=0.99, top=0.985,
                          bottom=0.01)
    r2 = gs[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.14)
    r3 = gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.95], wspace=0.14)
    K.draw_panel(fig, gs[0], "a", draw_a)
    K.draw_panel(fig, r2[0], "b", draw_b)
    K.draw_panel(fig, r2[1], "c", draw_c)
    K.draw_panel(fig, r3[0], "d", draw_d)
    K.draw_panel(fig, r3[1], "e", draw_e)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "fig3.py",
                       "Panel a is a vector schematic drawn in code. Panel b uses results/locked_v1_AGG; panel c "
                       "results/within_regime; panels d and e results/model_by_level and results/genus_ratio_rule.")
    print("Fig. 3 written to", OUT)


if __name__ == "__main__":
    main()
