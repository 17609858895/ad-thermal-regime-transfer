"""Fig. 7 | Prediction sets keep their coverage only when they are calibrated at the unit of deployment.

a calibration units and set shapes; b coverage vs mean set width over alpha (locked nested leave-one-study-out);
c per-study coverage, sample- vs study-calibrated intervals; d coverage and width when the held-out unit grows; e example
sets; f country held out, k local labels from other studies of the same country: threshold only, shift + threshold, and the
local mean without any microbiome input.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
import figkit_ad as K

STEM = "Fig7_prediction_sets"
OUT = os.path.join(K.FIGDIR, STEM)
R0 = os.path.join(K.RES, "locked_v1_AGG")
ALPHA = 0.10

curve = pd.read_csv(os.path.join(R0, "coverage_size_curve.csv"))
sets = pd.read_csv(os.path.join(R0, "per_sample_sets_alpha010.csv"))
SAMPLE_COL = K.ROLE["sample-calibrated"]
VAR = {"INT": dict(c=K.ROLE["INT"], m="o", ls="-", lab="Interval, by study"),
       "MIX2-H": dict(c=K.ROLE["MIX2-H"], m="D", ls="-", lab="Two-regime, by study"),
       "INT-rnd": dict(c=SAMPLE_COL, m="o", ls=(0, (4, 2)), lab="Interval, by sample"),
       "MIX2-rnd": dict(c=SAMPLE_COL, m="D", ls=(0, (4, 2)), lab="Two-regime, by sample"),
       "SEL": dict(c=K.ROLE["SEL"], m="s", ls="-", lab="Selected per fold")}


# ---------------------------------------------------------------- a: schematic strip
def _samples_block(ax, cx, cy, s, mode):
    """3 countries x 2 studies x 4 samples. mode: sample / study / country = what is held out together."""
    rng = np.random.default_rng(7)
    held_country, held_study = 1, (1, 0)
    for ci in range(3):
        bx = cx - 3.3 * s + ci * 2.25 * s
        if mode == "country":
            ax.add_patch(FancyBboxPatch((bx - 0.08 * s, cy - 1.55 * s), 2.0 * s, 3.1 * s,
                                        boxstyle="round,pad=0.02,rounding_size=0.18",
                                        facecolor=K.ROLE["country"] if ci == held_country else "white",
                                        edgecolor=K.INK, lw=0.9, zorder=1))
        for si in range(2):
            sy = cy + 0.1 * s - si * 1.45 * s
            held = mode == "study" and (ci, si) == held_study
            ax.add_patch(FancyBboxPatch((bx + 0.07 * s, sy - 0.05 * s), 1.7 * s, 1.15 * s,
                                        boxstyle="round,pad=0.02,rounding_size=0.15",
                                        facecolor=K.ROLE["study"] if held else K.LIGHT,
                                        edgecolor=K.INK if mode != "sample" else K.MUTED, lw=0.8, zorder=2))
            for k in range(4):
                px = bx + 0.37 * s + (k % 2) * 0.62 * s + 0.12 * s
                py = sy + 0.27 * s + (k // 2) * 0.5 * s
                hl = mode == "sample" and rng.uniform() < 0.3
                ax.add_patch(Circle((px, py), 0.17 * s, facecolor=SAMPLE_COL if hl else "white",
                                    edgecolor=K.INK, lw=0.7, zorder=3))


def _density(ax, cx, cy, s, two):
    x = np.linspace(-2.4, 2.4, 400)
    if two:
        yv = np.exp(-0.5 * ((x + 0.75) / 0.5) ** 2) + 0.8 * np.exp(-0.5 * ((x - 1.25) / 0.32) ** 2)
        thr, col = 0.3, K.ROLE["MIX2-H"]
    else:
        yv = np.exp(-0.5 * (x / 0.9) ** 2)
        thr, col = 0.26, K.ROLE["INT"]
    yv = yv * 2.2 * s
    base = cy - 1.3 * s
    m = yv > thr * 2.2 * s
    ax.fill_between(cx + x * s, base, base + yv, where=m, color=col, lw=0, zorder=2)
    ax.plot(cx + x * s, base + yv, color=K.INK, lw=1.0, zorder=3)
    ax.plot([cx - 2.4 * s, cx + 2.4 * s], [base, base], color=K.INK, lw=1.0, zorder=3)
    edges = np.flatnonzero(np.diff(m.astype(int)))
    segs = list(zip(edges[::2], edges[1::2]))
    for a, b in segs:
        ax.plot([cx + x[a] * s, cx + x[b] * s], [base - 0.45 * s] * 2, color=K.edge(col), lw=3.2,
                solid_capstyle="butt", zorder=3)


STRIP = [(lambda ax, cx, cy: _samples_block(ax, cx, cy, 1.0, "sample"), "Sample-level\ncalibration"),
         (lambda ax, cx, cy: _samples_block(ax, cx, cy, 1.0, "study"), "Study-level\ncalibration"),
         (lambda ax, cx, cy: _samples_block(ax, cx, cy, 1.0, "country"), "Country-level\ncalibration"),
         (lambda ax, cx, cy: _density(ax, cx, cy, 1.0, False), "Interval"),
         (lambda ax, cx, cy: _density(ax, cx, cy, 1.0, True), "Two-regime\nset")]


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    step = 9.6
    xs = [step * i + step / 2 for i in range(3)] + [step * 3 + 1.4 + step / 2, step * 4 + 1.4 + step / 2]
    for i, ((fn, lab), cx) in enumerate(zip(STRIP, xs)):
        fn(ax, cx, 5.6)
        ax.text(cx, 2.35, lab, ha="center", va="top", linespacing=1.15)
        if i in (0, 1):
            ax.add_patch(FancyArrowPatch((cx + 3.75, 5.6), (cx + step - 3.75, 5.6), arrowstyle="-|>",
                                         mutation_scale=14, color=K.INK, lw=1.6))
    ax.plot([step * 3 + 0.7] * 2, [1.0, 8.8], color=K.MUTED, lw=0.9, ls=(0, (3, 3)))
    ax.set_xlim(0, xs[-1] + step / 2)
    ax.set_ylim(-0.4, 8.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_gid("fixed_aspect")


# ---------------------------------------------------------------- b: coverage vs width
def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    for v in ["INT-rnd", "MIX2-rnd", "INT", "MIX2-H", "SEL"]:
        d = curve[curve.variant == v].sort_values("alpha")
        st = VAR[v]
        ax.plot(d.mean_size_C, d.coverage, ls=st["ls"], color=K.edge(st["c"]) if v != "SEL" else st["c"], lw=1.4,
                zorder=2)
        ax.plot(d.mean_size_C, d.coverage, st["m"], ls="none", ms=5.5, mfc=st["c"], mec=K.edge(st["c"]), mew=0.8,
                zorder=3, label=st["lab"])
        a = d[np.isclose(d.alpha, ALPHA)]
        ax.plot(a.mean_size_C, a.coverage, st["m"], ms=10, mfc=st["c"], mec=K.INK, mew=1.2, zorder=4)
    ax.axhline(0.90, color=K.MUTED, ls=(0, (2, 2)), lw=1.0, zorder=0)
    ax.text(1.0, 0.905, "nominal 0.90", color=K.MUTED, va="bottom", ha="left")
    ax.set_xlim(0, 32)
    ax.set_ylim(0.42, 1.0)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Mean set width (°C)")
    ax.set_ylabel("Coverage")
    ax.legend(loc="lower right", bbox_to_anchor=(1.04, -0.01), handlelength=0.9, handletextpad=0.4,
              labelspacing=0.25, borderaxespad=0.1)
    K.style(ax)


# ---------------------------------------------------------------- c: per-study coverage
def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    d = sets[sets.variant.isin(["INT", "INT-rnd"])].groupby(["study", "variant"]).covered.mean().unstack()
    n = sets[sets.variant == "INT"].groupby("study").size()
    d["n"] = n
    d = d.sort_values(["INT-rnd", "INT", "n"]).reset_index()
    sz = 14 + 9 * np.sqrt(d.n.values)
    for i, r in d.iterrows():
        if abs(r["INT"] - r["INT-rnd"]) > 1e-9:
            ax.plot([i, i], [r["INT-rnd"], r["INT"]], color=K.MUTED, lw=1.2, zorder=1)
    ax.scatter(d.index, d["INT-rnd"], s=sz, c=SAMPLE_COL, edgecolors=K.edge(SAMPLE_COL), linewidths=0.8, zorder=2,
               label="Sample-calibrated")
    ax.scatter(d.index, d["INT"], s=sz, c=K.ROLE["INT"], edgecolors=K.edge(K.ROLE["INT"]), linewidths=0.8, zorder=3,
               label="Study-calibrated")
    ax.axhline(0.8, color=K.MUTED, ls=(0, (2, 2)), lw=1.0, zorder=0)
    lo_r, lo_s = (d["INT-rnd"] < 0.8).sum(), (d["INT"] < 0.8).sum()
    ax.text(len(d) - 0.5, 0.38, f"Studies below 0.8: {lo_r} → {lo_s}", ha="right", va="bottom")
    ax.set_xlim(-1, len(d))
    ax.set_ylim(-0.045, 1.06)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks([])
    ax.set_xlabel("37 withheld studies (sorted)")
    ax.set_ylabel("Coverage within study")
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.10), handletextpad=0.2, labelspacing=0.3,
              borderaxespad=0.1)
    K.style(ax, x=False)
    ax.spines["bottom"].set_visible(True)


# ---------------------------------------------------------------- d: example sets
EXAMPLES = ["Ma_2021_BGP_35", "Ma_2021_BGP_33", "Zhang_2020_CSTR_3", "Detman_2021_CSTR_4", "Jia_2018_Batch_14",
            "Chen_2020_CSTR_1", "Gullert_2016_CSTR", "Tsapekos_2021_CSTR_4", "Maus_2016_BGP", "Fontana_2018_CSTR_2",
            "Zhu_2020_CSTR_1"]


def _segs(sstr):
    return [tuple(float(v) for v in p.split("-")) for p in str(sstr).split("; ") if p and p != "nan"]


def _regime(y):
    return "Thermophilic" if y > 45 else ("Mesophilic" if y > 25 else "Psychrophilic")


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    e = sets[sets["sample"].isin(EXAMPLES) & sets.variant.isin(["INT", "MIX2-H"])]
    order = e[e.variant == "INT"].sort_values(["y", "sample"])["sample"].tolist()
    for i, smp in enumerate(order):
        yy = len(order) - 1 - i
        for v, off in [("INT", 0.17), ("MIX2-H", -0.17)]:
            r = e[(e["sample"] == smp) & (e.variant == v)].iloc[0]
            for a, b in _segs(r.set_str):
                ax.plot([a, b], [yy + off] * 2, color=K.ROLE[v], lw=5.5, solid_capstyle="butt", zorder=2)
        y0 = e[e["sample"] == smp].y.iloc[0]
        c = K.ROLE[_regime(y0)]
        ax.plot(y0, yy, "o", ms=8, mfc=c, mec=K.INK, mew=1.0, zorder=4)
    labels = [s.split("_")[0] + " " + s.split("_")[1] for s in order][::-1]
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(0, 70)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Temperature (°C)")
    for t in (25, 45):
        ax.axvline(t, color=K.MUTED, ls=(0, (2, 2)), lw=0.9, zorder=0)
    h = [Line2D([], [], color=K.ROLE["INT"], lw=5, label="Interval"), Line2D([], [], color=K.ROLE["MIX2-H"], lw=5,
                                                                        label="Two-regime set"),
         Line2D([], [], marker="o", ls="none", ms=8, mfc="white", mec=K.INK, label="Reported")]
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.02, 1.0), ncol=3, handlelength=0.9,
              handletextpad=0.45, columnspacing=0.8, borderaxespad=0.2)
    K.style(ax)


# ---------------------------------------------------------------- e: holdout hierarchy
def _summ(folder, v):
    d = pd.read_csv(os.path.join(K.RES, folder, "conformal_summary_alpha010.csv")).set_index("variant")
    return d.loc[v, "coverage"], d.loc[v, "mean_size_C"]


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    rows = [("New study", [("sample", _summ("locked_v1_AGG", "INT-rnd")), ("study", _summ("locked_v1_AGG", "INT"))]),
            ("New country", [("sample", _summ("locked_v1_AGG_out-country_in-study", "INT-rnd")),
                             ("study", _summ("locked_v1_AGG_out-country_in-study", "INT")),
                             ("country", _summ("locked_v1_AGG_out-country_in-country", "INT"))]),
            ("New continent", [("sample", _summ("locked_v1_AGG_out-continent_in-country", "INT-rnd")),
                               ("country", _summ("locked_v1_AGG_out-continent_in-country", "INT"))])]
    col = {"sample": SAMPLE_COL, "study": K.ROLE["study"], "country": K.ROLE["country"]}
    mk = {"sample": "o", "study": "o", "country": "s"}
    off = {"sample": -0.27, "study": 0.0, "country": 0.27}
    for i, (lab, pts) in enumerate(rows):
        xs = [i + off[u] for u, _ in pts]
        ys = [c for _, (c, w) in pts]
        ax.plot(xs, ys, color=K.MUTED, lw=1.0, zorder=1)
        for (u, (c, w)), x in zip(pts, xs):
            ax.plot(x, c, mk[u], ms=11, mfc=col[u], mec=K.edge(col[u]), mew=1.0, zorder=3)
            right = u == "country" or len(pts) == 2
            ax.text(x + (0.1 if right else -0.1), c, f"{w:.0f}", ha="left" if right else "right", va="center")
    ax.axhline(0.90, color=K.MUTED, ls=(0, (2, 2)), lw=1.0, zorder=0)
    ax.set_xticks(range(3))
    ax.set_xticklabels([r[0].replace(" ", "\n") for r in rows], linespacing=1.1)
    ax.set_xlim(-0.5, 2.65)
    ax.set_ylim(0.62, 1.0)
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Interval coverage")
    ax.set_xlabel("Withheld unit")
    h = [Line2D([], [], marker=mk[u], ls="none", ms=10, mfc=col[u], mec=K.edge(col[u]), label="By " + u)
         for u in ["sample", "study", "country"]]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handletextpad=0.1,
              columnspacing=0.8, borderaxespad=0.2)
    K.style(ax)


# ---------------------------------------------------------------- f: k local labels in a held-out country
KS = pd.read_csv(os.path.join(K.RES, "kshot_constant_baseline", "kshot_constant_summary.csv"))
KP = pd.read_csv(os.path.join(K.RES, "kshot_internal_v1_3", "kshot_pooled.csv"))
KC = pd.read_csv(os.path.join(K.RES, "kshot_internal_v1_3", "kshot_per_country.csv"))
KMETH = [("R0", "Threshold only", K.ROLE["study"], "o", -0.6), ("R1", "Shift + threshold", K.ROLE["country"], "s", 0.0),
         ("Local mean only", "Local mean", K.PAL[6], "^", 0.6)]


def draw_g(fig, ss):
    g = ss.subgridspec(1, 3, wspace=0.62)
    base = KP[KP.k == 0].iloc[0]
    con = KS[(KS.setting == "Held-out countries") & (KS.method == "Local mean only")]
    for j, (col, lab, lim, ticks) in enumerate([("coverage", "Coverage", (0.5, 1.0), [0.6, 0.8, 1.0]),
                                                ("width", "Set width (°C)", (18, 32), [20, 24, 28, 32]),
                                                ("MAE", "MAE (°C)", (4, 8), [4, 6, 8])]):
        ax = fig.add_subplot(g[j])
        for m, name, c, mk, dx in KMETH:
            d = (con if m == "Local mean only" else KP[KP.method == m]).sort_values("k")
            x = d.k.values + dx
            if j == 0:
                ax.vlines(x, d.cov_p05, d.cov_p95, color=K.edge(c), lw=1.4, zorder=2)
            ax.plot(x, d[col], color=K.edge(c), lw=1.4, zorder=2)
            ax.plot(x, d[col], mk, ms=8, mfc=c, mec=K.edge(c), mew=0.9, zorder=3, label=name)
        ax.plot(0, base[col], "o", ms=9, mfc="white", mec=K.INK, mew=1.2, zorder=4, label="No local labels")
        if j == 0:
            de = KC[(KC.country == "Germany") & (KC.method == "R1")]
            ax.plot(de.k, de.coverage, "s", ls=(0, (2, 2)), lw=1.0, color=K.edge(K.ROLE["country"]), ms=6, mfc="white",
                    mec=K.edge(K.ROLE["country"]), mew=1.0, zorder=3)
            ax.text(de.k.max() + 1.0, de.coverage.iloc[-1], "Germany,\nshift", ha="left", va="center", linespacing=1.1)
            ax.axhline(0.90, color=K.MUTED, ls=(0, (2, 2)), lw=1.0, zorder=0)
            h, l = ax.get_legend_handles_labels()
            ax.legend(h, l, loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=4, handletextpad=0.3, labelspacing=0.25,
                      columnspacing=1.5, borderaxespad=0.2)
        ax.set_xlim(-2, 22.5)
        ax.set_xticks([0, 5, 10, 20])
        ax.set_ylim(*lim)
        ax.set_yticks(ticks)
        ax.set_xlabel("Local labels, k")
        ax.set_ylabel(lab)
        K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_e, "e": draw_d, "f": draw_g}
SIZES = {"a": (9.3, 1.9), "b": (4.6, 3.4), "c": (4.6, 3.4), "d": (4.3, 3.5), "e": (4.9, 3.8), "f": (9.3, 2.8)}


def main():
    K.setup()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
                         "mathtext.default": "regular"})
    fig = plt.figure(figsize=(9.3, 11.5))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.75, 2.9, 3.1, 2.4], hspace=0.13, left=0.035, right=0.99, top=0.985, bottom=0.01)
    r2 = gs[1].subgridspec(1, 2, wspace=0.1)
    r3 = gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.1)
    K.draw_panel(fig, gs[0], "a", draw_a)
    K.draw_panel(fig, r2[0], "b", draw_b)
    K.draw_panel(fig, r2[1], "c", draw_c)
    K.draw_panel(fig, r3[0], "d", draw_e)
    K.draw_panel(fig, r3[1], "e", draw_d)
    K.draw_panel(fig, gs[3], "f", draw_g)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "fig7.py",
                       "Panel a is a vector schematic drawn in code. Panel e shows the stored alpha = 0.10 sets "
                       "(per_sample_sets_alpha010.csv); per-sample densities were not stored.")
    print("Fig. 7 written to", OUT)


if __name__ == "__main__":
    main()
