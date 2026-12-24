"""Fig. 4 | Microbial features behind the predicted temperature.

a mean |SHAP| of the 12 leading features (coloured by view, stability across 10 study-grouped folds) with view shares;
b SHAP beeswarm for the same features; c abundance-weighted temperature distributions of the 12 archaeal genera, ordered
by thermal optimum (study-bootstrap 95% interval of the optimum); d thermal optimum vs tolerance of 240 MAGs found in
>= 5 studies; e SHAP dependence for Methanothrix, Methanothermobacter and Tepidanaerobacteraceae.
SHAP describes the fitted LightGBM (scripts/07_thermal_markers_niches.py), not causal effects.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import figkit_ad as K

sys.path.insert(0, os.path.join(K.ROOT, "scripts"))
from common import load, concat  # noqa: E402

STEM = "Fig4_microbial_markers"
OUT = os.path.join(K.FIGDIR, STEM)
TM = os.path.join(K.RES, "thermal_markers")
VIEWS = ["ARC", "FUN", "DIV", "FAM"]
VIEW_NAME = {"ARC": "Archaea", "FAM": "MAG families", "FUN": "Functions", "DIV": "Diversity"}
PHY = {"Firmicutes": K.PAL[6], "Bacteroidetes": K.PAL[2], "Proteobacteria": K.PAL[4], "Other": K.PAL[5]}
VAL_CMAP = LinearSegmentedColormap.from_list("pal_value", [K.PAL[1], K.PAL[6], K.PAL[0]])
TOPN = 12

meta, views = load()
X = concat(views, VIEWS)
ok = meta["temp_C"].notna().values
Xv = X[ok].reset_index(drop=True)
yv = meta.loc[ok, "temp_C"].values
SV = pd.read_csv(os.path.join(TM, "shap_values_full.csv"), index_col=0)
assert list(SV.index) == list(meta.loc[ok, "sample"]) and list(SV.columns) == list(X.columns)
imp = pd.read_csv(os.path.join(TM, "shap_importance_stability.csv"))
top = imp.head(TOPN).reset_index(drop=True)
niche = pd.read_csv(os.path.join(TM, "thermal_niches.csv"))

PHYLUM = {"Firmi": "Firmicutes", "Prote": "Proteobacteria", "Bacte": "Bacteroidetes", "Actin": "Actinobacteria",
          "Chlor": "Chloroflexi"}
FUNC = {"bOx": "β-oxidation", "rTCA": "rTCA", "ASR": "Sulfate assimilation", "WLP": "Wood–Ljungdahl",
        "Nitrif": "Nitrification", "Denit": "Denitrification", "DNRA": "DNRA", "ANR": "Nitrate reduction",
        "DSR": "Sulfate reduction", "NitAssim": "Nitrate assimilation", "Acetogen": "Acetogenesis",
        "Comammox": "Comammox"}


def it(name):
    return r"$\it{" + name + "}$"


def label(f):
    if f.startswith("clr_"):
        return it(f[4:])
    if f.startswith("fam_"):
        return f[4:]
    if f == "H2_share":
        return r"CO$_2$-to-methane module share"
    if f == "log_M00357":
        return "Acetate-to-methane module"
    if f == "log_M00567":
        return r"CO$_2$-to-methane module"
    if f.startswith("fun_"):
        p = f[4:].split("_")
        return FUNC.get(p[0], p[0]) + (f" ({PHYLUM.get(p[1], p[1])})" if len(p) > 1 else " (all)")
    return f


def regime_of(t):
    return np.where(t > 45, "Thermophilic", np.where(t > 25, "Mesophilic", "Psychrophilic"))


# ---------------------------------------------------------------- a: importance + view shares
def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    yy = np.arange(TOPN)[::-1]
    cols = [K.ROLE[v] for v in top.view]
    ax.barh(yy, top.mean_abs_shap, height=0.68, color=cols, edgecolor=[K.edge(c) for c in cols], lw=0.7)
    for y_, v, f in zip(yy, top.mean_abs_shap, top.top20_freq):
        ax.text(v + 0.05, y_, f"{int(round(f * 10))}/10", va="center", ha="left")
    ax.set_yticks(yy)
    ax.set_yticklabels([label(f) for f in top.feature])
    ax.set_xlim(0, 3.9)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(-0.6, TOPN - 0.4)
    ax.set_xlabel("Mean |SHAP| (°C)")
    K.style(ax)
    share = imp.groupby("view").share.sum().reindex(["ARC", "FAM", "FUN", "DIV"])
    ins = ax.inset_axes([0.50, 0.02, 0.36, 0.36])
    ins.pie(share.values, colors=[K.ROLE[v] for v in share.index], startangle=90, counterclock=False,
            wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1.0))
    ins.set_aspect("equal")
    ins.text(0, 0, "Groups", ha="center", va="center")
    h = [Patch(facecolor=K.ROLE[v], edgecolor=K.edge(K.ROLE[v]), lw=0.7, label=f"{VIEW_NAME[v]} {s * 100:.0f}%")
         for v, s in share.items()]
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.03, 0.40), handlelength=0.9, handleheight=0.9,
              handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)


# ---------------------------------------------------------------- b: beeswarm
def _swarm(v, width=0.38, nb=40):
    """Vertical offsets proportional to local density (deterministic)."""
    order = np.argsort(v)
    h, edges = np.histogram(v, bins=nb)
    idx = np.clip(np.digitize(v, edges) - 1, 0, nb - 1)
    off = np.zeros(len(v))
    for b in range(nb):
        m = np.flatnonzero(idx == b)
        if len(m) == 0:
            continue
        k = len(m)
        span = width * min(1.0, k / h.max() * 1.6)
        pos = np.linspace(-span, span, k) if k > 1 else np.zeros(1)
        rng = np.random.default_rng(b)
        off[m] = rng.permutation(pos)
    return off


def draw_b(fig, ss, labels=False):
    g = ss.subgridspec(1, 2, width_ratios=[1, 0.045], wspace=0.06)
    ax = fig.add_subplot(g[0])
    yy = np.arange(TOPN)[::-1]
    for y_, f in zip(yy, top.feature):
        s = SV[f].values
        v = Xv[f].values
        rk = pd.Series(v).rank(pct=True).values
        sc = ax.scatter(s, y_ + _swarm(s), c=rk, cmap=VAL_CMAP, vmin=0, vmax=1, s=13, linewidths=0.25,
                        edgecolors=K.INK, zorder=2)
    ax.axvline(0, color=K.MUTED, lw=1.0, zorder=0)
    ax.set_yticks(yy)
    ax.set_yticklabels([label(f) for f in top.feature] if labels else [])
    ax.set_ylim(-0.6, TOPN - 0.4)
    ax.set_xlim(-6.5, 5.0)
    ax.set_xticks([-6, -3, 0, 3])
    ax.set_xlabel("SHAP value (°C)")
    K.style(ax)
    cax = fig.add_subplot(g[1])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.outline.set_linewidth(0.8)
    cax.set_ylabel("Feature value (rank)", labelpad=2)
    cax.tick_params(length=4, width=1.0)


def draw_b_alone(fig, ss):
    draw_b(fig, ss, labels=True)


# ---------------------------------------------------------------- c: archaeal genus ridgelines
def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    ng = niche[niche.level == "archaeal_genus"].sort_values("optimum_C").reset_index(drop=True)
    A = np.expm1(views["ARCRAW"][ok]).clip(lower=0).reset_index(drop=True)
    grid = np.linspace(5, 65, 400)
    for i, r in ng.iterrows():
        w = A[r.taxon].values
        dens = (w[:, None] * np.exp(-0.5 * ((grid[None, :] - yv[:, None]) / 2.5) ** 2)).sum(0)
        dens = dens / dens.max() * 0.95
        base = i
        col = K.ROLE["Thermophilic"] if r.optimum_C > 45 else K.ROLE["Mesophilic"]
        ax.fill_between(grid, base, base + dens, color=col, lw=0, zorder=2 + (len(ng) - i) * 0.01)
        ax.plot(grid, base + dens, color=K.edge(col), lw=0.9, zorder=2.5)
        ax.plot([5, 65], [base, base], color=K.MUTED, lw=0.5, zorder=1)
        ax.plot([r.opt_lo, r.opt_hi], [base + 0.1] * 2, color=K.INK, lw=1.8, solid_capstyle="butt", zorder=40)
        ax.plot(r.optimum_C, base + 0.1, "o", ms=5.5, mfc="white", mec=K.INK, mew=1.1, zorder=41)
    for t in (25, 45):
        ax.axvline(t, color=K.MUTED, ls=(0, (2, 2)), lw=0.9, zorder=0)
    ax.set_yticks(np.arange(len(ng)) + 0.3)
    ax.set_yticklabels([it(t[4:]) for t in ng.taxon])
    ax.set_ylim(-0.45, len(ng) + 0.15)
    ax.set_xlim(5, 65)
    ax.set_xticks([10, 25, 45, 60])
    ax.set_xlabel("Temperature (°C)")
    K.style(ax)
    ax.tick_params(axis="y", length=0)


# ---------------------------------------------------------------- d: MAG niche map
def draw_d(fig, ss):
    m = niche[(niche.level == "MAG") & (niche.n_studies >= 5)].copy()
    m["grp"] = m.phylum.where(m.phylum.isin(["Firmicutes", "Bacteroidetes", "Proteobacteria"]), "Other")
    g = ss.subgridspec(2, 2, width_ratios=[4.0, 1.0], height_ratios=[1.0, 3.6], wspace=0.05, hspace=0.06)
    ax = fig.add_subplot(g[1, 0])
    at = fig.add_subplot(g[0, 0], sharex=ax)
    ar = fig.add_subplot(g[1, 1], sharey=ax)
    order = ["Firmicutes", "Bacteroidetes", "Proteobacteria", "Other"]
    for grp in order[::-1]:
        d = m[m.grp == grp]
        ax.scatter(d.optimum_C, d.tolerance_C, s=10 + 3.2 * d.n_studies, c=PHY[grp], edgecolors=K.edge(PHY[grp]),
                   linewidths=0.6, zorder=3, label=f"{grp} ({len(d)})")
    bx = np.arange(20, 58, 2.0)
    by = np.arange(0, 18, 1.0)
    bt, br = np.zeros(len(bx) - 1), np.zeros(len(by) - 1)
    for grp in order:
        d = m[m.grp == grp]
        h1, _ = np.histogram(d.optimum_C, bx)
        h2, _ = np.histogram(d.tolerance_C, by)
        at.bar(bx[:-1], h1, width=2.0, bottom=bt, align="edge", color=PHY[grp], edgecolor=K.edge(PHY[grp]), lw=0.4)
        ar.barh(by[:-1], h2, height=1.0, left=br, align="edge", color=PHY[grp], edgecolor=K.edge(PHY[grp]), lw=0.4)
        bt += h1
        br += h2
    for t in (25, 45):
        ax.axvline(t, color=K.MUTED, ls=(0, (2, 2)), lw=0.9, zorder=0)
        at.axvline(t, color=K.MUTED, ls=(0, (2, 2)), lw=0.9, zorder=0)
    for tx, lab, xy in [("28xzH2_153", it("Syntrophaceticus"), (51.0, 0.05)),
                        ("21ysBP_138", it("Tepidanaerobacter"), (56.8, 16.4))]:
        r = m[m.taxon == tx].iloc[0]
        ax.annotate(lab, (r.optimum_C, r.tolerance_C), xytext=xy, ha="right", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=K.INK, lw=0.8, shrinkA=2, shrinkB=5), zorder=6)
        ax.plot(r.optimum_C, r.tolerance_C, "o", ms=9, mfc="none", mec=K.INK, mew=1.2, zorder=5)
    ax.set_xlim(20, 57)
    ax.set_ylim(0, 17.5)
    ax.set_xticks([25, 35, 45, 55])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel("Thermal optimum (°C)")
    ax.set_ylabel("Thermal tolerance (°C)")
    hh, ll = ax.get_legend_handles_labels()
    at.legend(hh[::-1], ll[::-1], loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, handletextpad=0.1,
              labelspacing=0.25, columnspacing=0.8, borderaxespad=0.1, markerscale=1.0)
    K.style(ax)
    at.set_ylabel("MAGs")
    at.set_yticks([0, 20])
    K.style(at, x=False)
    at.spines["bottom"].set_visible(True)
    at.tick_params(axis="x", labelbottom=False, length=0)
    ar.set_xlabel("MAGs")
    ar.set_xticks([0, 40])
    K.style(ar, y=False)
    ar.spines["left"].set_visible(True)
    ar.tick_params(axis="y", labelleft=False, length=0)
    fig.add_subplot(g[0, 1]).axis("off")


# ---------------------------------------------------------------- e: dependence
DEP = [("clr_Methanothrix", it("Methanothrix") + " (CLR)"),
       ("clr_Methanothermobacter", it("Methanothermobacter") + " (CLR)"),
       ("fam_Tepidanaerobacteraceae", "Tepidanaerobacteraceae, log(1 + %)")]


def draw_e(fig, ss):
    g = ss.subgridspec(1, 3, wspace=0.32)
    reg = regime_of(yv)
    for j, (f, lab) in enumerate(DEP):
        ax = fig.add_subplot(g[j])
        x = Xv[f].values
        s = SV[f].values
        for rname in ["Mesophilic", "Thermophilic", "Psychrophilic"]:
            m = reg == rname
            ax.scatter(x[m], s[m], s=16, c=K.ROLE[rname], edgecolors=K.edge(K.ROLE[rname]), linewidths=0.5,
                       zorder=3 if rname != "Mesophilic" else 2, label=K.regime_label(rname))
        qs = np.quantile(x, np.linspace(0, 1, 13))
        mids, meds = [], []
        for a, b in zip(qs[:-1], qs[1:]):
            mm = (x >= a) & (x <= b)
            if mm.sum() >= 5:
                mids.append(np.median(x[mm]))
                meds.append(np.median(s[mm]))
        ax.plot(mids, meds, color=K.INK, lw=1.6, zorder=4)
        ax.axhline(0, color=K.MUTED, lw=0.9, zorder=0)
        lo, hi = ax.get_ylim()
        ax.plot(x, np.full(len(x), lo), "|", ms=6, color=K.MUTED, mew=0.6, zorder=1)
        ax.set_ylim(lo, hi)
        if f.startswith("fam_"):
            ax.set_xscale("symlog", linthresh=0.05, linscale=0.6)
            ax.set_xticks([0, 0.1, 0.5, 2])
            ax.set_xticklabels(["0", "0.1", "0.5", "2"])
            ax.set_xlim(-0.01, 2.3)
        ax.set_xlabel(lab)
        if j == 0:
            ax.set_ylabel("SHAP value (°C)")
            ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.06), handletextpad=0.1, labelspacing=0.25,
                      borderaxespad=0.1, markerscale=1.3)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        if not f.startswith("fam_"):
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d, "e": draw_e}
STANDALONE = {"a": draw_a, "b": draw_b_alone, "c": draw_c, "d": draw_d, "e": draw_e}
SIZES = {"a": (6.6, 4.8), "b": (7.6, 4.8), "c": (5.6, 5.2), "d": (7.2, 5.2), "e": (13.0, 3.8)}


def main():
    K.setup()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
                         "mathtext.default": "regular"})
    fig = plt.figure(figsize=(13.0, 14.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[4.7, 5.0, 3.5], hspace=0.16, left=0.035, right=0.99, top=0.985,
                          bottom=0.01)
    r1 = gs[0].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.08)
    r2 = gs[1].subgridspec(1, 2, width_ratios=[0.95, 1.12], wspace=0.14)
    K.draw_panel(fig, r1[0], "a", draw_a)
    K.draw_panel(fig, r1[1], "b", draw_b)
    K.draw_panel(fig, r2[0], "c", draw_c)
    K.draw_panel(fig, r2[1], "d", draw_d)
    K.draw_panel(fig, gs[2], "e", draw_e)
    K.save(fig, OUT, STEM)
    for k, fn in STANDALONE.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "fig4.py",
                       "Panel b in the combined figure shares the feature order and labels of panel a; the standalone "
                       "panel b repeats the labels. SHAP values come from results/thermal_markers/shap_values_full.csv.")
    print("Fig. 4 written to", OUT)


if __name__ == "__main__":
    main()
