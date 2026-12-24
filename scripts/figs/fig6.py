"""Fig. 6 | External test on 284 full-scale digesters (MiDAS 5).

a map of the digesters (V3-V5) coloured by the locked probability of thermophilic operation, ring = reported regime;
b Methanothermobacter / Methanothrix ratio by regime in metagenomes and two amplicon sets with the internally fixed cut-off;
c AUC and balanced accuracy of six rules on withheld studies of metagenomes and on the two amplicon sets; d balanced accuracy of all 66 genus pairs inside and
outside; e predicted vs reported temperature; f temperature error of simple baselines; g recalibration with k local labels.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import figkit_ad as K

STEM = "Fig6_external_test"
OUT = os.path.join(K.FIGDIR, STEM)
EXT = os.path.join(K.RES, "external_MiDAS5")
PRED = pd.read_csv(os.path.join(EXT, "external_digester_predictions.csv"))
V35 = PRED[PRED.region == "V35"].copy()
V4 = PRED[PRED.region == "V4"].copy()
LAB = ["Mesophilic", "Thermophilic"]
EUROPE = (-11, 27, 36.0, 62.0)
MISSED = ["BE-14", "BE-16", "BE-19", "DK-02", "DK-12", "DK-13", "DK-18", "SE-06", "SE-20"]   # thermophilic, P < 0.5
SEED = 20261209


def _coords():
    m = pd.read_csv(os.path.join(K.ROOT, "external", "MiDAS5", "extracted", "DataS1_AD_metadata_231220.txt"),
                    sep="\t", encoding="latin1")
    m["AD"] = m["SampleID"].str.rsplit("-", n=1).str[0]
    return m.groupby("AD").agg(lat=("Latitude", "first"), lon=("Longitude", "first"))


COORD = _coords()
V35 = V35.join(COORD, on="AD")


def _jitter(x, y, step):
    """Spread digesters that share coordinates on a small golden-angle spiral (display only)."""
    x, y = np.asarray(x, float).copy(), np.asarray(y, float).copy()
    key = pd.Series(list(zip(np.round(x, -3), np.round(y, -3))))
    for _, idx in key.groupby(key).groups.items():
        idx = np.asarray(list(idx))
        for j, i in enumerate(idx[1:], start=1):
            a = j * 2.39996
            r = step * np.sqrt(j)
            x[i] += r * np.cos(a)
            y[i] += r * np.sin(a)
    return x, y


def _points(ax, d, s_in, s_ring, step):
    x, y = K.map_proj(d.lon.values, d.lat.values)
    x, y = _jitter(x, y, step)
    ring = d.Temperature_range.fillna("Not reported").replace({"": "Not reported"}).values
    sc = None
    for z, reg in enumerate(["Mesophilic", "Not reported", "Thermophilic"]):   # thermophilic drawn on top
        m = ring == reg
        ax.scatter(x[m], y[m], s=s_ring, facecolor="white", edgecolor=K.ROLE[reg], lw=1.8, zorder=4 + 2 * z)
        sc = ax.scatter(x[m], y[m], s=s_in, c=d.p_thermo.values[m], cmap=K.DIV_CMAP, vmin=0, vmax=1,
                        edgecolor="none", zorder=5 + 2 * z)
    miss = d.AD.isin(MISSED).values
    ax.scatter(x[miss], y[miss], s=s_ring * 2.3, marker="s", facecolor="none", edgecolor=K.INK, lw=1.3, zorder=12)
    return sc


def _outline(ax, ext):
    lo = np.r_[np.linspace(ext[0], ext[1], 40), np.full(40, ext[1]), np.linspace(ext[1], ext[0], 40), np.full(40, ext[0])]
    la = np.r_[np.full(40, ext[2]), np.linspace(ext[2], ext[3], 40), np.full(40, ext[3]), np.linspace(ext[3], ext[2], 40)]
    xs, ys = K.map_proj(lo, la)
    ax.add_patch(Polygon(np.c_[xs, ys], closed=True, fill=False, edgecolor=K.MUTED, lw=1.0, zorder=6))


def _aspect(ext):
    lo, la = np.meshgrid(np.linspace(ext[0], ext[1], 30), np.linspace(ext[2], ext[3], 30))
    xs, ys = K.map_proj(lo.ravel(), la.ravel())
    return (xs.max() - xs.min()) / (ys.max() - ys.min())


# ---------------------------------------------------------------- a: hero map
def draw_a(fig, ss):
    pos = ss.get_position(fig)
    W, H = fig.get_size_inches()
    x0, y1, w = pos.x0, pos.y1, pos.width
    wm = 0.66 * w
    hm = wm * W / _aspect((-180, 180, -58, 84)) / H
    title = 0.30 / H
    wi = w - wm - 0.012 * w
    hi = wi * W / _aspect(EUROPE) / H
    if hi + title > hm:
        f = (hm - title) / hi
        hi, wi = hi * f, wi * f
    ax = fig.add_axes([x0, y1 - hm, wm, hm])
    K.basemap(ax)
    out = V35[~V35.Country.isin([])]
    _points(ax, out, 16, 34, 45e3)
    _outline(ax, EUROPE)
    # colour bar and ring key in the South Pacific
    cax = ax.inset_axes([0.035, 0.50, 0.17, 0.032])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), K.DIV_CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1])
    cb.outline.set_linewidth(0.8)
    cax.tick_params(length=4, width=1.0)
    cax.set_title("P(thermophilic)", fontsize=K.FONT, pad=5)
    hs = [Line2D([], [], marker="o", ls="none", ms=9, mfc="white", mec=K.ROLE[r], mew=1.8, label=r)
          for r in ["Mesophilic", "Thermophilic", "Not reported"]]
    hs.append(Line2D([], [], marker="s", ls="none", ms=11, mfc="none", mec=K.INK, mew=1.3,
                     label="Missed by the trees"))
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.3, labelspacing=0.3,
              borderaxespad=0.2)
    tx, ty = K.map_proj(178, -56)
    ax.text(float(tx), float(ty), f"{len(V35)} full-scale digesters · {V35.Country.nunique()} countries",
            ha="right", va="bottom")
    ai = fig.add_axes([x0 + w - wi, y1 - title - hi, wi, hi])
    K.basemap(ai, EUROPE)
    K.frame(ai)
    ai.set_title("Europe", loc="left", fontsize=K.FONT, pad=4)
    eu = V35[(V35.lon.between(EUROPE[0], EUROPE[1])) & (V35.lat.between(EUROPE[2], EUROPE[3]))]
    _points(ai, eu, 30, 62, 14e3)


# ---------------------------------------------------------------- b: genus ratio by regime and platform
RULE = pd.read_csv(os.path.join(K.RES, "genus_ratio_rule", "external_rule_predictions.csv"))
INNER = pd.read_csv(os.path.join(K.RES, "genus_ratio_rule", "internal_rule_predictions.csv"))
RATIO = r"$\it{Methanothermobacter}$ / $\it{Methanothrix}$"


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    i = INNER[(INNER.level == "study") & (INNER.rule == "ratio_fixed")]
    e = RULE[RULE.pair == "Methanothermobacter / Methanothrix"]
    cut = e.cut.iloc[0]
    groups = [("Metagenomes", i.score.values, i.z.values)]
    for reg, lab in [("V35", "16S V3–V5"), ("V4", "16S V4")]:
        d = e[e.region == reg]
        groups.append((lab, d.log_ratio.values, (d.reported == "Thermophilic").astype(int).values))
    rng = np.random.default_rng(4)
    for k, (lab, s, z) in enumerate(groups):
        for zz, dx, reg in [(0, -0.2, "Mesophilic"), (1, 0.2, "Thermophilic")]:
            v = s[z == zz]
            ax.scatter(k + dx + rng.uniform(-0.13, 0.13, len(v)), v / np.log(10), s=17, c=K.ROLE[reg],
                       edgecolors=K.edge(K.ROLE[reg]), linewidths=0.5, zorder=3, label=reg if k == 0 else None)
            ax.plot([k + dx - 0.16, k + dx + 0.16], [np.median(v) / np.log(10)] * 2, color=K.INK, lw=2.0, zorder=5)
    ax.axhline(cut / np.log(10), color=K.INK, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.set_xticks(range(3))
    ax.set_xticklabels([g[0].replace(" ", "\n") for g in groups], linespacing=1.1)
    ax.set_xlim(-0.5, 2.5)
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_yticklabels(["10$^{-4}$", "10$^{-2}$", "1", "10$^{2}$", "10$^{4}$"])
    ax.set_ylim(-4.6, 4.6)
    ax.set_ylabel(RATIO)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8, markerscale=1.5)
    K.style(ax)


# ---------------------------------------------------------------- c: rules on MiDAS 5
XR = pd.read_csv(os.path.join(K.RES, "genus_ratio_rule", "external_rules.csv")).set_index(["region", "rule"])
_S = pd.read_csv(os.path.join(K.RES, "genus_ratio_rule", "single_genus.csv"))
_M = _S[_S.data == "Metagenomes, withheld study"].rename(columns={"lo": "BAcc_lo", "hi": "BAcc_hi"}).set_index("marker")
_S = _S[_S.data.str.startswith("MiDAS") & _S.marker.str.endswith("alone")].rename(columns={"marker": "rule", "lo": "BAcc_lo", "hi": "BAcc_hi"})
_S["region"] = _S.data.str.split().str[-1]
XR = pd.concat([XR, _S.set_index(["region", "rule"])])
RULES = [("gate_12", "Boosted trees,\n12 genera"), ("logistic_12", "Logistic,\n12 genera"),
         ("ratio_fixed", r"$\it{Methanothermobacter}$" + "\n/ " + r"$\it{Methanothrix}$"), ("ratio_selected", r"$\it{Methanothermobacter}$" + "\n/ " + r"$\it{Methanobacterium}$"),
         ("Methanothermobacter alone", r"$\it{Methanothermobacter}$" + "\nalone"), ("Methanothrix alone", r"$\it{Methanothrix}$" + "\nalone")]
REG = [("META", "Metagenomes", K.PAL[6], "D", 0.24), ("V35", "V3–V5", K.ROLE["external"], "o", 0.0), ("V4", "V4", K.ROLE["INT"], "s", -0.24)]
_I = pd.read_csv(os.path.join(K.RES, "genus_ratio_rule", "internal_rules.csv")).query("level == 'study'").set_index("rule")
META = {"gate_12": _I.loc["gate_12"], "logistic_12": _I.loc["logistic_12"], "ratio_fixed": _M.loc["Ratio"],
        "ratio_selected": _M.loc["Methanothermobacter / Methanobacterium"],
        "Methanothermobacter alone": _M.loc["Methanothermobacter alone"], "Methanothrix alone": _M.loc["Methanothrix alone"]}


def draw_c(fig, ss):
    g = ss.subgridspec(1, 2, wspace=0.24)
    for j, (col, lab, lim, ticks) in enumerate([("AUC", "Regime AUC", (0.66, 1.03), [0.7, 0.85, 1.0]),
                                                ("BAcc", "Balanced accuracy", (0.5, 1.04), [0.6, 0.8, 1.0])]):
        ax = fig.add_subplot(g[j])
        for reg, rl, c, mk, dy in REG:
            for i, (k, _) in enumerate(RULES):
                r = META[k] if reg == "META" else XR.loc[(reg, k)]
                y = len(RULES) - 1 - i + dy
                ax.plot([r[col + "_lo"], r[col + "_hi"]], [y, y], color=K.edge(c), lw=1.8, zorder=2)
                ax.plot(r[col], y, mk, ms=8 if mk != "D" else 7, mfc=c, mec=K.edge(c), mew=1.0, zorder=3, label=rl if i == 0 else None)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xlabel(lab)
        ax.set_ylim(-0.6, len(RULES) - 0.4)
        ax.set_yticks(range(len(RULES))[::-1])
        ax.set_yticklabels([l for _, l in RULES] if j == 0 else [], linespacing=1.05)
        K.style(ax)
        if j == 1:
            ax.legend(loc="lower right", bbox_to_anchor=(1.04, 1.0), ncol=3, handletextpad=0.1, columnspacing=0.8)


# ---------------------------------------------------------------- d: all 66 genus pairs, inside vs outside
PAIRS = pd.read_csv(os.path.join(K.RES, "genus_ratio_rule", "all_pairs.csv"))


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    d = PAIRS[PAIRS.region == "V35"]
    h = d.pair.str.startswith("Methanothermobacter /").values
    for m, c, lab, z in [(~h, K.PAL[2], "Other pairs (55)", 2), (h, K.PAL[0], r"$\it{Methanothermobacter}$ pairs (11)", 3)]:
        ax.scatter(d.internal_BAcc[m], d.external_BAcc[m], s=44, c=c, edgecolors=K.edge(c), linewidths=0.8, zorder=z, label=lab)
    ax.plot([0.2, 1], [0.2, 1], color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.axhline(XR.loc[("V35", "gate_12"), "BAcc"], color=K.INK, lw=1.0, ls=(0, (1, 2)), zorder=1)
    ax.set_xlim(0.54, 0.95)
    ax.set_ylim(0.2, 1.0)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Internal balanced accuracy")
    ax.set_ylabel("External balanced accuracy")
    ax.legend(loc="lower center", bbox_to_anchor=(0.40, 1.0), ncol=1, handletextpad=0.1, labelspacing=0.25)
    K.style(ax)


# ---------------------------------------------------------------- e: predicted vs reported temperature
def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    d = V35[V35.Temperature_range.isin(LAB) & V35.Temperature.notna()]
    bias = float((d.point - d.Temperature).mean())
    mae = float((d.point - d.Temperature).abs().mean())
    for r in LAB:
        dd = d[d.Temperature_range == r]
        ax.scatter(dd.Temperature, dd.point, s=34, facecolor=K.ROLE[r], edgecolor=K.edge(K.ROLE[r]), lw=0.7,
                   zorder=3, label=r)
    g = np.array([10, 65])
    ax.plot(g, g, color=K.INK, lw=1.1, zorder=2)
    ax.plot(g, g + bias, color=K.MUTED, lw=1.3, ls=(0, (5, 3)), zorder=2)
    ax.text(0.03, 0.97, f"MAE {mae:.1f} °C\nBias {bias:.1f} °C".replace("-", "−"), transform=ax.transAxes,
            ha="left", va="top",
            linespacing=1.3)
    ax.set_xlim(12, 62)
    ax.set_ylim(12, 62)
    ax.set_xticks([20, 40, 60])
    ax.set_yticks([20, 40, 60])
    ax.set_xlabel("Reported temperature (°C)")
    ax.set_ylabel("Predicted (°C)")
    h, l = [], []
    h += [Line2D([], [], color=K.INK, lw=1.1), Line2D([], [], color=K.MUTED, lw=1.3, ls=(0, (5, 3)))]
    l += ["1:1", "Mean bias"]
    ax.legend(h, l, loc="upper left", bbox_to_anchor=(0.0, 0.83), handletextpad=0.3, borderaxespad=0.1,
              labelspacing=0.3, handlelength=1.6)
    K.style(ax)


# ---------------------------------------------------------------- f: temperature error of simple baselines
BASE = pd.read_csv(os.path.join(K.RES, "within_regime", "external_temperature_baselines.csv"))
BL = [("Boosted trees, 12 genera", "Temperature model"),
      ("Gate, regime median", "Median of regime\ngiven by the trees"), ("Two-genus rule, regime median", "Median of regime\ngiven by the ratio"),
      ("Constant, local median", "Median of\nthe survey")]


def draw_f(fig, ss):
    ax = fig.add_subplot(ss)
    d = BASE[BASE.region == "V35"].set_index("predictor")
    for i, (k, lab) in enumerate(BL):
        y = len(BL) - 1 - i
        ax.plot([d.MAE[k], d.MAE_thermo[k]], [y, y], color=K.MUTED, lw=1.4, zorder=1)
        ax.plot(d.MAE[k], y, "o", ms=9.5, mfc=K.ROLE["external"], mec=K.edge(K.ROLE["external"]), zorder=3,
                label="All digesters (236)" if i == 0 else None)
        ax.plot(d.MAE_thermo[k], y, "D", ms=8.5, mfc=K.ROLE["Thermophilic"], mec=K.edge(K.ROLE["Thermophilic"]), zorder=3,
                label="Thermophilic (12)" if i == 0 else None)
    ax.set_yticks(range(len(BL))[::-1])
    ax.set_yticklabels([l for _, l in BL], linespacing=1.05)
    ax.set_ylim(-0.6, len(BL) - 0.4)
    ax.set_xlim(0, 18)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("Mean absolute error (°C)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.0)
    K.style(ax)


# ---------------------------------------------------------------- g: recalibration with k local labels
KS = pd.read_csv(os.path.join(K.RES, "kshot_constant_baseline", "kshot_constant_summary.csv"))
KM = [("Threshold only", "Threshold only", K.ROLE["study"], "o", -1.0), ("Shift + threshold", "Shift + threshold", K.ROLE["country"], "s", 0.0),
      ("Local mean only", "Local mean, no microbiome", K.PAL[6], "^", 1.0)]


def draw_g(fig, ss):
    g = ss.subgridspec(1, 3, wspace=0.5)
    base = pd.read_csv(os.path.join(EXT, "external_sets_recalibration.csv"))
    b0 = base[(base.region == "V35") & (base.variant == "INT") & (base.k == 0)].iloc[0]
    dr = KS[KS.setting == "MiDAS V35"]
    for j, (col, z0, lab, lim, ticks) in enumerate([
            ("coverage", b0.coverage, "Coverage, all digesters", (0.0, 1.03), [0, 0.5, 1.0]),
            ("coverage_thermo", b0.coverage_thermo, "Coverage, thermophilic", (0.0, 1.03), [0, 0.5, 1.0]),
            ("width", b0.mean_size_C, "Set width (°C)", (20, 37), [20, 25, 30, 35])]):
        ax = fig.add_subplot(g[j])
        for m, name, c, mk, dx in KM:
            d = dr[dr.method == m].sort_values("k")
            ax.plot(d.k + dx, d[col], color=K.edge(c), lw=1.6, zorder=2)
            if j == 0:
                ax.vlines(d.k + dx, d.cov_p05, d.cov_p95, color=K.edge(c), lw=1.4, zorder=2)
            ax.plot(d.k + dx, d[col], mk, ms=8.5, mfc=c, mec=K.edge(c), mew=1.0, zorder=3, label=name)
        ax.plot(0, z0, "o", ms=9, mfc="white", mec=K.INK, mew=1.2, zorder=4, label="No local labels")
        if j < 2:
            ax.axhline(0.9, color=K.MUTED, lw=1.0, ls=(0, (2, 2)), zorder=0)
        ax.set_xlim(-3, 44)
        ax.set_xticks([0, 10, 20, 40])
        ax.set_ylim(*lim)
        ax.set_yticks(ticks)
        ax.set_xlabel("Labelled digesters, k")
        ax.set_ylabel(lab)
        K.style(ax)
        if j == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4, handletextpad=0.3, columnspacing=1.6)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d, "e": draw_e, "f": draw_f, "g": draw_g}
SIZES = {"a": (13.0, 4.6), "b": (5.0, 4.6), "c": (6.4, 4.4), "d": (4.6, 4.8), "e": (4.8, 4.4), "f": (6.4, 4.4), "g": (13.0, 4.0)}


def main():
    K.setup()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
                         "mathtext.default": "regular"})
    fig = plt.figure(figsize=(13.0, 16.4))
    gs = fig.add_gridspec(4, 1, height_ratios=[4.6, 4.3, 3.9, 3.3], hspace=0.17, left=0.035, right=0.99, top=0.985, bottom=0.01)
    r2 = gs[1].subgridspec(1, 3, width_ratios=[1.0, 1.32, 0.95], wspace=0.15)
    r3 = gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.15)
    K.draw_panel(fig, gs[0], "a", draw_a)
    K.draw_panel(fig, r2[0], "b", draw_b)
    K.draw_panel(fig, r2[1], "c", draw_c)
    K.draw_panel(fig, r2[2], "d", draw_d)
    K.draw_panel(fig, r3[0], "e", draw_e)
    K.draw_panel(fig, r3[1], "f", draw_f)
    K.draw_panel(fig, gs[3], "g", draw_g)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "fig6.py",
                       "Panels b-d use results/genus_ratio_rule, panel f results/within_regime, panel g "
                       "results/kshot_constant_baseline. Map points sharing coordinates are spread on a small spiral for "
                       "display only.")
    print("Fig. 6 written to", OUT)


if __name__ == "__main__":
    main()
