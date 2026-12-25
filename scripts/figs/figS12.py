"""Fig. S12 | External test on MiDAS 5: details.

a reads assigned to the 12 archaeal genera per sample (V3-V5 archaeal primers vs V4 universal primers), 1,000-read cut-off
from amendment v1.2 implementation notes; b V4 replicate: predicted vs reported temperature; c regime cut-off:
sensitivity and specificity with the fixed 0.5 cut-off (locked) and the k-shot cut-off (exploratory E1); d k-shot
recalibration draws on V3-V5 (proportional sampling, INT sets): coverage and thermophilic coverage per draw for R0
(locked) and R1/R2 (exploratory E1); e per-country mesophilic and thermophilic digesters classified correctly at the
locked 0.5 cut-off (V3-V5 and V4).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.metrics import roc_auc_score
import figkit_ad as K

STEM = "FigS12_external_details"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
EXT = os.path.join(K.RES, "external_MiDAS5")
RCL = os.path.join(EXT, "exploratory_recalibration")
PRED = pd.read_csv(os.path.join(EXT, "external_digester_predictions.csv"))
LAB = ["Mesophilic", "Thermophilic"]
REGION = {"V35": ("V3–V5", K.ROLE["external"]), "V4": ("V4", K.ROLE["INT"])}
METH = {"R0": ("R0", K.ROLE["study"], "o"), "R1": ("R1", K.ROLE["country"], "s"),
        "R2": ("R2", K.ROLE["continent"], "^")}
CUT = 1000




def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    r = pd.read_csv(os.path.join(EXT, "external_read_filter.csv"), index_col=0)
    bins = np.logspace(0, np.log10(2.5e5), 36)
    hs = []
    for reg in ["V35", "V4"]:
        lab, c = REGION[reg]
        v = r.loc[r.region == reg, "reads_12genera"].clip(lower=1).values
        kept = int(r.loc[r.region == reg, "kept"].sum())
        ax.hist(v, bins=bins, histtype="stepfilled", color=c, alpha=0.45, lw=0)
        ax.hist(v, bins=bins, histtype="step", color=K.edge(c), lw=1.6)
        hs.append(Patch(facecolor=c, edgecolor=K.edge(c), label=f"{lab}: {kept}/{len(v)} kept"))
    ax.axvline(CUT, color=K.INK, lw=1.2, ls=(0, (4, 3)))
    hs.append(Line2D([], [], color=K.INK, lw=1.2, ls=(0, (4, 3)), label="1,000 reads"))
    ax.set_xscale("log")
    ax.set_xlim(1, 2.5e5)
    ax.set_xticks([1, 1e2, 1e4])
    ax.set_xticklabels(["1", "10²", "10⁴"])
    ax.set_xlabel("Reads on the 12 genera")
    ax.set_ylabel("Samples")
    ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.02, 1.01), borderaxespad=0.1, handlelength=1.2,
              handletextpad=0.5, labelspacing=0.25)
    K.style(ax)


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    d = PRED[(PRED.region == "V4") & PRED.Temperature_range.isin(LAB)]
    z = (d.Temperature_range == "Thermophilic").astype(int)
    auc = roc_auc_score(z, d.p_thermo)
    dn = d[d.Temperature.notna()]
    bias = float((dn.point - dn.Temperature).mean())
    mae = float((dn.point - dn.Temperature).abs().mean())
    for r in LAB:
        dd = dn[dn.Temperature_range == r]
        ax.scatter(dd.Temperature, dd.point, s=34, facecolor=K.ROLE[r], edgecolor=K.edge(K.ROLE[r]), lw=0.7,
                   zorder=3)
    g = np.array([10, 65])
    ax.plot(g, g, color=K.INK, lw=1.1, zorder=2)
    ax.plot(g, g + bias, color=K.MUTED, lw=1.3, ls=(0, (5, 3)), zorder=2)
    ax.text(0.03, 0.97, f"AUC {auc:.3f}\nMAE {mae:.1f} °C\nBias {bias:.1f} °C".replace("-", "−"),
            transform=ax.transAxes, ha="left", va="top", linespacing=1.3)
    ax.set_xlim(12, 62)
    ax.set_ylim(12, 62)
    ax.set_xticks([20, 40, 60])
    ax.set_yticks([20, 40, 60])
    ax.set_xlabel("Reported temperature (°C)")
    ax.set_ylabel("Predicted, V4 (°C)")
    hs = [Line2D([], [], marker="o", ls="none", ms=7, mfc=K.ROLE[r], mec=K.edge(K.ROLE[r]), label=r) for r in LAB]
    hs += [Line2D([], [], color=K.INK, lw=1.1, label="1:1"),
           Line2D([], [], color=K.MUTED, lw=1.3, ls=(0, (5, 3)), label="Mean bias")]
    ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.02, 1.01), ncol=2, borderaxespad=0.1,
              handletextpad=0.3, labelspacing=0.3, handlelength=1.6, columnspacing=1.0)
    K.style(ax)


def _country():
    d = PRED[PRED.Temperature_range.isin(LAB)].copy()
    d["z"] = (d.Temperature_range == "Thermophilic").astype(int)
    d["hit"] = ((d.p_thermo >= 0.5).astype(int) == d.z)
    names = {"Czech Republic": "Czechia", "United Arab Emirates": "UAE", "Republic of Korea": "Korea"}
    d["cty"] = d.Country.map(lambda c: names.get(c, c))
    s = d.groupby(["cty", "region", "Temperature_range"]).hit.agg(["sum", "size"])
    n35 = d[d.region == "V35"].groupby("cty").size()
    cont = d.groupby("cty").Continent.first()
    corder = ["Europe", "Asia", "Oceania", "North America", "South America"]
    order = sorted(n35.index, key=lambda c: (corder.index(cont[c]), -n35[c]))
    return s, order, cont


CCOLS = [("V35", "Mesophilic"), ("V35", "Thermophilic"), ("V4", "Mesophilic"), ("V4", "Thermophilic")]
FRAC_CMAP = LinearSegmentedColormap.from_list("pal_frac", [K.PAL[0], "#FFFFFF", K.PAL[3]])


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    s, order, cont = _country()
    M = np.full((len(order), len(CCOLS)), np.nan)
    for i, c in enumerate(order):
        for j, key in enumerate(CCOLS):
            k = (c,) + key
            if k in s.index:
                hit, n = s.loc[k]
                M[i, j] = hit / n
                ax.text(j, i, f"{int(hit)}/{int(n)}", ha="center", va="center", color=K.INK)
            else:
                ax.text(j, i, "–", ha="center", va="center", color=K.MUTED)
    ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=FRAC_CMAP, norm=TwoSlopeNorm(0.5, 0, 1),
              interpolation="none")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xticks(range(len(CCOLS)))
    ax.set_xticklabels(["Meso", "Thermo", "Meso", "Thermo"])
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(1.5, color="white", lw=4)
    prev = None
    for i, c in enumerate(order):
        if prev is not None and cont[c] != cont[prev]:
            ax.axhline(i - 0.5, color=K.INK, lw=1.0)
        prev = c
    tr = ax.get_xaxis_transform()
    for x0, x1, lab in [(0, 1, "V3–V5"), (2, 3, "V4")]:
        ax.plot([x0 - 0.4, x1 + 0.4], [1.075, 1.075], color=K.INK, lw=1.2, transform=tr, clip_on=False)
        ax.text((x0 + x1) / 2, 1.085, lab, ha="center", va="bottom", transform=tr)
    ax.set_xlim(-0.5, len(CCOLS) - 0.5)
    ax.set_ylim(len(order) - 0.5, -0.5)


def _box(ax, data, x, c, width=0.8):
    q = np.percentile(data, [5, 25, 50, 75, 95])
    ax.vlines(x, q[0], q[4], color=K.edge(c), lw=1.4, zorder=2)
    ax.add_patch(plt.Rectangle((x - width / 2, q[1]), width, max(q[3] - q[1], 0.004), facecolor=c,
                               edgecolor=K.edge(c), lw=1.1, zorder=3))
    ax.hlines(q[2], x - width / 2, x + width / 2, color=K.INK, lw=1.8, zorder=4)
    ax.plot(x, np.mean(data), "o", ms=4.5, mfc="white", mec=K.INK, mew=1.0, zorder=5)


def draw_d(fig, ss):
    g = ss.subgridspec(1, 2, wspace=0.45)
    dr = pd.read_csv(os.path.join(RCL, "recalibration_draws.csv"))
    dr = dr[(dr.region == "V35") & (dr.design == "proportional") & (dr.variant == "INT")]
    ks = [10, 20, 40]
    for j, (col_, lab) in enumerate([("coverage", "Coverage per draw"),
                                     ("coverage_thermo", "Thermophilic coverage per draw")]):
        ax = fig.add_subplot(g[j])
        for ki, k in enumerate(ks):
            for mi, m in enumerate(METH):
                v = dr[(dr.k == k) & (dr.method == m)][col_].dropna().values
                _box(ax, v, ki * 4 + mi, METH[m][1])
        ax.axhline(0.9, color=K.INK, lw=1.0, ls=(0, (1, 2)), zorder=1)
        ax.set_xticks([1, 5, 9])
        ax.set_xticklabels([f"k = {k}" for k in ks])
        ax.set_xlim(-0.8, 10.8)
        ax.set_ylim(-0.03, 1.03) if j else ax.set_ylim(0.55, 1.01)
        ax.set_yticks([0, 0.5, 1.0] if j else [0.6, 0.8, 1.0])
        ax.set_ylabel(lab)
        ax.tick_params(axis="x", length=0)
        K.style(ax)
        if j == 0:
            hs = [Patch(facecolor=METH[m][1], edgecolor=K.edge(METH[m][1]), label=l)
                  for m, l in [("R0", "Threshold only"), ("R1", "Shift + threshold"),
                               ("R2", "Linear + threshold")]]
            hs += [Line2D([], [], color=K.INK, lw=1.0, ls=(0, (1, 2)), label="Nominal 90%")]
            ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=2, borderaxespad=0.2,
                      handlelength=1.3, columnspacing=1.2, handletextpad=0.4, labelspacing=0.3)


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    c = pd.read_csv(os.path.join(RCL, "regime_cut_summary.csv"))
    for reg in ["V35", "V4"]:
        lab, col = REGION[reg]
        f = c[(c.region == reg) & (c.rule == "fixed 0.5")][["sens", "spec"]].mean()
        ax.plot(f.spec, f.sens, "*", ms=17, mfc=col, mec=K.edge(col), mew=1.1, zorder=5)
        for design, mk in [("proportional", "o"), ("enriched", "s")]:
            d = c[(c.region == reg) & (c.design == design) & (c.rule == "k-shot cut")].sort_values("k")
            ax.plot(d.spec, d.sens, color=K.edge(col), lw=1.2, zorder=2)
            ax.plot(d.spec, d.sens, mk, ms=8, mfc=col if design == "proportional" else "white", mec=K.edge(col),
                    mew=1.3, ls="none", zorder=3)
            if reg != "V35":
                continue
            groups = []                                  # merge labels of points that coincide
            for _, r in d.iterrows():
                for gr in groups:
                    if abs(gr[0] - r.spec) < 0.006 and abs(gr[1] - r.sens) < 0.02:
                        gr[2].append(int(r.k))
                        break
                else:
                    groups.append([r.spec, r.sens, [int(r.k)]])
            dx, ha = (-8, "right") if design == "proportional" else (8, "left")
            for x_, y_, ks in groups:
                ax.annotate(", ".join(str(k) for k in ks), (x_, y_), xytext=(dx, 0), textcoords="offset points",
                            ha=ha, va="center", color=K.INK)
    ax.set_xlim(0.82, 1.0)
    ax.set_ylim(0.2, 0.9)
    ax.set_xticks([0.85, 0.9, 0.95, 1.0])
    ax.set_xticklabels(["0.85", "0.90", "0.95", "1"])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Specificity (mesophilic)")
    ax.set_ylabel("Sensitivity (thermophilic)")
    K.style(ax)
    hs = [Line2D([], [], marker="*", ls="none", ms=15, mfc=K.MUTED, mec=K.INK, label="Fixed 0.5"),
          Line2D([], [], marker="o", ls="none", ms=8, mfc=K.MUTED, mec=K.INK, label="k local, proportional"),
          Line2D([], [], marker="s", ls="none", ms=8, mfc="white", mec=K.INK, mew=1.3, label="k local, enriched"),
          Patch(facecolor=REGION["V35"][1], edgecolor=K.edge(REGION["V35"][1]), label="V3–V5"),
          Patch(facecolor=REGION["V4"][1], edgecolor=K.edge(REGION["V4"][1]), label="V4")]
    ax.legend(handles=hs, loc="lower left", borderaxespad=0.1, handletextpad=0.3, labelspacing=0.3, handlelength=1.3)


from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
V35P, V4P = PRED[PRED.region == "V35"].copy(), PRED[PRED.region == "V4"].copy()
SEED = 20261209


# ---------------------------------------------------------------- b: ROC + AUC within countries
def _roc_band(z, p, rng, n=1000):
    grid = np.linspace(0, 1, 101)
    tprs = []
    for _ in range(n):
        i = rng.integers(0, len(z), len(z))
        if 0 < z[i].sum() < len(z):
            f, t, _ = roc_curve(z[i], p[i])
            tprs.append(np.interp(grid, f, t))
    return grid, np.percentile(tprs, 2.5, axis=0), np.percentile(tprs, 97.5, axis=0)


def _auc_ci(z, p, rng, n=2000):
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(z), len(z))
        if 0 < z[i].sum() < len(z):
            bs.append(roc_auc_score(z[i], p[i]))
    return np.percentile(bs, [2.5, 97.5])


def draw_roc(fig, ss):
    g = ss.subgridspec(1, 2, width_ratios=[1.0, 0.75], wspace=0.85)
    ax = fig.add_subplot(g[0])
    rng = np.random.default_rng(SEED)
    for d, lab, col in [(V35P, "V3–V5", K.ROLE["external"]), (V4P, "V4", K.ROLE["INT"])]:
        d = d[d.Temperature_range.isin(LAB)]
        z = (d.Temperature_range == "Thermophilic").astype(int).values
        p = d.p_thermo.values
        gx, lo, hi = _roc_band(z, p, rng)
        ax.fill_between(gx, lo, hi, color=col, alpha=0.35, lw=0)
        f, t, _ = roc_curve(z, p)
        ax.plot(f, t, color=K.edge(col), lw=2.0, label=f"{lab}  {roc_auc_score(z, p):.2f}")
    ax.plot([0, 1], [0, 1], color=K.MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", title="AUC", title_fontsize=K.FONT, handlelength=0.9, handletextpad=0.5, borderaxespad=0.1,
              alignment="right")
    K.style(ax)
    # AUC within countries (V3-V5)
    a2 = fig.add_subplot(g[1])
    d = V35P[V35P.Temperature_range.isin(LAB)].copy()
    d["z"] = (d.Temperature_range == "Thermophilic").astype(int)
    rows = [("All", d), ("No Denmark", d[d.Country != "Denmark"])]
    names = {"Czech Republic": "Czechia"}
    for c in d[d.z == 1].Country.value_counts().index:
        rows.append((names.get(c, c), d[d.Country == c]))
    yy = np.arange(len(rows))[::-1]
    for y, (lab, dd) in zip(yy, rows):
        a = roc_auc_score(dd.z, dd.p_thermo)
        nt = int(dd.z.sum())
        if lab in ("All", "No Denmark"):
            lo, hi = _auc_ci(dd.z.values, dd.p_thermo.values, rng)
            a2.hlines(y, lo, hi, color=K.edge(K.ROLE["external"]), lw=1.8)
        a2.plot(a, y, "o", ms=8.5, mfc=K.ROLE["external"] if nt > 1 else "white",
                mec=K.edge(K.ROLE["external"]), mew=1.3, zorder=3)
        a2.text(1.04, y, f"{nt}/{len(dd)}", ha="left", va="center", transform=a2.get_yaxis_transform())
    a2.axvline(0.8, color=K.MUTED, lw=1.0, ls=(0, (4, 3)))
    a2.axhline(len(rows) - 2.5, color=K.LIGHT, lw=1.2)
    a2.set_yticks(yy)
    a2.set_yticklabels([r[0] for r in rows])
    a2.set_xlim(0.5, 1.04)
    a2.set_xticks([0.6, 0.8, 1.0])
    a2.set_ylim(-0.6, len(rows) - 0.4)
    a2.set_xlabel("AUC (V3–V5)")
    K.style(a2)


DRAW = {"a": draw_roc, "b": draw_a, "c": draw_b, "d": draw_e, "e": draw_d, "f": draw_c}   # letters in reading order
SIZES = {"a": (6.0, 3.1), "b": (3.3, 3.3), "c": (4.5, 3.7), "d": (4.7, 3.7), "e": (5.5, 4.6), "f": (3.9, 4.7)}


def main():
    K.setup()
    fig = plt.figure(figsize=(9.3, 11.5))
    gs = fig.add_gridspec(3, 12, height_ratios=[3.05, 3.5, 4.5], hspace=0.07, wspace=0.6,
                          left=0.035, right=0.99, top=0.985, bottom=0.01)
    K.draw_panel(fig, gs[0, :8], "a", draw_roc)
    K.draw_panel(fig, gs[0, 8:], "b", draw_a)
    K.draw_panel(fig, gs[1, :6], "c", draw_b)
    K.draw_panel(fig, gs[1, 6:], "d", draw_e)
    K.draw_panel(fig, gs[2, :7], "e", draw_d)
    K.draw_panel(fig, gs[2, 7:], "f", draw_c)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS12.py",
                       "Panels c and d: R0 and the fixed 0.5 cut-off are locked (amendment v1.2); R1, R2 and the "
                       "k-shot cut-off are exploratory analysis E1 (protocol/EXPLORATORY_E1_MiDAS_recalibration.md). "
                       "Boxes: interquartile range; whiskers: 5th-95th percentiles over draws; white dot: mean.")
    print("Fig. S12 written to", OUT)


if __name__ == "__main__":
    main()
