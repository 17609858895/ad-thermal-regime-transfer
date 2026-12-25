"""Fig. S1 | Samples, analysis sets and feature views.

a samples and studies entering each analysis set, stacked by reported thermal regime (MiDAS 5 digesters shown as the
external set); b feature views: number of features and fraction of zero entries, with the three locked feature sets;
c sequencing depth per study (reads, log scale), coloured by reported regime, studies ordered by country.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import figkit_ad as K

sys.path.insert(0, os.path.join(K.ROOT, "scripts"))
from common import load  # noqa: E402

STEM = "FigS1_data_sets"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
REG = ["Mesophilic", "Thermophilic", "Psychrophilic", "Not reported"]

meta, views = load()
meta["regime"] = K.temperature_group(meta)
EXT = pd.read_csv(os.path.join(K.RES, "external_MiDAS5", "external_digester_predictions.csv"))


def _zero(name, cols=None):
    X = pd.read_csv(os.path.join(K.DATA, name), index_col=0)
    X = X[[c for c in X.columns if c.startswith("Methano")]] if cols == "genera" else X
    return float((X.fillna(0).values == 0).mean())


# zero entries of the untransformed tables behind each view (diversity indices are never zero)
_arc0 = _zero("X_arc.csv", "genera")
ZERO = {"ARC": _arc0, "ARCRAW": _arc0, "FUN": _zero("X_fun.csv"), "DIV": 0.0, "FAM": _zero("X_mag_family.csv"),
        "MAG": _zero("X_mag.csv")}


def _counts(d, col="regime"):
    return {r: int((d[col] == r).sum()) for r in REG}


def analysis_sets():
    m = meta
    num = m[m.temp_C.notna()]
    scr = m[m.temp_regime.notna()]
    dml = pd.read_csv(os.path.join(K.RES, "dml_temperature", "propensity.csv"))
    dmls = m[m["sample"].isin(dml["sample"])]
    unrep = m[m.temp_C.isna()]
    rows = [("All metagenomes", m, m.study.nunique()),
            ("With temperature", num, num.study.nunique()),
            ("Regime screening", scr, scr.study.nunique()),
            ("Adjusted effects", dmls, dmls.study.nunique()),
            ("No temperature", unrep, unrep.study.nunique())]
    out = [(name, _counts(d), f"{s} studies") for name, d, s in rows]
    for reg, lab in [("V35", "MiDAS 5, V3–V5"), ("V4", "MiDAS 5, V4")]:
        e = EXT[EXT.region == reg].copy()
        e["regime"] = e.Temperature_range.where(e.Temperature_range.isin(["Mesophilic", "Thermophilic"]),
                                                "Not reported")
        out.append((lab, _counts(e), f"{e.Country.nunique()} countries"))
    return out


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    rows = analysis_sets()
    y = np.arange(len(rows))[::-1].astype(float)
    y[-2:] -= 0.45                                 # external block slightly apart
    for yi, (name, cnt, note) in zip(y, rows):
        left = 0
        for r in REG:
            v = cnt[r]
            if v == 0:
                continue
            c = K.ROLE[r]
            ax.barh(yi, v, left=left, height=0.66, color=c, edgecolor=K.edge(c), lw=0.8, zorder=2)
            left += v
        ax.text(left + 8, yi, f"{left} · {note}", va="center", ha="left")
    ax.axhline(y[-2] + 0.72, color=K.LIGHT, lw=1.4, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 560)
    ax.set_xticks([0, 100, 200, 300])
    ax.spines["bottom"].set_bounds(0, 300)
    ax.set_xlabel("Samples or digesters")
    K.style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    hs = [Patch(facecolor=K.ROLE[r], edgecolor=K.edge(K.ROLE[r]), lw=0.8, label=K.regime_label(r)) for r in REG]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.1,
              columnspacing=1.2, borderaxespad=0.1)


VIEWROWS = [("ARC", "ARC", "Archaea (CLR)"), ("ARCRAW", "ARC", "Archaea (%)"),
            ("FUN", "FUN", "Functions"), ("DIV", "DIV", "Diversity"),
            ("FAM", "FAM", "MAG families"), ("MAG", "MAG", "MAGs")]
# locked feature sets: main (121), sensitivity (+395 MAGs) and the 16S-compatible set (12 genera, CLR and %)
SETS = [("Main", {"ARC", "ARCRAW", "FUN", "DIV", "FAM"}), ("+MAGs", {"ARC", "ARCRAW", "FUN", "DIV", "FAM", "MAG"}),
        ("16S", {"ARC", "ARCRAW"})]


def draw_b(fig, ss):
    g = ss.subgridspec(1, 3, width_ratios=[1.0, 0.62, 0.82], wspace=0.24)
    ax = fig.add_subplot(g[0])
    ax2 = fig.add_subplot(g[1], sharey=ax)
    ax3 = fig.add_subplot(g[2], sharey=ax)
    y = np.arange(len(VIEWROWS))[::-1]
    for yi, (v, role, lab) in zip(y, VIEWROWS):
        n = views[v].shape[1]
        c = K.ROLE[role]
        ax.barh(yi, n, height=0.62, color=c, edgecolor=K.edge(c), lw=0.8, zorder=2,
                alpha=0.55 if v == "ARCRAW" else 1.0)
        ax.text(n * 1.2, yi, str(n), va="center", ha="left")
        zf = ZERO[v]
        ax2.plot([0, zf], [yi, yi], color=K.edge(c), lw=1.2, zorder=2)
        ax2.scatter(zf, yi, s=70, color=c, edgecolor=K.edge(c), lw=0.9, zorder=3, clip_on=False)
        for j, (sname, members) in enumerate(SETS):
            if v in members:
                ax3.scatter(j, yi, s=95, color=K.INK, zorder=3)
            else:
                ax3.scatter(j, yi, s=95, facecolor="white", edgecolor=K.MUTED, lw=1.0, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(3, 3500)
    ax.set_xticks([10, 100])
    ax.set_xticklabels(["10", "100"])
    ax.minorticks_off()
    ax.set_yticks(y)
    ax.set_yticklabels([r[2] for r in VIEWROWS])
    ax.set_ylim(-0.6, len(VIEWROWS) - 0.4)
    ax.set_xlabel("Features")
    K.style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax2.set_xlim(-0.05, 1.0)
    ax2.set_xticks([0, 1.0])
    ax2.set_xticklabels(["0", "1"])
    ax2.set_xlabel("Zeros")
    K.style(ax2)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0, labelleft=False)
    ax3.set_xlim(-0.5, len(SETS) - 0.5)
    K.style(ax3, x=False, y=False)
    ax3.set_xticks([])
    for j, (sname, _) in enumerate(SETS):
        ax3.text(j, -0.75, sname, ha="center", va="top", rotation=90)
    ax3.text(1, len(VIEWROWS) - 0.4, "In set", ha="center", va="bottom")


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    m = meta.copy()
    # three large countries first; the others in an order that keeps the two staggered rows of labels apart
    corder = ["China", "Denmark", "Germany", "Brazil", "Luxembourg", "Canada", "Italy", "Poland", "Japan", "Spain",
              "Sweden"]
    assert set(corder) == set(m.country.unique())
    st = (m.groupby("study").agg(country=("country", "first"), depth=("reads_R1", "median"))
          .assign(ci=lambda d: d.country.map({c: i for i, c in enumerate(corder)}))
          .sort_values(["ci", "depth"]))
    xpos = {s: i for i, s in enumerate(st.index)}
    rng = np.random.default_rng(1)
    for r in REG:
        d = m[m.regime == r]
        x = d.study.map(xpos).values + rng.uniform(-0.22, 0.22, len(d))
        c = K.ROLE[r]
        ax.scatter(x, d.reads_R1 / 1e6, s=22, color=c, edgecolor=K.edge(c), lw=0.5, zorder=3, label=r)
    # country spans
    for i, (cty, dd) in enumerate(st.groupby("country", sort=False)):
        xs = [xpos[s] for s in dd.index]
        ax.plot([min(xs) - 0.35, max(xs) + 0.35], [-0.06, -0.06], color=K.INK, lw=1.1,
                transform=ax.get_xaxis_transform(), clip_on=False)
        low = i > 2 and i % 2 == 0                      # stagger labels of countries with few studies
        dx = {"Luxembourg": -0.9, "Italy": 0.2, "Japan": -0.4, "Sweden": 0.2}.get(cty, 0)   # keep neighbours apart
        ax.text(np.mean(xs) + dx, -0.185 if low else -0.085, cty, ha="center", va="top",
                transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_ylim(0.4, 300)
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1", "10", "100"])
    ax.set_ylabel("Reads (millions)")
    ax.set_xlim(-0.8, len(st) - 0.2)
    ax.set_xticks([])
    K.style(ax, x=False)
    ax.spines["bottom"].set_visible(True)
    hs = [Line2D([], [], ls="", marker="o", ms=7, color=K.ROLE[r], mec=K.edge(K.ROLE[r]), label=K.regime_label(r)) for r in REG]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, handletextpad=0.3,
              columnspacing=1.2, borderaxespad=0.1)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c}
SIZES = {"a": (5.4, 3.7), "b": (4.6, 3.7), "c": (9.3, 3.9)}


def main():
    K.setup()
    fig = plt.figure(figsize=(9.3, 7.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.7, 3.9], width_ratios=[1.2, 1.0], hspace=0.09, wspace=0.09,
                          left=0.035, right=0.99, top=0.985, bottom=0.02)
    K.draw_panel(fig, gs[0, 0], "a", draw_a)
    K.draw_panel(fig, gs[0, 1], "b", draw_b)
    K.draw_panel(fig, gs[1, :], "c", draw_c)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS1.py")
    print("Fig. S1 written to", OUT)


if __name__ == "__main__":
    main()
