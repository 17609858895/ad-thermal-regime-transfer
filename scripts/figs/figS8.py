"""Fig. S8 | Coverage by held-out unit.

a per-study coverage of the nominal 90% sets for every locked variant (37 withheld studies, grouped by country), with
the number of labelled samples per study and regime; b coverage and c mean set width for each held-out country (study-
or country-calibrated) and continent (country-calibrated) for INT, MIX2-H and the per-fold selection SEL.
Sources: results/locked_v1_AGG*/per_sample_sets_alpha010.csv (locked protocol and amendment v1.1).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy
import figkit_ad as K

STEM = "FigS8_coverage_by_unit"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
RES = K.RES
COLS = ["INT-rnd", "MIX2-rnd", "INT", "INT-H", "MIX2", "MIX2-H", "MIX3", "MIX3-H", "SEL"]
COL_LAB = ["Interval", "Two-regime", "Interval", "Interval, scaled", "Two-regime", "Two-regime, scaled", "Three-regime",
           "Three-regime, scaled", "Selected per fold"]
COV_CMAP = LinearSegmentedColormap.from_list("pal_cov", [K.PAL[0], "#FFFFFF", K.PAL[3]])
REG = ["Mesophilic", "Thermophilic", "Psychrophilic"]
VARS = ["INT", "MIX2-H", "SEL"]
OFF = {"INT": 0.24, "MIX2-H": 0.0, "SEL": -0.24}

meta = pd.read_csv(os.path.join(K.DATA, "meta.csv"))
meta = meta[meta.temp_C.notna()]
sets = pd.read_csv(os.path.join(RES, "locked_v1_AGG", "per_sample_sets_alpha010.csv"))


def _label(s):
    return s.replace("Unpublished_np", "Unpublished").replace("_np", ", unpub.").replace("_", " ")


def _study_table():
    cov = sets.groupby(["study", "variant"]).covered.mean().unstack()[COLS]
    info = meta.groupby("study").agg(country=("country", "first"), n=("sample", "size"))
    reg = meta.assign(group=K.temperature_group(meta)).groupby(["study", "group"]).size().unstack(fill_value=0).reindex(columns=REG, fill_value=0)
    t = cov.join(info).join(reg)
    corder = meta.groupby("country").size().sort_values(ascending=False).index.tolist()
    t["ci"] = t.country.map({c: i for i, c in enumerate(corder)})
    t = t.sort_values(["ci", "n"], ascending=[True, False])
    return t


def draw_a(fig, ss):
    t = _study_table()
    g = ss.subgridspec(1, 2, width_ratios=[2.05, 0.6], wspace=0.14)
    ax = fig.add_subplot(g[0])
    norm = TwoSlopeNorm(vmin=0.0, vcenter=0.9, vmax=1.0)
    im = ax.imshow(t[COLS].values, aspect="auto", cmap=COV_CMAP, norm=norm, interpolation="none")
    n = len(t)
    ax.set_yticks(range(n))
    ax.set_yticklabels([_label(s) for s in t.index])
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(COL_LAB, rotation=90)
    ax.tick_params(axis="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # country separators and names
    bounds = np.r_[0, np.cumsum(t.groupby("ci", sort=True).size().values)]
    countries = t.groupby("ci", sort=True).country.first().values
    for b in bounds[1:-1]:
        ax.axhline(b - 0.5, color=K.INK, lw=1.2)
    ax.axvline(1.5, color="white", lw=3.0)
    ax.axvline(7.5, color="white", lw=3.0)
    lab_w = max(len(_label(s)) for s in t.index) * 6.4 + 10        # study-label width in points
    br = offset_copy(ax.get_yaxis_transform(), fig=fig, x=-lab_w, units="points")
    for lo, hi, c in zip(bounds[:-1], bounds[1:], countries):
        y = (lo + hi - 1) / 2
        ax.annotate(c, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(-lab_w - 7, 0),
                    textcoords="offset points", ha="right", va="center")
        ax.plot([0, 0], [lo - 0.32, hi - 0.68], color=K.INK, lw=1.2, transform=br, clip_on=False)
    # column group brackets
    tr = ax.get_xaxis_transform()
    for x0, x1, lab in [(0, 1, "Sample"), (2, 7, "Study"), (8, 8, "")]:
        if not lab:
            continue
        ax.plot([x0 - 0.35, x1 + 0.35], [1.012, 1.012], color=K.INK, lw=1.2, transform=tr, clip_on=False)
        ax.text((x0 + x1) / 2 - (0.8 if lab == "Study" else 0), 1.022, lab, ha="center", va="bottom", transform=tr)
    ax.set_xlim(-0.5, len(COLS) - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    cax = ax.inset_axes([0.0, -0.262, 1.0, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 0.9, 1.0])
    cb.set_ticklabels(["0", "0.5", "0.9", "1"])
    cb.set_label("Coverage of withheld study")
    cb.outline.set_linewidth(1.0)
    # samples per study by regime
    a2 = fig.add_subplot(g[1], sharey=ax)
    left = np.zeros(n)
    for r in REG:
        v = t[r].values
        a2.barh(range(n), v, left=left, height=0.72, color=K.ROLE[r], edgecolor=K.edge(K.ROLE[r]), lw=0.6,
                label=K.regime_label(r))
        left += v
    a2.set_xlim(0, 62)
    a2.set_xticks([0, 50])
    a2.set_xlabel("Samples")
    a2.tick_params(axis="y", left=False, labelleft=False)
    K.style(a2)
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", left=False, labelleft=False)
    a2.legend(loc="lower right", bbox_to_anchor=(1.05, 1.018), borderaxespad=0.1, handlelength=1.0,
              handletextpad=0.4, labelspacing=0.25)


def _unit_table():
    runs = [("locked_v1_AGG_out-country_in-study", "study"), ("locked_v1_AGG_out-country_in-country", "country"),
            ("locked_v1_AGG_out-continent_in-country", "country")]
    rows = []
    for d, cal in runs:
        p = pd.read_csv(os.path.join(RES, d, "per_sample_sets_alpha010.csv"))
        p = p[p.variant.isin(VARS)]
        level = "continent" if "continent" in d else "country"
        s = p.groupby(["unit", "variant"]).agg(cov=("covered", "mean"), width=("size", "mean"),
                                               n=("y", "size")).reset_index()
        s["cal"], s["level"] = cal, level
        rows.append(s)
    s = pd.concat(rows, ignore_index=True)
    nn = s[s.variant == "INT"].groupby(["level", "unit"]).n.first()
    cty = nn.loc["country"].sort_values(ascending=False).index.tolist()
    con = nn.loc["continent"].sort_values(ascending=False).index.tolist()
    order = [("country", u) for u in cty] + [("continent", u) for u in con]
    ypos = {}
    y = 0.0
    for i, key in enumerate(order):
        if i == len(cty):
            y += 0.9
        ypos[key] = y
        y += 1.0
    s["y"] = [ypos[(lv, u)] for lv, u in zip(s.level, s.unit)]
    labels = {ypos[k]: f"{k[1]} ({int(nn.loc[k])})" for k in order}
    sep = (ypos[order[len(cty) - 1]] + ypos[order[len(cty)]]) / 2
    return s, labels, sep


def _dots(ax, s, col_):
    for v in VARS:
        d = s[s.variant == v]
        c = K.ROLE[v]
        wide = d.pivot_table(index="y", columns="cal", values=col_)
        if "study" in wide:
            both = wide.dropna()
            for y, r in both.iterrows():
                ax.plot([r["study"], r["country"]], [y + OFF[v]] * 2, color=K.MUTED, lw=1.0, zorder=1)
        for cal, fill in [("study", "white"), ("country", c)]:
            dd = d[d.cal == cal]
            ax.plot(dd[col_], dd.y + OFF[v], "o", ms=8.5, mfc=fill, mec=K.edge(c), mew=1.3, ls="none", zorder=3)


def _rows(ax, labels, sep, show, head=0.6):
    ax.set_yticks(list(labels))
    ax.set_yticklabels(list(labels.values()) if show else [])
    ax.axhline(sep, color=K.LIGHT, lw=1.4, zorder=0)
    ax.set_ylim(max(labels) + 0.6, min(labels) - head)
    if not show:
        ax.tick_params(axis="y", length=0)


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    s, labels, sep = _unit_table()
    _dots(ax, s, "cov")
    ax.axvline(0.9, color=K.INK, lw=1.0, ls=(0, (1, 2)), zorder=0)
    ax.set_xlim(0.38, 1.04)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Coverage")
    _rows(ax, labels, sep, True)
    K.style(ax)
    hs = [Line2D([], [], marker="o", ls="none", ms=9, mfc=K.ROLE[v], mec=K.edge(K.ROLE[v]), mew=1.3,
                 label={"INT": "Interval", "MIX2-H": "Two-regime, scaled", "SEL": "Selected per fold"}[v])
          for v in VARS]
    hs += [Line2D([], [], marker="o", ls="none", ms=9, mfc="white", mec=K.INK, mew=1.3, label="By study"),
           Line2D([], [], marker="o", ls="none", ms=9, mfc=K.INK, mec=K.INK, mew=1.3, label="By country")]
    ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, borderaxespad=0.1,
              handletextpad=0.3, columnspacing=1.0, labelspacing=0.3)


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    s, labels, sep = _unit_table()
    _dots(ax, s, "width")
    ax.set_xlim(8, 62)
    ax.set_xticks([10, 30, 50])
    ax.set_xlabel("Mean set width (°C)")
    _rows(ax, labels, sep, True, head=1.3)
    K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c}
SIZES = {"a": (5.6, 12.2), "b": (4.0, 5.9), "c": (4.0, 5.0)}


def main():
    K.setup()
    fig = plt.figure(figsize=(9.3, 11.2))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.17, 1.0], hspace=0.06, wspace=0.5,
                          left=0.035, right=0.99, top=0.985, bottom=0.01)
    K.draw_panel(fig, gs[:, :7], "a", draw_a)
    K.draw_panel(fig, gs[0, 7:], "b", draw_b)
    K.draw_panel(fig, gs[1, 7:], "c", draw_c)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS8.py",
                       "Locked nested leave-one-study-out (a) and amendment v1.1 transfer levels (b, c); nominal 90%.")
    print("Fig. S8 written to", OUT)


if __name__ == "__main__":
    main()
