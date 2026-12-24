"""Fig. S15 | Labelled samples outside their locked held-out-study sets.

a the 28 of 288 labelled samples whose reported temperature lies outside the nominal 90% MIX2-H set from locked nested
leave-one-study-out (set segments as bars, reported temperature as marker coloured by reported regime), grouped by study;
b samples outside the set per study against the study's labelled samples; c distance from the reported temperature to
the nearest set boundary (near misses vs gross disagreements).
Source: results/recovery_locked/labelled_outside_MIX2H_set.csv (protocol/DEPLOYMENT_v1_recovery.md).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import figkit_ad as K

STEM = "FigS15_labelled_outside_sets"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
OUTSIDE = pd.read_csv(os.path.join(K.RES, "recovery_locked", "labelled_outside_MIX2H_set.csv"))
META = pd.read_csv(os.path.join(K.DATA, "meta.csv"))
META = META[META.temp_C.notna()]
REG = K.temperature_group(META.set_index("sample"))
SET_COL = K.ROLE["MIX2-H"]


def _segments(s):
    return [tuple(float(v) for v in seg.strip().split("-")) for seg in s.split(";")]


def _gap(y, segs):
    """Signed distance (°C) from the reported temperature to the nearest set boundary (+: set lies above)."""
    d = []
    for lo, hi in segs:
        d.append(lo - y if y < lo else hi - y)
    return min(d, key=abs)


def _label(s):
    return s.replace("Unpublished_np", "Unpublished").replace("_np", ", unpublished").replace("_", " ")


def _table():
    o = OUTSIDE.copy()
    o["segs"] = o.set_str.map(_segments)
    o["gap"] = [_gap(y, s) for y, s in zip(o.y, o.segs)]
    o["regime"] = o["sample"].map(REG)
    cnt = o.study.value_counts()
    o["n_out"] = o.study.map(cnt)
    o = o.sort_values(["n_out", "study", "y"], ascending=[False, True, True]).reset_index(drop=True)
    return o


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    o = _table()
    studies = list(dict.fromkeys(o.study))
    ypos, y, gaps = [], 0.0, []
    prev = None
    for st in o.study:
        if prev is not None and st != prev:
            y += 0.7
            gaps.append(y - 0.85)
        ypos.append(y)
        y += 1.0
        prev = st
    o["ypos"] = ypos
    for lo_, hi_ in [(25, 45)]:
        ax.axvline(lo_, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
        ax.axvline(hi_, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    for _, r in o.iterrows():
        for lo, hi in r.segs:
            ax.plot([lo, hi], [r.ypos, r.ypos], color=SET_COL, lw=7.5, solid_capstyle="butt", zorder=2)
        near = min([b for seg in r.segs for b in seg], key=lambda b: abs(b - r.y))
        ax.plot([r.y, near], [r.ypos, r.ypos], color=K.MUTED, lw=1.0, ls=(0, (2, 2)), zorder=1)
        c = K.ROLE[r.regime]
        ax.plot(r.y, r.ypos, "D", ms=8.5, mfc=c, mec=K.edge(c), mew=1.2, zorder=3)
    for g in gaps:
        ax.axhline(g, color=K.LIGHT, lw=1.2, zorder=0)
    for st in studies:
        yy = o.loc[o.study == st, "ypos"]
        ax.text(-0.015, yy.mean(), _label(st), ha="right", va="center", transform=ax.get_yaxis_transform())
    ax.set_yticks([])
    ax.set_ylim(o.ypos.max() + 0.8, -0.8)
    ax.set_xlim(10, 62)
    ax.set_xticks([10, 25, 45, 60])
    ax.set_xlabel("Temperature (°C)")
    K.style(ax, y=False)
    hs = [Line2D([], [], color=SET_COL, lw=7.5, solid_capstyle="butt", label="90% prediction set")]
    hs += [Line2D([], [], marker="D", ls="none", ms=8.5, mfc=K.ROLE[r], mec=K.edge(K.ROLE[r]), mew=1.2,
                  label=f"Reported, {K.regime_label(r).replace(r, r.lower())}") for r in ["Mesophilic", "Thermophilic", "Psychrophilic"]]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, borderaxespad=0.2,
              handletextpad=0.4, columnspacing=1.2, labelspacing=0.3, handlelength=1.6)


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    o = _table()
    n = META.groupby("study").size()
    out = o.study.value_counts().reindex(n.index, fill_value=0)
    d = pd.DataFrame(dict(n=n, out=out))
    rng = np.random.default_rng(3)
    zero = d[d.out == 0]
    ax.scatter(zero.n, rng.uniform(-0.18, 0.18, len(zero)), s=40, facecolor="white", edgecolor=K.MUTED, lw=1.0,
               zorder=2)
    pos = d[d.out > 0]
    ax.scatter(pos.n, pos.out, s=62, facecolor=SET_COL, edgecolor=K.edge(SET_COL), lw=1.0, zorder=3)
    for st, r in pos.iterrows():
        if r.out >= 2:
            dx, dy, ha, va = (8, 0, "left", "center")
            if st == "Yan_2020":
                dx, ha = (-8, "right")
            if st == "Tsapekos_2021":                  # above the point, clear of the axis title
                dx, dy, ha, va = (0, 9, "center", "bottom")
            ax.annotate(f"{_label(st)} ({int(r.out)}/{int(r.n)})", (r.n, r.out), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va=va)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 80)
    ax.set_ylim(-0.5, 8.0)
    ax.set_xticks([1, 10])
    ax.set_xticklabels(["1", "10"])
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xlabel("Labelled samples in study")
    ax.set_ylabel("Outside set")
    hs = [Line2D([], [], marker="o", ls="none", ms=8, mfc=SET_COL, mec=K.edge(SET_COL), label="≥ 1 outside"),
          Line2D([], [], marker="o", ls="none", ms=7.5, mfc="white", mec=K.MUTED, label="None outside")]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, borderaxespad=0.2,
              handlelength=1.4, handletextpad=0.4, columnspacing=1.0)
    K.style(ax)


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    o = _table()
    bins = np.arange(-6, 22, 2)
    bottom = np.zeros(len(bins) - 1)
    for r in ["Mesophilic", "Thermophilic", "Psychrophilic"]:
        h, _ = np.histogram(o.loc[o.regime == r, "gap"], bins=bins)
        ax.bar(bins[:-1] + 1, h, width=1.8, bottom=bottom, color=K.ROLE[r], edgecolor=K.edge(K.ROLE[r]), lw=0.8)
        bottom += h
    ax.axvline(0, color=K.INK, lw=1.0)
    near = int((o.gap.abs() <= 2).sum())
    ax.text(0.97, 0.97, f"≤ 2 °C: {near}\n> 10 °C: {int((o.gap.abs() > 10).sum())}", transform=ax.transAxes,
            ha="right", va="top", linespacing=1.3)
    ax.set_xlim(-6.5, 20.5)
    ax.set_xticks([-5, 0, 5, 10, 15, 20])
    ax.set_xticklabels(["−5", "0", "5", "10", "15", "20"])
    ax.set_xlabel("Set boundary − reported (°C)")
    ax.set_ylabel("Samples")
    K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c}
SIZES = {"a": (7.4, 9.0), "b": (5.8, 4.3), "c": (5.0, 4.0)}


def main():
    K.setup()
    fig = plt.figure(figsize=(13.0, 9.4))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 0.95], hspace=0.36, wspace=0.6,
                          left=0.03, right=0.99, top=0.985, bottom=0.01)
    K.draw_panel(fig, gs[:, :7], "a", draw_a)
    K.draw_panel(fig, gs[0, 7:], "b", draw_b)
    K.draw_panel(fig, gs[1, 7:], "c", draw_c)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS15.py",
                       "Sets from the locked nested leave-one-study-out MIX2-H variant (nominal 90%); listed in "
                       "results/recovery_locked/labelled_outside_MIX2H_set.csv by the locked deployment run.")
    print("Fig. S15 written to", OUT)


if __name__ == "__main__":
    main()
