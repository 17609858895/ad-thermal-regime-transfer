"""Fig. S13 | Genus-pair rules.

a balanced accuracy of the log-ratio of every pair of the 12 methanogen genera on the metagenomes (lower triangle: V3-V5
digesters with the cut-off fixed on the metagenomes); b sensitivity of the two Methanothermobacter ratios to the offset
added to zero abundances.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figkit_ad as K

STEM = "FigS13_genus_pairs"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
D = os.path.join(K.RES, "genus_ratio_rule")
PAIRS = pd.read_csv(os.path.join(D, "all_pairs.csv"))
SENS = pd.read_csv(os.path.join(D, "offset_sensitivity.csv"))


def draw_a(fig, ss):
    g = ss.subgridspec(1, 2, width_ratios=[1, 0.03], wspace=0.05)
    ax = fig.add_subplot(g[0])
    d = PAIRS[PAIRS.region == "V35"].copy()
    d[["n", "m"]] = d.pair.str.split(" / ", expand=True)
    names = sorted(set(d.n) | set(d.m), key=lambda q: -d[(d.n == q) | (d.m == q)].internal_BAcc.mean())
    ix = {q: i for i, q in enumerate(names)}
    M = np.full((12, 12), np.nan)
    for _, r in d.iterrows():
        i, j = sorted((ix[r.n], ix[r.m]))
        M[i, j], M[j, i] = r.internal_BAcc, r.external_BAcc
    im = ax.imshow(M, cmap=K.DIV_CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(12):
        for j in range(12):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center")
    for k in range(1, 12):
        ax.axvline(k - 0.5, color="white", lw=1.0)
        ax.axhline(k - 0.5, color="white", lw=1.0)
    ax.plot([-0.5, 11.5], [-0.5, 11.5], color=K.INK, lw=1.2)
    ax.set_xticks(range(12))
    ax.set_xticklabels(names, rotation=35, ha="right", rotation_mode="anchor", style="italic")
    ax.set_yticks(range(12))
    ax.set_yticklabels(names, style="italic")
    K.style(ax)
    for s in ["left", "bottom"]:
        ax.spines[s].set_visible(False)
    cax = fig.add_subplot(g[1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.5, 1])
    cb.outline.set_linewidth(0.8)
    cax.set_ylabel("Balanced accuracy")


def draw_b(fig, ss):
    g = ss.subgridspec(1, 2, wspace=0.3)
    for j, (p, lab) in enumerate([("Methanothermobacter / Methanothrix", "Methanothrix"),
                                  ("Methanothermobacter / Methanobacterium", "Methanobacterium")]):
        ax = fig.add_subplot(g[j])
        d = SENS[SENS.pair == p]
        i = d[d.region == "V35"]
        ax.plot(i.offset, i.internal_BAcc, "-D", color=K.edge(K.PAL[6]), mfc=K.PAL[6], ms=8, label="Metagenomes")
        for reg, name, c, mk in [("V35", "V3–V5", K.ROLE["external"], "o"), ("V4", "V4", K.ROLE["INT"], "s")]:
            q = d[d.region == reg]
            ax.plot(q.offset, q.external_BAcc, "-" + mk, color=K.edge(c), mfc=c, mec=K.edge(c), ms=8, label=name)
        ax.set_xscale("log")
        ax.set_xticks([1e-3, 1e-2, 1e-1])
        ax.set_xticklabels(["0.001", "0.01", "0.1"])
        ax.minorticks_off()
        ax.set_ylim(0.7, 1.02)
        ax.set_yticks([0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel(r"Offset (%), $\it{" + lab + "}$ ratio")
        ax.set_ylabel("Balanced accuracy")
        K.style(ax)
        if j == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handletextpad=0.4, columnspacing=1.4)


DRAW = {"a": draw_a, "b": draw_b}
SIZES = {"a": (9.3, 6.0), "b": (9.3, 3.1)}


def main():
    K.setup()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
                         "mathtext.default": "regular"})
    fig = plt.figure(figsize=(9.3, 9.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[6.0, 3.0], hspace=0.05, left=0.035, right=0.99, top=0.985, bottom=0.01)
    K.draw_panel(fig, gs[0], "a", draw_a)
    K.draw_panel(fig, gs[1], "b", draw_b)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS13.py", "")
    print("Fig. S13 written to", OUT)


if __name__ == "__main__":
    main()
