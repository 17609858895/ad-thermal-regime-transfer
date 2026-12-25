"""Fig. 5 | Adjusted effects of thermophilic operation on the community.

a pathway-switch schematic (arrow width = |DML effect|, colour = sign); b forest of four estimators for seven outcomes;
c placebo null (central 95% of 300 reassignments of whole-study regimes) versus the estimate for all 16 outcomes;
d Cinelli-Hazlett sensitivity contours for the obligate-hydrogenotroph fraction (reconstructed from the stored PLR
estimate, cluster SE and the script's degrees of freedom); e propensity overlap and robustness values.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
import figkit_ad as K

STEM = "Fig5_adjusted_effects"
OUT = os.path.join(K.FIGDIR, STEM)
DML = pd.read_csv(os.path.join(K.RES, "dml_temperature", "dml_ate.csv"))
PROP = pd.read_csv(os.path.join(K.RES, "dml_temperature", "propensity.csv"))
PLA = pd.read_csv(os.path.join(K.RES, "dml_temperature", "study_level_placebo.csv")).set_index("outcome")
DOF = int(DML["n_studies"].iloc[0]) - 1          # 05_dml_temperature.py: robustness_value(z, n_groups - 1)

SHORT = {"Obligate hydrogenotroph fraction (genus)": "Hydrogenotroph share",
         "Hydrogenotrophic module share": "CO$_2$-to-methane share",
         "Methanothrix (CLR)": "Methanothrix", "Methanosarcina (CLR)": "Methanosarcina",
         "Methanoculleus (CLR)": "Methanoculleus", "Methanothermobacter (CLR)": "Methanothermobacter",
         "Methanobacterium (CLR)": "Methanobacterium", "Methanobrevibacter (CLR)": "Methanobrevibacter",
         "Acetoclastic module M00357": "Acetate-to-methane", "Hydrogenotrophic module M00567": "CO$_2$-to-methane",
         "Wood-Ljungdahl M00377": "Wood–Ljungdahl", "beta-Oxidation M00087": "β-oxidation",
         "Dissimilatory sulfate red. M00596": "Dissim. sulfate red.", "DNRA M00530": "DNRA",
         "Assimilatory sulfate red. M00176": "Assim. sulfate red.", "Shannon diversity": "Shannon diversity"}
GENERA = {"Methanothrix", "Methanosarcina", "Methanoculleus", "Methanothermobacter", "Methanobacterium",
          "Methanobrevibacter"}
DML["short"] = DML["outcome"].map(SHORT)
EST = [("Partially linear", K.PAL[7], "o"), ("Doubly robust", K.PAL[4], "s"), ("Study bootstrap", K.PAL[3], "D"),
       ("Within study", K.PAL[6], "^")]
POS, NEG = K.ROLE["Thermophilic"], K.ROLE["Mesophilic"]


def italic_genera(labels):
    for lab in labels:
        if lab.get_text() in GENERA:
            lab.set_fontstyle("italic")


def eff(name):
    return float(DML.loc[DML.outcome == name, "ATE_PLR"].iloc[0])


# ---------------------------------------------------------------- a: pathway switch
def _cell(ax, cx, cy, w, h, col, z=4):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                facecolor=col, edgecolor=K.INK, lw=1.0, zorder=z))


def _filament(ax, cx, cy, col):
    ax.add_patch(FancyBboxPatch((cx - 7.6, cy - 1.25), 15.2, 2.5, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="white", edgecolor=K.INK, lw=1.0, zorder=3))
    for i in range(5):
        _cell(ax, cx - 6.0 + i * 3.0, cy, 2.7, 1.7, col)


def _rods(ax, cx, cy, col, n=3):
    for i, (dx, dy, a) in enumerate([(-2.2, 0.9, 0), (1.6, -0.6, 0), (0.0, -2.3, 0)][:n]):
        _cell(ax, cx + dx, cy + dy, 4.2, 1.6, col)


def _node(ax, cx, cy, text, w=11.0):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - 2.0), w, 4.0, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor=K.LIGHT, edgecolor=K.INK, lw=1.0, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", zorder=5)


def _arrow(ax, p0, p1, e=None, rad=0.0):
    lw = 1.3 if e is None else 1.5 + 3.6 * abs(e)
    col = K.MUTED if e is None else (POS if e > 0 else NEG)
    ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>,head_length=0.9,"
                                 "head_width=0.6", mutation_scale=7 + 2.6 * lw, lw=lw, color=col, zorder=2,
                                 shrinkA=0, shrinkB=0, capstyle="round"))


def _thermometer(ax, x, y0, y1):
    tube = FancyBboxPatch((x - 0.9, y0), 1.8, y1 - y0, boxstyle="round,pad=0,rounding_size=0.9",
                          fill=False, edgecolor=K.INK, lw=1.1, zorder=3)
    ax.add_patch(tube)
    im = ax.imshow(np.linspace(0, 1, 200)[:, None], extent=(x - 0.9, x + 0.9, y0, y1), origin="lower",
                   cmap=K.THERMAL, vmin=0, vmax=1, zorder=2, interpolation="bilinear")
    im.set_clip_path(tube)
    ax.add_patch(Circle((x, y0 - 0.9), 1.6, facecolor=K.THERMAL(0.0), edgecolor=K.INK, lw=1.1, zorder=3))
    ax.text(x + 2.2, y1, "55 °C", ha="left", va="center")
    ax.text(x + 2.2, y0 + 1.0, "35 °C", ha="left", va="center")


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    _thermometer(ax, 3.0, 6.5, 30.0)
    yt, yb = 27.0, 9.0                       # acetoclastic (top) and SAO-hydrogenotrophic (bottom) rows
    _node(ax, 20.5, 18.0, "Acetate", 12.5)
    _node(ax, 128.0, 18.0, "CH$_4$", 9.0)
    # top: acetoclastic Methanothrix
    _filament(ax, 62.0, yt, NEG)
    ax.text(62.0, yt + 2.2, "Methanothrix", ha="center", va="bottom", style="italic")
    _arrow(ax, (27.0, 20.0), (53.6, yt), eff("Methanothrix (CLR)"), rad=-0.12)
    _arrow(ax, (70.6, yt), (123.2, 20.0))
    ax.text(40.5, 27.3, "−1.26", ha="center", va="bottom", color=K.INK)
    ax.text(97.0, yt - 2.4, "aceticlastic route", ha="center", va="bottom", color=K.MUTED, rotation=-7.6,
            rotation_mode="anchor")
    # bottom: syntrophic acetate oxidation -> H2/CO2 -> Methanothermobacter
    _rods(ax, 50.0, yb + 0.6, K.PAL[2], n=2)
    ax.text(50.0, yb - 3.6, "Syntrophic acetate\noxidisers", ha="center", va="top", linespacing=1.1)
    _node(ax, 76.0, yb, "H$_2$ + CO$_2$", 13.5)
    _rods(ax, 104.0, yb + 0.6, POS, n=3)
    ax.text(104.0, yb - 3.6, "Methanothermobacter", ha="center", va="top", style="italic")
    ax.annotate("", xy=(45.0, yb + 1.0), xytext=(27.0, 16.0), arrowprops=dict(arrowstyle="-|>,head_width=0.42,head_length=0.8", lw=2.0, ls=(0, (4, 2.5)), color=K.edge(POS),
                connectionstyle="arc3,rad=0.12", shrinkA=0, shrinkB=0), zorder=1)
    ax.text(30.5, 10.4, "+0.73", ha="center", va="top")
    _arrow(ax, (54.6, yb + 0.6), (69.0, yb))
    _arrow(ax, (83.0, yb), (98.8, yb + 0.6), eff("Obligate hydrogenotroph fraction (genus)"))
    ax.text(89.0, yb + 2.8, "+1.20", ha="center", va="bottom")
    _arrow(ax, (109.0, yb + 1.2), (123.2, 16.0), eff("Methanothermobacter (CLR)"), rad=0.12)
    ax.text(113.0, 16.6, "+1.59", ha="right", va="bottom")
    # keys: colour and width
    ky = -5.5
    for kx, lab, col in [(2.0, "higher when thermophilic", POS), (46.0, "lower when thermophilic", NEG)]:
        ax.plot([kx, kx + 4.5], [ky] * 2, color=col, lw=5.2, solid_capstyle="butt")
        ax.text(kx + 6.0, ky, lab, ha="left", va="center")
    for i, e in enumerate([0.5, 1.0, 1.5]):
        kx = 89.0 + i * 15.5
        ax.plot([kx, kx + 3.6], [ky] * 2, color=K.MUTED, lw=1.5 + 3.6 * e, solid_capstyle="butt")
        ax.text(kx + 4.6, ky, f"{e:.1f} SD", ha="left", va="center")
    ax.set_xlim(-0.5, 135)
    ax.set_ylim(-7.5, 33.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_gid("fixed_aspect")


# ---------------------------------------------------------------- b: forest, four estimators
SEVEN = ["Methanothermobacter (CLR)", "Obligate hydrogenotroph fraction (genus)", "Wood-Ljungdahl M00377",
         "Methanoculleus (CLR)", "DNRA M00530", "Shannon diversity", "Methanothrix (CLR)"]


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    d = DML.set_index("outcome").loc[SEVEN]
    n = len(d)
    offs = np.linspace(0.27, -0.27, 4)
    for j, (lab, col, mk) in enumerate(EST):
        y = np.arange(n)[::-1] + offs[j]
        if j == 0:
            m, lo, hi = d.ATE_PLR, d.CI_lo, d.CI_hi
        elif j == 1:
            m, lo, hi = d.ATE_IRM, d.ATE_IRM - 1.96 * d.SE_IRM, d.ATE_IRM + 1.96 * d.SE_IRM
        elif j == 2:
            m, lo, hi = d.ATE_PLR, d.boot_lo, d.boot_hi
        else:
            m, lo, hi = d.within_study_FE, d.within_study_FE - 1.96 * d.within_study_FE_se, \
                d.within_study_FE + 1.96 * d.within_study_FE_se
        ax.hlines(y, lo, hi, color=K.edge(col), lw=1.6, zorder=2)
        ax.plot(m, y, mk, ms=7.5, mfc=col, mec=K.edge(col), mew=1.0, ls="none", zorder=3, label=lab)
    ax.axvline(0, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    for i in range(1, n):
        ax.axhline(i - 0.5, color=K.LIGHT, lw=1.0, zorder=0)
    ax.set_yticks(np.arange(n)[::-1])
    ax.set_yticklabels(d["short"])
    italic_genera(ax.get_yticklabels())
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(-2.4, 3.6)
    ax.set_xticks([-2, -1, 0, 1, 2, 3])
    ax.set_xlabel("Thermophilic effect (SD)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.18, 1.0), ncol=2, handletextpad=0.2, columnspacing=0.8,
              labelspacing=0.3)
    K.style(ax)


# ---------------------------------------------------------------- c: placebo null vs estimate, 16 outcomes
def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    d = DML.sort_values("ATE_PLR")
    y = np.arange(len(d))
    pl = PLA.loc[d.outcome]
    lo, hi = pl.lo.values, pl.hi.values
    ax.barh(y, hi - lo, left=lo, height=0.62, color=K.PAL[2], edgecolor=K.edge(K.PAL[2]), lw=0.6, zorder=1)
    sig = pd.Series(pl.q_study.values < 0.05, index=d.index)
    est = pd.Series(pl.effect_one_split.values, index=d.index)   # same single assignment of studies to folds as the placebos
    ax.plot(est[sig], y[sig.values], "o", ms=7.5, mfc=K.PAL[7], mec=K.edge(K.PAL[7]), mew=1.0, zorder=3)
    ax.plot(est[~sig], y[~sig.values], "o", ms=7.5, mfc="white", mec=K.edge(K.PAL[7]), mew=1.2, zorder=3)
    ax.axvline(0, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(d["short"])
    italic_genera(ax.get_yticklabels())
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.set_xlim(-1.6, 1.9)
    ax.set_xticks([-1, 0, 1])
    ax.set_xlabel("Effect (SD)")
    hs = [Patch(facecolor=K.PAL[2], edgecolor=K.edge(K.PAL[2]), lw=0.6, label="Placebo 95%"),
          Line2D([], [], marker="o", ls="none", ms=7.5, mfc=K.PAL[7], mec=K.edge(K.PAL[7]), label=r"$\it{P}$ < 0.05"),
          Line2D([], [], marker="o", ls="none", ms=7.5, mfc="white", mec=K.edge(K.PAL[7]), label="≥ 0.05")]
    ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.14, 1.0), ncol=3, handletextpad=0.4,
              columnspacing=0.9, handlelength=1.0, labelspacing=0.3)
    K.style(ax)


# ---------------------------------------------------------------- d: sensitivity contours (primary outcome)
def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    r = DML.set_index("outcome").loc["Methanothrix (CLR)"]
    th, se = abs(r.ATE_PLR), r.SE_cluster
    g = np.linspace(0.0, 0.8, 241)
    DZ, YZ = np.meshgrid(g, g)                        # x: partial R2 with treatment, y: with outcome
    bias = se * np.sqrt(DOF) * np.sqrt(YZ * DZ / (1 - DZ))
    adj = th - bias
    tcrit = stats.t.ppf(0.975, DOF - 1)
    lower = adj - tcrit * se * np.sqrt((1 - YZ) / (1 - DZ)) * np.sqrt(DOF / (DOF - 1))
    cmap = LinearSegmentedColormap.from_list("pal_white_purple", ["#FFFFFF", K.PAL[7]])
    ax.contourf(DZ, YZ, np.clip(adj, 0, None), levels=np.linspace(0, th, 7), cmap=cmap, zorder=0)
    cs = ax.contour(DZ, YZ, adj, levels=[0.25, 0.5, 0.75, 1.0], colors=[K.MUTED], linewidths=0.9, zorder=1)
    ax.clabel(cs, levels=[0.25, 0.5, 0.75], fmt="%.2f", fontsize=K.FONT, inline_spacing=3)
    ax.contour(DZ, YZ, adj, levels=[0.0], colors=[K.INK], linewidths=1.8, linestyles="--", zorder=2)
    ax.contour(DZ, YZ, lower, levels=[0.0], colors=[K.INK], linewidths=1.4, linestyles=":", zorder=2)
    rv_pt = 0.5 * (np.sqrt((th / se / np.sqrt(DOF)) ** 4 + 4 * (th / se / np.sqrt(DOF)) ** 2) - (th / se / np.sqrt(DOF)) ** 2)
    rv_a = r.robustness_value
    ax.plot([0, 0.8], [0, 0.8], color=K.LIGHT, lw=1.0, zorder=0)
    ax.plot(rv_a, rv_a, "o", ms=8, mfc=K.PAL[6], mec=K.edge(K.PAL[6]), mew=1.0, zorder=4)
    ax.text(rv_a + 0.03, rv_a - 0.012, f"RV {rv_a:.2f}", ha="left", va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0), zorder=3)
    ax.plot(0, 0, "o", ms=8, mfc=K.PAL[7], mec=K.INK, mew=1.0, zorder=4, clip_on=False)
    ax.text(0.03, 0.035, f"observed −{th:.2f} SD", ha="left", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.8)
    ax.set_xticks([0, 0.4, 0.8])
    ax.set_yticks([0, 0.4, 0.8])
    ax.set_xlabel("Partial R$^2$, regime")
    ax.set_ylabel("Partial R$^2$, outcome")
    hs = [Line2D([], [], color=K.INK, lw=1.8, ls="--", label="Estimate = 0"),
          Line2D([], [], color=K.INK, lw=1.4, ls=":", label="CI includes 0")]
    ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=2.2,
              labelspacing=0.3)
    K.style(ax)


# ---------------------------------------------------------------- e: propensity overlap + robustness values
def draw_e(fig, ss):
    g = ss.subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=1.45)
    ax = fig.add_subplot(g[0])
    bins = np.linspace(0, 1, 21)
    for t, sign, col, lab in [(1, 1, POS, "Thermophilic"), (0, -1, NEG, "Cooler")]:
        h, _ = np.histogram(PROP.loc[PROP["T"] == t, "propensity_crossfit"], bins)
        ax.bar(bins[:-1], sign * h, width=0.05, align="edge", color=col, edgecolor=K.edge(col), lw=0.6, label=lab)
    for v in (0.05, 0.95):
        ax.axvline(v, color=K.MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.axhline(0, color=K.INK, lw=0.9)
    inside = PROP.propensity_crossfit.between(0.05, 0.95).mean()
    ax.text(0.5, 1.0, f"{inside * 100:.0f}% in 0.05–0.95", transform=ax.transAxes, ha="center", va="bottom")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    yl = np.abs(ax.get_ylim()).max() * 1.12
    ax.set_ylim(-yl * 1.05, yl * 1.05)
    tk = ax.get_yticks()
    ax.set_yticks([t for t in tk if abs(t) <= yl])
    ax.set_yticklabels([f"{abs(int(t))}" for t in ax.get_yticks()])
    ax.set_xlabel("Propensity")
    ax.set_ylabel("Samples")
    ax.text(0.91, yl * 1.0, "Thermophilic", ha="right", va="top", color=K.INK)
    ax.text(0.91, -yl * 1.0, "Cooler", ha="right", va="bottom", color=K.INK)
    K.style(ax)
    ax2 = fig.add_subplot(g[1])
    d = DML[(DML.q_BH < 0.05) & (DML.robustness_value > 0)].sort_values("robustness_value")
    y = np.arange(len(d))
    cols = [POS if v > 0 else NEG for v in d.ATE_PLR]
    ax2.barh(y, d.robustness_value, height=0.62, color=cols, edgecolor=[K.edge(c) for c in cols], lw=0.7)
    for yi, v in zip(y, d.robustness_value):
        ax2.text(v + 0.015, yi, f"{v:.2f}", va="center", ha="left")
    ax2.set_yticks(y)
    ax2.set_yticklabels(d["short"])
    italic_genera(ax2.get_yticklabels())
    ax2.set_xlim(0, 0.75)
    ax2.set_xticks([0, 0.3, 0.6])
    ax2.set_ylim(-0.6, len(d) - 0.4)
    ax2.set_xlabel("Robustness value")
    K.style(ax2)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d, "e": draw_e}
SIZES = {"a": (9.3, 3.1), "b": (4.6, 4.6), "c": (4.7, 5.0), "d": (3.2, 3.8), "e": (6.4, 3.8)}


def main():
    K.setup()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
                         "mathtext.default": "regular"})
    fig = plt.figure(figsize=(9.3, 11.1))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.9, 4.45, 3.5], hspace=0.12, left=0.035, right=0.99, top=0.985, bottom=0.01)
    r2 = gs[1].subgridspec(1, 2, wspace=0.09)
    r3 = gs[2].subgridspec(1, 2, width_ratios=[1.0, 2.1], wspace=0.1)
    K.draw_panel(fig, gs[0], "a", draw_a)
    K.draw_panel(fig, r2[0], "b", draw_b)
    K.draw_panel(fig, r2[1], "c", draw_c)
    K.draw_panel(fig, r3[0], "d", draw_d)
    K.draw_panel(fig, r3[1], "e", draw_e)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "fig5.py",
                       "Panel a is a vector schematic drawn in code (arrow widths = |PLR effect|). Panel d is "
                       "reconstructed from the stored PLR estimate, cluster SE and dof = n_studies - 1 "
                       "(the convention of scripts/05_dml_temperature.py); no benchmark covariates are stored.")
    print("Fig. 5 written to", OUT)


if __name__ == "__main__":
    main()
