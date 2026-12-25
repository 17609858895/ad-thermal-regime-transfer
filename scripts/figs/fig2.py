"""Fig. 2 | Only temperature travels across studies.

a transfer-hierarchy schematic (random split / new study / new country / new continent); b random 5-fold vs
leave-one-study-out score for 8 process variables (best model and feature view, chance marked); c leave-one-study-out
score by variable x feature view; d 25 learners: inner random CV, inner study CV and outer held-out-study R²;
e model-free check: single-feature (cubic) R² under random and leave-one-study-out CV, top 15 features.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import figkit_ad as K

STEM = "Fig2_transferability"
OUT = os.path.join(K.FIGDIR, STEM)

# ---------------------------------------------------------------- data
QS = pd.read_csv(os.path.join(K.RES, "00_quick_scan", "quick_scan.csv"))
QS = pd.concat([QS[QS.cv == "random"],
                pd.read_csv(os.path.join(K.RES, "00_quick_scan", "scan_leave_one_study_out.csv")).assign(cv="LSO")])
QS = pd.concat([QS, pd.read_csv(os.path.join(K.RES, "00_quick_scan", "two_class_regime.csv")).replace({"cv": {"LOSO": "LSO"}})])
QS["score"] = np.where(QS["R2"].notna(), QS["R2"], QS["BAcc"])
TARGETS = [("temp_C", "Temperature", "reg", None), ("log_HRT", "HRT", "reg", None), ("pH", "pH", "reg", None),
           ("NH4_gL", "Ammonium", "reg", None), ("regime2", "Thermal regime", "clf", 1 / 2),
           ("scale", "Scale", "clf", 1 / 2), ("reactor", "Reactor type", "clf", 1 / 3),
           ("feed6", "Feedstock", "clf", 1 / 6)]
VIEWS = [("ARC", "Archaea"), ("FUN", "Function"), ("FAM", "MAG families"), ("DIV", "Diversity"),
         ("ARC+FUN+DIV", "No families"), ("ALL(+FAM)", "All four"), ("ALL(+MAG)", "All + MAGs")]
LEARN = pd.read_csv(os.path.join(K.RES, "reg_temp_C_AGG_tf", "learner_metrics_with_gap.csv"))
FP = pd.read_csv(os.path.join(K.RES, "fingerprint", "feature_fingerprint.csv"))
FAMILY_COL = {"ML": K.PAL[4], "Transfer function": K.PAL[6], "Mixture": K.PAL[2]}
VIEW_COL = {"ARC": K.ROLE["ARC"], "ARCRAW": K.ROLE["ARC"], "FUN": K.ROLE["FUN"], "FAM": K.ROLE["FAM"],
            "DIV": K.ROLE["DIV"], "MAG": K.ROLE["MAG"]}
VIEW_NAME = {"ARC": "Archaea", "FUN": "Function", "FAM": "MAG families", "DIV": "Diversity", "MAG": "MAG"}
FEAT_LABEL = {"raw_Methanothrix": r"$\it{Methanothrix}$ (%)", "clr_Methanothermobacter": r"$\it{Methanothermobacter}$",
              "clr_Methanothrix": r"$\it{Methanothrix}$", "clr_Methanospirillum": r"$\it{Methanospirillum}$",
              "mag_21ysBP_138": r"$\it{Tepidanaerobacter}$ MAG", "fun_Acetogen_Firmi": "Acetogenesis, Firmicutes",
              "mag_50dbBF_028": "Clostridiales MAG", "fun_DNRA_Bacte": "DNRA, Bacteroidetes",
              "fam_Tepidanaerobacteraceae": "Tepidanaerobacteraceae", "fun_WLP_Firmi": "Wood–Ljungdahl, Firmicutes",
              "Shannon": "Shannon diversity", "raw_Methanospirillum": r"$\it{Methanospirillum}$ (%)",
              "fun_ASR_Bacte": "SO$_4$ assimil., Bacteroidetes", "mag_15tlH2_148": "Firmicutes MAG",
              "fam_Syntrophaceae": "Syntrophaceae"}


def best(target, cv, features=None):
    d = QS[(QS.target == target) & (QS.cv == cv)]
    if features is not None:
        d = d[d.features == features]
    return d["score"].max()


def skill(v, kind, chance):
    return v if kind == "reg" else (v - chance) / (1 - chance)


# ---------------------------------------------------------------- a: schematic strip
def _unit_box(ax, x, y, w, h, fc, ec, lw, z, r=0.35):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fc,
                                edgecolor=ec, lw=lw, zorder=z))


def _scenario(ax, x0, level):
    """2 continents x 2 countries x 2 studies x 4 samples; highlight the held-out unit."""
    col = K.ROLE[{"random": "random", "study": "study", "country": "country", "continent": "continent"}[level]]
    for ci in range(2):
        cx = x0 + ci * 6.9
        held_c = level == "continent" and ci == 1
        _unit_box(ax, cx, 0, 6.5, 6.6, col if held_c else K.LIGHT, K.edge(col) if held_c else K.MUTED,
                  1.4 if held_c else 0.9, 1, r=0.5)
        for ki in range(2):
            ky = 0.35 + ki * 3.1
            held_k = level == "country" and ci == 1 and ki == 1
            _unit_box(ax, cx + 0.3, ky, 5.9, 2.85, col if held_k else "white",
                      K.edge(col) if held_k else K.MUTED, 1.4 if held_k else 0.8, 2, r=0.4)
            for si in range(2):
                sx = cx + 0.55 + si * 2.8
                held_s = level == "study" and ci == 1 and ki == 1 and si == 1
                _unit_box(ax, sx, ky + 0.25, 2.6, 2.35, col if held_s else "white",
                          K.edge(col) if held_s else K.MUTED, 1.3 if held_s else 0.7, 3, r=0.3)
                for j in range(4):
                    px, py = sx + 0.75 + (j % 2) * 1.1, ky + 0.85 + (j // 2) * 1.1
                    held = (level == "random" and j == (ci + ki + si) % 4) or held_s or held_k or held_c
                    ax.add_patch(Circle((px, py), 0.36, facecolor=col if held else "white",
                                        edgecolor=K.edge(col) if held else K.INK, lw=0.9, zorder=4))


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    labels = ["Random split", "New study", "New country", "New continent"]
    width = 13.4
    gap = 3.2
    for i, lev in enumerate(["random", "study", "country", "continent"]):
        x0 = i * (width + gap)
        _scenario(ax, x0, lev)
        ax.text(x0 + width / 2, -0.7, labels[i], ha="center", va="top")
    xend = 4 * width + 3 * gap
    ax.add_patch(FancyArrowPatch((0.5, -3.0), (xend - 0.5, -3.0), arrowstyle="-|>", mutation_scale=16,
                                 color=K.INK, lw=1.4))
    ax.text(xend / 2, -3.5, "Increasing transfer distance", ha="center", va="top", color=K.INK)
    # key: training vs held-out sample
    kx = xend + 1.6
    ax.add_patch(Circle((kx, 4.6), 0.36, facecolor="white", edgecolor=K.INK, lw=0.9))
    ax.text(kx + 0.8, 4.6, "Training", va="center")
    for i, lev in enumerate(["random", "study", "country", "continent"]):
        c = K.ROLE[lev]
        ax.add_patch(Circle((kx + i * 0.95, 3.1), 0.36, facecolor=c, edgecolor=K.edge(c), lw=0.9))
    ax.text(kx - 0.45, 2.2, "Withheld", va="top")
    ax.set_xlim(-0.3, xend + 8.2)
    ax.set_ylim(-5.4, 6.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_gid("fixed_aspect")


# ---------------------------------------------------------------- b: dumbbell random vs LOSO
def _rows():
    reg = [t for t in TARGETS if t[2] == "reg"]
    clf = [t for t in TARGETS if t[2] == "clf"]
    return reg, clf


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    K.style(ax)
    reg, clf = _rows()
    ypos, ylab = [], []
    y = 9
    header = {}
    for group, items in [("Continuous", reg), ("Categorical", clf)]:
        header[group] = y
        ypos.append(y)
        ylab.append(group)
        y -= 1
        for t in items:
            rnd, lso = best(t[0], "random"), best(t[0], "LSO")
            ax.plot([lso, rnd], [y, y], color=K.MUTED, lw=1.4, zorder=1)
            ax.plot(rnd, y, "o", ms=8.5, mfc="white", mec=K.edge(K.ROLE["random"]), mew=1.6, zorder=3)
            ax.plot(lso, y, "o", ms=8.5, mfc=K.ROLE["study"], mec=K.edge(K.ROLE["study"]), mew=1.0, zorder=4)
            mean = QS[(QS.target == t[0]) & (QS.cv == "LSO")]["score"].mean()
            if mean > -0.36:
                ax.plot(mean, y, "D", ms=5.5, mfc=K.PAL[6], mec=K.edge(K.PAL[6]), mew=0.8, zorder=5)
            if t[3] is not None:
                ax.plot([t[3], t[3]], [y - 0.3, y + 0.3], color=K.INK, lw=1.6, zorder=2)
            ypos.append(y)
            ylab.append(t[1])
            y -= 1
    for yy in header.values():
        ax.plot([0, 0], [yy - 4.45, yy - 0.55], color=K.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylab)
    for lab, yy in zip(ax.get_yticklabels(), ypos):
        if yy in header.values():
            lab.set_color(K.MUTED)
    for tick, yy in zip(ax.yaxis.get_major_ticks(), ypos):
        if yy in header.values():
            tick.tick1line.set_visible(False)
    ax.set_ylim(-0.6, 9.6)
    ax.set_xlim(-0.36, 1.08)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("R² or balanced accuracy")
    handles = [Line2D([], [], marker="o", ls="", ms=8.5, mfc="white", mec=K.edge(K.ROLE["random"]), mew=1.6,
                      label="Random, best"),
               Line2D([], [], marker="o", ls="", ms=8.5, mfc=K.ROLE["study"], mec=K.edge(K.ROLE["study"]),
                      label="Withheld, best"),
               Line2D([], [], marker="D", ls="", ms=5.5, mfc=K.PAL[6], mec=K.edge(K.PAL[6]), mew=0.8,
                      label="Withheld, mean"),
               Line2D([], [], marker="|", ls="", ms=11, mew=1.6, color=K.INK, label="Chance")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.16, -0.2), ncol=2, handletextpad=0.3,
              columnspacing=1.2, labelspacing=0.3)


# ---------------------------------------------------------------- c: heatmap variable x view
def draw_c(fig, ss):
    g = ss.subgridspec(2, 1, height_ratios=[8, 0.38], hspace=0.95)
    ax = fig.add_subplot(g[0])
    reg, clf = _rows()
    rows = reg + clf
    V = np.array([[best(t[0], "LSO", v) for v, _ in VIEWS] for t in rows])
    S = np.array([[skill(V[i, j], rows[i][2], rows[i][3]) for j in range(len(VIEWS))] for i in range(len(rows))])
    cmap = LinearSegmentedColormap.from_list("pal_blue_white_purple", [K.PAL[1], "#FFFFFF", K.PAL[7]])
    norm = TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=0.8)
    im = ax.imshow(np.clip(S, -0.5, 0.8), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    for i in range(len(rows)):
        for j in range(len(VIEWS)):
            ax.text(j, i, f"{V[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=K.DENSE,
                    gid="dense")
    for j in range(1, len(VIEWS)):
        ax.axvline(j - 0.5, color="white", lw=1.0)
    for i in range(1, len(rows)):
        ax.axhline(i - 0.5, color="white", lw=1.0)
    ax.axhline(len(reg) - 0.5, color=K.INK, lw=1.4)
    ax.set_xticks(range(len(VIEWS)))
    ax.set_xticklabels([n for _, n in VIEWS], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([t[1] for t in rows])
    K.style(ax)
    for s in ["left", "bottom"]:
        ax.spines[s].set_visible(False)
    cax = fig.add_subplot(g[1])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([-0.5, 0, 0.4, 0.8])
    cb.set_ticklabels(["−0.5", "0", "0.4", "0.8"])
    cb.outline.set_linewidth(0.8)
    cax.tick_params(length=4, width=1.0)
    cax.set_xlabel("Skill above baseline", labelpad=4)


# ---------------------------------------------------------------- d: slope chart over validation levels
def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    xs = [0, 1, 2]
    cols = ["innerCV_random_R2", "innerCV_study_R2", "R2"]
    order = LEARN.sort_values("R2")
    for _, r in order.iterrows():
        if r.learner == "LightGBM":
            continue
        c = FAMILY_COL["Transfer function" if r.family == "Transfer function" else
                       ("Mixture" if r.family == "Mixture" else "ML")]
        ax.plot(xs, [r[c_] for c_ in cols], "-o", color=c, mfc=c, mec=K.edge(c), ms=5.5, lw=1.3, zorder=2)
    lg = LEARN[LEARN.learner == "LightGBM"].iloc[0]
    ax.plot(xs, [lg[c_] for c_ in cols], "-o", color=K.PAL[7], mfc=K.PAL[7], mec=K.edge(K.PAL[7]), ms=8,
            lw=3.0, zorder=4)
    ax.text(2.03, lg["R2"] + 0.07, "LightGBM", va="bottom", ha="center")
    r_s = np.corrcoef(LEARN.innerCV_study_R2, LEARN.R2)[0, 1]
    r_r = np.corrcoef(LEARN.innerCV_random_R2, LEARN.R2)[0, 1]
    ax.text(2.45, -0.63, f"Correlation\nwith outer R²\nstudy {r_s:.2f}\nrandom {r_r:.2f}",
            ha="right", va="bottom", linespacing=1.15)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Inner\nrandom", "Inner\nstudy", "Outer\nstudy"])
    ax.set_xlim(-0.3, 2.45)
    ax.set_ylim(-0.65, 1.02)
    ax.set_yticks([-0.5, 0, 0.5, 1.0])
    ax.set_yticklabels(["−0.5", "0", "0.5", "1.0"])
    ax.set_ylabel("R²")
    handles = [Line2D([], [], color=FAMILY_COL[k], marker="o", mfc=FAMILY_COL[k], mec=K.edge(FAMILY_COL[k]), lw=1.3,
                      ms=5.5, label=lab) for k, lab in [("ML", "ML learners (20)"),
                                                         ("Transfer function", "Transfer functions (4)")]]
    handles.append(Line2D([], [], color=FAMILY_COL["Mixture"], marker="o", mfc=FAMILY_COL["Mixture"],
                          mec=K.edge(FAMILY_COL["Mixture"]), lw=1.3, ms=5.5, label="Mixture (1)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.38, -0.17), ncol=2, handlelength=1.3,
              handletextpad=0.4, labelspacing=0.3, columnspacing=0.9)
    K.style(ax)


# ---------------------------------------------------------------- e: single-feature R² top 15
def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    top = FP.sort_values("loso_R2", ascending=False).head(15).iloc[::-1]
    y = np.arange(len(top))
    for yi, (_, r) in zip(y, top.iterrows()):
        c = VIEW_COL[r["view"]]
        ax.plot([r.loso_R2, r.rnd_R2], [yi, yi], color=K.MUTED, lw=1.3, zorder=1)
        ax.plot(r.rnd_R2, yi, "o", ms=8, mfc="white", mec=K.edge(c), mew=1.5, zorder=3)
        ax.plot(r.loso_R2, yi, "o", ms=8, mfc=c, mec=K.edge(c), mew=1.0, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([FEAT_LABEL.get(f, f) for f in top.feature])
    ax.set_xlim(0, 0.62)
    ax.set_xticks([0, 0.3, 0.6])
    ax.set_xlabel("Single-feature R²")
    ax.set_ylim(-0.7, len(top) - 0.3)
    views_present = [v for v in ["ARC", "FUN", "FAM", "DIV", "MAG"] if v in set(top["view"].replace("ARCRAW", "ARC"))]
    handles = [Patch(facecolor=VIEW_COL[v], edgecolor=K.edge(VIEW_COL[v]), label=VIEW_NAME[v]) for v in views_present]
    handles += [Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=K.INK, mew=1.3, label="Random split"),
                Line2D([], [], marker="o", ls="", ms=8, mfc=K.MUTED, mec=K.INK, label="Withheld study")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.08, -0.15), ncol=3, handlelength=0.9,
              handletextpad=0.4, labelspacing=0.3, columnspacing=0.8)
    K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d, "e": draw_e}
SIZES = {"a": (9.3, 1.9), "b": (4.3, 4.3), "c": (5.0, 4.3), "d": (4.3, 5.0), "e": (5.0, 5.2)}


def main():
    K.setup()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
                         "mathtext.default": "regular"})
    fig = plt.figure(figsize=(9.3, 11.25))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.75, 4.2, 5.1], hspace=0.11, left=0.035, right=0.99, top=0.985,
                          bottom=0.01)
    r2 = gs[1].subgridspec(1, 2, width_ratios=[0.84, 1.16], wspace=0.11)
    r3 = gs[2].subgridspec(1, 2, width_ratios=[0.9, 1.16], wspace=0.11)
    K.draw_panel(fig, gs[0], "a", draw_a)
    K.draw_panel(fig, r2[0], "b", draw_b)
    K.draw_panel(fig, r2[1], "c", draw_c)
    K.draw_panel(fig, r3[0], "d", draw_d)
    K.draw_panel(fig, r3[1], "e", draw_e)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "fig2.py",
                       "Panel a is a vector schematic drawn in code. Panels b and c use the variable scan "
                       "(results/00_quick_scan; one study per fold), panel d the 25-learner benchmark (results/reg_temp_C_AGG_tf); panel e uses "
                       "results/fingerprint/feature_fingerprint.csv.")
    print("Fig. 2 written to", OUT)


if __name__ == "__main__":
    main()
