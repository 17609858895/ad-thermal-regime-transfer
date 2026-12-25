"""Fig. S9 | Ensemble-density (KDE) prediction sets narrow the interval only slightly (negative result).

a pooled coverage against mean set width (alpha = 0.10) for the absolute-residual interval (INT) and the ensemble
kernel-density set (KDE), calibrated on random (sample) or study-grouped out-of-fold predictions, and with equal
study weights (KDE, study-weighted); b coverage in each of 37 withheld studies; c set width per sample for the two
study-calibrated sets. Exploratory round (scripts/09_conformal_sets.py, results/reg_temp_C_AGG_tf), not the locked
protocol.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import figkit_ad as K

STEM = "FigS9_alternative_sets"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
RD = os.path.join(K.RES, "reg_temp_C_AGG_tf")
SUMM = pd.read_csv(os.path.join(RD, "conformal_sets_summary.csv")).set_index("method")
PER = pd.read_csv(os.path.join(RD, "conformal_sets_per_sample.csv"))
METH = ["INT-rnd", "KDE-rnd", "INT-grp", "KDE-grp", "KDE-grp-w"]
LAB = {"INT-rnd": "Interval, by sample", "KDE-rnd": "Kernel, by sample", "INT-grp": "Interval, by study",
       "KDE-grp": "Kernel, by study", "KDE-grp-w": "Kernel, weighted"}
TICK = {"INT-rnd": "Interval", "KDE-rnd": "Kernel", "INT-grp": "Interval", "KDE-grp": "Kernel",
        "KDE-grp-w": "Kernel,\nweighted"}
COL = {"INT": K.ROLE["INT"], "KDE": K.PAL[5]}


def look(m):
    c = COL[m.split("-")[0]]
    mk = "o" if m.startswith("INT") else "D"
    face = "white" if m.endswith("rnd") else c
    mew = 2.0 if m.endswith("-w") else 1.1
    mec = K.INK if m.endswith("-w") else K.edge(c)
    return c, mk, face, mec, mew


# ---------------------------------------------------------------- a: coverage vs width
def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    for m in METH:
        c, mk, face, mec, mew = look(m)
        r = SUMM.loc[m]
        ax.plot(r.mean_size_C, r.coverage, mk, ms=12, mfc=face, mec=mec, mew=mew, zorder=3)
    a, b = SUMM.loc["INT-grp"], SUMM.loc["KDE-grp"]
    ax.annotate("", xy=(b.mean_size_C + 0.35, b.coverage + 0.003), xytext=(a.mean_size_C - 0.35, a.coverage - 0.003),
                arrowprops=dict(arrowstyle="-|>", color=K.INK, lw=1.0, mutation_scale=12))
    ax.text((a.mean_size_C + b.mean_size_C) / 2 + 0.3, (a.coverage + b.coverage) / 2 - 0.012,
            f"{b.mean_size_C - a.mean_size_C:+.1f} °C".replace("-", "−"), ha="left", va="top")
    ax.axhline(0.90, color=K.MUTED, ls=(0, (2, 2)), lw=1.0, zorder=0)
    ax.text(13.2, 0.905, "nominal 0.90", color=K.MUTED, ha="left", va="bottom")
    ax.set_xlim(13, 27.5)
    ax.set_ylim(0.73, 0.95)
    ax.set_xticks([15, 20, 25])
    ax.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95])
    ax.set_xlabel("Mean set width (°C)")
    ax.set_ylabel("Coverage")
    K.style(ax)
    handles = []
    for m in METH:
        c, mk, face, mec, mew = look(m)
        handles.append(Line2D([], [], marker=mk, ls="", ms=9, mfc=face, mec=mec, mew=mew, label=LAB[m]))
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, -0.21), ncol=2, handletextpad=0.2,
              labelspacing=0.3, columnspacing=0.8, borderaxespad=0.1)


# ---------------------------------------------------------------- b: per-study coverage
def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    st = PER.groupby(["method", "study"]).agg(cov=("covered", "mean"), n=("covered", "size")).reset_index()
    rng = np.random.default_rng(3)
    for i, m in enumerate(METH):
        c, mk, face, mec, mew = look(m)
        d = st[st.method == m]
        x = i + rng.uniform(-0.22, 0.22, len(d))
        ax.scatter(x, d["cov"], s=12 + 2.2 * d["n"], marker=mk, facecolor=face, edgecolor=mec,
                   lw=0.9 if not m.endswith("-w") else 1.4, alpha=0.9, zorder=3)
        below = (d["cov"] < 0.8).mean()
        ax.text(i, -0.15, f"{below:.0%}", ha="center", va="center")
    ax.text(-0.03, -0.15, "< 0.8", ha="right", va="center", transform=ax.get_yaxis_transform())
    ax.axhline(0.90, color=K.MUTED, ls=(0, (2, 2)), lw=1.0, zorder=0)
    ax.axhline(-0.07, color=K.LIGHT, lw=1.0, zorder=0)
    ax.set_xticks(range(len(METH)))
    ax.set_xticklabels([TICK[m] for m in METH])
    for lo_, hi_, txt in [(0, 1, "By sample"), (2, 4, "By study")]:
        ax.plot([lo_ - 0.3, hi_ + 0.3], [-0.185, -0.185], color=K.INK, lw=1.0, transform=ax.get_xaxis_transform(),
                clip_on=False)
        ax.text((lo_ + hi_) / 2, -0.205, txt, ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.set_xlim(-0.6, len(METH) - 0.4)
    ax.set_ylim(-0.22, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1"])
    ax.set_ylabel("Coverage per withheld study")
    K.style(ax)


# ---------------------------------------------------------------- c: width distributions
def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    bins = np.arange(8, 44.1, 1.5)
    for m in ["INT-grp", "KDE-grp"]:
        c, mk, face, mec, mew = look(m)
        w = PER[PER.method == m]["size"].values
        ax.hist(w, bins=bins, color=c, alpha=0.75 if m == "KDE-grp" else 0.85, edgecolor=K.edge(c), lw=0.7,
                zorder=2 if m == "INT-grp" else 3, label=LAB[m])
        ax.axvline(np.median(w), ymax=0.62, color=K.edge(c), lw=1.4, ls=(0, (4, 2)), zorder=4)
    rr = {m: PER[PER.method == m].regime_resolved.mean() for m in ["INT-grp", "KDE-grp"]}
    ax.text(0.03, 0.83, f"single-regime sets\ninterval {rr['INT-grp']:.0%}, kernel {rr['KDE-grp']:.0%}",
            transform=ax.transAxes, ha="left", va="top", linespacing=1.3)
    ax.set_xlim(8, 44)
    ax.set_ylim(0, 205)
    ax.set_yticks([0, 40, 80, 120])
    ax.set_xticks([10, 20, 30, 40])
    ax.set_xlabel("Set width (°C)")
    ax.set_ylabel("Samples")
    ax.legend(loc="upper left", handlelength=1.0, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)
    K.style(ax)


L0 = os.path.join(K.RES, "locked_v1_AGG")
sets = pd.read_csv(os.path.join(L0, "per_sample_sets_alpha010.csv"))
folds = pd.read_csv(os.path.join(L0, "fold_choices.csv")).set_index("study")


# ---------------------------------------------------------------- d: selection cost
def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    s = sets[sets.variant == "SEL"].copy()
    s["choice"] = s.study.map(folds["sel_a0.10"])
    s["mix"] = s["sample"].map(sets[sets.variant == "MIX2-H"].set_index("sample").covered)
    groups = [("All folds", s),
              ("Ma 2021: three-regime", s[s.study == "Ma_2021"]),
              ("Other three-regime", s[(s.choice == "MIX3") & (s.study != "Ma_2021")]),
              ("Two-regime", s[s.choice == "MIX2"]),
              ("Two-regime, scaled", s[s.choice == "MIX2-H"]),
              ("Other", s[s.choice.isin(["INT-H", "MIX3-H"])])]
    for i, (lab, d) in enumerate(groups):
        y = len(groups) - 1 - i
        a, b = d.covered.mean(), d.mix.mean()
        ax.plot([a, b], [y, y], color=K.MUTED, lw=1.4, zorder=1)
        ax.plot(b, y, "D", ms=12, mfc="white", mec=K.edge(K.ROLE["MIX2-H"]), mew=1.6, zorder=2)
        ax.plot(b, y, "D", ms=7, mfc=K.ROLE["MIX2-H"], mec=K.edge(K.ROLE["MIX2-H"]), mew=0.8, zorder=2)
        ax.plot(a, y, "s", ms=8, mfc=K.ROLE["SEL"], mec=K.edge(K.ROLE["SEL"]), mew=1.0, zorder=3)
        ax.text(1.06, y, f"{len(d)}", va="center", ha="left")
    ax.axvline(0.85, color=K.INK, ls=(0, (4, 2)), lw=1.1, zorder=0)
    ax.axvline(0.90, color=K.MUTED, ls=(0, (2, 2)), lw=1.0, zorder=0)
    ax.text(0.845, -0.55, "0.85", ha="right", va="bottom")
    ax.text(1.06, len(groups) - 0.45, "n", va="bottom", ha="left")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[0] for g in groups][::-1])
    ax.set_xlim(0.55, 1.04)
    ax.set_xticks([0.6, 0.8, 1.0])
    ax.set_ylim(-0.6, len(groups) - 0.2)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Folds by selected set")
    h = [Line2D([], [], marker="s", ls="none", ms=8, mfc=K.ROLE["SEL"], mec=K.edge(K.ROLE["SEL"]), label="Selected per fold"),
         Line2D([], [], marker="D", ls="none", ms=8, mfc=K.ROLE["MIX2-H"], mec=K.edge(K.ROLE["MIX2-H"]),
                label="Two-regime, scaled")]
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.12, 1.0), ncol=2, handletextpad=0.3,
              columnspacing=0.8, borderaxespad=0.2)
    K.style(ax)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d}
SIZES = {"a": (4.4, 4.8), "b": (4.9, 4.8), "c": (4.4, 4.0), "d": (4.9, 4.0)}


def main():
    K.setup()
    fig = plt.figure(figsize=(9.3, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[4.8, 4.0], width_ratios=[1.0, 1.12], wspace=0.09, hspace=0.08, left=0.035, right=0.99, top=0.985, bottom=0.015)
    K.draw_panel(fig, gs[0, 0], "a", draw_a)
    K.draw_panel(fig, gs[0, 1], "b", draw_b)
    K.draw_panel(fig, gs[1, 0], "c", draw_c)
    K.draw_panel(fig, gs[1, 1], "d", draw_d)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS9.py",
                       "Exploratory round (scripts/09_conformal_sets.py; results/reg_temp_C_AGG_tf, "
                       "conformal_sets_summary.csv and conformal_sets_per_sample.csv), alpha = 0.10. Panel b: symbol "
                       "area grows with study size; horizontal jitter is for display only. Panel c: dashed lines, "
                       "medians.")
    print("Fig. S9 written to", OUT)


if __name__ == "__main__":
    main()
