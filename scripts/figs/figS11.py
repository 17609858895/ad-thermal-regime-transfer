"""Fig. S11 | Double machine learning for all 16 outcomes.

a forest of the four estimators (PLR with study-cluster CI, AIPW, study-cluster bootstrap, within-study fixed effects)
for every outcome in results/dml_temperature/dml_ate.csv (Fig. 5b shows seven of them); b covariate balance: absolute
standardised mean differences of the DML adjustment set (scripts/05_dml_temperature.py: reactor, scale, feedstock
class, world region, log10 sequencing depth; 278 mesophilic or thermophilic samples) before and after inverse
propensity weighting with the stored cross-fitted propensity (clipped to [0.02, 0.98] as in the DML script);
c refutation estimates (largest study dropped, random common cause added) and the within-study estimate against PLR.
The placebo null and robustness values for all outcomes are in Fig. 5c, e.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figkit_ad as K

sys.path.insert(0, os.path.join(K.ROOT, "scripts"))
from common import load  # noqa: E402

STEM = "FigS11_adjusted_effects"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
DML = pd.read_csv(os.path.join(K.RES, "dml_temperature", "dml_ate.csv"))
PROP = pd.read_csv(os.path.join(K.RES, "dml_temperature", "propensity.csv"))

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
REF = [("Largest study dropped", "drop_Ma2021_ATE", K.PAL[5], "o"),
       ("Random common cause", "random_cc_ATE", K.PAL[2], "s"),
       ("Within study", "within_study_FE", K.PAL[6], "^")]


def italic_genera(labels):
    for lab in labels:
        if lab.get_text().replace("*", "").strip() in GENERA:
            lab.set_fontstyle("italic")


# ---------------------------------------------------------------- covariate balance (same set as 05_dml_temperature.py)
def _balance():
    meta, _ = load()
    sel = meta["temp_regime"].isin(["Mesophilic", "Thermophilic"]).values
    m = meta[sel].reset_index(drop=True)
    assert (m["sample"].values == PROP["sample"].values).all()
    T = (m["temp_regime"] == "Thermophilic").astype(int).values
    region = m["country"].map(lambda c: "Asia" if c in ["China", "Japan"] else
                              ("Americas" if c in ["Brazil", "Canada"] else "Europe"))
    cov = pd.get_dummies(pd.DataFrame({"Reactor": m["reactor"], "Scale": m["scale"],
                                       "Feed": m["feed6"].fillna("Unknown"), "Region": region}),
                         prefix_sep=": ").astype(float)
    cov = cov.drop(columns=["Scale: Lab"])                 # binary: one level carries the same information
    cov["log$_{10}$ reads"] = np.log10(m["reads_R1"].values)
    e = np.clip(PROP["propensity_crossfit"].values, 0.02, 0.98)
    w = np.where(T == 1, 1 / e, 1 / (1 - e))
    rows = []
    for c in cov.columns:
        x = cov[c].values
        x1, x0, w1, w0 = x[T == 1], x[T == 0], w[T == 1], w[T == 0]
        sd = np.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2)
        raw = (x1.mean() - x0.mean()) / sd
        wtd = (np.average(x1, weights=w1) - np.average(x0, weights=w0)) / sd
        rows.append(dict(covariate=c, smd_raw=raw, smd_ipw=wtd))
    return pd.DataFrame(rows)


BAL = _balance()
COVLAB = {"Feed: Unknown": "Unknown feed", "Scale: Full": "Full scale"}


# ---------------------------------------------------------------- a: forest, all outcomes
def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    d = DML.sort_values("ATE_PLR").reset_index(drop=True)
    n = len(d)
    offs = np.linspace(0.27, -0.27, 4)
    for j, (lab, col, mk) in enumerate(EST):
        y = np.arange(n) + offs[j]
        if j == 0:
            m, lo, hi = d.ATE_PLR, d.CI_lo, d.CI_hi
        elif j == 1:
            m, lo, hi = d.ATE_IRM, d.ATE_IRM - 1.96 * d.SE_IRM, d.ATE_IRM + 1.96 * d.SE_IRM
        elif j == 2:
            m, lo, hi = d.ATE_PLR, d.boot_lo, d.boot_hi
        else:
            m, lo, hi = d.within_study_FE, d.within_study_FE - 1.96 * d.within_study_FE_se, \
                d.within_study_FE + 1.96 * d.within_study_FE_se
        ax.hlines(y, lo, hi, color=K.edge(col), lw=1.5, zorder=2)
        ax.plot(m, y, mk, ms=6.5, mfc=col, mec=K.edge(col), mew=0.9, ls="none", zorder=3, label=lab)
    ax.axvline(0, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    for i in range(1, n):
        ax.axhline(i - 0.5, color=K.LIGHT, lw=0.9, zorder=0)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([s + (" *" if q < 0.05 else "") for s, q in zip(d["short"], d["q_BH"])])
    italic_genera(ax.get_yticklabels())
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(-2.4, 3.6)
    ax.set_xticks([-2, -1, 0, 1, 2, 3])
    ax.text(0.99, 0.012, "* adjusted\nP < 0.05", transform=ax.transAxes, ha="right", va="bottom")
    ax.set_xlabel("Thermophilic effect (SD)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0,
              labelspacing=0.3)
    K.style(ax)


# ---------------------------------------------------------------- b: love plot
def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    d = BAL.assign(a=BAL.smd_raw.abs()).sort_values("a").reset_index(drop=True)
    y = np.arange(len(d))
    for yi, r in zip(y, d.itertuples()):
        ax.plot([abs(r.smd_raw), abs(r.smd_ipw)], [yi, yi], color=K.LIGHT, lw=2.0, zorder=1)
    ax.plot(d.smd_raw.abs(), y, "o", ms=7.5, mfc="white", mec=K.INK, mew=1.1, ls="none", zorder=3,
            label="Unweighted")
    ax.plot(d.smd_ipw.abs(), y, "o", ms=7.5, mfc=K.PAL[7], mec=K.edge(K.PAL[7]), mew=1.0, ls="none", zorder=4,
            label="Propensity-weighted")
    ax.axvline(0.1, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([COVLAB.get(c, c.split(": ")[1] if c.startswith(("Feed", "Region")) else c) for c in d.covariate])
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlim(0, max(0.85, d.smd_raw.abs().max() * 1.08))
    ax.set_xlabel("|Standardised difference|")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=0.9,
              borderaxespad=0.2)
    K.style(ax)


# ---------------------------------------------------------------- c: refutation vs PLR
def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    lim = (-1.9, 2.0)
    ax.plot(lim, lim, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.axhline(0, color=K.LIGHT, lw=1.0, zorder=0)
    ax.axvline(0, color=K.LIGHT, lw=1.0, zorder=0)
    for lab, col_, col, mk in REF:
        ax.plot(DML.ATE_PLR, DML[col_], mk, ms=7.5, mfc=col, mec=K.edge(col), mew=0.9, ls="none", zorder=3,
                label=lab)
    agree = {lab: (np.sign(DML[c]) == np.sign(DML.ATE_PLR)).sum() for lab, c, _, _ in REF}
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xticks([-1.5, 0, 1.5])
    ax.set_yticks([-1.5, 0, 1.5])
    ax.set_xlabel("Partially linear effect (SD)")
    ax.set_ylabel("Refutation estimate (SD)")
    ax.legend(loc="upper left", handletextpad=0.2, labelspacing=0.3, borderaxespad=0.1)
    K.style(ax)
    return agree


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c}
SIZES = {"a": (4.9, 8.4), "b": (4.3, 4.6), "c": (4.3, 3.8)}


def main():
    K.setup()
    fig = plt.figure(figsize=(9.3, 8.7))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 0.85], hspace=0.08, wspace=0.6,
                          left=0.035, right=0.99, top=0.985, bottom=0.01)
    K.draw_panel(fig, gs[:, :6], "a", draw_a)
    K.draw_panel(fig, gs[0, 6:], "b", draw_b)
    K.draw_panel(fig, gs[1, 6:], "c", draw_c)
    K.save(fig, OUT, STEM, page=True)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "figS11.py",
                       "Source: results/dml_temperature/ (scripts/05_dml_temperature.py). Panel b recomputes "
                       "standardised mean differences from data_processed/meta.csv with the stored cross-fitted "
                       "propensity; denominators are the unweighted pooled SDs.")
    BAL.to_csv(os.path.join(OUT, STEM + "_balance.csv"), index=False)
    print("Fig. S11 written to", OUT)
    print(BAL.round(3).to_string(index=False))
    print({lab: int((np.sign(DML[c]) == np.sign(DML.ATE_PLR)).sum()) for lab, c, _, _ in REF})


if __name__ == "__main__":
    main()
