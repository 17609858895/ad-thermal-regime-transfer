"""Fig. S14 | Regime calls for samples and digesters without a reported regime.

Probability of thermophilic operation for 26 metagenomes and 23 MiDAS 5 digesters, with independent checks.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import figkit_ad as K

STEM = "FigS14_unreported_regimes"
OUT = os.path.join(K.FIGDIR, "SI", STEM)
PRED = pd.read_csv(os.path.join(K.RES, "external_MiDAS5", "external_digester_predictions.csv"))
V35 = PRED[PRED.region == "V35"].copy()
LAB = ["Mesophilic", "Thermophilic"]


# ---------------------------------------------------------------- a: unreported regimes
def _recovery():
    # locked deployment run (protocol/DEPLOYMENT_v1_recovery.md, scripts/17_recover_unreported_locked.py)
    r = pd.read_csv(os.path.join(K.RES, "recovery_locked", "recovered_temperatures_locked.csv"))
    r = r.rename(columns={"p_thermo_2": "P_thermophilic"})
    short = {"Ruiz-Sanchez_2018": "Ruiz-Sánchez", "Calusinska_2016": "Calusinska", "Macedo_2020": "Macedo",
             "Chao_np": "Chao"}
    rows = []
    for _, x in r.iterrows():
        lab = x.independent_label if isinstance(x.independent_label, str) else ""
        check = None
        if lab.startswith("Mesophilic"):
            check = x.P_thermophilic < 0.5
        rows.append(dict(source="Centurion", group=short[x.study], p=x.P_thermophilic, check=check,
                         order=x.P_thermophilic))
    u = V35[~V35.Temperature_range.isin(LAB)].copy()
    cc = {"Czech Republic": "CZ", "India": "IN", "Portugal": "PT", "Sweden": "SE", "United Kingdom": "UK",
          "USA": "US"}
    for _, x in u.iterrows():
        check = None
        if pd.notna(x.Temperature):                    # numeric temperature reported without a regime label
            check = (x.p_thermo >= 0.5) == (x.Temperature > 45)
        rows.append(dict(source="MiDAS 5", group=cc.get(x.Country, x.Country), p=x.p_thermo, check=check,
                         order=x.p_thermo))
    d = pd.DataFrame(rows)
    gorder = {g_: i for i, g_ in enumerate(["Ruiz-Sánchez", "Calusinska", "Macedo", "Chao", "CZ", "IN", "PT",
                                             "SE", "UK", "US"])}
    d["gi"] = d.group.map(gorder)
    return d.sort_values(["gi", "order"]).reset_index(drop=True)


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    d = _recovery()
    x = np.arange(len(d)) + d.gi.values * 0.9
    cols = [K.ROLE["Thermophilic"] if p >= 0.5 else K.ROLE["Mesophilic"] for p in d.p]
    ax.vlines(x, 0, d.p, color=[K.edge(c) for c in cols], lw=1.4, zorder=2)
    ax.scatter(x, d.p, s=58, c=cols, edgecolor=[K.edge(c) for c in cols], lw=0.9, zorder=3)
    ax.axhline(0.5, color=K.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    for xi, c in zip(x, d.check):
        if c is None or (isinstance(c, float) and np.isnan(c)):
            continue
        ax.text(xi, 1.10, "✓" if c else "✗", ha="center", va="center", color=K.INK, fontfamily="DejaVu Sans")
    # group labels under the axis
    for gname, dd in d.groupby("group", sort=False):
        xs = x[dd.index]
        ax.text(xs.mean(), -0.08, gname, ha="center", va="top", transform=ax.get_xaxis_transform())
    for src, dd in d.groupby("source", sort=False):
        xs = x[dd.index]
        ax.plot([xs.min() - 0.4, xs.max() + 0.4], [-0.27, -0.27], color=K.INK, lw=1.0,
                transform=ax.get_xaxis_transform(), clip_on=False)
        ax.text(xs.mean(), -0.31, f"{dict(Centurion='Metagenomes').get(src,src)} (n = {len(dd)})", ha="center", va="top",
                transform=ax.get_xaxis_transform())
    sep = (x[d.source == "Centurion"].max() + x[d.source == "MiDAS 5"].min()) / 2
    ax.axvline(sep, color=K.LIGHT, lw=1.5, zorder=0)
    ax.set_xlim(x.min() - 1.0, x.max() + 1.0)
    ax.set_ylim(-0.02, 1.18)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks([])
    ax.set_ylabel("Probability of\nthermophilic operation")
    K.style(ax, x=False)
    ax.spines["bottom"].set_visible(True)


def main():
    K.setup()
    fig = plt.figure(figsize=(13.0, 3.7))
    gs = fig.add_gridspec(1, 1, left=0.035, right=0.99, top=0.97, bottom=0.03)
    K.draw_panel(fig, gs[0], "a", draw_a)
    K.save(fig, OUT, STEM, letters=False)
    print("Fig. S14 written to", OUT)


if __name__ == "__main__":
    main()
