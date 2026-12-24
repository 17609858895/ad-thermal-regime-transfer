"""Fig. 1 | A global archive with study-structured thermal labels.

a world map of 41 studies (country donuts) with Europe and East Asia insets (study donuts); b temperature histogram by
country group; c label completeness (8 process variables x 41 studies); d Bray-Curtis within study / between studies in
one country / between countries; e workflow strip (vector schematic).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Rectangle, Circle, FancyBboxPatch, Ellipse, Wedge
import figkit_ad as K

STEM = "Fig1_global_archive"
OUT = os.path.join(K.FIGDIR, STEM)
REG_ORDER = ["Psychrophilic", "Mesophilic", "Thermophilic", "Not reported"]
# Country-level positions (no site coordinates in the source metadata); lon, lat
CPOS = {"Denmark": (9.6, 56.0), "Germany": (10.4, 51.0), "Italy": (12.6, 42.9), "Poland": (19.3, 52.0),
        "Sweden": (15.8, 60.8), "Spain": (-3.7, 40.3), "Luxembourg": (6.1, 49.8), "China": (108.0, 33.5),
        "Japan": (138.2, 36.4), "Canada": (-97.0, 55.0), "Brazil": (-50.0, -12.0)}
GROUP = {"Denmark": "Denmark", "China": "China", "Germany": "Other Europe", "Italy": "Other Europe",
         "Poland": "Other Europe", "Sweden": "Other Europe", "Spain": "Other Europe", "Luxembourg": "Other Europe",
         "Canada": "Other", "Brazil": "Other", "Japan": "Other"}
GROUPS = ["Denmark", "Other Europe", "China", "Other"]
EUROPE = (-12, 42, 36.5, 62.5)
EASTASIA = (92, 150, 17, 48)

meta = pd.read_csv(os.path.join(K.DATA, "meta.csv"))
meta["regime"] = K.temperature_group(meta)
meta["group"] = meta["country"].map(GROUP)


def regime_fracs(d):
    c = d["regime"].value_counts()
    return [c.get(r, 0) / len(d) for r in REG_ORDER]


def repel(anchor, r, gap=1.06, iters=900, pull=0.015):
    anchor = np.asarray(anchor, float)
    n = len(r)
    ang = np.arange(n) * 2.39996
    pos = anchor + np.c_[np.cos(ang), np.sin(ang)] * np.asarray(r)[:, None] * 0.3
    r = np.asarray(r, float)
    for _ in range(iters):
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.hypot(d[..., 0], d[..., 1]) + np.eye(n)
        need = (r[:, None] + r[None, :]) * gap
        ov = np.clip(need - dist, 0, None) * (1 - np.eye(n))
        push = (d / dist[..., None] * ov[..., None] * 0.5).sum(1)
        pos += push + (anchor - pos) * pull
    return pos


def glyphs(ax, units, rmax_frac, nmax):
    """units: DataFrame with x, y (projected anchors), n, fracs. Radii relative to the axis width."""
    x0, x1 = ax.get_xlim()
    R = (x1 - x0) * rmax_frac
    rr = R * np.sqrt(units["n"].values / nmax)
    pos = repel(units[["x", "y"]].values, rr)
    for (px, py), (ax_, ay_), r, f in zip(pos, units[["x", "y"]].values, rr, units["fracs"]):
        if np.hypot(px - ax_, py - ay_) > r * 1.2:
            ax.plot([ax_, px], [ay_, py], color=K.MUTED, lw=0.6, zorder=3)
        K.donut(ax, px, py, r, f, [K.ROLE[g] for g in REG_ORDER])
    ax.plot(units["x"], units["y"], "o", ms=2.2, color=K.INK, zorder=4)
    return R


def extent_outline(ax, ext):
    lo = np.r_[np.linspace(ext[0], ext[1], 40), np.full(40, ext[1]), np.linspace(ext[1], ext[0], 40), np.full(40, ext[0])]
    la = np.r_[np.full(40, ext[2]), np.linspace(ext[2], ext[3], 40), np.full(40, ext[3]), np.linspace(ext[3], ext[2], 40)]
    xs, ys = K.map_proj(lo, la)
    ax.add_patch(Polygon(np.c_[xs, ys], closed=True, fill=False, edgecolor=K.MUTED, lw=1.0, zorder=6))


def _aspect(ext):
    lo = np.linspace(ext[0], ext[1], 30)
    la = np.linspace(ext[2], ext[3], 30)
    LO, LA = np.meshgrid(lo, la)
    xs, ys = K.map_proj(LO.ravel(), LA.ravel())
    return (xs.max() - xs.min()) / (ys.max() - ys.min())


def draw_a(fig, ss):
    """Explicit geometry: world map on the left, two insets stacked on the right, same outer height."""
    pos = ss.get_position(fig)
    W, H = fig.get_size_inches()
    x0, y1, w = pos.x0, pos.y1, pos.width
    asp_w = _aspect((-180, 180, -58, 84))
    wm = 0.735 * w
    hm = wm * W / asp_w / H
    title, gap = 0.30 / H, 0.22 / H
    wi = w - wm - 0.012 * w
    hi = [wi * W / _aspect(e) / H for e in (EUROPE, EASTASIA)]
    f = min(1.0, (hm - 2 * title - gap) / sum(hi))
    hi = [h * f for h in hi]
    wi_eff = wi * f
    inset_pos = [[x0 + w - wi_eff, y1 - title - hi[0], wi_eff, hi[0]], [x0 + w - wi_eff, y1 - hm, wi_eff, hi[1]]]
    ax = fig.add_axes([x0, y1 - hm, wm, hm])
    K.basemap(ax)
    # country level glyphs
    cu = []
    for c, d in meta.groupby("country"):
        x, y = K.map_proj(*CPOS[c])
        cu.append(dict(x=float(x), y=float(y), n=len(d), fracs=regime_fracs(d)))
    cu = pd.DataFrame(cu)
    R = glyphs(ax, cu, 0.032, cu.n.max())
    extent_outline(ax, EUROPE)
    extent_outline(ax, EASTASIA)
    # size key (row of rings) above the regime legend, both in the South Pacific
    kx, ky = K.map_proj(-168, 2)
    xx = float(kx)
    for n in [10, 50, 120]:
        r = R * np.sqrt(n / cu.n.max())
        ax.add_patch(Circle((xx + r, float(ky)), r, fill=False, edgecolor=K.INK, lw=0.9))
        ax.text(xx + r, float(ky) - R * 1.25, str(n), ha="center", va="top")
        xx += 2 * r + R * 0.75
    ax.text(xx - R * 0.2, float(ky), "samples", ha="left", va="center")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=K.ROLE[r_], edgecolor=K.edge(K.ROLE[r_]), lw=0.7, label=K.regime_label(r_)) for r_ in REG_ORDER],
              loc="lower left", bbox_to_anchor=(0.0, 0.0), handlelength=1.0, handleheight=0.9, labelspacing=0.3,
              handletextpad=0.5, borderaxespad=0.2)
    tx, ty = K.map_proj(178, -56)
    ax.text(float(tx), float(ty), "41 studies · 314 metagenomes · 11 countries", ha="right", va="bottom")
    # insets: study-level glyphs
    for row, (ext, title, countries) in enumerate([(EUROPE, "Europe", ["Denmark", "Germany", "Italy", "Poland",
                                                                        "Sweden", "Spain", "Luxembourg"]),
                                                   (EASTASIA, "East Asia", ["China", "Japan"])]):
        ai = fig.add_axes(inset_pos[row])
        K.basemap(ai, ext)
        K.frame(ai)
        ai.set_title(title, loc="left", fontsize=K.FONT, pad=4)
        su = []
        for (c, s), d in meta[meta.country.isin(countries)].groupby(["country", "study"]):
            x, y = K.map_proj(*CPOS[c])
            su.append(dict(x=float(x), y=float(y), n=len(d), fracs=regime_fracs(d)))
        glyphs(ai, pd.DataFrame(su), 0.075 if row == 0 else 0.07, 60)
        ai.set_xlim(*ai.get_xlim())


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    d = meta.dropna(subset=["temp_C"])
    bins = np.arange(10, 72.5, 2.5)
    bottom = np.zeros(len(bins) - 1)
    for gname in GROUPS:
        h, _ = np.histogram(d.loc[d.group == gname, "temp_C"], bins)
        ax.bar(bins[:-1], h, width=2.5, bottom=bottom, align="edge", color=K.ROLE[gname],
               edgecolor=K.edge(K.ROLE[gname]), lw=0.5, label=gname)
        bottom += h
    for t in (25, 45):
        ax.axvline(t, color=K.MUTED, ls=(0, (4, 3)), lw=1.0, zorder=0)
        ax.text(t + 0.8, 124, f"{t} °C", ha="left", va="top", color=K.MUTED)
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 40, 80, 120])
    ax.set_xlim(10, 70)
    ax.set_xticks([10, 30, 50, 70])
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Samples")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, handlelength=1.0, handletextpad=0.5,
              labelspacing=0.25, columnspacing=1.0)
    K.style(ax)


VARS = [("temp_C", "Temperature"), ("temp_regime", "Thermal regime"), ("reactor", "Reactor type"),
        ("scale", "Scale"), ("feed_class", "Feedstock"), ("HRT_d", "HRT"), ("pH", "pH"), ("NH4_gL", "Ammonium")]


def draw_c(fig, ss):
    g = ss.subgridspec(4, 1, height_ratios=[0.35, 8, 1.55, 0.45], hspace=0.05)
    st = meta.groupby("study").agg(country=("country", "first"), n=("sample", "size")).reset_index()
    st["group"] = st.country.map(GROUP)
    st["gi"] = st.group.map({gname: i for i, gname in enumerate(GROUPS)})
    st = st.sort_values(["gi", "n"], ascending=[True, False])
    M = np.array([[meta.loc[meta.study == s, v].notna().mean() for s in st.study] for v, _ in VARS])
    at = fig.add_subplot(g[0])
    for j, gname in enumerate(st.group):
        at.add_patch(Rectangle((j, 0), 1, 1, facecolor=K.ROLE[gname], edgecolor="white", lw=0.3))
    at.set_xlim(0, len(st))
    at.set_ylim(0, 1)
    at.axis("off")
    ax = fig.add_subplot(g[1])
    im = ax.imshow(M, aspect="auto", cmap=K.SEQ_TEAL, vmin=0, vmax=1, interpolation="nearest",
                   extent=(0, len(st), len(VARS), 0))
    for j in range(1, len(st)):
        ax.axvline(j, color="white", lw=0.35)
    for i in range(1, len(VARS)):
        ax.axhline(i, color="white", lw=0.8)
    ax.set_yticks(np.arange(len(VARS)) + 0.5)
    ax.set_yticklabels([lab for _, lab in VARS])
    ax.set_xticks([])
    ax.set_xlabel("41 studies (grouped by country)")
    K.style(ax, x=False)
    ax.spines["bottom"].set_visible(False)
    cax = fig.add_subplot(g[3])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1])
    cb.outline.set_linewidth(0.8)
    cax.set_xlabel("Fraction of samples reported", labelpad=4)
    cax.tick_params(length=4, width=1.0)


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    from scipy.spatial.distance import pdist, squareform
    fam = pd.read_csv(os.path.join(K.DATA, "X_mag_family.csv"), index_col=0).reindex(meta["sample"])
    ok = (fam.sum(1) > 0).values
    P = fam[ok].div(fam[ok].sum(1), axis=0)
    D = squareform(pdist(P.values, "braycurtis"))      # Bray-Curtis on MAG-family profiles (shared taxonomy)
    iu = np.triu_indices(ok.sum(), 1)
    v = D[iu]
    s, c = meta.study.values[ok], meta.country.values[ok]
    same_s = s[iu[0]] == s[iu[1]]
    same_c = c[iu[0]] == c[iu[1]]
    cats = [("Within study", v[same_s], K.ROLE["study"]),
            ("Between studies,\nsame country", v[~same_s & same_c], K.ROLE["country"]),
            ("Between countries", v[~same_c], K.ROLE["continent"])]
    for i, (lab, vals, col) in enumerate(cats):
        y = len(cats) - 1 - i
        vp = ax.violinplot(vals, positions=[y], vert=False, widths=0.82, showextrema=False, bw_method=0.18)
        for b in vp["bodies"]:
            b.set_facecolor(col)
            b.set_edgecolor(K.edge(col))
            b.set_alpha(1)
            b.set_linewidth(0.8)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        ax.plot([q1, q3], [y, y], color=K.INK, lw=2.2, solid_capstyle="butt", zorder=3)
        ax.plot(med, y, "o", ms=6, mfc="white", mec=K.INK, mew=1.2, zorder=4)
        ax.text(1.06, y, f"{med:.2f}", va="center", ha="left")
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([c_[0] for c_ in cats][::-1])
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Bray–Curtis dissimilarity")
    ax.set_ylim(-0.6, len(cats) - 0.4)
    K.style(ax)


# ---------------------------------------------------------------- e: workflow strip (vector schematic)
def _digester(ax, cx, cy, s):
    w, h = 3.2 * s, 3.4 * s
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=K.ROLE["Mesophilic"],
                           edgecolor=K.INK, lw=1.0, zorder=2))
    ax.add_patch(Ellipse((cx, cy + h / 2), w, 1.0 * s, facecolor=K.LIGHT, edgecolor=K.INK, lw=1.0, zorder=3))
    ax.add_patch(Wedge((cx, cy + h / 2), w / 2, 0, 180, facecolor=K.PAL[2], edgecolor=K.INK, lw=1.0, zorder=1))
    ax.add_patch(Ellipse((cx, cy - h / 2), w, 1.0 * s, facecolor=K.ROLE["Mesophilic"], edgecolor=K.INK, lw=1.0,
                         zorder=1))
    rng = np.random.default_rng(3)
    for _ in range(16):
        px, py = cx + rng.uniform(-w / 2.6, w / 2.6), cy + rng.uniform(-h / 2.4, h / 2.6)
        col = [K.PAL[0], K.PAL[7], K.PAL[3], K.PAL[6]][rng.integers(4)]
        ax.add_patch(Ellipse((px, py), 0.55 * s, 0.32 * s, angle=rng.uniform(0, 180), facecolor=col,
                             edgecolor=K.INK, lw=0.5, zorder=4))


def _views(ax, cx, cy, s):
    for i, key in enumerate(["DIV", "FAM", "FUN", "ARC"]):
        ax.add_patch(FancyBboxPatch((cx - 2.0 * s + i * 0.35 * s, cy - 1.7 * s + i * 0.75 * s), 3.2 * s, 1.5 * s,
                                    boxstyle="round,pad=0.02,rounding_size=0.25", facecolor=K.ROLE[key],
                                    edgecolor=K.INK, lw=0.9, zorder=2 + i))
        for j in range(5):
            ax.plot([cx - 1.75 * s + i * 0.35 * s + j * 0.55 * s] * 2,
                    [cy - 1.45 * s + i * 0.75 * s, cy - 1.45 * s + i * 0.75 * s + (0.35 + 0.15 * ((i + j) % 4)) * s],
                    color=K.INK, lw=1.3, zorder=2 + i, solid_capstyle="round")


def _holdout(ax, cx, cy, s):
    n, m = 6, 5
    w = 0.62 * s
    for i in range(n):
        for j in range(m):
            held = i == 4
            ax.add_patch(Rectangle((cx - n * w / 2 + i * w, cy - m * w / 2 + j * w), w * 0.9, w * 0.9,
                                   facecolor=K.ROLE["study"] if held else K.LIGHT,
                                   edgecolor=K.INK if held else K.MUTED, lw=0.7, zorder=2))
    ax.annotate("", xy=(cx - n * w / 2 + 4.45 * w, cy - m * w / 2 - 0.15 * s),
                xytext=(cx - n * w / 2 + 4.45 * w, cy - m * w / 2 - 1.05 * s),
                arrowprops=dict(arrowstyle="-|>", color=K.INK, lw=1.0, mutation_scale=9))


def _experts(ax, cx, cy, s):
    x = np.linspace(-2.2, 2.2, 200) * s
    for mu, sd, col in [(-0.8, 0.5, K.ROLE["Mesophilic"]), (1.05, 0.38, K.ROLE["Thermophilic"])]:
        yv = np.exp(-0.5 * ((x / s - mu) / sd) ** 2) * 2.4 * s * (0.75 if mu > 0 else 1)
        ax.fill_between(cx + x, cy - 1.4 * s, cy - 1.4 * s + yv, color=col, zorder=2, lw=0)
        ax.plot(cx + x, cy - 1.4 * s + yv, color=K.edge(col), lw=1.0, zorder=3)
    ax.plot([cx - 2.2 * s, cx + 2.2 * s], [cy - 1.4 * s] * 2, color=K.INK, lw=1.0, zorder=3)


def _set(ax, cx, cy, s):
    x = np.linspace(-2.2, 2.2, 300) * s
    yv = (np.exp(-0.5 * ((x / s + 0.7) / 0.45) ** 2) + 0.75 * np.exp(-0.5 * ((x / s - 1.1) / 0.35) ** 2)) * 2.0 * s
    base = cy - 1.2 * s
    inset = yv > 0.42 * s
    ax.fill_between(cx + x, base, base + yv, where=inset, color=K.ROLE["MIX2-H"], lw=0, zorder=2)
    ax.plot(cx + x, base + yv, color=K.INK, lw=1.0, zorder=3)
    ax.plot([cx - 2.2 * s, cx + 2.2 * s], [base] * 2, color=K.INK, lw=1.0, zorder=3)
    ax.plot([cx - 2.2 * s, cx + 2.2 * s], [base + 0.42 * s] * 2, color=K.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=3)


def _mechanism(ax, cx, cy, s):
    a = (cx - 1.4 * s, cy + 0.2 * s)
    b = (cx + 1.4 * s, cy + 0.2 * s)
    ax.add_patch(Ellipse(a, 1.9 * s, 0.75 * s, facecolor=K.ROLE["Mesophilic"], edgecolor=K.INK, lw=1.0, zorder=3))
    ax.add_patch(Circle(b, 0.55 * s, facecolor=K.ROLE["Thermophilic"], edgecolor=K.INK, lw=1.0, zorder=3))
    ax.add_patch(FancyArrowPatch((a[0] + 1.0 * s, a[1]), (b[0] - 0.62 * s, b[1]), arrowstyle="-|>",
                                 mutation_scale=11, color=K.INK, lw=1.2, zorder=2))
    ax.add_patch(FancyArrowPatch((cx, cy - 1.5 * s), (cx, cy - 0.05 * s), arrowstyle="-|>", mutation_scale=11,
                                 color=K.INK, lw=1.2, zorder=2))
    ax.add_patch(Circle((cx, cy - 1.75 * s), 0.3 * s, facecolor=K.PAL[6], edgecolor=K.INK, lw=1.0, zorder=3))


def _globe(ax, cx, cy, s):
    r = 1.9 * s
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=K.INK, lw=1.1, zorder=2))
    for k in (-0.55, 0, 0.55):
        ax.add_patch(Ellipse((cx, cy), 2 * r * np.sqrt(1 - k ** 2) if k else 2 * r, 2 * r, fill=False,
                             edgecolor=K.MUTED, lw=0.6, zorder=2))
        ax.plot([cx - r * np.sqrt(1 - k ** 2), cx + r * np.sqrt(1 - k ** 2)], [cy + k * r] * 2, color=K.MUTED,
                lw=0.6, zorder=2)
    rng = np.random.default_rng(5)
    for _ in range(14):
        t, rr = rng.uniform(0, 2 * np.pi), r * np.sqrt(rng.uniform(0.05, 0.75))
        col = K.ROLE["Thermophilic"] if rng.uniform() < 0.2 else K.ROLE["Mesophilic"]
        ax.add_patch(Circle((cx + rr * np.cos(t), cy + rr * np.sin(t)), 0.22 * s, facecolor=col, edgecolor=K.INK,
                            lw=0.6, zorder=3))


STAGES = [(_digester, "314 metagenomes\n41 studies"), (_views, "Four feature\ngroups"),
          (_holdout, "Nested\nwithheld units"), (_experts, "Regime and\ntemperature"),
          (_mechanism, "Adjusted regime\neffects"), (_globe, "External test,\n284 digesters"),
          (_set, "Calibration by\nstudy or country")]


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    step, s = 10.0, 1.0
    for i, (fn, lab) in enumerate(STAGES):
        cx = step * i + step / 2
        fn(ax, cx, 6.2, s)
        ax.text(cx, 2.6, lab, ha="center", va="top", linespacing=1.15)
        if i < len(STAGES) - 1:
            ax.add_patch(FancyArrowPatch((cx + 3.1, 6.2), (cx + step - 3.1, 6.2), arrowstyle="-|>",
                                         mutation_scale=14, color=K.INK, lw=1.6))
    ax.set_xlim(0, step * len(STAGES))
    ax.set_ylim(-0.3, 9.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_gid("fixed_aspect")


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d, "e": draw_e}
SIZES = {"a": (13.0, 4.9), "b": (4.6, 3.9), "c": (4.6, 3.9), "d": (4.6, 3.9), "e": (13.0, 2.6)}


def main():
    K.setup()
    fig = plt.figure(figsize=(13.0, 12.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[5.0, 3.6, 2.35], hspace=0.20, wspace=0.42,
                          left=0.035, right=0.99, top=0.985, bottom=0.01)
    K.draw_panel(fig, gs[0, :], "a", draw_a)
    K.draw_panel(fig, gs[1, 0], "b", draw_b)
    K.draw_panel(fig, gs[1, 1], "c", draw_c)
    K.draw_panel(fig, gs[1, 2], "d", draw_d)
    K.draw_panel(fig, gs[2, :], "e", draw_e)
    K.save(fig, OUT, STEM)
    for k, fn in DRAW.items():
        K.standalone(OUT, STEM, k, SIZES[k], fn)
    K.write_sub_readme(OUT, STEM, list(DRAW), "fig1.py",
                       "Panel e is a vector schematic drawn in code.")
    print("Fig. 1 written to", OUT)


if __name__ == "__main__":
    main()
