"""Figure kit for the AD microbial-thermometer paper.

Adapted from the user's HodgeMap figure kit (全球污水厂微生物多样性): regular-weight Arial at >= 13 pt, the nature_new palette,
coast-only Robinson maps from Natural Earth, panels aligned by their complete outer visual bounds, and standalone
subfigures re-rendered by the same drawing function (never cropped from the combined figure).
"""
import os
import sys
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba_array
from matplotlib.transforms import Bbox
from matplotlib.text import Text
from matplotlib.artist import Artist
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ml_publication_style import configure_publication_style  # noqa: E402
from scientific_palettes import get_palette, STYLE_COLORS      # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIGDIR = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data_processed")
ASSETS = os.path.join(ROOT, "assets")
QA = os.path.join(ROOT, "results", "figure_qa")
INK, MUTED, LIGHT = STYLE_COLORS["ink"], STYLE_COLORS["muted"], STYLE_COLORS["light"]
LAND, COAST = "#EEF0F2", "#B7B7B7"

PAL = get_palette("nature_new")   # rose, blue, sage, teal, lavender, pink, gold, purple
# One semantic map for every main and supplementary figure.
ROLE = {
    # thermal regimes (fixed across the paper)
    "Thermophilic": PAL[0], "Mesophilic": PAL[1], "Psychrophilic": PAL[3], "Not reported": PAL[6],
    # calibration unit / transfer level
    "random": PAL[2], "study": PAL[4], "country": PAL[7], "continent": PAL[6], "external": PAL[3],
    # set variants
    "INT": PAL[4], "MIX2-H": PAL[7], "sample-calibrated": PAL[2], "SEL": PAL[6],
    # feature views
    "ARC": PAL[7], "FUN": PAL[2], "FAM": PAL[3], "DIV": PAL[6], "MAG": PAL[4],
    # country groups (Fig. 1)
    "Denmark": PAL[4], "China": PAL[2], "Other Europe": PAL[5], "Other": "#D5D8DC",
}
DIV_CMAP = LinearSegmentedColormap.from_list("pal_div", [PAL[1], "#FFFFFF", PAL[0]])
SEQ_TEAL = LinearSegmentedColormap.from_list("pal_seq", ["#FFFFFF", PAL[3]])
SEQ_ROSE = LinearSegmentedColormap.from_list("pal_rose", ["#FFFFFF", PAL[0]])
SEQ_PURPLE = LinearSegmentedColormap.from_list("pal_purple", ["#FFFFFF", PAL[7]])
THERMAL = LinearSegmentedColormap.from_list("pal_thermal", [PAL[3], PAL[1], PAL[6], PAL[0]])  # cold -> hot
FONT = 13.0
DENSE = 11.4          # 7 pt in the manuscript, for the numbers inside narrow heat-map cells (gid "dense")
PAGE_IN = 9.34   # width of a figure in inches; at 146 mm in the manuscript 13 pt becomes 8 pt and 16.25 pt becomes 10 pt


def setup():
    configure_publication_style()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
    plt.rcParams.update({"axes.labelpad": 7, "xtick.major.pad": 5, "ytick.major.pad": 5, "legend.frameon": False,
                         "axes.unicode_minus": True, "font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
                         "legend.fontsize": FONT, "axes.labelweight": "normal", "axes.linewidth": 1.3,
                         "xtick.major.width": 1.3, "ytick.major.width": 1.3, "xtick.major.size": 5.5,
                         "ytick.major.size": 5.5, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none"})


def style(ax, x=True, y=True):
    ax.grid(False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK)
        ax.spines[s].set_linewidth(1.3)
    ax.spines["left"].set_visible(y)
    ax.spines["bottom"].set_visible(x)
    ax.tick_params(axis="x", which="major", direction="out", length=5.5 if x else 0, width=1.3, bottom=x,
                   labelbottom=x, color=INK)
    ax.tick_params(axis="y", which="major", direction="out", length=5.5 if y else 0, width=1.3, left=y,
                   labelleft=y, color=INK)


def darker(c, f=0.62):
    r, g, b = to_rgb(c)
    return (r * f, g * f, b * f)


def edge(c):
    """Outline colour for pale fills (structural, derived from the fill)."""
    return darker(c, 0.55)


# ---------------------------------------------------------------- panels and layout
def draw_panel(fig, ss, key, draw):
    """Register the complete panel, including colourbars, insets and outside legends."""
    before = set(fig.axes)
    draw(fig, ss)
    axes = [ax for ax in fig.axes if ax not in before]
    if not hasattr(fig, "_panel_records"):
        fig._panel_records = []
    fig._panel_records.append(dict(key=key, axes=axes, target=ss.get_position(fig).frozen()))


def _panel_bbox(fig, axes, renderer):
    boxes = [ax.get_tightbbox(renderer) for ax in axes if ax.get_visible()]
    return Bbox.union([b for b in boxes if b is not None]).transformed(fig.transFigure.inverted())


def refine_layout(fig, min_font=FONT):
    """Fit the *outer visual bounds* of each registered panel into its grid cell (fonts stay in points).

    Panels tagged gid 'fixed_aspect' (maps, illustrations) keep their aspect: they are scaled to the cell width and the
    other panels in the same row take their outer height."""
    fig.canvas.draw()
    for txt in fig.findobj(Text):
        if txt.get_text():
            txt.set_fontsize(max(DENSE if txt.get_gid() == "dense" else min_font, txt.get_fontsize()))
            txt.set_fontweight("normal")
    records = getattr(fig, "_panel_records", [])
    for rec in records:
        for ax in rec["axes"]:
            ax.set_axes_locator(None)
    for rec in records:
        if not any(ax.get_gid() == "fixed_aspect" for ax in rec["axes"]):
            continue
        allocated = rec["target"]
        for _ in range(8):
            fig.canvas.draw()
            outer = _panel_bbox(fig, rec["axes"], fig.canvas.get_renderer())
            s = allocated.width / outer.width
            for ax in rec["axes"]:
                p = ax.get_position(original=True)
                ax.set_position([allocated.x0 + (p.x0 - outer.x0) * s, allocated.y1 - (outer.y1 - p.y0) * s,
                                 p.width * s, p.height * s], which="both")
        fig.canvas.draw()
        outer = _panel_bbox(fig, rec["axes"], fig.canvas.get_renderer())
        rec["fixed"] = True
        rec["target"] = Bbox.from_extents(allocated.x0, outer.y0, allocated.x1, allocated.y1)
        slack = outer.y0 - allocated.y0          # >0: panel shorter than its cell; <0: taller
        rec["slack"] = float(slack)
        for other in records:                     # move every panel below this row by the slack
            if other is rec or other["target"].y1 > allocated.y0 + 1e-6:
                continue
            t = other["target"]
            other["target"] = Bbox.from_extents(t.x0, t.y0 + slack, t.x1, t.y1 + slack)
            if other.get("fixed"):
                for ax in other["axes"]:
                    p = ax.get_position(original=True)
                    ax.set_position([p.x0, p.y0 + slack, p.width, p.height], which="both")
    report = []
    for rec in records:
        if rec.get("fixed"):
            fig.canvas.draw()
            outer = _panel_bbox(fig, rec["axes"], fig.canvas.get_renderer())
            report.append(dict(panel=rec["key"], outer=list(outer.extents), max_residual_pt=0.0, fixed_aspect=True,
                               slack_fraction=rec.get("slack")))
            continue
        target, axes = rec["target"], rec["axes"]
        for _ in range(20):
            fig.canvas.draw()
            outer = _panel_bbox(fig, axes, fig.canvas.get_renderer())
            err = np.array(outer.extents) - np.array(target.extents)
            if np.max(np.abs(err * np.tile(fig.get_size_inches(), 2) * 72)) < 0.35:
                break
            sx, sy = target.width / outer.width, target.height / outer.height
            for ax in axes:
                p = ax.get_position(original=True)
                ax.set_position([target.x0 + (p.x0 - outer.x0) * sx, target.y0 + (p.y0 - outer.y0) * sy,
                                 p.width * sx, p.height * sy], which="both")
        fig.canvas.draw()
        outer = _panel_bbox(fig, axes, fig.canvas.get_renderer())
        residual = (np.array(outer.extents) - target.extents) * np.tile(fig.get_size_inches(), 2) * 72
        report.append(dict(panel=rec["key"], target=list(target.extents), outer=list(outer.extents),
                           max_residual_pt=float(np.max(np.abs(residual)))))
    return report


def add_letters(fig, report, size=16.25):
    W = fig.get_size_inches()[0] * 72
    for p in report:
        x0, y0, x1, y1 = p["outer"]
        fig.text(x0 - 6 / W, y1, p["panel"], ha="right", va="top", fontsize=size, fontweight="normal",
                 color=INK, clip_on=False, zorder=100)


def audit_style(fig):
    approved = [to_rgb(c) for c in PAL]
    neutral = [to_rgb(c) for c in [INK, MUTED, LIGHT, LAND, COAST, "white", "black", "#D9DCE0"]]
    bad, inspected = [], 0
    for art in fig.findobj(Artist):
        if not art.get_visible() or isinstance(art, Text) or art.get_gid() in ("raster_asset", "derived_edge"):
            continue
        if hasattr(art, "get_array") and art.get_array() is not None:
            continue                                  # numeric colour maps are built from palette anchors only
        getters = ["get_color", "get_facecolor", "get_edgecolor"]
        if isinstance(art, Line2D):
            if art.get_linestyle() in [None, "None", "", "none"]:
                getters.remove("get_color")
            getters += ["get_markerfacecolor", "get_markeredgecolor"]
        for g in getters:
            if not hasattr(art, g):
                continue
            try:
                cols = to_rgba_array(getattr(art, g)())
            except (TypeError, ValueError):
                continue
            for rgba in cols:
                if rgba[3] == 0:
                    continue
                inspected += 1
                ok = any(np.allclose(rgba[:3], c, atol=2e-3) for c in approved + neutral) or \
                    any(np.allclose(rgba[:3], darker(c, f), atol=2e-3) for c in approved for f in (0.55, 0.62))
                if not ok:
                    bad.append(dict(artist=type(art).__name__, getter=g, rgb=[round(v, 3) for v in rgba[:3]]))
    fonts = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    return dict(palette="nature_new", checked=inspected, unexpected_colours=bad[:30], n_unexpected=len(bad),
                min_font_pt=min(fonts) if fonts else None)


def _page_box(fig, pad=0.05):
    """Tight box of a figure with the fixed page width, so that the font size in the manuscript is exact."""
    fig.canvas.draw()
    b = fig.get_tightbbox(fig.canvas.get_renderer())
    if b.width > PAGE_IN:
        print(f"[warn] content {b.width:.2f} in is wider than the page box")
    c = (b.x0 + b.x1) / 2
    half = max(PAGE_IN, b.width) / 2
    print(f"height at 146 mm width: {(b.height + 2 * pad) / (2 * half) * 146:.0f} mm")
    return Bbox.from_extents(c - half, b.y0 - pad, c + half, b.y1 + pad)


def save(fig, folder, stem, letters=True, page=False):
    os.makedirs(folder, exist_ok=True)
    os.makedirs(QA, exist_ok=True)
    report = refine_layout(fig)
    if letters:
        add_letters(fig, report)
    audit = audit_style(fig)
    with open(os.path.join(QA, stem + "_qa.json"), "w", encoding="utf-8") as f:
        json.dump(dict(alignment=report, style=audit), f, indent=2)
    if audit["n_unexpected"]:
        print(f"[warn] {stem}: {audit['n_unexpected']} unexpected colours, e.g. {audit['unexpected_colours'][:3]}")
    meta_png = {"Software": None}
    box = _page_box(fig) if page else "tight"
    fig.savefig(os.path.join(folder, stem + ".png"), dpi=100 if os.environ.get("FIG_DRAFT") else 600, bbox_inches=box, pad_inches=0.06,
                facecolor="white", metadata=meta_png)
    fig.savefig(os.path.join(folder, stem + ".pdf"), bbox_inches=box, pad_inches=0.06, facecolor="white",
                metadata={"Creator": None, "Producer": None, "Title": stem})
    plt.close(fig)
    return report


def standalone(folder, stem, letter, size, draw):
    """Render one panel on its own canvas with the same drawing function (not cropped)."""
    if os.environ.get("FIG_DRAFT"):      # combined figure only, while the layout is being adjusted
        return
    sub = os.path.join(folder, "subfigures")
    os.makedirs(sub, exist_ok=True)
    fig = plt.figure(figsize=size)
    gs = fig.add_gridspec(1, 1, left=0.03, right=0.97, bottom=0.04, top=0.96)
    draw_panel(fig, gs[0], letter, draw)
    save(fig, sub, f"{stem}_{letter}", letters=False)


def write_sub_readme(folder, stem, letters, script, notes=""):
    sub = os.path.join(folder, "subfigures")
    lines = ["# Subfigures", "",
             "Each panel is rendered on its own canvas by the same drawing function as the combined figure "
             "(not cropped from it).", ""]
    lines += [f"- {l}: `{stem}_{l}.png`, `{stem}_{l}.pdf`" for l in letters]
    lines += ["", f"Drawing code: `scripts/figs/{script}`; shared style, layout, maps and export: "
                  "`scripts/figs/figkit_ad.py`."]
    if notes:
        lines += ["", notes]
    open(os.path.join(sub, "README.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- maps
_land = _cty = None
MAP_CRS = "+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs"


def map_proj(lon, lat):
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", MAP_CRS, always_xy=True)
    return tf.transform(np.asarray(lon, float), np.asarray(lat, float))


def land():
    global _land
    if _land is None:
        import geopandas as gpd
        from shapely.geometry import box
        g = gpd.read_file(os.path.join(ASSETS, "basemap", "ne_50m_land.geojson"))
        geom = g.geometry.union_all().intersection(box(-180, -58, 180, 84))
        _land = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(MAP_CRS)
    return _land


def country_points():
    """Representative point (lon, lat) per country name from Natural Earth."""
    global _cty
    if _cty is None:
        import geopandas as gpd
        c = gpd.read_file(os.path.join(ASSETS, "basemap", "ne_110m_admin_0_countries.geojson"))
        rp = c.geometry.representative_point()
        _cty = {n: (p.x, p.y) for n, p in zip(c["NAME"], rp)}
    return _cty


def basemap(ax, extent=None):
    ax.set_gid("fixed_aspect")
    land().plot(ax=ax, color=LAND, edgecolor=COAST, linewidth=0.45, zorder=0)
    if extent is not None:
        lo = np.linspace(extent[0], extent[1], 30)
        la = np.linspace(extent[2], extent[3], 30)
        LO, LA = np.meshgrid(lo, la)
        xs, ys = map_proj(LO.ravel(), LA.ravel())
        ax.set_xlim(xs.min(), xs.max())
        ax.set_ylim(ys.min(), ys.max())
    else:
        xs, _ = map_proj([-180, 180], [0, 0])
        _, y0 = map_proj(0, -58)
        _, y1 = map_proj(0, 84)
        ax.set_xlim(xs[0], xs[1])
        ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")


def frame(ax, color=MUTED, lw=1.0):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(color)
        s.set_linewidth(lw)


def donut(ax, x, y, r, fracs, colors, width=0.55, lw=0.7, z=5):
    """Ring glyph in data units; fracs sum to 1."""
    from matplotlib.patches import Wedge, Circle
    a0 = 90.0
    for f, c in zip(fracs, colors):
        if f <= 0:
            continue
        a1 = a0 - 360 * f
        ax.add_patch(Wedge((x, y), r, a1, a0, width=r * width, facecolor=c, edgecolor="white", lw=0.4, zorder=z))
        a0 = a1
    ax.add_patch(Circle((x, y), r, fill=False, edgecolor=INK, lw=lw, zorder=z + 1))
    ax.add_patch(Circle((x, y), r * (1 - width), fill=False, edgecolor=INK, lw=lw * 0.8, zorder=z + 1))


def pack(n, radii, gap=1.08):
    """Place n circles around the origin without overlap (greedy spiral packing). Returns offsets."""
    pos = []
    order = np.argsort(-np.asarray(radii))
    out = np.zeros((n, 2))
    for i in order:
        r = radii[i]
        if not pos:
            out[i] = 0, 0
            pos.append((0.0, 0.0, r))
            continue
        placed = False
        for t in np.linspace(0, 60, 4000):
            d = (pos[0][2] + r) * gap * (0.35 + t / 12.0)
            cand = (d * np.cos(t * 1.7), d * np.sin(t * 1.7))
            if all(np.hypot(cand[0] - px, cand[1] - py) >= (r + pr) * gap for px, py, pr in pos):
                out[i] = cand
                pos.append((cand[0], cand[1], r))
                placed = True
                break
        if not placed:
            out[i] = 0, 0
    return out


LEARNER_NAME = {"RegimeMoE": "Regime mixture", "HistGB": "Histogram boosting", "GBDT": "Gradient boosting", "RF": "Random forest",
                "ExtraTrees": "Extra trees", "ElasticNet": "Elastic net", "BayesRidge": "Bayesian ridge", "CART": "Decision tree",
                "WA": "Weighted averaging", "WA-Tol": "Weighted av., tolerance", "WA-Arch": "Weighted av., archaea", "MAT": "Modern analogue",
                "SVR": "Support vector", "KNN": "Nearest neighbours", "GPR": "Gaussian process", "GPC": "Gaussian process",
                "PLS": "Partial least squares", "KRR": "Kernel ridge", "MLP": "Neural network", "LDA": "Linear discriminant",
                "Logit-L1": "Logistic, L1", "Logit-L2": "Logistic, L2", "Logit-EN": "Logistic, elastic net", "SVC-RBF": "Support vector, radial",
                "SVC-Lin": "Support vector, linear", "GaussNB": "Naive Bayes"}   # names in the supplementary figures


def regime_label(r):
    """Name printed in the figures; samples at or below 25 °C are not a regime of their own in the text."""
    return "≤25 °C" if r == "Psychrophilic" else r


def temperature_group(meta):
    """Colour group of a sample: at or below 25 °C by the reported temperature, otherwise the reported regime."""
    g = meta["temp_regime"].fillna("Not reported")
    return g.where(~(meta["temp_C"] <= 25), "Psychrophilic")
