"""Build a sample-level modelling table from the Centurion et al. (2024) supplementary files.

Outputs (data_processed/):
  meta.csv            cleaned sample metadata + derived targets
  X_arc.csv           archaeal genus composition (%), methanogenesis modules
  X_fun.csv           bacterial functional-module abundance (total and by phylum)
  X_mag_family.csv    bacterial MAG abundance aggregated to family
  X_div.csv           alpha diversity
  beta.csv            314 x 314 beta-diversity matrix
Usage: python scripts/01_build_dataset.py
"""
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "source_data"
OUT = ROOT / "data_processed"
OUT.mkdir(exist_ok=True)
F1 = SRC / "40793_2023_545_MOESM1_ESM.xlsx"
F3 = SRC / "40793_2023_545_MOESM3_ESM.xlsx"
F4 = SRC / "40793_2023_545_MOESM4_ESM.xlsx"


def canon(x):
    """Harmonise sample names across sheets (accents, ae ligature, '.' vs '-')."""
    x = str(x).strip().replace("æ", "ae").replace("Æ", "AE")
    x = unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode()
    return x.replace(".", "-")


# ---------------------------------------------------------------- metadata
def read_meta():
    raw = pd.read_excel(F1, sheet_name="Datasets and metadata", header=None, dtype=str)
    h1 = raw.iloc[0].ffill().fillna("")
    h2 = raw.iloc[1].fillna("")
    cols = [a.strip() if str(b).strip() == "" else f"{a.strip()} | {str(b).strip()}" for a, b in zip(h1, h2)]
    df = raw.iloc[2:].copy()
    df.columns = cols
    df = df[df["Samples_ID"].notna()].copy()
    df["Samples_ID"] = df["Samples_ID"].map(canon)
    return df


def study_of(sid):
    m = re.match(r"^(.*?)_(BGP|Batch|CSTR)", sid)
    return m.group(1) if m else sid


def num(s):
    return pd.to_numeric(s, errors="coerce")


def temp_regime(t, txt):
    if pd.isna(t):
        if isinstance(txt, str) and "meso" in txt.lower():
            return "Mesophilic"
        return np.nan
    if t < 20:
        return "Psychrophilic"
    if t <= 45:
        return "Mesophilic"
    return "Thermophilic"


FEED_RULES = [
    ("Defined substrate", r"medium|acetate|propi|butyrate|lactate|glucose|vfa|methanol|enrichment|h2 and co2|casein|avicel|xylan|cellulose$|^cellulose"),
    ("Sludge/wastewater", r"sludge|wastewater|sewage|wwtp|uasb|granule|laundry"),
    ("Food/municipal waste", r"food|municipal|biowaste|whey|ofmsw|forsu|slaughter|supermarket|yard"),
    ("Crop/lignocellulose", r"straw|silage of perennial|sweet potato|cellulose and straw|lignocell"),
    ("Manure + energy crop", r"silage|maize|grass|cereal|sugar beet|agricultural"),
    ("Manure", r"manure|slurry"),
    ("Digestate", r"digestate"),
]


def feed_class(txt):
    if not isinstance(txt, str) or txt.strip() == "":
        return np.nan
    t = txt.lower()
    # manure-dominant co-digestion with crops
    if "manure" in t and re.search(r"silage|maize|grass|cereal|sugar beet|agricultural", t):
        return "Manure + energy crop"
    if "manure" in t and re.search(r"sewage water|vegetable|straw|oleate|hydrogen|food", t):
        return "Manure"
    for name, pat in FEED_RULES:
        if re.search(pat, t):
            return name
    return "Other"


def build_meta():
    df = read_meta()
    df["study"] = df["Samples_ID"].map(study_of)
    out = pd.DataFrame({"sample": df["Samples_ID"].values})
    out["study"] = df["study"].values
    out["country"] = df["Country"].str.strip().values
    out["reactor"] = df["Reactor Configuration"].str.strip().replace(
        {"Biogas Plant (BGP)": "BGP", "Batch Experiment": "Batch", "(Semi)Continuous Lab Reactor (CSTR)": "CSTR"}).values
    out["scale"] = df["Scale"].str.strip().values
    out["temp_C"] = num(df["Temperature"]).values
    out["temp_regime"] = [temp_regime(t, x) for t, x in zip(out["temp_C"], df["Temperature"])]
    out["HRT_d"] = num(df["HRT (days)"]).values
    out["pH"] = num(df["pH"]).values
    nh = num(df["Ammoniacal nitrogen | g/L or g/Kg"])
    out["NH4_gL"] = nh.values
    out["volume_m3"] = num(df["Volume (m3)"]).values
    out["feed_text"] = df["Influent Feedstock"].str.strip().values
    out["feed_class"] = [feed_class(x) for x in df["Influent Feedstock"]]
    out["carb_TS"] = num(df["Total Carbohydrates | % of TS"]).values
    out["lipid_TS"] = num(df["Total Lipids | % of TS"]).values
    out["prot_TS"] = num(df["Total Proteins | % of TS"]).values
    out["vfa_TS"] = num(df["Total VFA | % of TS"]).values
    out["TC_pct"] = num(df["TC | %"]).values
    out["reads_R1"] = num(df["Number of Reads after Trimming Analysis (R1)"]).values
    out["db"] = df["Which_DB"].values
    return out


# ---------------------------------------------------------------- archaea
def build_arc():
    a = pd.read_excel(F3, header=None)
    genera = a.iloc[2, 4:].tolist()
    d = a.iloc[3:].copy()
    d.columns = ["sample", "M00357", "M00567", "arc_temp"] + genera
    d["sample"] = d["sample"].map(canon)
    d = d.set_index("sample")
    for c in ["M00357", "M00567"] + genera:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


# ---------------------------------------------------------------- bacteria
MODULE_SHORT = {
    "M00087": "bOx",        # beta-oxidation
    "M00173": "rTCA",       # reductive citrate cycle
    "M00176": "ASR",        # assimilatory sulfate reduction
    "M00377": "WLP",        # Wood-Ljungdahl
    "M00528": "Nitrif",     # nitrification
    "M00529": "Denit",      # denitrification
    "M00530": "DNRA",       # dissimilatory nitrate -> ammonia
    "M00531": "ANR",        # assimilatory nitrate -> ammonia
    "M00596": "DSR",        # dissimilatory sulfate reduction
    "M00615": "NitAssim",   # nitrate assimilation
    "M00618": "Acetogen",   # acetogen
    "M00804": "Comammox",
}


def build_fun(samples):
    tot = {}
    byphy = {}
    for mod, short in MODULE_SHORT.items():
        m = pd.read_excel(F4, sheet_name=mod)
        m.columns = ["module", "phylum", "sample", "ra"]
        m["sample"] = m["sample"].map(canon)
        tot[f"fun_{short}"] = m.groupby("sample")["ra"].sum()
        for ph in ["Firmicutes", "Proteobacteria", "Bacteroidetes", "Actinobacteria", "Chloroflexi", "Synergistetes"]:
            s = m[m["phylum"] == ph].groupby("sample")["ra"].sum()
            if s.sum() > 0:
                byphy[f"fun_{short}_{ph[:5]}"] = s
    X = pd.concat([pd.DataFrame(tot), pd.DataFrame(byphy)], axis=1).reindex(samples).fillna(0.0)
    # drop near-constant columns
    X = X.loc[:, (X > 0).mean() >= 0.05]
    return X


def build_mag(samples):
    b = pd.read_excel(F4, sheet_name="bac_kemet_abundance", header=None, skiprows=1)
    h2 = b.iloc[1].tolist()
    d = b.iloc[2:].copy()
    d.columns = ["mag_id", "mag_name", "module", "function", "completeness", "domain", "phylum", "class",
                 "order", "family", "genus", "species"] + [canon(x) for x in h2[12:]]
    d = d.drop_duplicates("mag_id")
    scols = [c for c in d.columns[12:]]
    A = d[scols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    A.index = d["mag_id"].values
    tax = d.set_index("mag_id")[["phylum", "class", "order", "family", "genus", "species"]]
    fam = tax["family"].fillna("unclassified").astype(str)
    fam = np.where(fam.str.strip().isin(["", "nan"]), "f__" + tax["order"].astype(str), fam)
    F = A.groupby(fam).sum().T.reindex(samples).fillna(0.0)
    F = F.loc[:, (F > 0).mean() >= 0.10]
    F.columns = ["fam_" + re.sub(r"[^A-Za-z0-9]+", "_", c) for c in F.columns]
    A_t = A.T.reindex(samples).fillna(0.0)
    A_t = A_t.loc[:, (A_t > 0).mean() >= 0.05]
    return F, A_t, tax


def build_div(samples):
    a = pd.read_excel(F1, sheet_name="Alpha diversity")
    a["Samples"] = a["Samples"].map(canon)
    a = a.set_index("Samples")[["Observed", "Chao1", "ACE", "Shannon", "Simpson", "InvSimpson", "Fisher"]]
    return a.reindex(samples)


def build_beta(samples):
    # Express Beta Diversity lower-triangular output: row i holds distances to rows 0..i-1
    b = pd.read_excel(F1, sheet_name="Beta diversity", header=None)
    names = [canon(x) for x in b.iloc[1:, 0].tolist()]
    n = len(names)
    L = b.iloc[1:, 1:].apply(pd.to_numeric, errors="coerce").values
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            M[i, j] = M[j, i] = L[i, j]
    B = pd.DataFrame(M, index=names, columns=names).reindex(index=samples, columns=samples)
    assert not B.isna().any().any()
    return B


def main():
    meta = build_meta()
    samples = meta["sample"].tolist()
    arc = build_arc().reindex(samples)
    print("arc missing:", arc["M00357"].isna().sum())
    meta["arc_temp"] = arc["arc_temp"].values
    arc = arc.drop(columns=["arc_temp"])
    fun = build_fun(samples)
    fam, mag, tax = build_mag(samples)
    div = build_div(samples)
    beta = build_beta(samples)
    print("beta shape", beta.shape, "overlap", len(set(beta.index) & set(samples)))
    print("div missing", div.isna().any(axis=1).sum(), "fun", fun.shape, "fam", fam.shape, "mag", mag.shape)
    meta.to_csv(OUT / "meta.csv", index=False)
    arc.to_csv(OUT / "X_arc.csv")
    fun.to_csv(OUT / "X_fun.csv")
    fam.to_csv(OUT / "X_mag_family.csv")
    mag.to_csv(OUT / "X_mag.csv")
    tax.to_csv(OUT / "mag_taxonomy.csv")
    div.to_csv(OUT / "X_div.csv")
    beta.to_csv(OUT / "beta.csv")
    print(meta["feed_class"].value_counts(dropna=False))
    print(meta["temp_regime"].value_counts(dropna=False))
    print(pd.crosstab(meta["temp_regime"].fillna("NA"), meta["arc_temp"].fillna("NA")))
    print(meta.groupby("study").size().describe())


if __name__ == "__main__":
    main()
