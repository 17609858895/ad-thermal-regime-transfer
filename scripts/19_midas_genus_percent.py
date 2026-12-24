"""Percent abundance of the 12 methanogen genera in each MiDAS 5 digester (V3-V5 and V4 amplicons).
Same taxonomy mapping, rounding and 1,000-read filter as 14_external_midas.py; replicates of a digester are averaged.
Output: results/external_MiDAS5/genus_percent_by_digester.csv"""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "external" / "MiDAS5" / "extracted"
GENERA = [c for c in pd.read_csv(ROOT / "data_processed" / "X_arc.csv", index_col=0).columns if c.startswith("Methano")]
FILES = {"V35": ("V35_reverse_250bp_ASVtab.txt", "V35_ASV_vs_MiDAS_5.2.sintax", "V35_metadata.txt"),
         "V4": ("V4_ASVtab.txt", "V4_ASV_vs_MiDAS_5.2.sintax", "V4c_metadata.txt")}
out = []
for region, (asv, tax, meta) in FILES.items():
    t = pd.read_csv(RAW / asv, sep="\t", index_col=0)
    x = pd.read_csv(RAW / tax, sep="\t", header=None, index_col=0)
    g = x[3].fillna("").str.extract(r"g:([^,]+)")[0].replace({"Methanosaeta": "Methanothrix"}).reindex(t.index)
    c = t.groupby(g.fillna("unassigned").values).sum().reindex(GENERA).fillna(0).T
    c.index = c.index.map(pd.read_csv(RAW / meta, sep="\t", header=None, index_col=0)[1])
    c = c[c.sum(axis=1) >= 1000]
    p = (c.div(c.sum(axis=1), axis=0) * 100).round(2)
    p["AD"] = p.index.str.rsplit("-", n=1).str[0]
    d = p.groupby("AD").mean()
    d["region"] = region
    out.append(d.reset_index())
pd.concat(out).to_csv(ROOT / "results" / "external_MiDAS5" / "genus_percent_by_digester.csv", index=False)
