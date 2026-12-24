import pandas as pd, numpy as np, sys
CSV = sys.argv[1]
raw = pd.read_csv(CSV + '/SM1_E_Datasets_and_metadata.csv', header=None, dtype=str)
h1 = raw.iloc[0].ffill().fillna('')
h2 = raw.iloc[1].fillna('')
cols = []
for a, b in zip(h1, h2):
    a = str(a).strip(); b = str(b).strip()
    cols.append(a if (b == '' ) else f'{a} | {b}')
df = raw.iloc[2:].copy(); df.columns = cols
df = df[df['Samples_ID'].notna()]
print(df.shape)
pd.set_option('display.width', 250, 'display.max_rows', 200, 'display.max_colwidth', 80)
rows = []
for c in df.columns:
    s = df[c]
    nn = s.notna().sum()
    num = pd.to_numeric(s, errors='coerce')
    rows.append((c, nn, num.notna().sum(), s.nunique(), str(s.dropna().unique()[:4])[:90]))
prof = pd.DataFrame(rows, columns=['col', 'nonnull', 'numeric', 'nunique', 'examples'])
print(prof.to_string())
for c in ['Reactor Configuration', 'Scale', 'Temperature', 'Influent Feedstock', 'Feedstock main composition', 'Country', 'Which_DB']:
    print('\n==', c); print(df[c].value_counts(dropna=False).head(40).to_string())
df['study'] = df['Samples_ID'].str.extract(r'^([A-Za-z]+_[0-9np]+)')[0]
print('\nstudies', df['study'].nunique()); print(df['study'].value_counts().to_string())
df.to_csv(CSV + '/meta_clean.csv', index=False)
