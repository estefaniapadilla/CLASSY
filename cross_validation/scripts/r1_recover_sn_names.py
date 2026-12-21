"""Attach the SN name to every row of training_set_dash.csv (output of 02a), by matching
each row's flux values against the spectra in the local SNID/DASH .lnw template files.
02a read the files in Colab os.listdir order and did not keep names, so matching by content
is the only safe way. Writes training_set_dash_named.csv (same rows, same order, + 'sn_name').

Usage: python r1_recover_sn_names.py <training_set_dash.csv> <output.csv> <folder with the .lnw templates>
"""
import os, sys, numpy as np, pandas as pd

SRC = sys.argv[1]       # path to training_set_dash.csv (output of 02a)
OUT = sys.argv[2]
LNW_DIR = sys.argv[3]   # folder with the SNID-format .lnw template files used by 02a

def read_lnw(filename):  # identical logic to 02a snid_template_spectra_all
    with open(filename) as f:
        for n, line in enumerate(f):
            if n == 0:
                h = [x for x in line.strip('\n').split(' ') if x != '']
                numAges, mostknots, ttype = int(h[0]), int(h[4]), h[7]
                break
    arr = np.loadtxt(filename, skiprows=mostknots + 2)
    ages = np.delete(arr[0], 0); arr = np.delete(arr, 0, 0)
    wave = arr[:, 0]; fluxes = arr[:, 1:].T
    if ttype == 'Ia-99aa': ttype = 'Ia-91T'
    elif ttype == 'Ia-02cx': ttype = 'Iax'
    return wave, fluxes, ages, ttype

df = pd.read_csv(SRC)
wcols = [c for c in df.columns if c not in ('Unnamed: 0', 'phase_numeric', 'classification')]
wvals = np.array([float(c) for c in wcols])
X = df[wcols].to_numpy(dtype=float)
names = np.array([None] * len(df), dtype=object)

key = {}  # (classification, rounded phase) -> row indices
for i, (c, p) in enumerate(zip(df['classification'], df['phase_numeric'])):
    key.setdefault((c, round(float(p), 3)), []).append(i)

skip = {'create_templist.py', 'templist.txt', 'texplist', 'tfirstlist', 'SLSN'}
files = sorted(f for f in os.listdir(LNW_DIR) if f not in skip and os.path.isfile(os.path.join(LNW_DIR, f)))
unmatched_files = []
for f in files:
    try:
        wave, fluxes, ages, ttype = read_lnw(os.path.join(LNW_DIR, f))
    except Exception as e:
        unmatched_files.append((f, str(e))); continue
    cols = np.array([np.argmin(np.abs(wvals - w)) for w in wave])
    sn = f[:-4] if f.endswith('.lnw') else f
    hit_any = False
    for j, age in enumerate(ages):
        for i in key.get((ttype, round(float(age), 3)), []):
            if names[i] is None and np.allclose(X[i, cols], fluxes[j], atol=1e-6, equal_nan=True):
                names[i] = sn; hit_any = True; break
    if not hit_any: unmatched_files.append((f, 'no rows matched'))

df.insert(len(df.columns), 'sn_name', names)
n_ok = int(pd.notna(df['sn_name']).sum())
print(f'rows matched: {n_ok}/{len(df)}; SNe: {df.sn_name.nunique()}; lnw files without a match: {len(unmatched_files)}')
for u in unmatched_files[:40]: print('  ', u)
df.to_csv(OUT, index=False)
