"""Build one cross-validation fold: SN-level split -> 02b oversampling (training side only) -> 03b resampling.
The oversampling and resampling code is copied from notebooks 02b and 03b.

Usage:  python r2_prepare_fold.py <fold 0-4>
Reads : data/training_set_dash_named.csv.gz  (templates from 02a with supernova names, from r1)
Writes: data/split_info_fold<k>.csv               (which SN/spectrum is train or val)
        ~/CLASSY_retrain_cache/fold<k>/train_lcogrid.pkl, val_lcogrid.pkl   (large, regenerable)
Never overwrites: if the fold's cache already exists it only checks that the split is identical and exits.
"""
import os, re, sys, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from specutils import Spectrum1D
from astropy import units as u
from specutils.manipulation import LinearInterpolatedResampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # .../cross_validation
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'code'))          # project modules
import data_manipulation as dm

FOLD = int(sys.argv[1]); SEED = 42; N_FOLDS = 5
CACHE = os.path.expanduser(f'~/CLASSY_retrain_cache/fold{FOLD}')
SPLIT_CSV = os.path.join(ROOT, 'data', f'split_info_fold{FOLD}.csv')

def canon(s):
    s = s.lower(); s = re.sub(r'_bsnip$', '', s); s = re.sub(r'^sn', '', s)
    m = re.match(r'^(\d{2})([a-z]+)$', s)
    if m: s = ('19' if int(m.group(1)) > 50 else '20') + m.group(1) + m.group(2)
    return s

df = pd.read_csv(os.path.join(ROOT, 'data', 'training_set_dash_named.csv.gz'))
df['sn'] = df['sn_name'].map(canon)
df['class6'] = df['classification'].replace(dm.classification_mapping)
folds = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(df, df['class6'], groups=df['sn']))
tr_idx, va_idx = folds[FOLD]
assert set(df.sn.iloc[tr_idx]).isdisjoint(set(df.sn.iloc[va_idx]))
df['split'] = 'train'; df.loc[df.index[va_idx], 'split'] = 'val'
split = df[['sn_name', 'sn', 'classification', 'class6', 'phase_numeric', 'split']]

if os.path.exists(CACHE):
    if os.path.exists(SPLIT_CSV):
        old = pd.read_csv(SPLIT_CSV)
        assert (old['split'].values == split['split'].values).all(), 'existing cache has a different split!'
    else:
        split.to_csv(SPLIT_CSV, index=False)
    print(f'fold {FOLD}: cache exists and split is identical; nothing rebuilt'); sys.exit(0)
os.makedirs(CACHE)
split.to_csv(SPLIT_CSV, index=False)
print(f'fold {FOLD}: {len(tr_idx)} train / {len(va_idx)} val spectra; {split[split.split=="val"].sn.nunique()} val SNe')

layout_cols = [c for c in df.columns if c not in ('sn_name', 'sn', 'class6', 'split')]
train_df = df.iloc[tr_idx][layout_cols].reset_index(drop=True)
val_df = df.iloc[va_idx][layout_cols].reset_index(drop=True)

# ---- 02b oversampling, copied; training side only ----
np.random.seed(SEED)
def div0(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        c = np.true_divide(a, b); c[~np.isfinite(c)] = 0
    return c
labels = train_df['classification'].factorize()[0]
counts = np.bincount(labels).astype(float)
amount = np.rint(div0(1 * max(counts), counts))
data, labs, phases = [], [], []
for i in range(len(labels)):
    li = labels[i]; std = 0.03 if amount[li] < 10 else 0.05
    flux = train_df.iloc[i, 1:-2].values.astype(float)
    for _ in range(int(amount[li])):
        data.append(flux + np.random.normal(0.05, std, flux.shape)); labs.append(li); phases.append(train_df['phase_numeric'].iloc[i])
p = np.random.permutation(len(labs))
data, labs, phases = np.array(data)[p], np.array(labs)[p], np.array(phases)[p]
train_os = pd.DataFrame(data, columns=train_df.columns[1:-2])
train_os['phase_numeric'] = phases
train_os['classification'] = pd.Series(labs).map(dict(enumerate(train_df['classification'].factorize()[1]))).values

# ---- 03b resampling, copied ----
GRID = np.arange(3503, 8000, 3) * u.AA
def resample_block(frame):
    frame = frame.copy(); wcols = list(frame.columns[:-2])
    frame[wcols] = frame[wcols].astype(float).fillna(0)
    wave = np.asarray(wcols, dtype=float) * u.AA; lin = LinearInterpolatedResampler()
    rows = [np.array(lin(Spectrum1D(spectral_axis=wave, flux=v * u.Unit('erg cm-2 s-1 AA-1')), GRID).flux) for v in frame[wcols].to_numpy(float)]
    out = pd.DataFrame(rows, columns=[str(float(w)) for w in GRID.value])
    out.insert(0, 'Unnamed: 0', np.arange(len(out)))
    out['classification'] = frame['classification'].values; out['phase_numeric'] = frame['phase_numeric'].values
    return out
val_layout = val_df.drop(columns=['Unnamed: 0'])
resample_block(train_os).to_pickle(os.path.join(CACHE, 'train_lcogrid.pkl'))
resample_block(val_layout).to_pickle(os.path.join(CACHE, 'val_lcogrid.pkl'))
print(f'fold {FOLD}: saved to {CACHE}')
