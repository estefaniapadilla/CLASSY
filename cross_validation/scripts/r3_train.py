"""Train one SWAE + degree-3 logistic regression on one fold. Same training loop as 04c_hyperparameter_search_warmup.py. Epoch is chosen by validation accuracy only.

Usage:
  python r3_train.py --fold K --latent L --lamb X --slices S --run NAME            # CV run: never loads LCO
  python r3_train.py ... --final-lco                                               # final model: evaluates LCO ONCE
Writes runs/NAME/{config.json, results.json, history.csv, train_log via stdout, models/, code_snapshot/}.
Refuses to start if runs/NAME already exists (no overwriting).
LCO is normalized with normalize_row, the same as the templates (decided from label-free flux statistics).
"""
import os, sys, json, copy, random, shutil, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, joblib
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'code'))
import deep_learning_WAE as WAE
from deep_learning_WAE import latent_loss
import data_manipulation as dm

ap = argparse.ArgumentParser()
ap.add_argument('--fold', type=int, required=True); ap.add_argument('--latent', type=int, required=True)
ap.add_argument('--lamb', type=float, required=True); ap.add_argument('--slices', type=int, required=True)
ap.add_argument('--run', required=True); ap.add_argument('--epochs', type=int, default=500)
ap.add_argument('--final-lco', action='store_true')
a = ap.parse_args()

RUN = os.path.join(ROOT, 'runs', a.run)
if os.path.exists(RUN): sys.exit(f'refusing: {RUN} already exists')
os.makedirs(os.path.join(RUN, 'models')); os.makedirs(os.path.join(RUN, 'code_snapshot'))
for f in ('r2_prepare_fold.py', 'r3_train.py'): shutil.copy(os.path.join(ROOT, 'scripts', f), os.path.join(RUN, 'code_snapshot', f))
CACHE = os.path.expanduser(f'~/CLASSY_retrain_cache/fold{a.fold}')
HF_REPO, LCO_NAME = 'estepadilla/sne_classifier', 'lco_dashgrid_preprocessed_8k.csv'   # LCO test set (Hugging Face)
CLASSES = sorted(dm.mutual_classes)
cfg = dict(vars(a), n_layers=6, lr=1e-4, weight_decay=1e-2, batch=100, seed=42, lco_normalize_row=True, classes=CLASSES)
json.dump(cfg, open(os.path.join(RUN, 'config.json'), 'w'), indent=1)

def seeds(s=42):
    np.random.seed(s); random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def to_xy(d):
    cols = d.columns[:-1]
    d[cols] = d[cols].apply(dm.normalize_row, axis=1)
    X = np.array(d.drop(columns=['classification']), dtype=np.float32); X[np.isnan(X)] = 0
    return X, np.array([CLASSES.index(c) for c in d['classification']])

Xtr, ytr = to_xy(dm.process_df_max(pd.read_pickle(os.path.join(CACHE, 'train_lcogrid.pkl'))))
Xva, yva = to_xy(dm.process_df_max(pd.read_pickle(os.path.join(CACHE, 'val_lcogrid.pkl'))))
print('train', len(ytr), np.bincount(ytr, minlength=6), '| val', len(yva), np.bincount(yva, minlength=6), flush=True)

def encode(ae, X):
    ae.eval()
    with torch.no_grad(): return ae.encode(torch.tensor(X).unsqueeze(1)).numpy()[:, 0, :]
def fit_clf(Z, y):
    m = make_pipeline(PolynomialFeatures(degree=3), LogisticRegression()); m.fit(Z, y); return m

seeds()
tl_loader = DataLoader(TensorDataset(torch.tensor(Xtr).unsqueeze(1)), batch_size=100, shuffle=True)
vl_loader = DataLoader(TensorDataset(torch.tensor(Xva).unsqueeze(1)), batch_size=100, shuffle=False)
seeds()
ae = WAE.AE_mixed(input_size=Xtr.shape[1], n_layers=6, latent_size=a.latent)
opt = torch.optim.AdamW(ae.parameters(), lr=1e-4, weight_decay=1e-2)
mse = nn.MSELoss()
prior = torch.distributions.MultivariateNormal(torch.zeros(a.latent), torch.eye(a.latent))

hist, best, tls = [], {'acc': -1}, []
for epoch in range(a.epochs + 1):
    ae.train(); tl = 0
    for (x,) in tl_loader:
        opt.zero_grad(); z = ae.encode(x); r = ae.decode(z)
        pz = prior.sample(z.shape[:1]); z = z.squeeze(1)
        loss = mse(r, x) + a.lamb * latent_loss(pz, z, a.slices); loss.backward(); opt.step(); tl += loss.item()
    tl /= len(tl_loader); tls.append(tl)
    ae.eval(); vl = 0
    with torch.no_grad():
        for (x,) in vl_loader: vl += mse(ae(x.squeeze(1)), x.squeeze(1)).item()
    vl /= len(vl_loader); va = None
    if epoch % 50 == 49:
        clf = fit_clf(encode(ae, Xtr), ytr); va = accuracy_score(yva, clf.predict(encode(ae, Xva)))
        if va > best['acc']: best = {'acc': va, 'epoch': epoch, 'state': copy.deepcopy(ae.state_dict()), 'clf': clf}
        print(f'epoch {epoch:3d} train {tl:.3e} val {vl:.3e} val_acc {va:.4f}', flush=True)
    hist.append((epoch, tl, vl, va))
    if epoch % 50 == 49 and epoch > 150 and tl > tls[-50]: print('early stop', epoch); break
pd.DataFrame(hist, columns=['epoch', 'train_loss', 'val_loss', 'val_acc']).to_csv(os.path.join(RUN, 'history.csv'), index=False)

ae.load_state_dict(best['state']); clf = best['clf']
IA = {i for i, c in enumerate(CLASSES) if c.startswith('Ia') or c == 'Iax'}
def rep(name, y, p):
    acc = accuracy_score(y, p); fam = float(np.mean([(u == v) or (u in IA and v in IA) for u, v in zip(y, p)]))
    cm = confusion_matrix(y, p, labels=range(6))
    print(f'== {name}: N={len(y)} acc={acc:.4f} three-class={fam:.4f}\n{cm}', flush=True)
    return {'N': int(len(y)), 'accuracy': float(acc), 'three_class_accuracy': fam, 'confusion_matrix': cm.tolist()}
res = {'selected_epoch': best['epoch'], 'validation': rep('validation', yva, clf.predict(encode(ae, Xva)))}
if a.final_lco:
    from huggingface_hub import hf_hub_download
    lco = dm.process_df_max(pd.read_csv(hf_hub_download(HF_REPO, LCO_NAME)))
    Xte, yte = to_xy(lco)
    res['lco_test'] = rep('LCO TEST (once)', yte, clf.predict(encode(ae, Xte)))
json.dump(res, open(os.path.join(RUN, 'results.json'), 'w'), indent=1)
save_file(ae.state_dict(), os.path.join(RUN, 'models', 'wae.safetensors'))
joblib.dump(clf, os.path.join(RUN, 'models', 'logistic_regressor.pkl'))
print('done', RUN)
