"""Summarize the CV grid: mean +- std of validation accuracy per setting (no LCO numbers exist for CV runs).
Usage: python r5_summarize_cv.py   -> prints table and writes results/cv_summary.csv"""
import os, glob, json, re, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for f in glob.glob(os.path.join(ROOT, 'runs', 'cv_*', 'results.json')):
    m = re.search(r'cv_l(\d+)_lam([\d.]+)_s(\d+)_fold(\d)', f); r = json.load(open(f))
    rows.append(dict(latent=int(m[1]), lamb=float(m[2]), slices=int(m[3]), fold=int(m[4]), val_acc=r['validation']['accuracy'],
                     val_3class=r['validation']['three_class_accuracy'], epoch=r['selected_epoch'], N=r['validation']['N']))
d = pd.DataFrame(rows).sort_values(['latent', 'lamb', 'fold'])
s = d.groupby(['latent', 'lamb', 'slices']).agg(folds=('fold', 'count'), val_acc_mean=('val_acc', 'mean'), val_acc_std=('val_acc', 'std'),
                                                 val_3class_mean=('val_3class', 'mean'), median_epoch=('epoch', 'median')).round(4)
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
d.to_csv(os.path.join(ROOT, 'results', 'cv_all_runs.csv'), index=False); s.to_csv(os.path.join(ROOT, 'results', 'cv_summary.csv'))
print(s.sort_values('val_acc_mean', ascending=False).to_string())
