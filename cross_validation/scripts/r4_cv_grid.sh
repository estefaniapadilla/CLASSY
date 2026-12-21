#!/bin/zsh
# Cross-validation grid: latent 12/18/24 x lambda 0.01/0.1 x 17/20 slices x 5 folds (60 runs). Never touches LCO.
# Each run -> runs/cv_l<L>_lam<X>_s<S>_fold<k>/, log -> runs/logs/. Run r2_prepare_fold.py 0..4 first.
# Set PYTHON to choose the interpreter (default: python).
# Runs that already exist are skipped (r3 refuses to overwrite), so this script can be re-launched safely.
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}
mkdir -p runs/logs
for S in 17 20; do for L in 12 18 24; do for X in 0.01 0.1; do for K in 0 1 2 3 4; do
  N="cv_l${L}_lam${X}_s${S}_fold${K}"
  [[ -d runs/$N ]] || echo "$L $X $K $N $S"
done; done; done; done | OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 xargs -P 3 -L 1 zsh -c \
  "$PY -W ignore -u scripts/r3_train.py --latent \$0 --lamb \$1 --slices \$4 --fold \$2 --run \$3 > runs/logs/\$3.log 2>&1; echo finished \$3"
