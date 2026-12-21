"""Classify a supernova spectrum with the released CLASSY model.

Command line (run from the code/ folder):

    python classify.py my_spectrum.txt --z 0.021

The file has two columns, observed wavelength (Angstrom) and flux (any units); lines starting
with # are ignored, and columns may be separated by spaces, tabs or commas.

From Python:

    from classify import classify
    probabilities = classify(wavelength, flux, z=0.021)   # dict: class -> probability

The spectrum goes through the same steps as the LCO test spectra in the paper (notebooks 03a and
03b): it is put on the LCO wavelength grid, smoothed, de-redshifted, log-binned, continuum-removed,
apodized, normalized and resampled to 3503-7997 A (rest frame). The model was trained and tested
on spectra within a few days of maximum light; spectra far from maximum may be misclassified.
"""
import argparse
import functools
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import data_manipulation as dm
import processing_tools as pt

REPO = "estepadilla/sne_classifier"
AE_FILE = "wae_hypertune1_87.safetensors"
CLF_FILE = "logistic_regressor_hypernuning1_87.pkl"
CLASSES = ["II", "Ia-91T", "Ia-91bg", "Ia-norm", "Iax", "Ibc"]   # order of the classifier's outputs

# Wavelength grid of the LCO spectra before preprocessing (observed frame, 1,299 points)
LCO_GRID = np.concatenate([[3502.4995], np.arange(3507.5, 9992.5 + 1, 5.0)])
MODEL_GRID = np.arange(3503, 8000, 3)                            # model input (rest frame, 1,499 points)


@functools.lru_cache(maxsize=1)
def load_model():
    """Download (first time only) and load the released autoencoder and classifier."""
    import joblib
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    import deep_learning_WAE as WAE
    ae = WAE.AE_mixed(input_size=len(MODEL_GRID), n_layers=6, latent_size=18)
    ae.load_state_dict(load_file(hf_hub_download(REPO, AE_FILE)))
    ae.eval()
    return ae, joblib.load(hf_hub_download(REPO, CLF_FILE))


def to_lco_grid(wavelength, flux):
    """Linear interpolation onto the LCO grid; beyond the ends of the data the end values are kept."""
    w = np.asarray(wavelength, dtype=float)
    f = np.asarray(flux, dtype=float)
    good = np.isfinite(w) & np.isfinite(f)
    order = np.argsort(w[good])
    return np.interp(LCO_GRID, w[good][order], f[good][order])


def preprocess(flux_on_lco_grid, z):
    """Steps of notebooks 03a and 03b for one spectrum on the LCO grid. Returns the 1,499 model inputs."""
    smoothed = dm.medfilt_smooth(LCO_GRID, flux_on_lco_grid, 3500, 10000)
    row = pd.Series(list(smoothed) + [None, None, z, None],
                    index=list(LCO_GRID) + ["classification", "phase", "redshift", "name"], dtype=object)
    normalized = dm.process_row(row, LCO_GRID, pt.numSplinePoints)[5]
    normalized = normalized.iloc[:-19]                                   # as in 03a
    on_3a_grid = pt.resample_spectrum(normalized, np.asarray(normalized.index, dtype=float))  # 3503-9638 A
    return on_3a_grid.loc[MODEL_GRID].to_numpy(dtype=np.float32)        # as in 03b: 3503-7997 A


def coverage(wavelength, z):
    """Fraction of the model's rest-frame range 3503-7997 A covered by the data."""
    rest = np.asarray(wavelength, dtype=float) / (1 + z)
    lo, hi = max(rest.min(), MODEL_GRID[0]), min(rest.max(), MODEL_GRID[-1])
    return max(0.0, hi - lo) / (MODEL_GRID[-1] - MODEL_GRID[0])


def classify_inputs(X):
    """Class probabilities for model inputs X (n_spectra x 1,499). Returns an array n_spectra x 6."""
    import torch
    ae, clf = load_model()
    with torch.no_grad():
        Z = ae.encode(torch.tensor(np.atleast_2d(X), dtype=torch.float32).unsqueeze(1)).numpy()[:, 0, :]
    return clf.predict_proba(Z)


def classify(wavelength, flux, z):
    """Class probabilities for one spectrum (observed wavelength in Angstrom, flux in any units)."""
    X = preprocess(to_lco_grid(wavelength, flux), z)
    return dict(zip(CLASSES, classify_inputs(X)[0]))


def read_spectrum(path):
    data = pd.read_csv(path, comment="#", sep=r"[\s,]+", header=None, engine="python").to_numpy(dtype=float)
    return data[:, 0], data[:, 1]


def main():
    ap = argparse.ArgumentParser(description="Classify a supernova spectrum with CLASSY.")
    ap.add_argument("spectrum", help="text file: observed wavelength (Angstrom) and flux")
    ap.add_argument("--z", type=float, required=True, help="redshift of the supernova")
    args = ap.parse_args()

    wave, flux = read_spectrum(args.spectrum)
    cov = coverage(wave, args.z)
    probs = classify(wave, flux, args.z)

    print(f"{args.spectrum}  (z = {args.z})")
    for c, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        print(f"  {c:8s} {p:6.3f}")
    print(f"Most likely: {max(probs, key=probs.get)}")
    if cov < 0.999:
        print(f"Note: the data cover {cov:.0%} of the model's rest-frame range (3503-7997 A); the rest is filled\n"
              "with the end values. Missing coverage lowers the accuracy: on the LCO test set, cutting the\n"
              "spectra to 4000-9000 A (observed) lowers it from 87% to 69%.")
    print("The model was trained on spectra within a few days of maximum light.")


if __name__ == "__main__":
    sys.exit(main())
