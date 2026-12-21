# CLASSY: Classification via Latent Autoencoding of Supernova Spectroscopy

CLASSY classifies supernova spectra with a **Sliced Wasserstein Autoencoder (SWAE)**. The autoencoder learns a compact, continuous latent representation of supernova spectra without labels; a logistic regression on that latent space then assigns one of six classes:

**II · Ia-norm · Ia-91T · Ia-91bg · Iax · Ibc**

This repository contains the code behind the paper (Padilla Gonzalez et al., submitted). The trained model is on Hugging Face: [`estepadilla/sne_classifier`](https://huggingface.co/estepadilla/sne_classifier).

## Results

The model is trained on 4,580 public spectral templates (SNID, BSNIP, Liu & Modjaz 2014–2016) and tested on spectra from Las Cumbres Observatory (LCO), a different instrument and reduction pipeline that the model never saw during training.

| Test | Accuracy |
|---|---|
| Template spectra of supernovae held out from training (5-fold, split by supernova; see [`cross_validation/`](cross_validation/)) | 91% |
| 423 LCO spectra near maximum light, six classes | 87% |
| Same LCO spectra, Ia subtypes merged (Ia / II / Ibc) | 93% |

LCO accuracy was monitored when the final model was selected, so the LCO numbers are upper estimates. Ia-91bg and Iax are the weakest classes; see the paper for the confusion matrices.

## What the model can and cannot do

- **Near maximum light only.** It was trained on spectra within a few days of peak brightness (|phase| < 3.5 days). Spectra far from peak are outside what it has seen.
- **Redshift must be known.** Spectra are de-redshifted before classification.
- **Wavelength coverage.** The input is a rest-frame spectrum on a 3503–7997 Å grid in 3 Å steps (1,499 points).
- **Six classes only.** Any other type (for example a superluminous supernova or a tidal disruption event) will still be assigned one of the six.
- **Preprocessing matters.** Spectra must be processed exactly as in notebooks `03a` and `03b` (smoothing, de-redshifting, log-wavelength binning, spline continuum removal, apodization, normalization, resampling). A standalone function for classifying new spectra is planned.

## Installation

Tested with Python 3.11.

```bash
git clone <this repository>
cd <repository folder>
pip install -r requirements.txt
```

Run notebooks and scripts from the `code/` folder: they import `deep_learning_WAE`, `data_manipulation` and `processing_tools` from there, and pass intermediate files to each other by name in the same folder. Put files downloaded from Hugging Face in `code/` too. Figures are saved into `code/figures/`.

## Repository layout

```
code/               classify.py, shared modules, pipeline notebooks 01a–05c, hyperparameter search script, verify_final_model.py
data/               small tables: dates of maximum light, the list of LCO spectra; an example spectrum
cross_validation/   5-fold cross-validation split by supernova (scripts, fold assignments, results)
```

## Classify your own spectrum

From the `code/` folder:

```bash
python classify.py ../data/example_spectrum.txt --z 0.01417
```

```
../data/example_spectrum.txt  (z = 0.01417)
  Ia-norm   1.000
  Ibc       0.000
  ...
Most likely: Ia-norm
```

The input is a text file with two columns, observed wavelength (Å) and flux in any units (lines starting with `#` are ignored; spaces, tabs or commas). You also give the redshift. The model is downloaded from Hugging Face on the first run. In Python:

```python
from classify import classify
probabilities = classify(wavelength, flux, z=0.01417)   # {'II': ..., 'Ia-91T': ..., ...}
```

`classify.py` applies the same preprocessing as the LCO test set (notebooks `03a` and `03b`); run on the raw LCO spectra, it gives the paper's result (369 of 423, with the same prediction for every spectrum).

Things to know:
- **Phase.** The model was trained and tested on spectra within a few days of maximum light. Spectra far from maximum may be misclassified.
- **Wavelength coverage.** The model uses 3503–7997 Å in the rest frame. Missing coverage, especially at the blue end, lowers the accuracy: cutting the LCO spectra to 4000–9000 Å (observed) lowers it from 87% to 69%. The script reports the coverage of your spectrum.
- **Classes.** Ia-norm, Ia-91T, Ia-91bg, Iax, II, Ibc. Other types (e.g. superluminous or interacting supernovae) will still be assigned one of these.

## Quick start: reproduce the LCO result

```bash
cd code
python verify_final_model.py . lco
```

This downloads the released model and the preprocessed LCO test set from Hugging Face and prints the accuracy (0.8723, 369 of 423) and the confusion matrix.

To load the model yourself:

```python
import joblib, torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import deep_learning_WAE as WAE

REPO = "estepadilla/sne_classifier"
ae = WAE.AE_mixed(input_size=1499, n_layers=6, latent_size=18)
ae.load_state_dict(load_file(hf_hub_download(REPO, "wae_hypertune1_87.safetensors")))
ae.eval()
clf = joblib.load(hf_hub_download(REPO, "logistic_regressor_hypernuning1_87.pkl"))

# X: preprocessed spectra, shape (n_spectra, 1499), on the 3503-7997 Å grid
with torch.no_grad():
    z = ae.encode(torch.tensor(X, dtype=torch.float32).unsqueeze(1)).numpy()[:, 0, :]
pred = clf.predict(z)   # 0..5 = II, Ia-91T, Ia-91bg, Ia-norm, Iax, Ibc
```

## The model

| Part | File on Hugging Face | Details |
|---|---|---|
| Autoencoder | `wae_hypertune1_87.safetensors` | 1D convolution (kernel 3), then linear layers 1497 → 717 → 343 → 164 → 78 → 37 → **18**; the decoder mirrors it. λ = 0.01, 17 projection slices |
| Classifier | `logistic_regressor_hypernuning1_87.pkl` | degree-3 polynomial features of the 18-d latent vector + logistic regression (scikit-learn) |

Training: AdamW, learning rate 10⁻⁴, weight decay 10⁻², batch size 100, up to 500 epochs.

## Pipeline

```
 LCO light curves and spectra                        Public templates (SNID, BSNIP, Liu & Modjaz)
        │                                                        │
 01a/01b  date of B-band maximum                          02a  read .lnw templates
        │  → data/sn_peak*.txt                                   │
        │  (spectra then retrieved and binned;            02b  noise-augmented oversampling
        │   see "Stage 01" below)                                │
 03a  smooth, de-redshift, log-bin, continuum removal,           │
      apodize, normalize                                         │
        └──────────────► 03b  resample both onto 3503–7997 Å, 3 Å ◄┘
                                         │
                         keep spectra near maximum light, map to 6 classes
                                         │
 04c      hyperparameter search (monitored on LCO; see the paper)
 04e      training procedure (SWAE + logistic regression)
                                         │
 05a  released model: confusion matrices (LCO, validation), t-SNE
 05b  loss curve        05c  data figures
```

All files below are in `code/`.

| File | What it does |
|---|---|
| `deep_learning_WAE.py` | SWAE model (`AE_mixed`) and sliced Wasserstein loss |
| `processing_tools.py` | Spectral processing: de-redshift, log binning, spline continuum, apodization, smoothing, SNR, resampling |
| `data_manipulation.py` | Full preprocessing chain (`process_row`), selection near maximum light and class mapping (`process_df_max`) |
| `01a_lco_lightcurve_peak_fit_clean.ipynb` | Date of B-band maximum from LCO light curves: first 20 days, daily weighted binning, polynomial fit, quality cuts → `data/sn_peak.txt` |
| `01b_lco_lightcurve_peak_fit_typeII_clean.ipynb` | Same for Type II, with a check for a second peak → `data/sn_peak_2.txt` |
| `02a_templates_read_dash.ipynb` | Read the SNID-format `.lnw` templates → `training_set_dash.csv` |
| `02b_templates_oversample.ipynb` | Noise-augmented oversampling of the templates → `oversampled_dash.csv` |
| `03a_lco_preprocess.ipynb` | Preprocess the LCO spectra like the templates; draws the preprocessing figure |
| `03b_common_wavelength_grid.ipynb` | Resample templates and LCO spectra onto the common grid |
| `04c_hyperparameter_search_warmup.py` | Hyperparameter search over λ and the number of slices at latent size 18 |
| `04e_train_swae_classifier.ipynb` | Training procedure, shown for an example run (latent size 20; the released model uses 18) |
| `05a_evaluate_final_model.ipynb` | Released model: LCO and validation confusion matrices, t-SNE of the latent space |
| `05b_training_loss_curve.ipynb` | Loss curve |
| `05c_data_distribution_figures.ipynb` | Class and phase distributions of the templates and LCO spectra, zero-filled bins |
| `classify.py` | Classifies a spectrum from a text file (or from Python) with the released model |
| `verify_final_model.py` | Re-evaluates the released model from Hugging Face |

The supernova-level cross-validation is in its own folder, [`cross_validation/`](cross_validation/README.md).

### Figures in the paper

Every figure made from data is produced by one of these notebooks, and the notebooks are saved with those figures shown:

| Figure | Notebook |
|---|---|
| Templates and LCO spectra: classes and phases (doughnuts, phase histograms), zero-filled bins | `05c` |
| Preprocessing steps for one LCO spectrum | `03a` |
| Loss curve | `05b` |
| Confusion matrices (validation, LCO) and t-SNE of the latent space | `05a` |

The architecture diagrams were drawn by hand.

### Stage 01 (LCO data)

The LCO light curves and spectra come from the LCO Global Supernova Project database. Notebooks `01a` and `01b` show how the date of maximum light was found (polynomial fits, cuts, and a visual check of each fit); they are a record of the method and are not meant to be rerun, since the light curves are not public. Their results are in `data/`. The spectra were then retrieved, kept if their signal-to-noise ratio was above 3, and binned; the resulting table is public (see Data).

## Data

| Data | Where |
|---|---|
| Spectral templates (SNID, BSNIP, Liu & Modjaz) | Public; `02a` reads the SNID-format `.lnw` files |
| LCO spectra, raw (`lco_raw_spec.csv`) | [Hugging Face](https://huggingface.co/estepadilla/sne_classifier) |
| LCO spectra, preprocessed (`lco_preprocessed_all_likedash_dataextension.csv`) | Hugging Face |
| LCO test set on the common grid (`lco_dashgrid_preprocessed_8k.csv`) | Hugging Face |
| Dates of maximum light (`sn_peak.txt`, `sn_peak_2.txt`, `sn_peak_all.txt`) | `data/` |
| List of LCO spectra with phase and redshift (`sn_info_public.txt`) | `data/` |
| Example spectrum for `classify.py` (an LCO Type Ia near maximum light) | `data/example_spectrum.txt` |
| Template spectra with supernova names and fold assignments | `cross_validation/data/` |
| Loss history of the run shown in the loss figure | `cross_validation/results/` |
| Training templates on the common grid (`dash_oversampled_lcogrid.csv`, 3503–9638 Å) | Hugging Face. Cut at 8000 Å with `data_manipulation.crop_to_8k`, it is exactly `dash_oversampled_lcogrid_8k.csv`, the training set of the released model |

Notes:
- `02a` reads the `.lnw` templates from the folder set in `TEMPLATE_DIR`.
- The intermediate files `training_set_dash.csv` (02a) and `oversampled_dash.csv` (02b) are not distributed. The first is `cross_validation/data/training_set_dash_named.csv.gz` without the `sn_name` column. The second depends on random noise (02b sets no seed), so rerunning 02b gives an equivalent but not identical file; the exact training set is the Hugging Face file above.

## Citation

If you use CLASSY, please cite:

> Padilla Gonzalez, E., et al., *CLASSY: Classification via Latent Autoencoding of Supernova Spectroscopy*, submitted.

The full reference will be added when the paper is published.

## Acknowledgments

This work uses data from the Las Cumbres Observatory Global Supernova Project, and spectral templates from SNID (Blondin & Tonry 2007), the Berkeley Supernova Ia Program (Silverman et al. 2012) and the Liu & Modjaz stripped-envelope releases (Liu et al. 2014, 2016; Modjaz et al. 2014, 2016).

## License

MIT; see [`LICENSE`](LICENSE).

## Questions

Please open an issue on this repository.
