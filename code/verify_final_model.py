"""Read-only re-evaluation of the final CLASSY model from Hugging Face.

Usage: python verify_final_model.py <code_dir> [lco|val|both] [templates.csv] [norm]
  lco   accuracy on the LCO test set
  val   accuracy on the 80/20 split of the training templates (add "norm" to normalize them as in
        training); the templates are downloaded from Hugging Face unless a local copy is given
"""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, torch, joblib
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import deep_learning_WAE as WAE
import data_manipulation as dm

REPO = "estepadilla/sne_classifier"
AE, CLF = "wae_hypertune1_87.safetensors", "logistic_regressor_hypernuning1_87.pkl"
mode = sys.argv[2] if len(sys.argv) > 2 else "both"

def load(n_in):
    sd = load_file(hf_hub_download(REPO, AE))
    for k, v in sd.items():
        print("  state_dict", k, tuple(v.shape))
    ae = WAE.AE_mixed(input_size=n_in, n_layers=6, latent_size=18)
    ae.load_state_dict(sd); ae.eval()
    return ae, joblib.load(hf_hub_download(REPO, CLF))

def encode(ae, X):
    with torch.no_grad():
        return ae.encode(torch.tensor(X, dtype=torch.float32).unsqueeze(1)).numpy()[:, 0, :]

def report(name, y, p, classes):
    print(f"\n== {name}: N={len(y)}  accuracy={accuracy_score(y, p):.4f}")
    print("classes:", list(classes))
    print(confusion_matrix(y, p))
    ia = {i for i, c in enumerate(classes) if c.startswith("Ia")}
    iax = {i for i, c in enumerate(classes) if c.startswith("Ia") or c == "Iax"}
    fam1 = np.mean([(a == b) or (a in ia and b in ia) for a, b in zip(y, p)])
    fam2 = np.mean([(a == b) or (a in iax and b in iax) for a, b in zip(y, p)])
    print(f"family accuracy (Ia-* merged)={fam1:.4f}  (Ia-* + Iax merged)={fam2:.4f}")

if mode in ("lco", "both"):
    lco = dm.process_df_max(pd.read_csv(hf_hub_download(REPO, "lco_dashgrid_preprocessed_8k.csv")))
    X = np.array(lco.drop(columns=["classification"]), dtype=np.float32)
    le = LabelEncoder(); y = le.fit_transform(lco["classification"])
    ae, clf = load(X.shape[1])
    report("LCO test set", y, clf.predict(encode(ae, X)), le.classes_)

if mode in ("val", "both"):
    extra = sys.argv[3:]
    path = next((a for a in extra if a != "norm"), None)  # optional local copy of dash_oversampled_lcogrid_8k.csv
    d = dm.process_df_max(pd.read_csv(path) if path else dm.crop_to_8k(pd.read_csv(hf_hub_download(REPO, "dash_oversampled_lcogrid.csv"))))
    if "norm" in extra:  # same as 04c/04e training: normalize_row on templates
        cols = d.columns[:-1]
        d[cols] = d[cols].apply(dm.normalize_row, axis=1)
        print("applied normalize_row to template spectra")
    X = np.array(d.drop(columns=["classification"]), dtype=np.float32)
    le = LabelEncoder(); y = le.fit_transform(d["classification"])
    ae, clf = load(X.shape[1])
    Z = encode(ae, X)
    Ztr, Zte, ytr, yte = train_test_split(Z, y, test_size=0.2, random_state=42)
    report("templates TRAIN split (80%)", ytr, clf.predict(Ztr), le.classes_)
    report("templates VALIDATION split (20%)", yte, clf.predict(Zte), le.classes_)
