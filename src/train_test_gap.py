"""Brecha entre entrenamiento y prueba (diagnostico de sobreajuste).

Para cada dataset y fold del experimento principal (semilla 42, k = 4, L = 2) calcula el MCC
de cada modelo sobre su propio conjunto de entrenamiento y sobre el de prueba. El hibrido usa
los pesos guardados en results/models (simulador exacto); MLP, regresion logistica y RF se
reentrenan con la misma semilla y particion que en el experimento.

  python -m src.train_test_gap        ->  results/tables/train_test_gap.csv
"""
from __future__ import annotations

import os
import pickle
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import matthews_corrcoef

from src.data import load_dataset, log_transform
from src.models import (MLP, HybridNet, make_logreg, make_rf, mlp_hidden_for,
                        predict_proba_torch, train_torch)

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K, L, SEED = 4, 2, 42


def main():
    rows = []
    mdir = os.path.join(ROOT, "results", "models")
    for ds in ["CM1", "PC1", "KC1"]:
        X, y, _ = load_dataset(ds)
        for fold in range(5):
            tag = f"{ds}_k{K}_L{L}_s{SEED}_f{fold}"
            with open(os.path.join(mdir, f"{tag}_prep.pkl"), "rb") as fh:
                prep = pickle.load(fh)
            tr, te = prep["train_idx"], prep["test_idx"]
            sc, pca, mm = prep["scaler"], prep["pca"], prep["minmax"]
            Ltr, Lte = log_transform(X[tr]), log_transform(X[te])
            Ztr, Zte = pca.transform(sc.transform(Ltr)), pca.transform(sc.transform(Lte))
            Qtr = np.clip(mm.transform(Ztr), 0, np.pi)
            Qte = np.clip(mm.transform(Zte), 0, np.pi)

            net = HybridNet(K, L, True, seed=0, precision=0.0)
            net.load_state_dict(torch.load(os.path.join(mdir, f"{tag}.pt")))
            fseed = SEED * 100 + fold
            torch.manual_seed(fseed); np.random.seed(fseed)
            mlp = MLP(K, mlp_hidden_for(K, L), seed=fseed)
            train_torch(mlp, Ztr, y[tr], epochs=15, lr=0.05, batch=32, seed=fseed)
            lr = make_logreg(fseed).fit(Ztr, y[tr])
            rf = make_rf(fseed).fit(Ltr, y[tr])

            with torch.no_grad():
                ph_tr = torch.sigmoid(net(torch.tensor(Qtr, dtype=torch.float32))).numpy().ravel()
                ph_te = torch.sigmoid(net(torch.tensor(Qte, dtype=torch.float32))).numpy().ravel()
            preds = {
                "H": (ph_tr, ph_te),
                "M": (np.ravel(predict_proba_torch(mlp, Ztr)), np.ravel(predict_proba_torch(mlp, Zte))),
                "LR": (lr.predict_proba(Ztr)[:, 1], lr.predict_proba(Zte)[:, 1]),
                "RF": (rf.predict_proba(Ltr)[:, 1], rf.predict_proba(Lte)[:, 1]),
            }
            for m, (ptr, pte) in preds.items():
                rows.append(dict(dataset=ds, fold=fold, model=m,
                                 MCC_train=matthews_corrcoef(y[tr], (ptr >= 0.5).astype(int)),
                                 MCC_test=matthews_corrcoef(y[te], (pte >= 0.5).astype(int))))
            print(ds, fold, "ok", flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(ROOT, "results", "tables", "train_test_gap.csv")
    df.to_csv(out, index=False)
    s = df.groupby(["dataset", "model"])[["MCC_train", "MCC_test"]].mean()
    s["brecha"] = s.MCC_train - s.MCC_test
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
