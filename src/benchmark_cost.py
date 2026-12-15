"""Medicion limpia del costo (RQ3): cada modelo se entrena SOLO, en secuencia, sin otros
procesos del experimento, sobre el fold 0. Para el hibrido se miden 2 epocas y se extrapola
a 15 (el costo por epoca es constante); los modelos clasicos se entrenan completos.

Los tiempos de results/raw/*.csv se tomaron con 3 procesos en paralelo (y algunos folds
durante una saturacion de memoria), por eso el articulo usa esta medicion para el costo.

  python -m src.benchmark_cost
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from .data import ROOT, load_dataset, preprocess_fold
from .models import (MLP, HybridNet, make_logreg, make_rf, mlp_hidden_for, n_params,
                     predict_proba_torch, sklearn_n_params, train_torch)

EPOCHS_FULL, EPOCHS_H = 15, 2
CONFIGS = [("CM1", 4, 2), ("PC1", 4, 2), ("KC1", 4, 2),
           ("CM1", 4, 1), ("CM1", 6, 1), ("CM1", 6, 2)]


def main():
    rows = []
    for ds, k, L in CONFIGS:
        X, y, _ = load_dataset(ds)
        tr, te = next(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
        fd = preprocess_fold(X, tr, te, k, 42)
        models = ["H", "M", "LR", "RF"] if (k, L) == (4, 2) else ["H"]
        if (ds, k, L) == ("CM1", 4, 2):
            models.append("H-noEnt")
        for m in models:
            torch.manual_seed(0)
            if m in ("H", "H-noEnt"):
                net = HybridNet(k, L, m == "H", seed=0)
                hist = train_torch(net, fd.Qtr, y[tr], epochs=EPOCHS_H, lr=0.05, batch=32, seed=0)
                per_epoch = float(np.mean([h["secs"] for h in hist]))
                train = per_epoch * EPOCHS_FULL
                t1 = time.time(); predict_proba_torch(net, fd.Qte); inf = time.time() - t1
                npar = n_params(net)
            elif m == "M":
                net = MLP(k, mlp_hidden_for(k, L), seed=0)
                t0 = time.time()
                train_torch(net, fd.Ztr, y[tr], epochs=EPOCHS_FULL, lr=0.05, batch=32, seed=0)
                train = time.time() - t0; per_epoch = train / EPOCHS_FULL
                t1 = time.time(); predict_proba_torch(net, fd.Zte); inf = time.time() - t1
                npar = n_params(net)
            else:
                mdl = make_logreg(0) if m == "LR" else make_rf(0)
                A, B = (fd.Ztr, fd.Zte) if m == "LR" else (fd.Ftr, fd.Fte)
                t0 = time.time(); mdl.fit(A, y[tr]); train = time.time() - t0; per_epoch = np.nan
                t1 = time.time(); mdl.predict_proba(B); inf = time.time() - t1
                npar = sklearn_n_params(mdl)
            n_batches = int(np.ceil(len(tr) / 32))
            rows.append(dict(dataset=ds, k=k, L=L, model=m, n_params=npar, n_train=len(tr),
                             secs_per_epoch=per_epoch,
                             secs_per_batch=per_epoch / n_batches if m in ("H", "H-noEnt", "M") else np.nan,
                             train_secs_15ep=train, infer_secs_per100=inf / len(te) * 100))
            print(rows[-1], flush=True)
    out = os.path.join(ROOT, "results", "tables", "cost_clean.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
