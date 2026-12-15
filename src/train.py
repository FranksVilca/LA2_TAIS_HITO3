"""Corrida de experimentos: validacion cruzada estratificada de 5 folds.

Cada fold se guarda en CSV apenas termina, asi una corrida cortada se puede
reanudar (los folds ya hechos se saltan).

Ejemplos:
  python -m src.train --exp main --datasets CM1 PC1 KC1
  python -m src.train --exp seeds --datasets CM1 --seeds 7 123
  python -m src.train --exp ablation --datasets CM1 --qubits 6 --reps 1 --models H M LR
"""
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from .data import ROOT, load_dataset, preprocess_fold
from .evaluate import compute_metrics
from .models import (MLP, HybridNet, make_logreg, make_rf, mlp_hidden_for, n_params,
                     predict_proba_torch, sklearn_n_params, train_torch)

RES = os.path.join(ROOT, "results")
EPOCHS, LR, BATCH = 15, 0.05, 32


def _done(csv: str) -> set:
    if not os.path.exists(csv):
        return set()
    df = pd.read_csv(csv)
    return set(zip(df.dataset, df.seed, df.fold, df.model, df.k, df.L))


def _append(csv: str, rows: list[dict]):
    pd.DataFrame(rows).to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)


def run(exp, dataset, seed, k, L, models, epochs, save_models, log):
    os.makedirs(os.path.join(RES, "raw"), exist_ok=True)
    os.makedirs(os.path.join(RES, "history"), exist_ok=True)
    os.makedirs(os.path.join(RES, "models"), exist_ok=True)
    stem = f"{exp}_{dataset}_k{k}_L{L}_s{seed}"
    csv = os.path.join(RES, "raw", f"{stem}.csv")
    done = _done(csv)
    X, y, _ = load_dataset(dataset)
    log(f"=== {exp} | {dataset}: n={len(y)}, defectuosos={y.mean():.1%} | "
        f"seed={seed} k={k} L={L} epocas={epochs} | modelos={models}")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        fd = preprocess_fold(X, tr, te, k, seed)
        rows, hist_rows = [], []
        for name in models:
            if (dataset, seed, fold, name, k, L) in done:
                continue
            fseed = seed * 100 + fold
            torch.manual_seed(fseed)
            np.random.seed(fseed)
            t0 = time.time()
            if name in ("H", "H-noEnt"):
                model = HybridNet(k, L, entanglement=(name == "H"), seed=fseed)
                log(f"  [{dataset} s{seed} f{fold}] {name}: {n_params(model)} parametros")
                hist = train_torch(model, fd.Qtr, y[tr], epochs=epochs, lr=LR, batch=BATCH,
                                   seed=fseed, log=log)
                train_s = time.time() - t0
                t1 = time.time(); p = predict_proba_torch(model, fd.Qte); inf_s = time.time() - t1
                npar = n_params(model)
            elif name == "M":
                model = MLP(k, mlp_hidden_for(k, L), seed=fseed)
                hist = train_torch(model, fd.Ztr, y[tr], epochs=epochs, lr=LR, batch=BATCH,
                                   seed=fseed)
                train_s = time.time() - t0
                t1 = time.time(); p = predict_proba_torch(model, fd.Zte); inf_s = time.time() - t1
                npar = n_params(model)
            elif name in ("LR", "RF"):
                model = make_logreg(fseed) if name == "LR" else make_rf(fseed)
                A, B = (fd.Ztr, fd.Zte) if name == "LR" else (fd.Ftr, fd.Fte)
                model.fit(A, y[tr]); hist = []
                train_s = time.time() - t0
                t1 = time.time(); p = model.predict_proba(B)[:, 1]; inf_s = time.time() - t1
                npar = sklearn_n_params(model)
            else:
                raise ValueError(name)

            m = compute_metrics(y[te], p)
            rows.append(dict(exp=exp, dataset=dataset, seed=seed, fold=fold, model=name, k=k, L=L,
                             epochs=epochs if name in ("H", "H-noEnt", "M") else np.nan,
                             n_params=npar, train_secs=train_s,
                             infer_secs_per100=inf_s / len(te) * 100,
                             n_train=len(tr), n_test=len(te), n_test_pos=int(y[te].sum()),
                             pca_var=fd.explained_var, **m))
            for h in hist:
                hist_rows.append(dict(exp=exp, dataset=dataset, seed=seed, fold=fold,
                                      model=name, k=k, L=L, **h))
            log(f"  [{dataset} s{seed} f{fold}] {name}: MCC={m['MCC']:.3f} F1={m['F1']:.3f} "
                f"AUC={m['AUC']:.3f} Rec={m['Recall']:.3f}  train={train_s:.1f}s")

            # se guardan los modelos hibridos para la evaluacion con ruido / hardware
            if save_models and name == "H":
                tag = f"{dataset}_k{k}_L{L}_s{seed}_f{fold}"
                torch.save(model.state_dict(), os.path.join(RES, "models", f"{tag}.pt"))
                with open(os.path.join(RES, "models", f"{tag}_prep.pkl"), "wb") as fh:
                    pickle.dump(dict(scaler=fd.scaler, pca=fd.pca, minmax=fd.minmax,
                                     test_idx=te, train_idx=tr, k=k, L=L, seed=fseed), fh)
        if rows:
            _append(csv, rows)
        if hist_rows:
            _append(os.path.join(RES, "history", f"{stem}.csv"), hist_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="main")
    ap.add_argument("--datasets", nargs="+", default=["CM1", "PC1", "KC1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--models", nargs="+", default=["H", "M", "LR", "RF"])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--save-models", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(RES, "logs"), exist_ok=True)
    logf = open(os.path.join(RES, "logs", f"{a.exp}_{'-'.join(a.datasets)}_k{a.qubits}"
                             f"_L{a.reps}_s{'-'.join(map(str, a.seeds))}.log"),
                "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    for ds in a.datasets:
        for s in a.seeds:
            run(a.exp, ds, s, a.qubits, a.reps, a.models, a.epochs, a.save_models, log)
    log("FIN")


if __name__ == "__main__":
    main()
