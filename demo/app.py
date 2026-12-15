"""Web local de demostracion del clasificador hibrido.

  python -m uvicorn demo.app:app --port 8000      (desde la carpeta del proyecto)
  luego abrir http://127.0.0.1:8000

Permite elegir cualquiera de los 5 folds (semilla 42) de cada dataset: el hibrido carga los
pesos entrenados en el experimento (results/models) y se evalua con el simulador exacto; MLP,
regresion logistica y RF se reentrenan al iniciar con el mismo codigo y la misma particion.
No envia trabajos a IBM: para las 50 muestras de KC1 (fold 0) que se ejecutaron en ibm_fez se
muestra el resultado guardado.
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from src.code_metrics import ESTIMATED, extract_metrics  # noqa: E402
from src.data import load_dataset, log_transform  # noqa: E402
from src.models import (MLP, HybridNet, make_logreg, make_rf, mlp_hidden_for,  # noqa: E402
                        predict_proba_torch, train_torch)

DATASETS = ["CM1", "PC1", "KC1"]
K, L, SEED, N_FOLDS = 4, 2, 42, 5
STATE: dict = {}          # clave: (dataset, fold)
MODEL_NAMES = {"H": "Híbrido (Cirq, 4 qubits)", "M": "MLP clásico", "LR": "Regresión logística",
               "RF": "Random Forest"}


def _setup(ds: str, fold: int):
    tag = f"{ds}_k{K}_L{L}_s{SEED}_f{fold}"
    mdir = os.path.join(ROOT, "results", "models")
    with open(os.path.join(mdir, f"{tag}_prep.pkl"), "rb") as fh:
        prep = pickle.load(fh)
    X, y, names = load_dataset(ds)
    tr, te = prep["train_idx"], prep["test_idx"]
    sc, pca, mm = prep["scaler"], prep["pca"], prep["minmax"]
    Ltr = log_transform(X[tr])
    Ztr = pca.transform(sc.transform(Ltr))

    net = HybridNet(K, L, True, seed=0, precision=0.0)
    net.load_state_dict(torch.load(os.path.join(mdir, f"{tag}.pt")))
    fseed = SEED * 100 + fold
    torch.manual_seed(fseed); np.random.seed(fseed)
    mlp = MLP(K, mlp_hidden_for(K, L), seed=fseed)
    train_torch(mlp, Ztr, y[tr], epochs=15, lr=0.05, batch=32, seed=fseed)
    lr = make_logreg(fseed).fit(Ztr, y[tr])
    rf = make_rf(fseed).fit(Ltr, y[tr])

    hw = {}
    hw_csv = os.path.join(ROOT, "results", "noise_hw", f"per_sample_{tag}.csv")
    if os.path.exists(hw_csv):
        d = pd.read_csv(hw_csv)
        if "p_hardware" in d:
            for _, r in d[d.en_subconjunto].iterrows():
                hw[int(r.idx_test)] = dict(p=float(r.p_hardware), ev=float(r.ev_hardware))
    st = dict(X=X, y=y, names=names, te=te, sc=sc, pca=pca, mm=mm, net=net, mlp=mlp,
              lr=lr, rf=rf, hw=hw)
    st["eval"] = _evaluate_fold(st)
    STATE[(ds, fold)] = st


def _probs(s, x):
    """Probabilidad de defecto de los cuatro modelos para una matriz de metricas crudas x."""
    Lx = log_transform(x)
    z = s["pca"].transform(s["sc"].transform(Lx))
    q = np.clip(s["mm"].transform(z), 0, np.pi)
    qt = torch.tensor(q, dtype=torch.float32)
    with torch.no_grad():
        ev = s["net"].expectation(qt).numpy().ravel()
        p_h = torch.sigmoid(s["net"](qt)).numpy().ravel()
    return dict(H=p_h, M=np.asarray(predict_proba_torch(s["mlp"], z)).ravel(),
                LR=s["lr"].predict_proba(z)[:, 1], RF=s["rf"].predict_proba(Lx)[:, 1]), ev, q, Lx


def _summary(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, n=len(y),
                mcc=float(matthews_corrcoef(y, pred)),
                recall=float(recall_score(y, pred, zero_division=0)),
                precision=float(precision_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)))


def _evaluate_fold(s):
    """Predicciones de los cuatro modelos (y del hardware, si existe) sobre todo el fold de prueba."""
    y = s["y"][s["te"]].astype(int)
    P, _, _, _ = _probs(s, s["X"][s["te"]])
    rows = []
    for mid, name in MODEL_NAMES.items():
        pred = (P[mid] >= 0.5).astype(int)
        rows.append(dict(id=mid, name=name, p=[round(float(v), 4) for v in P[mid]],
                         summary=_summary(y, pred)))
    if s["hw"]:
        pos = sorted(s["hw"])
        p_hw = [s["hw"][i]["p"] if i in s["hw"] else None for i in range(len(y))]
        pred_hw = np.array([int(s["hw"][i]["p"] >= 0.5) for i in pos])
        pred_ex = (P["H"][pos] >= 0.5).astype(int)
        sm = _summary(y[pos], pred_hw)
        sm["concordancia"] = float((pred_hw == pred_ex).mean())
        rows.append(dict(id="HW", name="Híbrido en ibm_fez (50 módulos)", p=p_hw, summary=sm))
    return dict(labels=y.tolist(), models=rows)


app = FastAPI(title="Demo: clasificador híbrido de defectos")


@app.on_event("startup")
def startup():
    for ds in DATASETS:
        for fold in range(N_FOLDS):
            _setup(ds, fold)


class PredictIn(BaseModel):
    dataset: str
    fold: int = 0
    sample: int | None = None          # posicion dentro del fold de prueba
    metrics: dict[str, float] | None = None


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))


@app.get("/circuit.svg")
def circuit():
    return FileResponse(os.path.join(ROOT, "figures", "fig2_circuit.svg"))


def _get(ds: str, fold: int):
    if (ds, fold) not in STATE:
        raise HTTPException(404)
    return STATE[(ds, fold)]


@app.get("/api/samples/{ds}")
def samples(ds: str, fold: int = 0):
    s = _get(ds, fold)
    out = []
    for pos, i in enumerate(s["te"]):
        out.append(dict(pos=pos, label=int(s["y"][i]), hw=pos in s["hw"]))
    return dict(names=s["names"], samples=out, n_train=int(len(s["y"]) - len(s["te"])),
                n_total=int(len(s["y"])), fold=fold, n_folds=N_FOLDS)


@app.get("/api/evaluate/{ds}")
def evaluate(ds: str, fold: int = 0):
    return _get(ds, fold)["eval"]


@app.post("/api/predict")
def predict(inp: PredictIn):
    s = _get(inp.dataset, inp.fold)
    label, hw = None, None
    if inp.metrics:
        x = np.array([[inp.metrics.get(n, 0.0) for n in s["names"]]], dtype=float)
        if inp.sample is not None:
            label = int(s["y"][s["te"][inp.sample]])
    else:
        i = s["te"][inp.sample]
        x = s["X"][[i]]
        label = int(s["y"][i])
        hw = s["hw"].get(inp.sample)
    P, ev, q, _ = _probs(s, x)
    res = dict(
        label=label,
        raw={n: float(v) for n, v in zip(s["names"], x[0])},
        angles=[float(a) for a in q[0]],
        expectation=float(ev[0]),
        models=[
            dict(id="H", name=MODEL_NAMES["H"], p=float(P["H"][0]), params=14),
            dict(id="M", name=MODEL_NAMES["M"], p=float(P["M"][0]), params=13),
            dict(id="LR", name=MODEL_NAMES["LR"], p=float(P["LR"][0]), params=5),
            dict(id="RF", name=MODEL_NAMES["RF"], p=float(P["RF"][0]),
                 params=int(sum(t.tree_.node_count for t in s["rf"].estimators_))),
        ],
        hardware=hw,
    )
    return res


class CodeIn(BaseModel):
    code: str = Field(max_length=20000)
    metrics: dict[str, float] | None = None      # valores editados a mano


@app.post("/api/code")
def predict_code(inp: CodeIn):
    """Evalua codigo nuevo con los modelos de KC1, promediando los 5 folds."""
    try:
        metrics = extract_metrics(inp.code)
    except ValueError as err:
        raise HTTPException(422, str(err))
    folds = [_get("KC1", f) for f in range(N_FOLDS)]
    names, X = folds[0]["names"], folds[0]["X"]
    metrics.update({n: v for n, v in (inp.metrics or {}).items() if n in metrics})
    x = np.array([[metrics[n] for n in names]], dtype=float)
    probs = [_probs(s, x)[0] for s in folds]
    models = []
    for mid, name in MODEL_NAMES.items():
        p = [float(P[mid][0]) for P in probs]
        models.append(dict(id=mid, name=name, p=float(np.mean(p)), min=min(p), max=max(p)))
    outside = [dict(name=n, value=float(x[0, i]), lo=float(X[:, i].min()), hi=float(X[:, i].max()))
               for i, n in enumerate(names) if not X[:, i].min() <= x[0, i] <= X[:, i].max()]
    return dict(names=names, metrics=metrics, estimated=ESTIMATED, models=models, outside=outside)
