"""RQ3 (migrado a Cirq): efecto de shots finitos, ruido despolarizante y lectura.

Evalua un modelo YA entrenado (k=4, L=2) en tres condiciones locales con Cirq:
  exact : cirq.Simulator().simulate_expectation_values (exacto)
  shots : cirq.Simulator con muestreo finito (repetitions = shots)
  noisy : cirq.DensityMatrixSimulator con ruido despolarizante + bit-flip de lectura
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import cirq
import numpy as np
import pandas as pd
import torch

from .data import ROOT, load_dataset, log_transform
from .evaluate import compute_metrics
from .models import HybridNet, build_circuit

OUT = os.path.join(ROOT, "results", "noise_hw")


def load_trained(dataset: str, fold: int, k=4, L=2, seed=42):
    tag = f"{dataset}_k{k}_L{L}_s{seed}_f{fold}"
    mdir = os.path.join(ROOT, "results", "models")
    with open(os.path.join(mdir, f"{tag}_prep.pkl"), "rb") as fh:
        prep = pickle.load(fh)
    net = HybridNet(k, L, True, seed=0, precision=0.0)
    net.load_state_dict(torch.load(os.path.join(mdir, f"{tag}.pt"), map_location="cpu"))
    X, y, _ = load_dataset(dataset)
    te = prep["test_idx"]
    Z = prep["pca"].transform(prep["scaler"].transform(log_transform(X[te])))
    Q = np.clip(prep["minmax"].transform(Z), 0, np.pi)
    theta = net.quantum.weight.detach().numpy().astype(float)
    a, b = float(net.head.weight.item()), float(net.head.bias.item())
    return net, Q, y[te], theta, a, b, tag


def select_subset(y, n, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos = min(len(pos), max(int(round(n * max(y.mean(), 1 / 3))), 1))
    idx = np.concatenate([rng.choice(pos, n_pos, replace=False),
                          rng.choice(neg, n - n_pos, replace=False)])
    return np.sort(idx)


def run_cirq_sampler(Q, theta, k, L, shots, label, log, p_depol: float = 0.0, p_readout: float = 0.0):
    """COMO FUNCIONA EL RUIDO Y EL MUESTREO (SHOTS) EN CIRQ:
    - Para muestrear bits (0 o 1) en lugar de valores exactos, se debe anadir una compuerta
      cirq.measure(qubits[0], key="m0") al final del circuito.
    - Sin ruido (p_depol == 0): cirq.Simulator().run(..., repetitions=shots) simula lanzamientos ideales.
    - Con ruido (p_depol > 0): cirq.DensityMatrixSimulator usa matrices de densidad en lugar de
      vectores de estado puros para poder modelar decoherencia y ruido despolarizante (cirq.depolarize)
      en cada qubit tras cada compuerta, mas un canal cirq.bit_flip antes de medir (error de lectura).
    """
    circuit, qubits, x_syms, w_syms, _ = build_circuit(k, L, True)
    meas_circuit = circuit.copy()
    if p_readout > 0.0:
        # Error de lectura: con probabilidad p_readout, el bit medido en q(0) se invierte (0 <-> 1)
        meas_circuit.append(cirq.bit_flip(p_readout)(qubits[0]))
    # Medicion proyectiva en la base computacional Z sobre q(0)
    meas_circuit.append(cirq.measure(qubits[0], key="m0"))

    if p_depol > 0.0:
        # ConstantQubitNoiseModel aplica ruido despolarizante a TODOS los qubits en cada Moment del circuito
        noise_model = cirq.ConstantQubitNoiseModel(cirq.depolarize(p_depol))
        sim = cirq.DensityMatrixSimulator(noise=noise_model, seed=42)
    else:
        sim = cirq.Simulator(seed=42)

    base_w = {sym: float(val) for sym, val in zip(w_syms, theta)}
    t0 = time.time()
    evs = np.empty(len(Q), dtype=np.float64)
    for idx, row in enumerate(Q):
        params = dict(base_w)
        for sym, val in zip(x_syms, row):
            params[sym] = float(val)
        # repetitions=shots ejecuta el circuito N veces (ej. 1024) devolviendo 0s y 1s
        res = sim.run(meas_circuit, param_resolver=cirq.ParamResolver(params), repetitions=shots)
        bits = res.measurements["m0"].ravel()
        # Conversion de bits {0, 1} a valor esperado de Pauli-Z: 0 -> +1, 1 -> -1 => <Z> = 1 - 2*media(bits)
        evs[idx] = 1.0 - 2.0 * float(np.mean(bits))
    secs = time.time() - t0
    log(f"  [{label}] simulacion Cirq completada en {secs:.2f}s (depth={len(meas_circuit)})")
    info = dict(secs=secs, depth=len(meas_circuit), p_depol=p_depol, p_readout=p_readout)
    return evs, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="KC1")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--n-hw", type=int, default=50)
    ap.add_argument("--p-depol", type=float, default=0.015, help="ruido despolarizante por compuerta")
    ap.add_argument("--p-readout", type=float, default=0.02, help="error de lectura en q0")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "noise_hw_cirq.log"), "a", encoding="utf-8")

    def log(m):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    net, Q, y, theta, A, B, tag = load_trained(a.dataset, a.fold)
    k, L = 4, 2
    sub = select_subset(y, a.n_hw)

    with torch.no_grad():
        ev_exact = net.expectation(torch.tensor(Q, dtype=torch.float32)).numpy().ravel()
    evs = {"exact": ev_exact}
    meta = {"exact": dict(backend="cirq.Simulator (exacto)", shots=None)}

    ev, info = run_cirq_sampler(Q, theta, k, L, a.shots, "shots", log)
    evs["shots"] = ev
    meta["shots"] = dict(backend="cirq.Simulator ideal", shots=a.shots, **info)

    ev, info = run_cirq_sampler(Q, theta, k, L, a.shots, "noisy", log,
                                p_depol=a.p_depol, p_readout=a.p_readout)
    evs["noisy"] = ev
    meta["noisy"] = dict(
        backend=f"cirq.DensityMatrixSimulator (depol={a.p_depol}, readout={a.p_readout})",
        shots=a.shots, **info,
    )

    per_sample = pd.DataFrame({"idx_test": np.arange(len(y)), "y": y, "en_subconjunto": np.isin(np.arange(len(y)), sub)})
    for c, ev in evs.items():
        per_sample[f"ev_{c}"] = ev
        per_sample[f"p_{c}"] = 1 / (1 + np.exp(-(A * ev + B)))
    per_sample.to_csv(os.path.join(OUT, f"per_sample_{tag}_cirq.csv"), index=False)

    rows = []
    for scope, mask in [("prueba completa", np.ones(len(y), bool)), ("subconjunto", np.isin(np.arange(len(y)), sub))]:
        for c in evs:
            ev = per_sample[f"ev_{c}"].values[mask]
            p = per_sample[f"p_{c}"].values[mask]
            m = compute_metrics(y[mask], p)
            same = ((p >= 0.5) == (per_sample["p_exact"].values[mask] >= 0.5)).mean()
            rows.append(dict(Alcance=scope, Condicion=c, Backend=meta[c]["backend"], n=int(mask.sum()),
                             MCC=m["MCC"], F1=m["F1"], Recall=m["Recall"], AUC=m["AUC"],
                             MAE_Z=float(np.abs(ev - per_sample["ev_exact"].values[mask]).mean()),
                             Concordancia=same))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, f"summary_{tag}_cirq.csv"), index=False)
    with open(os.path.join(OUT, f"meta_{tag}_cirq.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False, default=str)
    log("\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
