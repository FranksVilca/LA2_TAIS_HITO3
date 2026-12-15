"""Prototipo de referencia migrado a Cirq (equivalente a proto_qiskit.py).

Clasificador hibrido clasico-cuantico con Cirq para prediccion de defectos de
software (NASA MDP, CM1 / PC1 / KC1), comparado con modelos clasicos.
Uso:  py proto_cirq.py CM1
"""
import sys, time, os, urllib.request, warnings
import cirq, sympy
import numpy as np, pandas as pd
from scipy.io import arff
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (f1_score, matthews_corrcoef, roc_auc_score,
                             balanced_accuracy_score, recall_score)
warnings.filterwarnings("ignore")

NQ = 4
REPS = 2
EPOCHS = int(os.environ.get("EPOCHS", 10))
BATCH, LR, SEED = 32, 0.05, 42
URL = "https://raw.githubusercontent.com/klainfo/NASADefectDataset/master/CleanedData/MDP/D%27%27/{}.arff"


def load(name):
    local_data = os.path.join("data", f"{name}.arff")
    path = local_data if os.path.exists(local_data) else f"{name}.arff"
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL.format(name), path)
    d, _ = arff.loadarff(path)
    df = pd.DataFrame(d)
    y = df.iloc[:, -1].apply(lambda v: v.decode() if isinstance(v, bytes) else str(v))
    y = y.isin(["Y", "true", "yes"]).astype(int).values
    X = df.iloc[:, :-1].astype(float).values
    return np.log1p(np.clip(X, 0, None)), y


class CirqProtoQNN:
    def __init__(self):
        self.qubits = cirq.LineQubit.range(NQ)
        self.x_syms = [sympy.Symbol(f"x_{i}") for i in range(NQ)]
        self.w_syms = [sympy.Symbol(f"theta_{j}") for j in range(NQ * (REPS + 1))]
        self.num_weights = len(self.w_syms)

        self.ansatz = cirq.Circuit()
        for r in range(REPS + 1):
            self.ansatz.append(cirq.Moment(cirq.ry(self.w_syms[r * NQ + i])(self.qubits[i]) for i in range(NQ)))
            if r < REPS:
                for i in range(NQ - 2, -1, -1):
                    self.ansatz.append(cirq.CNOT(self.qubits[i], self.qubits[i + 1]))

        self.circuit = cirq.Circuit(
            cirq.Moment(cirq.ry(self.x_syms[i])(self.qubits[i]) for i in range(NQ))
        ) + self.ansatz
        self.obs = cirq.Z(self.qubits[0])
        self.obs_mat = cirq.unitary(cirq.Circuit(self.obs, *[cirq.I(q) for q in self.qubits[1:]]))
        self.sim = cirq.Simulator(seed=SEED)

    def _encode_states(self, X):
        X = np.atleast_2d(X)
        # Estado |psi(x)> = (Ry(x_0) (x) ... (x) Ry(x_{n-1})) |0...0> (big-endian Cirq)
        c = np.cos(X / 2.0)
        s = np.sin(X / 2.0)
        states = np.stack([c[:, 0], s[:, 0]], axis=1)
        for i in range(1, NQ):
            states = np.einsum("bi,bj->bij", states, np.stack([c[:, i], s[:, i]], axis=1)).reshape(len(X), -1)
        return states

    def forward(self, X, w):
        res_ansatz = cirq.resolve_parameters(
            self.ansatz, cirq.ParamResolver({s: float(v) for s, v in zip(self.w_syms, w)})
        )
        U = cirq.unitary(res_ansatz)
        psi = self._encode_states(X) @ U.T
        return np.real(np.einsum("bi,ij,bj->b", np.conj(psi), self.obs_mat, psi))

    def backward(self, X, w):
        shift = np.pi / 2.0
        psi_in = self._encode_states(X)
        dq = np.empty((len(X), len(w)), dtype=np.float64)
        for j in range(len(w)):
            wp, wm = w.copy(), w.copy()
            wp[j] += shift; wm[j] -= shift
            Up = cirq.unitary(cirq.resolve_parameters(self.ansatz, cirq.ParamResolver({s: float(v) for s, v in zip(self.w_syms, wp)})))
            Um = cirq.unitary(cirq.resolve_parameters(self.ansatz, cirq.ParamResolver({s: float(v) for s, v in zip(self.w_syms, wm)})))
            psip = psi_in @ Up.T
            psim = psi_in @ Um.T
            evp = np.real(np.einsum("bi,ij,bj->b", np.conj(psip), self.obs_mat, psip))
            evm = np.real(np.einsum("bi,ij,bj->b", np.conj(psim), self.obs_mat, psim))
            dq[:, j] = 0.5 * (evp - evm)
        return dq


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def train_hybrid(Xtr, ytr, rng):
    qnn = CirqProtoQNN()
    w = rng.normal(0, 0.1, qnn.num_weights)
    a, b = 1.0, 0.0
    pos_w = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    m = np.zeros(len(w) + 2); v = np.zeros_like(m); t = 0
    for _ in range(EPOCHS):
        idx = rng.permutation(len(ytr))
        for bidx in np.array_split(idx, max(len(idx) // BATCH, 1)):
            xb, yb = Xtr[bidx], ytr[bidx]
            q = qnn.forward(xb, w)
            dq = qnn.backward(xb, w)
            p = sigmoid(a * q + b)
            sw = np.where(yb == 1, pos_w, 1.0)
            g = sw * (p - yb) / sw.sum()
            grad = np.concatenate([(g * a) @ dq, [g @ q, g.sum()]])
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            step = LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            w -= step[:-2]; a -= step[-2]; b -= step[-1]
    predict = lambda X: sigmoid(a * qnn.forward(X, w) + b)
    return predict, qnn.num_weights + 2


def metrics(y, p):
    yh = (p >= 0.5).astype(int)
    return dict(MCC=matthews_corrcoef(y, yh), F1=f1_score(y, yh), AUC=roc_auc_score(y, p),
                Recall=recall_score(y, yh), BalAcc=balanced_accuracy_score(y, yh))


def run(name):
    X, y = load(name)
    print(f"\n=== {name} (Cirq): {X.shape[0]} modulos, {X.shape[1]} metricas, "
          f"defectuosos={y.mean():.1%}, epocas={EPOCHS} ===", flush=True)
    res = {k: [] for k in ["Hibrido-Cirq", "LogReg-PCA4", "RF-todas"]}
    secs = dict.fromkeys(res, 0.0)
    rng = np.random.default_rng(SEED)
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)):
        sc = StandardScaler().fit(X[tr])
        pca = PCA(NQ, random_state=SEED).fit(sc.transform(X[tr]))
        Ztr, Zte = pca.transform(sc.transform(X[tr])), pca.transform(sc.transform(X[te]))
        mm = MinMaxScaler((0, np.pi)).fit(Ztr)
        Qtr, Qte = mm.transform(Ztr), np.clip(mm.transform(Zte), 0, np.pi)

        t0 = time.time(); predict, nparams = train_hybrid(Qtr, y[tr], rng)
        res["Hibrido-Cirq"].append(metrics(y[te], predict(Qte)))
        secs["Hibrido-Cirq"] += time.time() - t0
        for k, mdl, A, B in [
            ("LogReg-PCA4", LogisticRegression(class_weight="balanced"), Ztr, Zte),
            ("RF-todas", RandomForestClassifier(300, class_weight="balanced", random_state=SEED), X[tr], X[te]),
        ]:
            t0 = time.time(); mdl.fit(A, y[tr])
            res[k].append(metrics(y[te], mdl.predict_proba(B)[:, 1]))
            secs[k] += time.time() - t0
        print(f"  fold {f + 1}/5 listo ({secs['Hibrido-Cirq']:.0f} s acumulados del hibrido)", flush=True)
    print(f"  parametros entrenables del hibrido: {nparams}")
    table = {k: {m: f"{np.mean([r[m] for r in v]):.3f}±{np.std([r[m] for r in v]):.3f}" for m in v[0]}
             | {"tiempo(s)": f"{secs[k]:.1f}"} for k, v in res.items()}
    print(pd.DataFrame(table).T.to_string())


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["CM1"]):
        run(n)
