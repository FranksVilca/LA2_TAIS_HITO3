"""Modelos del experimento (migrado de Qiskit a Cirq).

H  : hibrido Cirq -> codificacion por angulos (RY) + ansatz RealAmplitudes en Cirq
     + <Z> del qubit 0 (cirq.Simulator + parameter-shift) -> capa PyTorch -> Linear(1,1) -> sigmoide
M  : MLP clasico en PyTorch con la MISMA perdida ponderada y optimizador
LR : regresion logistica (class_weight="balanced") sobre PCA-k
RF : Random Forest (300 arboles, class_weight="balanced") con todas las metricas
H-noEnt : hibrido sin entrelazamiento (solo capas de RY), para la ablacion
"""
from __future__ import annotations

import time
import warnings

import cirq
import numpy as np
import sympy
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


# --------------------------------------------------------------------------- #
# Circuito cuantico en Cirq (equivalente a RealAmplitudes reverse_linear)
# --------------------------------------------------------------------------- #
def build_circuit(n_qubits: int, reps: int, entanglement: bool = True):
    """Devuelve (circuito Cirq, qubits, simbolos entrada, simbolos pesos, observable)."""
    qubits = cirq.LineQubit.range(n_qubits)
    x_syms = [sympy.Symbol(f"x_{i}") for i in range(n_qubits)]
    w_syms = [sympy.Symbol(f"theta_{j}") for j in range(n_qubits * (reps + 1))]

    circuit = cirq.Circuit()
    # Codificacion por angulos: una rotacion RY por caracteristica
    circuit.append(cirq.Moment(cirq.ry(x_syms[i])(qubits[i]) for i in range(n_qubits)))

    # Ansatz equivalente a real_amplitudes(n_qubits, reps=reps, entanglement="reverse_linear")
    for r in range(reps + 1):
        circuit.append(
            cirq.Moment(cirq.ry(w_syms[r * n_qubits + i])(qubits[i]) for i in range(n_qubits))
        )
        if entanglement and r < reps:
            for i in range(n_qubits - 2, -1, -1):
                circuit.append(cirq.CNOT(qubits[i], qubits[i + 1]))

    # Observable <Z> sobre el qubit 0
    obs = cirq.Z(qubits[0])
    return circuit, qubits, x_syms, w_syms, obs


TRAIN_PRECISION = 0.015625


class CirqQNN:
    """Equivalente en Cirq a EstimatorQNN + ParamShiftEstimatorGradient."""

    def __init__(self, n_qubits: int, reps: int, entanglement: bool = True,
                 precision: float = TRAIN_PRECISION, seed: int = 42):
        self.circuit, self.qubits, self.x_syms, self.w_syms, self.obs = build_circuit(
            n_qubits, reps, entanglement
        )
        self.n_qubits = n_qubits
        self.num_weights = len(self.w_syms)
        self.precision = precision
        self.sim = cirq.Simulator(seed=seed)
        self.rng = np.random.default_rng(seed)

    def _eval_batch_exact(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        w = np.asarray(weights, dtype=np.float64)
        out = np.empty(len(X), dtype=np.float64)
        base_w = {sym: float(val) for sym, val in zip(self.w_syms, w)}
        for idx, row in enumerate(X):
            params = dict(base_w)
            for sym, val in zip(self.x_syms, row):
                params[sym] = float(val)
            ev = self.sim.simulate_expectation_values(
                self.circuit, observables=[self.obs], param_resolver=cirq.ParamResolver(params)
            )[0]
            out[idx] = float(np.real(ev))
        return out

    def forward(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        ev = self._eval_batch_exact(X, weights)
        if self.precision > 0.0:
            ev = np.clip(ev + self.rng.normal(0.0, self.precision, size=ev.shape), -1.0, 1.0)
        return ev[:, None]

    def backward_weights(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Gradiente exacto respecto a los pesos mediante parameter-shift (+/- pi/2)."""
        shift = np.pi / 2.0
        w = np.asarray(weights, dtype=np.float64)
        grads = np.empty((len(X), len(w)), dtype=np.float64)
        for j in range(len(w)):
            wp, wm = w.copy(), w.copy()
            wp[j] += shift
            wm[j] -= shift
            grads[:, j] = 0.5 * (self._eval_batch_exact(X, wp) - self._eval_batch_exact(X, wm))
        return grads


class _CirqAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, qnn: CirqQNN):
        x_np = x.detach().cpu().numpy().astype(np.float64)
        w_np = weight.detach().cpu().numpy().astype(np.float64)
        ctx.qnn = qnn
        ctx.save_for_backward(x, weight)
        out_np = qnn.forward(x_np, w_np)
        return torch.tensor(out_np, dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        x_np = x.detach().cpu().numpy().astype(np.float64)
        w_np = weight.detach().cpu().numpy().astype(np.float64)
        dq_dw = ctx.qnn.backward_weights(x_np, w_np)  # (B, num_weights)
        g_out = grad_output.detach().cpu().numpy().reshape(-1)  # (B,)
        grad_w = g_out @ dq_dw
        return None, torch.tensor(grad_w, dtype=weight.dtype, device=weight.device), None


class CirqQuantumLayer(nn.Module):
    """Capa PyTorch conectada a CirqQNN (reemplazo directo de TorchConnector)."""

    def __init__(self, qnn: CirqQNN, initial_weights: np.ndarray):
        super().__init__()
        self.qnn = qnn
        self.weight = nn.Parameter(torch.tensor(initial_weights, dtype=torch.float32))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Compatibilidad con checkpoints guardados desde TorchConnector (alias _weights)
        state_dict.pop(prefix + "_weights", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _CirqAutogradFn.apply(x, self.weight, self.qnn)


def build_qnn(n_qubits: int, reps: int, entanglement: bool = True,
              precision: float = TRAIN_PRECISION) -> CirqQNN:
    return CirqQNN(n_qubits, reps, entanglement, precision=precision)


class HybridNet(nn.Module):
    """Capa cuantica en Cirq seguida de una capa lineal clasica 1->1."""

    def __init__(self, n_qubits: int, reps: int, entanglement: bool, seed: int,
                 precision: float = TRAIN_PRECISION):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.qnn = build_qnn(n_qubits, reps, entanglement, precision)
        init = rng.normal(0.0, 0.1, self.qnn.num_weights)
        self.quantum = CirqQuantumLayer(self.qnn, initial_weights=init)
        self.head = nn.Linear(1, 1)
        with torch.no_grad():
            self.head.weight.fill_(1.0)
            self.head.bias.fill_(0.0)

    def expectation(self, x: torch.Tensor) -> torch.Tensor:
        return self.quantum(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.quantum(x)).squeeze(-1)

    def quantum_params(self):
        return [self.quantum.weight]


class MLP(nn.Module):
    """MLP pequeno k -> h -> 1 (tanh), con cantidad de parametros similar al hibrido."""

    def __init__(self, n_in: int, hidden: int, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def quantum_params(self):
        return []


def mlp_hidden_for(n_qubits: int, reps: int) -> int:
    target = n_qubits * (reps + 1) + 2
    return min(range(1, 16), key=lambda h: abs(h * (n_qubits + 2) + 1 - target))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_torch(model: nn.Module, X: np.ndarray, y: np.ndarray, *, epochs: int, lr: float,
                batch: int, seed: int, log=None):
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    pos_w = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for ep in range(epochs):
        t0 = time.time()
        perm = torch.randperm(len(yt), generator=gen)
        losses, qgrads = [], []
        model.train()
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            qp = model.quantum_params()
            if qp and qp[0].grad is not None:
                qgrads.append(qp[0].grad.abs().mean().item())
            opt.step()
            losses.append(loss.item() * len(idx))
        rec = dict(epoch=ep + 1, loss=sum(losses) / len(yt), secs=time.time() - t0,
                   qgrad_mean_abs=float(np.mean(qgrads)) if qgrads else np.nan)
        history.append(rec)
        if log:
            log(f"    epoca {ep + 1:2d}/{epochs}  perdida={rec['loss']:.4f}  "
                f"|grad_q|={rec['qgrad_mean_abs']:.2e}  ({rec['secs']:.1f}s)")
    return history


@torch.no_grad()
def predict_proba_torch(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def make_logreg(seed: int):
    return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)


def make_rf(seed: int):
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=seed, n_jobs=1)


def sklearn_n_params(model) -> int:
    if isinstance(model, LogisticRegression):
        return int(model.coef_.size + model.intercept_.size)
    if isinstance(model, RandomForestClassifier):
        return int(sum(t.tree_.node_count for t in model.estimators_))
    return -1
