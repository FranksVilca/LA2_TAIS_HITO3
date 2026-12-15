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
    """Devuelve (circuito Cirq, qubits, simbolos entrada, simbolos pesos, observable).

    COMO FUNCIONA CIRQ AQUI:
    1. En Cirq los qubits son objetos explicitos: cirq.LineQubit.range(4) crea q(0), q(1), q(2), q(3).
    2. Los parametros variables del circuito NO son clases propias de Cirq, sino simbolos de SymPy
       (sympy.Symbol), que luego se rellenan con numeros reales usando cirq.ParamResolver.
    3. Un cirq.Circuit es una lista ordenada de cirq.Moment (cada Moment agrupa compuertas que
       se aplican en paralelo en el mismo instante de tiempo sobre qubits distintos).
    """
    # Paso 1: crear los 4 qubits en linea -> [LineQubit(0), LineQubit(1), LineQubit(2), LineQubit(3)]
    qubits = cirq.LineQubit.range(n_qubits)

    # Paso 2: crear simbolos matematicos para los datos de entrada (x_0..x_3) y pesos entrenables (theta_0..theta_11)
    x_syms = [sympy.Symbol(f"x_{i}") for i in range(n_qubits)]
    w_syms = [sympy.Symbol(f"theta_{j}") for j in range(n_qubits * (reps + 1))]

    # Paso 3: inicializar circuito vacio y aplicar codificacion por angulos (Angle Encoding)
    # Cada caracteristica x_i (proveniente de PCA-4, escalada a [0, pi]) gira el qubit i con Ry(x_i)
    circuit = cirq.Circuit()
    circuit.append(cirq.Moment(cirq.ry(x_syms[i])(qubits[i]) for i in range(n_qubits)))

    # Paso 4: construir el ansatz variacional (equivalente a RealAmplitudes con entanglement="reverse_linear")
    # Se alternan capas de rotaciones entrenables Ry(theta) con compuertas CNOT que entrelazan qubits vecinos
    for r in range(reps + 1):
        # Capa de rotaciones entrenables aplicadas en paralelo (un solo Moment)
        circuit.append(
            cirq.Moment(cirq.ry(w_syms[r * n_qubits + i])(qubits[i]) for i in range(n_qubits))
        )
        # Capa de entrelazamiento: conecta (q2->q3), (q1->q2), (q0->q1) para mezclar informacion entre qubits
        if entanglement and r < reps:
            for i in range(n_qubits - 2, -1, -1):
                circuit.append(cirq.CNOT(qubits[i], qubits[i + 1]))

    # Paso 5: definir el observable a medir -> Pauli-Z sobre el qubit 0 (<Z_0> devuelve un valor en [-1, +1])
    # A diferencia de Qiskit ("IIIZ"), en Cirq se indica directamente el objeto qubit: cirq.Z(qubits[0])
    obs = cirq.Z(qubits[0])
    return circuit, qubits, x_syms, w_syms, obs


TRAIN_PRECISION = 0.015625


class CirqQNN:
    """Equivalente en Cirq a EstimatorQNN + ParamShiftEstimatorGradient.

    Encapsula:
    - El circuito simbolico en Cirq.
    - cirq.Simulator(): simulador exacto de vector de estado en CPU.
    - forward(): sustituye x y theta con ParamResolver y calcula el valor esperado <Z_0>.
    - backward_weights(): calcula gradientes exactos con la regla parameter-shift (+/- pi/2).
    """

    def __init__(self, n_qubits: int, reps: int, entanglement: bool = True,
                 precision: float = TRAIN_PRECISION, seed: int = 42):
        self.circuit, self.qubits, self.x_syms, self.w_syms, self.obs = build_circuit(
            n_qubits, reps, entanglement
        )
        self.n_qubits = n_qubits
        self.num_weights = len(self.w_syms)
        self.precision = precision
        # Simulador exacto de Cirq (calcula el estado cuantico completo |psi> de 2^4 = 16 amplitudes)
        self.sim = cirq.Simulator(seed=seed)
        self.rng = np.random.default_rng(seed)

    def _eval_batch_exact(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Evalua <Z_0> para cada fila de X sustituyendo los simbolos SymPy via ParamResolver."""
        X = np.atleast_2d(X)
        w = np.asarray(weights, dtype=np.float64)
        out = np.empty(len(X), dtype=np.float64)
        # Diccionario base con los 12 pesos cuanticos actuales {theta_0: val, ..., theta_11: val}
        base_w = {sym: float(val) for sym, val in zip(self.w_syms, w)}
        for idx, row in enumerate(X):
            params = dict(base_w)
            # Agregar los 4 angulos de entrada {x_0: val, ..., x_3: val} del modulo actual
            for sym, val in zip(self.x_syms, row):
                params[sym] = float(val)
            # ParamResolver reemplaza cada simbolo SymPy por su valor numerico antes de simular
            ev = self.sim.simulate_expectation_values(
                self.circuit, observables=[self.obs], param_resolver=cirq.ParamResolver(params)
            )[0]
            out[idx] = float(np.real(ev))
        return out

    def forward(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Pasada hacia adelante: devuelve <Z_0> (con ruido gaussiano opcional si precision > 0)."""
        ev = self._eval_batch_exact(X, weights)
        if self.precision > 0.0:
            ev = np.clip(ev + self.rng.normal(0.0, self.precision, size=ev.shape), -1.0, 1.0)
        return ev[:, None]

    def backward_weights(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Regla Parameter-Shift: d<Z_0>/d(theta_j) = 0.5 * [f(theta_j + pi/2) - f(theta_j - pi/2)].

        Esta regla permite calcular derivadas exactas de compuertas cuanticas Ry evaluando el
        mismo circuito dos veces por parametro, sin necesitar diferenciacion simbolica interna.
        """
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
    """Puente manual entre Cirq (NumPy) y PyTorch (autograd).

    Cirq no tiene conector oficial para PyTorch (su conector oficial es TensorFlow Quantum),
    por lo que esta clase le ensena a PyTorch como hacer forward() y backward() sobre CirqQNN.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, qnn: CirqQNN):
        # 1. Convertir tensores de PyTorch a arreglos NumPy para pasarlos a Cirq
        x_np = x.detach().cpu().numpy().astype(np.float64)
        w_np = weight.detach().cpu().numpy().astype(np.float64)
        ctx.qnn = qnn
        ctx.save_for_backward(x, weight)
        # 2. Ejecutar simulacion en Cirq y devolver resultado como tensor PyTorch
        out_np = qnn.forward(x_np, w_np)
        return torch.tensor(out_np, dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # 3. Al llamar loss.backward(), PyTorch invoca este metodo para obtener dL/d(weight)
        x, weight = ctx.saved_tensors
        x_np = x.detach().cpu().numpy().astype(np.float64)
        w_np = weight.detach().cpu().numpy().astype(np.float64)
        dq_dw = ctx.qnn.backward_weights(x_np, w_np)  # Regla parameter-shift en Cirq: (B, 12)
        g_out = grad_output.detach().cpu().numpy().reshape(-1)  # Regla de la cadena desde la cabeza clasica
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
