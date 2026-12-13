\
\
\
\
\
\
\
\
\
\
\
\
\


import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, SparsePauliOp

SEED = 42
rng = np.random.default_rng(SEED)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, "figuras_nisq")
os.makedirs(FIG_DIR, exist_ok=True)

NUM_QUBITS = 4


def generate_surface_image(label: int, defect_type: str, size: int = 32, local_rng=None):
    if local_rng is None:
        local_rng = rng
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) / size
    base = 0.55 + 0.14 * np.sin(2 * np.pi * (xx * 0.7 + yy * 0.3 + local_rng.uniform(0, 1)))
    brushed = 0.06 * np.sin(2 * np.pi * size * yy * 0.45 + local_rng.uniform(0, 2 * np.pi))
    noise = local_rng.normal(0.0, 0.08, size=(size, size))
    img = base + brushed + noise

    if local_rng.random() < 0.30:
        bx, by = local_rng.integers(5, size - 5, size=2)
        yy_b, xx_b = np.mgrid[0:size, 0:size]
        img += -local_rng.uniform(0.07, 0.14) * np.exp(-(((xx_b - bx) ** 2 + (yy_b - by) ** 2) / 4.5))

    if label == 1:
        if defect_type == "rayadura":
            x0, y0 = local_rng.integers(5, size - 5, size=2)
            angle = local_rng.uniform(0, np.pi)
            length = local_rng.uniform(9, 18)
            intensity = local_rng.uniform(-0.30, -0.18)
            for t in np.linspace(-length / 2, length / 2, 50):
                px = int(round(x0 + t * np.cos(angle)))
                py = int(round(y0 + t * np.sin(angle)))
                if 0 <= px < size and 0 <= py < size:
                    img[py, px] += intensity
                    if py + 1 < size:
                        img[py + 1, px] += intensity * 0.35
        elif defect_type == "inclusion":
            cx, cy = local_rng.integers(6, size - 6, size=2)
            rx = local_rng.uniform(1.6, 3.0)
            ry = local_rng.uniform(1.6, 3.0)
            yy_p, xx_p = np.mgrid[0:size, 0:size]
            dist = ((xx_p - cx) / rx) ** 2 + ((yy_p - cy) / ry) ** 2
            img += -local_rng.uniform(0.24, 0.36) * np.exp(-1.6 * dist)
        elif defect_type == "grieta":
            px = float(local_rng.integers(6, size - 6))
            py = float(local_rng.integers(6, size - 6))
            angle = local_rng.uniform(0, 2 * np.pi)
            steps = local_rng.integers(10, 17)
            intensity = local_rng.uniform(-0.30, -0.18)
            for _ in range(steps):
                angle += local_rng.normal(0, 0.45)
                px = np.clip(px + 1.1 * np.cos(angle), 1, size - 2)
                py = np.clip(py + 1.1 * np.sin(angle), 1, size - 2)
                ix, iy = int(round(px)), int(round(py))
                img[iy, ix] += intensity
                img[iy, min(ix + 1, size - 1)] += intensity * 0.30

    return np.clip(img, 0.0, 1.0)


def create_dataset(n_samples: int = 360, defect_ratio: float = 0.35):
    n_def = int(n_samples * defect_ratio)
    n_ok = n_samples - n_def
    defect_types = ["rayadura", "inclusion", "grieta"]

    images, labels, subtypes = [], [], []
    for _ in range(n_ok):
        images.append(generate_surface_image(0, "sana"))
        labels.append(0)
        subtypes.append("sana")
    for i in range(n_def):
        dt = defect_types[i % len(defect_types)]
        images.append(generate_surface_image(1, dt))
        labels.append(1)
        subtypes.append(dt)

    images = np.array(images, dtype=np.float64)
    labels = np.array(labels, dtype=np.int64)
    subtypes = np.array(subtypes)

    idx_ok = np.where(labels == 0)[0]
    idx_def = np.where(labels == 1)[0]
    rng.shuffle(idx_ok)
    rng.shuffle(idx_def)

    s_ok, s_def = int(0.75 * len(idx_ok)), int(0.75 * len(idx_def))
    tr_idx = np.concatenate([idx_ok[:s_ok], idx_def[:s_def]])
    te_idx = np.concatenate([idx_ok[s_ok:], idx_def[s_def:]])
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)

    return (
        images[tr_idx], labels[tr_idx], subtypes[tr_idx],
        images[te_idx], labels[te_idx], subtypes[te_idx],
    )


def downsample_to_4x4(img: np.ndarray) -> np.ndarray:

    return img.reshape(4, 8, 4, 8).mean(axis=(1, 3))


def extract_downsampled_features(images: np.ndarray) -> np.ndarray:

    return np.array([downsample_to_4x4(img).flatten() for img in images], dtype=np.float64)


def conv2d_valid(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    H, W = img.shape
    out = np.zeros((H - kh + 1, W - kw + 1), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * img[i:H - kh + 1 + i, j:W - kw + 1 + j]
    return out


KERNELS = [
    np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64),
    np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64),
    np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64),
    np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=np.float64),
]


def extract_cnn_features(images: np.ndarray) -> np.ndarray:
    feats = []
    for img in images:
        f = []
        for k in KERNELS:
            fmap = np.abs(conv2d_valid(img, k))
            f.extend([np.max(fmap), np.percentile(fmap, 95), np.std(fmap)])
        feats.append(f)
    return np.array(feats, dtype=np.float64)


def build_qiskit_pqc(num_qubits: int = NUM_QUBITS, reps: int = 1):
    x_params = ParameterVector("x", num_qubits)
    theta_params = ParameterVector("theta", reps * 2 * num_qubits)
    qc = QuantumCircuit(num_qubits)
    for i in range(num_qubits):
        qc.ry(x_params[i], i)
    qc.barrier()
    idx = 0
    for _ in range(reps):
        for i in range(num_qubits):
            qc.ry(theta_params[idx], i)
            idx += 1
        for i in range(num_qubits):
            qc.rz(theta_params[idx], i)
            idx += 1
        for i in range(num_qubits):
            qc.cz(i, (i + 1) % num_qubits)
        qc.barrier()
    observables = [
        SparsePauliOp.from_list([("I" * (num_qubits - 1 - i) + "Z" + "I" * i, 1.0)])
        for i in range(num_qubits)
    ]
    return qc, x_params, theta_params, observables


def qiskit_exact_expectations(qc, x_params, theta_params, observables, z_vec, theta_vec):
    bind = {x_params[i]: float(z_vec[i]) for i in range(len(z_vec))}
    for j in range(len(theta_vec)):
        bind[theta_params[j]] = float(theta_vec[j])
    sv = Statevector.from_instruction(qc.assign_parameters(bind))
    return np.array([np.real(sv.expectation_value(obs)) for obs in observables], dtype=np.float64)


_STATE_INDICES = np.arange(1 << NUM_QUBITS)
_Z_SIGNS = np.array([np.where((_STATE_INDICES >> i) & 1, -1.0, 1.0) for i in range(NUM_QUBITS)])
_CZ_PHASE = np.ones(1 << NUM_QUBITS, dtype=np.complex128)
for _a, _b in [(i, (i + 1) % NUM_QUBITS) for i in range(NUM_QUBITS)]:
    _mask = (((_STATE_INDICES >> _a) & 1) & ((_STATE_INDICES >> _b) & 1)).astype(bool)
    _CZ_PHASE[_mask] *= -1.0


def _apply_ry_batch(states, angles, qubit):
    B = states.shape[0]
    s = states.reshape(B, 1 << (NUM_QUBITS - 1 - qubit), 2, 1 << qubit)
    c = np.cos(angles / 2.0)[:, None, None]
    sn = np.sin(angles / 2.0)[:, None, None]
    out = np.empty_like(s)
    out[:, :, 0, :] = c * s[:, :, 0, :] - sn * s[:, :, 1, :]
    out[:, :, 1, :] = sn * s[:, :, 0, :] + c * s[:, :, 1, :]
    return out.reshape(B, 1 << NUM_QUBITS)


def _apply_rz_batch(states, angles, qubit):
    B = states.shape[0]
    s = states.reshape(B, 1 << (NUM_QUBITS - 1 - qubit), 2, 1 << qubit)
    out = np.empty_like(s)
    out[:, :, 0, :] = np.exp(-0.5j * angles)[:, None, None] * s[:, :, 0, :]
    out[:, :, 1, :] = np.exp(0.5j * angles)[:, None, None] * s[:, :, 1, :]
    return out.reshape(B, 1 << NUM_QUBITS)


def pqc_forward_batch(Z_batch: np.ndarray, theta: np.ndarray, reps: int) -> np.ndarray:
    B = Z_batch.shape[0]
    states = np.zeros((B, 1 << NUM_QUBITS), dtype=np.complex128)
    states[:, 0] = 1.0
    for i in range(NUM_QUBITS):
        states = _apply_ry_batch(states, Z_batch[:, i], i)
    idx = 0
    for _ in range(reps):
        for i in range(NUM_QUBITS):
            states = _apply_ry_batch(states, np.full(B, theta[idx]), i)
            idx += 1
        for i in range(NUM_QUBITS):
            states = _apply_rz_batch(states, np.full(B, theta[idx]), i)
            idx += 1
        states = states * _CZ_PHASE[None, :]
    probs = np.abs(states) ** 2
    return probs @ _Z_SIGNS.T


def apply_nisq_channel(q_ideal: np.ndarray, p_gate_err: float, reps: int, shots: int, local_rng):
\
\
\
\
\

    if p_gate_err <= 0.0:
        return q_ideal

    survival = ((1.0 - p_gate_err) ** (1.2 * reps)) * (1.0 - 0.5 * p_gate_err)
    q_att = survival * q_ideal
    p_zero = np.clip(0.5 * (1.0 + q_att), 0.0, 1.0)
    counts_zero = local_rng.binomial(shots, p_zero)
    return 2.0 * (counts_zero / shots) - 1.0


def pqc_parameter_shift_grads(Z_batch, theta, dL_dq, reps):
    shift = np.pi / 2.0
    grad_theta = np.zeros_like(theta)
    for j in range(len(theta)):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += shift
        tm[j] -= shift
        dq_dt = 0.5 * (pqc_forward_batch(Z_batch, tp, reps) - pqc_forward_batch(Z_batch, tm, reps))
        grad_theta[j] = np.sum(dL_dq * dq_dt)

    grad_Z = np.zeros_like(Z_batch)
    for i in range(Z_batch.shape[1]):
        Zp, Zm = Z_batch.copy(), Z_batch.copy()
        Zp[:, i] += shift
        Zm[:, i] -= shift
        dq_dz = 0.5 * (pqc_forward_batch(Zp, theta, reps) - pqc_forward_batch(Zm, theta, reps))
        grad_Z[:, i] = np.sum(dL_dq * dq_dz, axis=1)
    return grad_Z, grad_theta


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    order = np.argsort(-y_prob)
    y_s = y_true[order]
    n_pos = max(int(np.sum(y_true == 1)), 1)
    n_neg = max(int(np.sum(y_true == 0)), 1)
    tps = np.cumsum(y_s == 1)
    fps = np.cumsum(y_s == 0)
    roc_auc = float(np.trapezoid(np.concatenate([[0.0], tps / n_pos]), np.concatenate([[0.0], fps / n_neg])))
    pr_auc = float(np.trapezoid(np.concatenate([[1.0], tps / np.maximum(tps + fps, 1)]), np.concatenate([[0.0], tps / n_pos])))
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


class AdamOptimizer:
    def __init__(self, shapes, lr=0.035):
        self.lr = lr
        self.t = 0
        self.m = [np.zeros(s) for s in shapes]
        self.v = [np.zeros(s) for s in shapes]

    def step(self, params, grads):
        self.t += 1
        out = []
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * (g ** 2)
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            out.append(p - self.lr * mh / (np.sqrt(vh) + 1e-8))
        return out


def train_hqcnn(X_tr, y_tr, reps=1, epochs=35, batch_size=32, lr=0.035, alpha_pos=1.8, noise_aware_p=0.0, seed_offset=1):
    local_rng = np.random.default_rng(SEED + seed_offset)
    D_in = X_tr.shape[1]
    W_enc = local_rng.normal(0, 0.35, size=(D_in, NUM_QUBITS))
    b_enc = np.zeros(NUM_QUBITS)
    theta = local_rng.uniform(-np.pi, np.pi, size=(reps * 2 * NUM_QUBITS,))
    u = local_rng.normal(0, 0.5, size=(NUM_QUBITS,))
    b_out = np.array([0.0])

    opt = AdamOptimizer([W_enc.shape, b_enc.shape, theta.shape, u.shape, b_out.shape], lr=lr)
    t0 = time.perf_counter()

    for _ in range(epochs):
        perm = local_rng.permutation(len(X_tr))
        for start in range(0, len(X_tr), batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X_tr[idx], y_tr[idx]
            B = len(xb)

            h = xb @ W_enc + b_enc
            th = np.tanh(h)
            z = np.pi * th


            if noise_aware_p > 0.0:
                p_sample = local_rng.uniform(0.0, noise_aware_p)
                z_noisy = z + local_rng.normal(0.0, 0.12 * p_sample, size=z.shape)
                q_ideal = pqc_forward_batch(z_noisy, theta, reps)
                q = apply_nisq_channel(q_ideal, p_sample, reps, shots=512, local_rng=local_rng)
            else:
                q = pqc_forward_batch(z, theta, reps)

            logits = q @ u + b_out[0]
            probs = sigmoid(logits)
            weights = np.where(yb == 1, alpha_pos, 1.0)
            dL_dlogit = (weights * (probs - yb)) / B

            grad_u = q.T @ dL_dlogit
            grad_b_out = np.array([np.sum(dL_dlogit)])
            dL_dq = dL_dlogit[:, None] * u[None, :]

            grad_z, grad_theta = pqc_parameter_shift_grads(z, theta, dL_dq, reps)
            dL_dh = grad_z * np.pi * (1.0 - th ** 2)
            grad_W_enc = xb.T @ dL_dh
            grad_b_enc = np.sum(dL_dh, axis=0)

            W_enc, b_enc, theta, u, b_out = opt.step(
                [W_enc, b_enc, theta, u, b_out],
                [grad_W_enc, grad_b_enc, grad_theta, grad_u, grad_b_out],
            )

    elapsed = time.perf_counter() - t0
    return {"W_enc": W_enc, "b_enc": b_enc, "theta": theta, "u": u, "b_out": b_out, "reps": reps}, elapsed


def evaluate_model(params, X_te, y_te, p_noise=0.0, shots=1024, n_trials=5):

    z_te = np.pi * np.tanh(X_te @ params["W_enc"] + params["b_enc"])
    q_ideal = pqc_forward_batch(z_te, params["theta"], params["reps"])
    if p_noise <= 0.0:
        probs = sigmoid(q_ideal @ params["u"] + params["b_out"][0])
        return compute_metrics(y_te, probs)

    trial_metrics = []
    eval_rng = np.random.default_rng(SEED + 500 + int(p_noise * 1000))
    for _ in range(n_trials):
        q_n = apply_nisq_channel(q_ideal, p_noise, params["reps"], shots, eval_rng)
        probs = sigmoid(q_n @ params["u"] + params["b_out"][0])
        trial_metrics.append(compute_metrics(y_te, probs))

    avg = {}
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        avg[k] = float(np.mean([m[k] for m in trial_metrics]))
    avg["confusion_matrix"] = trial_metrics[0]["confusion_matrix"]
    return avg


def save_plots(imgs_te, st_te, m_down, m_hq_L1, noise_levels, sweep_L1, sweep_L3, sweep_NAT, qc_L1, cm_down, cm_L3_15, cm_NAT_15):

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.4]})
    idx_crack = np.where(st_te == "grieta")[0][0]
    img_orig = imgs_te[idx_crack]
    img_4x4 = downsample_to_4x4(img_orig)

    axes[0].imshow(img_orig, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original 32x32\n(Microgrieta visible)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(img_4x4, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title("Downsampling 4x4 (Cap. 15)\n(Defecto destruido)", fontsize=10, fontweight="bold", color="#c0504d")
    axes[1].axis("off")

    names = ["Accuracy", "Precision", "Recall", "F1-Score", "PR-AUC"]
    keys = ["accuracy", "precision", "recall", "f1", "pr_auc"]
    x = np.arange(len(names))
    w = 0.34
    axes[2].bar(x - w / 2, [m_down[k] for k in keys], w, label="Downsampling 4x4 -> PQC", color="#c0504d")
    axes[2].bar(x + w / 2, [m_hq_L1[k] for k in keys], w, label="H-QCNN (CNN 32x32 -> 4 qubits)", color="#1f4e79")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, fontsize=8.5)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_ylabel("Puntaje")
    axes[2].set_title("Impacto de la Escasez de Qubits", fontsize=10, fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_problema_qubits_downsampling.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


    fig_qc = qc_L1.draw(output="mpl", fold=-1)
    fig_qc.savefig(os.path.join(FIG_DIR, "fig2_circuito_qiskit_nisq.png"), dpi=200, bbox_inches="tight")
    plt.close(fig_qc)


    pct = [p * 100 for p in noise_levels]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    ax1.plot(pct, [m["f1"] for m in sweep_NAT], "o-", color="#2e8b57", linewidth=2.4, label="H-QCNN L=1 + Noise-Aware (NAT)")
    ax1.plot(pct, [m["f1"] for m in sweep_L1], "s--", color="#1f4e79", linewidth=2.0, label="H-QCNN L=1 (Poco profundo)")
    ax1.plot(pct, [m["f1"] for m in sweep_L3], "^:", color="#c0504d", linewidth=2.0, label="H-QCNN L=3 (Profundo)")
    ax1.set_title("Degradacion de F1-Score ante Ruido NISQ", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Tasa de error por compuerta p (%) [1024 shots]")
    ax1.set_ylabel("F1-Score (promedio 5 ejecuciones)")
    ax1.set_ylim(0.55, 0.95)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.plot(pct, [m["recall"] for m in sweep_NAT], "o-", color="#2e8b57", linewidth=2.4, label="H-QCNN L=1 + Noise-Aware (NAT)")
    ax2.plot(pct, [m["recall"] for m in sweep_L1], "s--", color="#1f4e79", linewidth=2.0, label="H-QCNN L=1 (Poco profundo)")
    ax2.plot(pct, [m["recall"] for m in sweep_L3], "^:", color="#c0504d", linewidth=2.0, label="H-QCNN L=3 (Profundo)")
    ax2.set_title("Degradacion de Recall (Defectos) ante Ruido NISQ", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Tasa de error por compuerta p (%) [1024 shots]")
    ax2.set_ylabel("Recall de clase defectuosa")
    ax2.set_ylim(0.55, 0.98)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_curva_ruido_nisq_profundidad.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    cms = [
        (cm_down, "Downsampling 4x4 -> PQC\n(Sin ruido)"),
        (cm_L3_15, "H-QCNN Profundo (L=3)\nRuido NISQ p=15%"),
        (cm_NAT_15, "H-QCNN Poco Profundo + NAT\nRuido NISQ p=15%"),
    ]
    for ax, (cm, title) in zip(axes, cms):
        arr = np.array(cm)
        ax.imshow(arr, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: Sana", "Pred: Defecto"], fontsize=8.5)
        ax.set_yticklabels(["Real: Sana", "Real: Defecto"], fontsize=8.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        for i in range(2):
            for j in range(2):
                c = "white" if arr[i, j] > arr.max() / 2 else "black"
                ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=c, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_matrices_confusion_nisq.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    print("1) Generando dataset de defectos superficiales (360 imagenes 32x32)...")
    imgs_tr, y_tr, st_tr, imgs_te, y_te, st_te = create_dataset(360, 0.35)


    Xd_tr_raw = extract_downsampled_features(imgs_tr)
    Xd_te_raw = extract_downsampled_features(imgs_te)
    mu_d, sd_d = Xd_tr_raw.mean(axis=0), Xd_tr_raw.std(axis=0) + 1e-8
    Xd_tr, Xd_te = (Xd_tr_raw - mu_d) / sd_d, (Xd_te_raw - mu_d) / sd_d


    Xc_tr_raw = extract_cnn_features(imgs_tr)
    Xc_te_raw = extract_cnn_features(imgs_te)
    mu_c, sd_c = Xc_tr_raw.mean(axis=0), Xc_tr_raw.std(axis=0) + 1e-8
    Xc_tr, Xc_te = (Xc_tr_raw - mu_c) / sd_c, (Xc_te_raw - mu_c) / sd_c


    qc_L1, xp, tp, obs = build_qiskit_pqc(NUM_QUBITS, reps=1)
    z_chk = rng.uniform(-np.pi, np.pi, size=(1, NUM_QUBITS))
    t_chk = rng.uniform(-np.pi, np.pi, size=(2 * NUM_QUBITS,))
    err_qiskit = float(np.max(np.abs(qiskit_exact_expectations(qc_L1, xp, tp, obs, z_chk[0], t_chk) - pqc_forward_batch(z_chk, t_chk, 1)[0])))
    print(f"2) Verificacion exacta Qiskit 2.6.2 Statevector: error max = {err_qiskit:.2e}")
    assert err_qiskit < 1e-12

    print("3) Experimento A: Entrenando Downsampling 4x4 -> PQC (L=1)...")
    p_down, t_down = train_hqcnn(Xd_tr, y_tr, reps=1, epochs=35, seed_offset=10)
    m_down = evaluate_model(p_down, Xd_te, y_te, p_noise=0.0)

    print("4) Experimento B: Entrenando H-QCNN poco profundo (L=1) y profundo (L=3)...")
    p_L1, t_L1 = train_hqcnn(Xc_tr, y_tr, reps=1, epochs=35, seed_offset=1)
    p_L3, t_L3 = train_hqcnn(Xc_tr, y_tr, reps=3, epochs=35, seed_offset=2)

    print("5) Experimento C: Entrenando H-QCNN poco profundo (L=1) con Noise-Aware Training (NAT)...")
    p_NAT, t_NAT = train_hqcnn(Xc_tr, y_tr, reps=1, epochs=35, noise_aware_p=0.18, seed_offset=1)

    noise_levels = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
    sweep_L1, sweep_L3, sweep_NAT = [], [], []
    for p_err in noise_levels:
        sweep_L1.append(evaluate_model(p_L1, Xc_te, y_te, p_noise=p_err, shots=1024))
        sweep_L3.append(evaluate_model(p_L3, Xc_te, y_te, p_noise=p_err, shots=1024))
        sweep_NAT.append(evaluate_model(p_NAT, Xc_te, y_te, p_noise=p_err, shots=1024))

    print("6) Generando graficos...")
    save_plots(
        imgs_te, st_te, m_down, sweep_L1[0],
        noise_levels, sweep_L1, sweep_L3, sweep_NAT,
        qc_L1,
        m_down["confusion_matrix"],
        sweep_L3[4]["confusion_matrix"],
        sweep_NAT[4]["confusion_matrix"],
    )

    results = {
        "qiskit_verification_error": err_qiskit,
        "dataset": {"total": 360, "train": len(y_tr), "test": len(y_te), "test_defects": int(y_te.sum())},
        "exp_A_downsampling_4x4": m_down,
        "exp_A_hqcnn_L1_ideal": sweep_L1[0],
        "noise_levels": noise_levels,
        "sweep_L1": sweep_L1,
        "sweep_L3": sweep_L3,
        "sweep_NAT": sweep_NAT,
        "train_times_s": {"downsampling": round(t_down, 2), "L1": round(t_L1, 2), "L3": round(t_L3, 2), "NAT": round(t_NAT, 2)},
    }
    with open(os.path.join(OUT_DIR, "resultados_nisq.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=== RESUMEN EXPERIMENTOS (PRIMER PROBLEMA CAP. 15) ===")
    print(f"Exp A - Downsampling 4x4 -> PQC : Acc={m_down['accuracy']:.3f}, Rec={m_down['recall']:.3f}, F1={m_down['f1']:.3f}, PR-AUC={m_down['pr_auc']:.3f}")
    print(f"Exp A - H-QCNN (CNN -> 4 qubits): Acc={sweep_L1[0]['accuracy']:.3f}, Rec={sweep_L1[0]['recall']:.3f}, F1={sweep_L1[0]['f1']:.3f}, PR-AUC={sweep_L1[0]['pr_auc']:.3f}")
    print("\nBarrido de Ruido NISQ (F1-Score / Recall):")
    for p, m1, m3, mn in zip(noise_levels, sweep_L1, sweep_L3, sweep_NAT):
        print(f"  p={int(p*100):2d}% | L=1: F1={m1['f1']:.3f} Rec={m1['recall']:.3f} | L=3: F1={m3['f1']:.3f} Rec={m3['recall']:.3f} | NAT: F1={mn['f1']:.3f} Rec={mn['recall']:.3f}")


if __name__ == "__main__":
    main()
