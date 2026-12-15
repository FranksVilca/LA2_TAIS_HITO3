"""Figuras que no dependen de los resultados: circuito cuantico y pipeline.

  python -m src.figures
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .models import build_circuit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")


def fig_circuit():
    qc, *_ = build_circuit(4, 2, True)
    fig = qc.draw("mpl", style="bw", fold=-1)
    fig.savefig(os.path.join(FIG, "fig2_circuit.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig2_circuit.svg"), bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(FIG, "fig2_circuit.txt"), "w", encoding="utf-8") as fh:
        fh.write(str(qc.draw("text", fold=-1)))


def fig_pipeline():
    """Pipeline en serpentina de 2 columnas (cabe en una columna IEEE)."""
    steps = [
        ("NASA MDP D''\nCM1, PC1, KC1", "#e0e0e0"),
        ("CV estratificada\n5 folds", "#e0e0e0"),
        ("log1p +\nStandardScaler", "#cfe2f3"),
        ("PCA → k\ncomponentes", "#cfe2f3"),
        ("MinMax a [0, π]\n(solo híbrido)", "#d9d2e9"),
        ("Codificación RY +\nreal_amplitudes (L)", "#d9d2e9"),
        ("⟨Z₀⟩ con EstimatorQNN\n→ TorchConnector", "#d9d2e9"),
        ("Lineal 1→1 + sigmoide\n(BCE ponderada, Adam)", "#d9d2e9"),
    ]
    W, H, GX, GY = 1.5, 0.62, 0.45, 0.32
    nrow = len(steps) // 2
    fig, ax = plt.subplots(figsize=(3.45, 3.3))
    ax.set_xlim(0, 2 * W + GX + 0.1)
    ax.set_ylim(-0.75, nrow * (H + GY))
    ax.axis("off")
    pos = []
    for i, (txt, c) in enumerate(steps):
        row, col = divmod(i, 2)
        if row % 2 == 1:
            col = 1 - col
        x = 0.05 + col * (W + GX)
        y = (nrow - 1 - row) * (H + GY)
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02", fc=c, ec="black", lw=0.6))
        ax.text(x + W / 2, y + H / 2, txt, ha="center", va="center", fontsize=6.3)
        pos.append((x, y))
    for i in range(len(steps) - 1):
        (x0, y0), (x1, y1) = pos[i], pos[i + 1]
        if y0 == y1:
            xa, xb = (x0 + W + 0.02, x1 - 0.02) if x1 > x0 else (x0 - 0.02, x1 + W + 0.02)
            a = FancyArrowPatch((xa, y0 + H / 2), (xb, y1 + H / 2), arrowstyle="->", mutation_scale=8, lw=0.7)
        else:
            a = FancyArrowPatch((x0 + W / 2, y0 - 0.02), (x1 + W / 2, y1 + H + 0.02), arrowstyle="->",
                                mutation_scale=8, lw=0.7)
        ax.add_patch(a)
    ax.text(0.05, -0.12, "Comparación (misma entrada PCA-k estandarizada): MLP con la misma\n"
            "BCE ponderada y Adam; regresión logística. RF: todas las métricas.\n"
            "Métricas: MCC, F1, AUC, recall y balanced accuracy.", fontsize=5.8, style="italic", va="top")
    fig.savefig(os.path.join(FIG, "fig1_pipeline.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig1_pipeline.svg"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_circuit()
    fig_pipeline()
    print("figuras en", FIG)
