"""Metricas, agregacion de resultados, pruebas estadisticas y figuras.

  python -m src.evaluate        # lee results/raw/*.csv y genera tablas y figuras
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
METRICS = ["MCC", "F1", "AUC", "Recall", "BalAcc"]
MODEL_LABEL = {"H": "Híbrido (Cirq)", "M": "MLP clásico", "LR": "Reg. logística",
               "RF": "Random Forest", "H-noEnt": "Híbrido sin entrelaz."}
ORDER = ["H", "M", "LR", "RF", "H-noEnt"]


def compute_metrics(y, p, thr: float = 0.5) -> dict:
    yh = (np.asarray(p) >= thr).astype(int)
    return dict(MCC=matthews_corrcoef(y, yh), F1=f1_score(y, yh, zero_division=0),
                AUC=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                Recall=recall_score(y, yh, zero_division=0),
                BalAcc=balanced_accuracy_score(y, yh),
                Precision=precision_score(y, yh, zero_division=0),
                Accuracy=accuracy_score(y, yh))


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def cliffs_magnitude(d: float) -> str:   # umbrales de Romano et al. (2006)
    d = abs(d)
    return "despreciable" if d < 0.147 else "pequeño" if d < 0.33 else "mediano" if d < 0.474 else "grande"


def load_raw(prefix: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(RES, "raw", f"{prefix}_*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def load_hist(prefix: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(RES, "history", f"{prefix}_*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def mean_sd(s: pd.Series) -> str:
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}"


# --------------------------------------------------------------------------- #
def table_main(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, m), g in df.groupby(["dataset", "model"]):
        r = dict(Dataset=ds, Modelo=MODEL_LABEL.get(m, m), _o=ORDER.index(m))
        for k in METRICS:
            r[k] = mean_sd(g[k])
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(["Dataset", "_o"]).drop(columns="_o")
    return t


def table_cost(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, m), g in df.groupby(["dataset", "model"]):
        rows.append(dict(Dataset=ds, Modelo=MODEL_LABEL.get(m, m), _o=ORDER.index(m),
                         Parametros=int(g.n_params.median()),
                         **{"Entrenamiento por fold (s)": mean_sd(g.train_secs),
                            "Inferencia por 100 muestras (s)": f"{g.infer_secs_per100.mean():.4f}"}))
    return pd.DataFrame(rows).sort_values(["Dataset", "_o"]).drop(columns="_o")


def stats_tests(df: pd.DataFrame, group_cols=("dataset",), pairs=(("H", "M"), ("H", "LR"), ("H", "RF"))):
    from scipy.stats import wilcoxon
    rows = []
    for key, g in df.groupby(list(group_cols)):
        piv = {m: g[g.model == m].sort_values(["seed", "fold"]) for m in g.model.unique()}
        for a, b in pairs:
            if a not in piv or b not in piv:
                continue
            for met in ["MCC", "F1", "AUC", "Recall"]:
                x, y = piv[a][met].values, piv[b][met].values
                n = len(x)
                try:
                    p = wilcoxon(x, y, zero_method="zsplit").pvalue if np.any(x != y) else 1.0
                except ValueError:
                    p = np.nan
                d = cliffs_delta(x, y)
                rows.append(dict(Grupo=key if isinstance(key, str) else key[0],
                                 Comparacion=f"{a} vs {b}", Metrica=met, n=n,
                                 Mediana_dif=float(np.median(x - y)), p_valor=p,
                                 Significativo=bool(p < 0.05) if not np.isnan(p) else False,
                                 Cliff_delta=d, Magnitud=cliffs_magnitude(d)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight", "font.size": 7.5})
    return plt


COLORS = {"H": "#6a3d9a", "M": "#1f78b4", "LR": "#33a02c", "RF": "#ff7f00", "H-noEnt": "#cab2d6"}


def fig_bars(df: pd.DataFrame, out: str):
    plt = _plt()
    dsets = sorted(df.dataset.unique())
    models = [m for m in ORDER if m in df.model.unique()]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.2))
    w = 0.8 / len(models)
    for ax, met in zip(axes, ["MCC", "F1"]):
        for i, m in enumerate(models):
            g = df[df.model == m].groupby("dataset")[met]
            mu, sd = g.mean().reindex(dsets), g.std(ddof=1).reindex(dsets)
            ax.bar(np.arange(len(dsets)) + (i - (len(models) - 1) / 2) * w, mu, w, yerr=sd,
                   capsize=2, color=COLORS[m], label=MODEL_LABEL[m], error_kw=dict(lw=0.7))
        ax.set_xticks(range(len(dsets)), dsets)
        ax.set_ylabel(met)
        ax.axhline(0, color="k", lw=0.5)
        
    axes[0].legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.25))
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}")
    plt.close(fig)


def fig_folds(df: pd.DataFrame, out: str):
    """MCC de cada fold (puntos) y media (linea) por modelo y dataset."""
    plt = _plt()
    dsets = sorted(df.dataset.unique())
    models = [m for m in ORDER if m in df.model.unique()]
    fig, axes = plt.subplots(1, len(dsets), figsize=(3.45, 2.0), sharey=True)
    rng = np.random.default_rng(0)
    for ax, ds in zip(np.atleast_1d(axes), dsets):
        for i, m in enumerate(models):
            v = df[(df.dataset == ds) & (df.model == m)].MCC.values
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=9, color=COLORS[m], alpha=0.8, lw=0)
            ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color="k", lw=1)
        short = {"H": "Híb.", "M": "MLP", "LR": "RegLog", "RF": "RF", "H-noEnt": "Híb.-sE"}
        ax.set_xticks(range(len(models)), [short[m] for m in models], rotation=45)
        ax.set_title(ds)
        ax.axhline(0, color="#999", lw=0.5)
    np.atleast_1d(axes)[0].set_ylabel("MCC por fold")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}")
    plt.close(fig)


def fig_ablation(df: pd.DataFrame, out: str):
    plt = _plt()
    h = df[df.model == "H"].groupby(["k", "L"]).MCC.agg(["mean", "std"]).reset_index()
    ks, Ls = sorted(h.k.unique()), sorted(h.L.unique())
    M = np.full((len(ks), len(Ls)), np.nan)
    S = np.full_like(M, np.nan)
    for _, r in h.iterrows():
        M[ks.index(r.k), Ls.index(r.L)] = r["mean"]
        S[ks.index(r.k), Ls.index(r.L)] = r["std"]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    im = ax.imshow(M, cmap="Purples", vmin=np.nanmin(M) - 0.05, vmax=np.nanmax(M) + 0.05)
    for i in range(len(ks)):
        for j in range(len(Ls)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f}\n±{S[i, j]:.3f}", ha="center", va="center",
                        fontsize=8, color="white" if M[i, j] > np.nanmean(M) else "black")
    ax.set_xticks(range(len(Ls)), [f"L={l}" for l in Ls])
    ax.set_yticks(range(len(ks)), [f"{k} qubits" for k in ks])
    ax.set_title("MCC del híbrido en CM1")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}")
    plt.close(fig)


def fig_loss(hist: pd.DataFrame, out: str):
    plt = _plt()
    dsets = sorted(hist.dataset.unique())
    fig, axes = plt.subplots(1, len(dsets), figsize=(3.45, 1.9), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, dsets):
        for m in ["H", "M"]:
            g = hist[(hist.dataset == ds) & (hist.model == m)].groupby("epoch").loss
            mu, sd = g.mean(), g.std(ddof=1)
            ax.plot(mu.index, mu.values, color=COLORS[m], label=MODEL_LABEL[m])
            ax.fill_between(mu.index, mu - sd, mu + sd, color=COLORS[m], alpha=0.2)
        ax.set_title(ds)
        ax.set_xlabel("Época")
    axes[0].set_ylabel("BCE ponderada")
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}")
    plt.close(fig)


def fig_qgrad(hist: pd.DataFrame, out: str):
    """Magnitud media del gradiente de los pesos cuanticos por epoca (barren plateaus)."""
    plt = _plt()
    h = hist[hist.model == "H"]
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    for (k, L), g in h.groupby(["k", "L"]):
        mu = g.groupby("epoch").qgrad_mean_abs.mean()
        ax.plot(mu.index, mu.values, label=f"{k} qubits, L={L}")
    ax.set_yscale("log")
    ax.set_xlabel("Época")
    ax.set_ylabel("|∂pérdida/∂θ| medio")
    ax.set_ylim(1e-3, 1)
    ax.legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}")
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    tabs = os.path.join(RES, "tables")
    os.makedirs(tabs, exist_ok=True)

    main_df = load_raw("main")
    if not main_df.empty:
        table_main(main_df).to_csv(os.path.join(tabs, "main_results.csv"), index=False)
        table_cost(main_df).to_csv(os.path.join(tabs, "cost.csv"), index=False)
        stats_tests(main_df).to_csv(os.path.join(tabs, "wilcoxon_main.csv"), index=False)
        fig_bars(main_df, os.path.join(FIG, "fig3_mcc_f1"))
        fig_folds(main_df, os.path.join(FIG, "fig3b_folds"))
        hist = load_hist("main")
        if not hist.empty:
            fig_loss(hist, os.path.join(FIG, "fig5_loss"))
        print(table_main(main_df).to_string(index=False))
        print(table_cost(main_df).to_string(index=False))

    seeds_df = load_raw("seeds")
    if not seeds_df.empty and not main_df.empty:
        cm1 = pd.concat([main_df[main_df.dataset == "CM1"], seeds_df], ignore_index=True)
        cm1.to_csv(os.path.join(tabs, "cm1_3seeds_raw.csv"), index=False)
        table_main(cm1).to_csv(os.path.join(tabs, "cm1_3seeds_results.csv"), index=False)
        st = stats_tests(cm1)
        st.to_csv(os.path.join(tabs, "wilcoxon_cm1_3seeds.csv"), index=False)
        print(st[st.Metrica == "MCC"].to_string(index=False))

    abl = load_raw("ablation")
    if not abl.empty:
        base = main_df[(main_df.dataset == "CM1")] if not main_df.empty else pd.DataFrame()
        abl_all = pd.concat([abl, base], ignore_index=True)
        rows = []
        for (k, L, m), g in abl_all.groupby(["k", "L", "model"]):
            rows.append(dict(k=k, L=L, Modelo=MODEL_LABEL.get(m, m), Parametros=int(g.n_params.median()),
                             MCC=mean_sd(g.MCC), F1=mean_sd(g.F1), AUC=mean_sd(g.AUC),
                             **{"Entrenamiento por fold (s)": f"{g.train_secs.mean():.1f}"}))
        pd.DataFrame(rows).to_csv(os.path.join(tabs, "ablation.csv"), index=False)
        print(pd.DataFrame(rows).to_string(index=False))
        fig_ablation(abl_all[abl_all.model == "H"], os.path.join(FIG, "fig4_ablation"))
        hist = pd.concat([load_hist("ablation"), load_hist("main")], ignore_index=True)
        hist = hist[hist.dataset == "CM1"]
        if not hist.empty:
            fig_qgrad(hist, os.path.join(FIG, "fig6_qgrad"))


if __name__ == "__main__":
    main()
