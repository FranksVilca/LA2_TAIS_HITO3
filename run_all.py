"""Reproduce todo el experimento con un solo comando.

  python run_all.py            # entrena todo (3 procesos en paralelo), evalua y genera figuras
  python run_all.py --jobs 4   # limita la cantidad de procesos simultaneos
  python run_all.py --only-eval

Cada trabajo guarda sus folds en results/raw/ a medida que termina; si se corta,
volver a ejecutar el comando reanuda desde el ultimo fold guardado.
La parte de ruido/hardware se ejecuta aparte: python -m src.noise_hw (ver README).
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PY = sys.executable
JOBS = [
    # corrida principal (RQ1, RQ3): k=4, L=2, semilla 42; se guardan los modelos
    "--exp main --datasets KC1 --save-models",
    "--exp main --datasets PC1 --save-models",
    "--exp main --datasets CM1 --save-models",
    # semillas extra en CM1 para la prueba de Wilcoxon con 15 pares
    "--exp seeds --datasets CM1 --seeds 7",
    "--exp seeds --datasets CM1 --seeds 123",
    # ablacion en CM1 (RQ2): qubits {4,6} x repeticiones {1,2}; k=4,L=2 sale de main
    "--exp ablation --datasets CM1 --qubits 6 --reps 2 --models H M LR",
    "--exp ablation --datasets CM1 --qubits 6 --reps 1 --models H M LR",
    "--exp ablation --datasets CM1 --qubits 4 --reps 1 --models H M LR",
    "--exp ablation --datasets CM1 --qubits 4 --reps 2 --models H-noEnt",
]
# un hilo por proceso: evita sobresuscripcion de CPU con varios procesos
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")


def run(args: str):
    t0 = time.time()
    r = subprocess.run([PY, "-m", "src.train", *args.split()], stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True, env=ENV)
    status = "ok" if r.returncode == 0 else f"ERROR\n{r.stderr[-2000:]}"
    print(f"[{time.time() - t0:7.0f}s] {args} -> {status}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only-eval", action="store_true")
    a = ap.parse_args()
    if not a.only_eval:
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(run, JOBS))
        # costo medido sin otros procesos en paralelo (RQ3)
        subprocess.run([PY, "-m", "src.benchmark_cost"], check=True, env=ENV)
    subprocess.run([PY, "-m", "src.evaluate"], check=True)
    subprocess.run([PY, "-m", "src.figures"], check=True)


if __name__ == "__main__":
    main()
