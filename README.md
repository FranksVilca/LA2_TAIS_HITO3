# LA2_TAIS_HITO3 — Migración a Cirq (IA Híbrida Clásico-Cuántica para Predicción de Defectos)

Proyecto de clasificación híbrida clásico-cuántica para predicción de defectos de software sobre datasets NASA MDP (`CM1`, `KC1`, `PC1`), migrado de **Qiskit** a **Cirq 1.7.0 + SymPy** tomando como base `tais-final`.

## Estructura del proyecto
- `src/models.py`: circuito variacional `RealAmplitudes` (`reverse_linear`) implementado en **Cirq**, evaluador `CirqQNN` con gradientes exactos por *parameter-shift rule* y capa compatible con PyTorch (`CirqQuantumLayer`).
- `src/noise_hw.py`: evaluación de *shots* finitos (`cirq.Simulator`) y ruido NISQ (`cirq.DensityMatrixSimulator` con ruido despolarizante y *bit-flip* de lectura).
- `src/code_metrics.py`: analizador léxico de funciones C/C++ para extraer las 21 métricas de `KC1`.
- `demo/app.py` y `demo/index.html`: aplicación web FastAPI con predicción por módulo y panel **Probar con código propio** (`POST /api/code`).
- `proto_cirq.py`: prototipo ejecutable directo con optimización por lotes vía `cirq.unitary(...)`.
- `MIGRACION_CIRQ.md`: detalle de cambios de la migración, verificación numérica (`2.50 × 10⁻⁷`) y resultados reales en `CM1.arff`.

## Ejecución rápida
```bash
pip install -r requirements.txt
py proto_cirq.py CM1
```
