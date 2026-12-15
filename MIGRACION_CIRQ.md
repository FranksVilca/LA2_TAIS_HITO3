# Migración de Qiskit a Cirq (`tais-final` → `tais-final-cirq`)

## 1. Resumen de lo realizado
Se clonó el repositorio base (`https://github.com/JamesCordova/tais-final`) y se migró completamente su capa cuántica de **Qiskit** a **Cirq 1.7.0 + SymPy 1.14.0**, verificando tanto la equivalencia matemática exacta frente al circuito original como la ejecución real sobre el dataset de defectos de software de la NASA (**`CM1.arff`**).

### Archivos modificados / creados
- `src/models.py`: reemplazo de `QuantumCircuit`, `real_amplitudes`, `EstimatorQNN`, `ParamShiftEstimatorGradient` y `TorchConnector` por `cirq.Circuit`, `cirq.LineQubit`, `sympy.Symbol`, `CirqQNN` y una capa PyTorch personalizada (`CirqQuantumLayer` + `_CirqAutogradFn`).
- `src/noise_hw.py`: reemplazo de `AerSimulator`, `BackendEstimatorV2`, `FakeFez` y `qiskit-ibm-runtime` por `cirq.Simulator` (exacto y con *shots* finitos) y `cirq.DensityMatrixSimulator` con ruido despolarizante (`cirq.depolarize`) y error de lectura (`cirq.bit_flip`).
- `proto_cirq.py`: migración de `proto_qiskit.py` a Cirq con optimización por lotes mediante `cirq.unitary(...)` sobre el *ansatz*.
- `requirements.txt`, `src/evaluate.py` y `demo/app.py`: actualización de dependencias (`cirq-core`, `sympy`) y etiquetas de interfaz.
- `figures/fig2_circuit.svg`: diagrama vectorial del circuito cuántico de 4 qubits en Cirq servido por la demo web.
- **Estado:** Migración a Cirq finalizada y verificada (`0` importaciones de Qiskit restantes, demo web funcional con checkpoints `.pt` y `POST /api/code`).

---

## 2. Verificación Numérica y Prueba Real en Vivo

### A. Equivalencia exacta Qiskit vs. Cirq (`RealAmplitudes`, 4 qubits, `reps=2`)
- **Error máximo en 10 entradas aleatorias:** `2.50 × 10⁻⁷` (precisión exacta de `float32` en `cirq.Simulator`).
- **Simulación de ruido en Cirq (`1024 shots`, `p_depol=1.5%`, `p_readout=2%`):** `⟨Z₀⟩ exacto = 0.3478` → `⟨Z₀⟩ ruidoso = 0.2324`.

### B. Ejecución real en NASA `CM1.arff` (`proto_cirq.py CM1`, 5 *folds*, 10 épocas, 14 parámetros)

| Modelo | MCC | F1 | AUC | Recall | BalAcc | Tiempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Híbrido-Cirq (4 qubits)** | `0.245 ± 0.222` | **`0.369 ± 0.170`** | `0.687 ± 0.142` | `0.592 ± 0.153` | `0.648 ± 0.124` | `48.3` |
| **LogReg-PCA4** | `0.246 ± 0.123` | `0.350 ± 0.086` | `0.717 ± 0.103` | `0.683 ± 0.168` | `0.668 ± 0.077` | `0.1` |
| **RF-todas (300 árboles)** | `0.105 ± 0.112` | `0.197 ± 0.120` | `0.712 ± 0.106` | `0.186 ± 0.114` | `0.551 ± 0.049` | `5.6` |

---

## 3. Análisis de Factibilidad: ¿Qiskit o Cirq para este proyecto?
Para este proyecto específico (`tais-final`), **Qiskit resulta más factible que Cirq** porque:
1. **Ecosistema PyTorch:** el proyecto completo está en PyTorch; Qiskit cuenta con conector nativo (`EstimatorQNN` + `TorchConnector`), mientras que Cirq está orientado a TensorFlow Quantum (TFQ) y obliga a programar manualmente el puente `torch.autograd.Function`.
2. **Hardware cuántico público y *fake backends* calibrados (`RQ3`):** Qiskit ofrece acceso público a QPUs de IBM Quantum y *fake backends* reales (`FakeFez`); en Cirq el acceso a QPUs de Google requiere autorización restringida.
3. **Abstracciones de circuitos:** Qiskit provee `real_amplitudes()` directamente; en Cirq se debe construir manualmente el patrón `reverse_linear` de compuertas `CNOT` y optimizar la evaluación por lotes.
