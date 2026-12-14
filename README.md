# LA2_TAIS_HITO3

Trabajo N.º 16 — **Inteligencia Artificial Híbrida Clásico-Cuántica para Clasificación de Defectos bajo Restricciones de Hardware NISQ** (Capítulo 15, *Quantum Software Engineering*, Ramos Ferreira et al., 2022).

## Contenido del repositorio
- `experimento_nisq_defectos.py`: experimento reproducible en Qiskit 2.6.2 (escasez de qubits: *downsampling* 4×4 vs. H-QCNN; barrido de ruido NISQ `0 %–20 %` para `L=1` vs. `L=3`; y *Noise-Aware Training*).
- `resultados_nisq.json` y `figuras_nisq/`: métricas y gráficos generados.
- `Trabajo_16_Articulo_IEEE.docx` y `generar_articulo_ieee.py`: artículo completo en formato IEEE de doble columna.
- `migracion_cirq/`: migración completa del proyecto de referencia `tais-final` de **Qiskit a Cirq 1.7.0**, verificación numérica (`2.50e-07`), prueba real en `CM1.arff` y análisis de factibilidad Qiskit vs. Cirq (`MIGRACION_CIRQ.md`).

## Ejecución
```bash
pip install -r requirements.txt
py experimento_nisq_defectos.py
```
