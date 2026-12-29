# Fase IV — Validez de la explicación en EEG de reposo (MODMA): WindowSHAP, controles negativos y alcance computacional

- `codigo/`: `src/proyecto` (datos, normalización, modelos, WindowSHAP, evaluación), `scripts/` (particiones, entrenamiento, réplica de AMCCBDep, explicaciones bajo controles, escalamiento), `configs/`, `tests/` y `notebooks/` (sin salidas).
- `documentacion/`: plan experimental, decisiones, glosario y trazabilidad.
- `resultados/`: salidas de los scripts en JSON (métricas, recálculos de la revisión y réplica sin traslape) y figuras. Las explicaciones (`phi_*.npz`) y los modelos entrenados (`.pt`) no se versionan.

Los datos no se incluyen. Las series de MODMA (Cai et al., 2022) se obtienen de su fuente original bajo sus condiciones de acceso y se preprocesan con `01_OSEMN_preprocesamiento_EEG.ipynb`.
