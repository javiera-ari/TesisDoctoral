"""
EL EXPERIMENTO: lo único que cada proyecto reemplaza.

Una *unidad* es la pieza mínima que se puede recalcular sola (p. ej. escenario × n × réplica).
Debe tardar de segundos a pocos minutos: es la granularidad de los checkpoints.

Ejemplo de juguete: comparar la media y la mediana como estimadores del centro de una
distribución. Reemplazar `TABLES`, `units` y `run_unit` por los del proyecto.
"""
import numpy as np

from .seeds import scenario_seed

# Esquema fijo de cada tabla de resultados (estándar §5: las columnas nunca cambian entre bloques).
TABLES = {
    "runs": ["unit_id", "distribution", "n", "replica", "seed", "estimator", "status",
             "estimate", "abs_error", "error"],
}


def units(cfg):
    """Lista de unidades del experimento, en un orden fijo."""
    return [{"unit_id": f"{dist}|{n}|{r}", "distribution": dist, "n": n, "replica": r}
            for dist in cfg["distributions"] for n in cfg["sample_sizes"]
            for r in range(cfg["n_replicas"])]


def run_unit(unit, cfg):
    """Corre una unidad y devuelve {tabla: filas}. Cada paso aleatorio usa una semilla derivada
    de la unidad (estable entre procesos). Las fallas se registran como filas (estándar §5)."""
    seed = scenario_seed(unit["unit_id"])
    rng = np.random.default_rng(seed)
    base = {**unit, "seed": seed}
    if unit["distribution"] == "normal":
        sample, truth = rng.normal(0.0, 1.0, unit["n"]), 0.0
    elif unit["distribution"] == "laplace":
        sample, truth = rng.laplace(0.0, 1.0, unit["n"]), 0.0
    else:
        raise ValueError(f"distribución desconocida: {unit['distribution']}")
    rows = []
    for name in cfg["estimators"]:
        try:
            estimate = float({"mean": np.mean, "median": np.median}[name](sample))
            rows.append({**base, "estimator": name, "status": "ok", "estimate": estimate,
                         "abs_error": abs(estimate - truth)})
        except Exception as exc:  # se registra, nunca se omite
            rows.append({**base, "estimator": name, "status": "error",
                         "error": f"{type(exc).__name__}: {exc}"})
    return {"runs": rows}
