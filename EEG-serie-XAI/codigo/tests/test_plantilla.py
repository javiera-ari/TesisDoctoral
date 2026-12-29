"""
Suite T1–T8 de la plantilla (ESTANDAR-PROYECTOS.md §4), escrita contra el experimento de juguete.
Al reemplazar `experiment.py`, reemplazar estos tests por los del proyecto manteniendo las
categorías. Cada test lleva su código (T1…T8). Rápidos: `pytest -m "not slow"`.
Ejemplo real: utalca-ai/bn-feature-selection-degradation, code/tests/.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from proyecto import experiment, runner
from proyecto.checkpoint import CheckpointStore
from proyecto.seeds import scenario_seed

CODE = Path(__file__).resolve().parents[1]
PRE = yaml.safe_load((CODE / "configs" / "preespecificado.yaml").read_text(encoding="utf-8"))
TIME_COLUMNS = {"unit_time_s"}


def load_config(name):
    exp = yaml.safe_load((CODE / "configs" / name).read_text(encoding="utf-8"))
    return {**PRE, **exp}


def comparable(run_dir, name="runs.csv"):
    df = pd.read_csv(Path(run_dir) / name)
    df = df.drop(columns=[c for c in df.columns if c in TIME_COLUMNS])
    return df.sort_values(["unit_id", "estimator"]).reset_index(drop=True)


# T1 — valor conocido, calculado a mano
def test_T1_mediana_de_un_caso_a_mano():
    assert float(np.median([3.0, 1.0, 2.0, 10.0])) == 2.5


def test_T1_semilla_estable():
    assert scenario_seed("normal|50|0") == scenario_seed("normal|50|0")
    assert scenario_seed("normal|50|0") != scenario_seed("normal|50|1")


# T2 — recuperación de la verdad con n grande
@pytest.mark.slow
def test_T2_estimadores_recuperan_el_centro_con_n_grande():
    cfg = {**PRE, "sample_sizes": [200000], "n_replicas": 1}
    for unit in experiment.units(cfg):
        for row in experiment.run_unit(unit, cfg)["runs"]:
            assert row["abs_error"] < 0.01, row


# T3 — equivalencia con una implementación de referencia
def test_T3_mediana_igual_a_la_libreria_estandar():
    import statistics
    rng = np.random.default_rng(0)
    x = rng.normal(size=101)
    assert float(np.median(x)) == pytest.approx(statistics.median(x))


# T4 — reproducibilidad entre procesos con PYTHONHASHSEED distinto (criterio de E0)
@pytest.mark.slow
def test_T4_E0_identico_en_dos_procesos(tmp_path):
    outs = []
    for hash_seed in ("1", "2"):
        out = tmp_path / hash_seed
        subprocess.run([sys.executable, str(CODE / "scripts" / "run_experiment.py"),
                        str(CODE / "configs" / "E0.yaml"), "--out", str(out)],
                       env={**os.environ, "PYTHONHASHSEED": hash_seed}, check=True, capture_output=True)
        outs.append(next((out / "E0").iterdir()))
    pd.testing.assert_frame_equal(comparable(outs[0]), comparable(outs[1]), check_exact=True)


# T4 — checkpoints: retomar tras un corte da lo mismo que una corrida sin cortes
def test_T4_retomar_tras_un_corte(tmp_path):
    cfg = load_config("E0.yaml")
    units = experiment.units(cfg)
    runner.run(units, experiment.run_unit, experiment.TABLES, cfg, tmp_path / "sin_corte")
    cut = tmp_path / "con_corte"
    runner.run(units, experiment.run_unit, experiment.TABLES, cfg, cut, limit=1)  # se apaga…
    store = CheckpointStore(cut, experiment.TABLES)
    (store.dir / f"{store._stem(units[1]['unit_id'])}.runs.csv").write_text("a medio\n1,")  # …a medias
    runner.run(units, experiment.run_unit, experiment.TABLES, cfg, cut)                    # retoma
    pd.testing.assert_frame_equal(comparable(tmp_path / "sin_corte"), comparable(cut), check_exact=True)


# T5 — sin fuga: lo que se ajusta con entrenamiento no depende del test
def test_T5_ejemplo_escalado_solo_con_train():
    from sklearn.preprocessing import StandardScaler
    train = np.array([[1.0], [2.0], [3.0]])
    s1 = StandardScaler().fit(train)
    s2 = StandardScaler().fit(train)  # en el proyecto: el pipeline recibe un test distinto
    assert np.allclose(s1.mean_, s2.mean_)


# T6 — ningún experimento (salvo E0) cambia lo preespecificado
FROZEN = ["alpha", "distributions", "estimators", "sample_sizes", "n_replicas"]


@pytest.mark.parametrize("cfg_path", sorted(p for p in (CODE / "configs").glob("E*.yaml") if p.stem != "E0"))
def test_T6_configuracion_respeta_lo_preespecificado(cfg_path):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    changed = {k: cfg[k] for k in FROZEN if k in cfg and cfg[k] != PRE[k]}
    assert not changed, f"{cfg_path.name} cambia valores preespecificados: {changed}"


# T7 — humo de punta a punta: el punto de entrada escribe manifest y el esquema esperado
def test_T7_run_experiment_escribe_manifest_y_esquema(tmp_path):
    subprocess.run([sys.executable, "scripts/run_experiment.py", "configs/E0.yaml", "--out", str(tmp_path)],
                   cwd=CODE, env={**os.environ, "PYTHONHASHSEED": "0"}, check=True, capture_output=True)
    run_dir = next((tmp_path / "E0").iterdir())
    assert (run_dir / "manifest.json").exists() and (run_dir / "DONE").exists()
    assert list(pd.read_csv(run_dir / "runs.csv").columns) == experiment.TABLES["runs"] + ["unit_time_s"]


# T8 — invariantes de las salidas
def test_T8_errores_no_negativos_y_sin_fallas():
    cfg = load_config("E0.yaml")
    for unit in experiment.units(cfg):
        rows = experiment.run_unit(unit, cfg)["runs"]
        assert all(r["status"] == "ok" and r["abs_error"] >= 0 for r in rows)
