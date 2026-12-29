"""
Validación cruzada anidada sobre los 46 sujetos de desarrollo (D15).

    python code/scripts/particion_cv.py

- Ciclo externo: 5 pliegues estratificados por grupo. Cada sujeto queda exactamente una vez en
  la prueba externa; con eso se estima el desempeño.
- Ciclo interno: dentro del entrenamiento de cada pliegue externo, 4 pliegues estratificados para
  elegir hiperparámetros. Nunca se usa la prueba externa para decidir nada.
- Las filas son sujetos: todas las ventanas o segmentos de un sujeto quedan en el mismo pliegue.
- Pesos por clase calculados solo con el entrenamiento de cada pliegue: n / (2 · n_clase).
- Semillas derivadas de identificadores fijos (seeds.scenario_seed); asignación con numpy
  (PCG64), estable entre versiones.

Lee data/processed/desarrollo_final.csv (salida del notebook, §4.7) y escribe
code/configs/particion_cv.yaml. Los 6 sujetos de prueba de D7 no participan (D9).
"""
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE / "src"))
from proyecto.seeds import scenario_seed  # noqa: E402

ENTRADA = ROOT / "data" / "processed" / "desarrollo_final.csv"
SALIDA = CODE / "configs" / "particion_cv.yaml"
K_EXTERNO, K_INTERNO = 5, 4
GRUPOS = ("MDD", "HC")


class _Id(str):
    """Id de sujeto: siempre entre comillas en el YAML (conserva el 0 inicial)."""


yaml.SafeDumper.add_representer(_Id, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style="'"))


def estratificar(sujetos, grupo, k, semilla):
    """Asigna un pliegue 0..k-1 a cada sujeto: dentro de cada grupo, orden aleatorio y reparto cíclico."""
    rng = np.random.default_rng(semilla)
    pliegue = {}
    desfase = 0
    for g in GRUPOS:
        ids = sorted(s for s in sujetos if grupo[s] == g)
        for i, s in enumerate(rng.permutation(ids)):
            pliegue[str(s)] = (i + desfase) % k
        desfase += len(ids)          # el grupo siguiente parte donde terminó el anterior: tamaños parejos
    return pliegue


def pesos(sujetos, grupo):
    n = len(sujetos)
    return {g: round(n / (2 * sum(grupo[s] == g for s in sujetos)), 4) for g in GRUPOS}


def main():
    filas = list(csv.DictReader(open(ENTRADA)))
    grupo = {f["sujeto"]: f["grupo"] for f in filas}
    sujetos = sorted(grupo)
    prueba_d7 = yaml.safe_load(open(CODE / "configs" / "particion.yaml"))["prueba"]
    excluidos = [str(e["sujeto"]) for e in yaml.safe_load(open(CODE / "configs" / "exclusiones.yaml"))["excluidos"]]
    assert not set(sujetos) & {str(s) for v in prueba_d7.values() for s in v}, "hay sujetos de prueba (D7)"
    assert not set(sujetos) & set(excluidos), "hay sujetos excluidos (D12)"

    sem_ext = scenario_seed("cv_externa")
    externo = estratificar(sujetos, grupo, K_EXTERNO, sem_ext)
    pliegues = []
    for k in range(K_EXTERNO):
        prueba = [s for s in sujetos if externo[s] == k]
        entren = [s for s in sujetos if externo[s] != k]
        sem_int = scenario_seed("cv_interna", k)
        interno = estratificar(entren, grupo, K_INTERNO, sem_int)
        pliegues.append({
            "pliegue": k,
            "prueba": [_Id(s) for s in prueba],
            "entrenamiento": [_Id(s) for s in entren],
            "n_prueba": {g: sum(grupo[s] == g for s in prueba) for g in GRUPOS},
            "n_entrenamiento": {g: sum(grupo[s] == g for s in entren) for g in GRUPOS},
            "pesos_clase": pesos(entren, grupo),
            "semilla_interna": sem_int,
            "validacion_interna": [[_Id(s) for s in entren if interno[s] == j] for j in range(K_INTERNO)],
        })
    # Verificaciones
    vistos = [s for p in pliegues for s in p["prueba"]]
    assert sorted(vistos) == sujetos, "cada sujeto debe quedar una vez en la prueba externa"
    for p in pliegues:
        assert not set(p["prueba"]) & set(p["entrenamiento"])
        assert sorted(s for v in p["validacion_interna"] for s in v) == sorted(p["entrenamiento"])

    salida = {
        "decision": "D15",
        "descripcion": "Validación cruzada anidada estratificada por grupo, agrupada por sujeto",
        "n_sujetos": {g: sum(grupo[s] == g for s in sujetos) for g in GRUPOS},
        "k_externo": K_EXTERNO, "k_interno": K_INTERNO,
        "semilla_externa_id": "cv_externa", "semilla_externa": sem_ext,
        "semilla_interna_id": "cv_interna|<pliegue>",
        "pliegues": pliegues,
    }
    SALIDA.write_text("# Generado por code/scripts/particion_cv.py (D15). No editar a mano.\n"
                      + yaml.safe_dump(salida, allow_unicode=True, sort_keys=False))
    for p in pliegues:
        print(f"pliegue {p['pliegue']}: prueba {p['n_prueba']} | entrenamiento {p['n_entrenamiento']} | pesos {p['pesos_clase']}")
    print(f"→ {SALIDA.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
