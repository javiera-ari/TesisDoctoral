"""
Diagnóstico posterior (D22): ¿hay señal aprendible con un modelo simple?

    /usr/bin/python3 code/scripts/diagnostico_lineal.py            # ~15–30 min
    /usr/bin/python3 code/scripts/diagnostico_lineal.py --n-perm 200

Se decidió DESPUÉS de ver que la CNN-BiGRU no cumple H1 (exactitud balanceada 0,41). Mismo orden y
misma validación anidada que D21, con otro modelo:
  1. División: code/configs/particion_cv.yaml (D15). La prueba externa no se usa hasta el paso 5.
  2. Balance: class_weight="balanced" (n / (2·n_c)), calculado con el entrenamiento de cada ajuste.
  3. Normalización: z-score por sujeto y canal (D16) antes de calcular características; luego
     StandardScaler ajustado SOLO con el entrenamiento de cada ajuste.
  4. Selección: C de la regresión logística (L2) en el ciclo interno, por exactitud balanceada media.
  5. Ajuste final con todo el entrenamiento externo y predicción de la prueba externa.
Características: log10 de la potencia por banda (delta 1–4, theta 4–8, alfa 8–13, beta 13–30,
gamma 30–40 Hz) de cada canal: 129 × 5 = 645 por sujeto (Welch, ventanas de 4 s, Hann, 50 %).
Además, prueba de permutación: se repite TODO el procedimiento con etiquetas permutadas para obtener
la distribución de la exactitud balanceada cuando no hay señal (posible aquí porque el modelo es rápido).
Salida (fuera de git): data/processed/modelo_lineal/
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE / "src"))
from proyecto.datos import cargar_desarrollo  # noqa: E402
from proyecto.evaluacion import bootstrap_ic, exactitud_balanceada  # noqa: E402
from proyecto.seeds import scenario_seed  # noqa: E402

BANDAS = {"delta": (1, 4), "theta": (4, 8), "alfa": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
C_GRID = [0.001, 0.01, 0.1, 1.0]
SFREQ, NW, HOP = 250, 1000, 500


def caracteristicas(X):
    f = np.fft.rfftfreq(NW, 1 / SFREQ)
    hann = np.hanning(NW)
    salida = []
    for x in X:                                                    # x: (129, 74000), ya normalizada (D16)
        seg = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), NW, axis=1)[:, ::HOP, :]
        P = (np.abs(np.fft.rfft((seg - seg.mean(2, keepdims=True)) * hann, axis=2)) ** 2).mean(1)
        salida.append(np.concatenate([np.log10(P[:, (f >= lo) & (f < hi)].sum(1)) for lo, hi in BANDAS.values()]))
    return np.array(salida)                                        # (n, 645): banda-major, luego canal


def ajustar(F, y, C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(F, y)


def cv_anidada(F, y, pliegues, pos):
    """Devuelve probabilidades de MDD de la prueba externa (orden de pos) y la C elegida por pliegue."""
    prob, elegidas = np.full(len(y), np.nan), []
    for pl in pliegues:
        entren = [pos[str(s)] for s in pl["entrenamiento"]]
        prueba = [pos[str(s)] for s in pl["prueba"]]
        puntaje = []
        for C in C_GRID:                                           # paso 4
            ba = []
            for val in pl["validacion_interna"]:
                iv = [pos[str(s)] for s in val]
                it = [i for i in entren if i not in iv]
                ba.append(exactitud_balanceada(y[iv], ajustar(F[it], y[it], C).predict(F[iv])))
            puntaje.append(np.mean(ba))
        C = C_GRID[int(np.argmax(puntaje))]                        # empate: el primero (C menor, más regularizado)
        prob[prueba] = ajustar(F[entren], y[entren], C).predict_proba(F[prueba])[:, 1]   # paso 5
        elegidas.append(C)
    return prob, elegidas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=1000)
    args = ap.parse_args()
    salida = ROOT / "data/processed/modelo_lineal"
    salida.mkdir(parents=True, exist_ok=True)
    cv = yaml.safe_load(open(CODE / "configs/particion_cv.yaml"))
    ev = yaml.safe_load(open(CODE / "configs/evaluacion.yaml"))["umbral_h1"]

    t0 = time.time()
    cache = salida / "caracteristicas.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False); F, y, sujetos = z["F"], z["y"], list(z["sujetos"])
    else:
        X, y, sujetos = cargar_desarrollo(ROOT)                   # paso 3 (D16)
        F = caracteristicas(X); del X
        np.savez(cache, F=F, y=y, sujetos=np.array(sujetos))
    pos = {s: i for i, s in enumerate(sujetos)}
    print(f"Características {F.shape} · {time.time() - t0:.0f} s", flush=True)

    prob, elegidas = cv_anidada(F, y, cv["pliegues"], pos)
    pred = (prob >= 0.5).astype(int)
    ba = exactitud_balanceada(y, pred)
    lo, hi = bootstrap_ic(y, pred, n=ev["n_bootstrap"], semilla=scenario_seed(ev["semilla_id"], "lineal"))
    print(f"Regresión logística · exactitud balanceada {ba:.3f} · IC 95 % [{lo:.3f}, {hi:.3f}] · C por pliegue {elegidas}", flush=True)

    rng = np.random.default_rng(scenario_seed("diagnostico_lineal", "permutaciones"))
    nulo = []
    for b in range(args.n_perm):
        yp = rng.permutation(y)
        pp, _ = cv_anidada(F, yp, cv["pliegues"], pos)
        nulo.append(exactitud_balanceada(yp, (pp >= 0.5).astype(int)))
        if (b + 1) % 100 == 0:
            print(f"  permutaciones {b + 1}/{args.n_perm} · {time.time() - t0:.0f} s", flush=True)
    nulo = np.array(nulo)
    p_valor = float((1 + np.sum(nulo >= ba)) / (1 + len(nulo)))

    dl = json.load(open(ROOT / "data/processed/modelo_cv/resultados.json"))["resumen"]["exactitud_balanceada"]
    p_dl = float((1 + np.sum(nulo >= dl)) / (1 + len(nulo)))
    resumen = {"exactitud_balanceada": ba, "ic95": [lo, hi], "C_por_pliegue": elegidas, "p_permutacion": p_valor,
               "h1_se_cumple": bool(ba >= ev["minimo"] and lo > ev["limite_inferior_ic_mayor_que"]),
               "nulo_percentiles": {q: float(np.percentile(nulo, q)) for q in (5, 50, 95, 99)},
               "nulo_media": float(nulo.mean()), "n_perm": len(nulo),
               "cnn_bigru_exactitud_balanceada": dl, "cnn_bigru_p_frente_al_nulo": p_dl,
               "minutos": (time.time() - t0) / 60}
    json.dump({"resumen": resumen, "nulo": nulo.tolist(),
               "predicciones": [{"sujeto": s, "y": int(y[i]), "prob_mdd": float(prob[i])} for s, i in pos.items()]},
              open(salida / "resultados.json", "w"), indent=1)
    print(f"\nNulo (etiquetas permutadas): media {nulo.mean():.3f} · percentil 95 {np.percentile(nulo, 95):.3f}")
    print(f"Regresión logística: {ba:.3f}, p = {p_valor:.3f} · CNN-BiGRU: {dl:.3f}, p = {p_dl:.3f}")
    print(f"→ {salida.relative_to(ROOT)}/resultados.json")


if __name__ == "__main__":
    main()
