"""Métricas y selección para la validación cruzada anidada (D15, D19, D21). Solo numpy."""
import numpy as np


def exactitud_balanceada(y, pred):
    """Promedio de la sensibilidad de cada clase (0 = HC, 1 = MDD). Azar = 0,5."""
    y, pred = np.asarray(y), np.asarray(pred)
    return float(np.mean([np.mean(pred[y == c] == c) for c in (0, 1)]))


def pesos_clase(y):
    """w_c = n / (2 · n_c), calculado con las etiquetas de entrenamiento que se entreguen (D15)."""
    y = np.asarray(y)
    return np.array([len(y) / (2 * np.sum(y == c)) for c in (0, 1)], dtype=np.float32)


def elegir(curvas):
    """Elige configuración y número de épocas a partir de las curvas de validación interna.

    curvas: {config_id: {"ba": array (pliegues_internos, épocas), "perdida": array (mismo tamaño)}}
    Para cada configuración se promedian los pliegues internos época por época; su mejor época es la de
    mayor exactitud balanceada media (desempate: menor pérdida media; luego, la época más temprana).
    Se elige la configuración con mejor exactitud balanceada media en su mejor época (mismo desempate;
    luego, el orden de la lista). Devuelve (config_id, épocas, tabla de resumen).
    """
    resumen = []
    for orden, (cid, c) in enumerate(curvas.items()):
        ba, perd = np.mean(c["ba"], axis=0), np.mean(c["perdida"], axis=0)
        e = int(np.lexsort((np.arange(len(ba)), perd, -ba))[0])
        resumen.append({"config": cid, "epocas": e + 1, "ba_media": float(ba[e]), "perdida_media": float(perd[e]), "orden": orden})
    mejor = sorted(resumen, key=lambda r: (-r["ba_media"], r["perdida_media"], r["orden"]))[0]
    return mejor["config"], mejor["epocas"], resumen


def bootstrap_ic(y, pred, n=10000, semilla=0, nivel=0.95):
    """IC de la exactitud balanceada por remuestreo de sujetos, estratificado por grupo (D19)."""
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(semilla)
    idx = [np.flatnonzero(y == c) for c in (0, 1)]
    est = np.empty(n)
    for b in range(n):
        m = np.concatenate([rng.choice(i, size=len(i), replace=True) for i in idx])
        est[b] = exactitud_balanceada(y[m], pred[m])
    a = (1 - nivel) / 2
    return float(np.quantile(est, a)), float(np.quantile(est, 1 - a))
