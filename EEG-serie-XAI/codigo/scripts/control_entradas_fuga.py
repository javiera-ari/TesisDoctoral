"""
Control de la similitud de las entradas para el análisis XAI de la fuga (D27). Solo numpy.

    /usr/bin/python3 code/scripts/control_entradas_fuga.py

Para las mismas 460 ventanas explicadas en D26 se construye una representación de la ENTRADA con la
misma estructura que las explicaciones: log de la varianza de la señal (normalizada, D16) en cada par
canal × tramo de 0,5 s (16 × 8 = 128). Luego, para cada modelo:
  1. índice de identidad de la entrada (misma métrica que D26);
  2. correlación (Spearman) entre la similitud de explicaciones y la de entradas, par a par;
  3. índice de identidad de las explicaciones tras descontar linealmente la similitud de entrada
     (residuo de la regresión par a par), con nulo por 1.000 permutaciones de sujeto dentro de grupo;
  4. reconocimiento del grupo por vecino más cercano EXCLUYENDO ventanas del mismo sujeto.
Salida: data/processed/fuga_xai/control_entradas.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE / "src"))
from proyecto.seeds import scenario_seed  # noqa: E402

CANALES = [f"E{i}" for i in range(1, 129)] + ["Cz"]


def coseno(V):
    V = V.reshape(len(V), -1).astype(np.float64)
    V = V - V.mean(1, keepdims=True) * 0                      # coseno sin centrar, como D26
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    S = V @ V.T; np.fill_diagonal(S, np.nan); return S


def rangos(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r


def indice(S, suj, grp):
    ms = suj[:, None] == suj[None]; mg = grp[:, None] == grp[None]
    return np.nanmean(S[ms]) - np.nanmean(S[~ms & mg])


def nulo(S, suj, grp, rng, n):
    out = []
    for _ in range(n):
        sp = suj.copy()
        for g in np.unique(grp):
            m = grp == g; sp[m] = rng.permutation(sp[m])
        out.append(indice(S, sp, grp))
    return np.array(out)


def main():
    cfg = yaml.safe_load(open(CODE / "configs/replica_amccbdep.yaml"))
    base = ROOT / "data/processed/fuga_xai"
    sujetos = [str(s) for s in json.load(open(base / "modelos/info.json"))["sujetos"]]
    idx = [CANALES.index(e) for e in cfg["electrodos"].values()]
    ref = np.load(base / "phi_A.npz")
    vent, suj, grp = ref["ventanas"], ref["sujeto"], ref["grupo"]
    k, L, paso = 293, 1000, 250

    # Entrada: log-varianza por canal × tramo de 0,5 s, sobre la serie normalizada por sujeto y canal (D16)
    E = np.zeros((len(vent), 16, 8))
    cache = {}
    for j, w in enumerate(vent):
        i, p = int(w) // k, int(w) % k
        if i not in cache:
            x = np.load(ROOT / "data/processed/continuo_final" / f"{sujetos[i]}.npy", mmap_mode="r")[idx].astype(np.float64)
            cache = {i: (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)}
        seg = cache[i][:, p * paso:p * paso + L].reshape(16, 8, L // 8)
        E[j] = np.log(seg.var(axis=2) + 1e-12)
    Ec = E.reshape(len(E), -1); Ec = Ec - Ec.mean(0)                   # centrar entre ventanas (la log-varianza es siempre del mismo signo)
    S_in = coseno(Ec)
    iu = np.triu_indices(len(E), 1)
    ms = (suj[:, None] == suj[None])[iu]; mg = (grp[:, None] == grp[None])[iu]
    rng = np.random.default_rng(scenario_seed("fuga_xai", "control_entradas"))
    res = {"entrada": {"indice_identidad": float(indice(S_in, suj, grp)),
                       "p_identidad": float((1 + np.sum(nulo(S_in, suj, grp, rng, 1000) >= indice(S_in, suj, grp))) / 1001)}}
    for m in ["A", "A_perm", "A_azar", "B"]:
        phi = np.load(base / f"phi_{m}.npz")["phi"]
        S = coseno(phi)
        x, yv = S_in[iu], S[iu]
        rho = float(np.corrcoef(rangos(x), rangos(yv))[0, 1])
        b = np.polyfit(x, yv, 1)
        resid = np.full_like(S, np.nan); resid[iu] = yv - np.polyval(b, x); resid.T[iu] = resid[iu]
        ir = indice(resid, suj, grp); nr = nulo(resid, suj, grp, rng, 1000)
        # vecino más cercano por grupo, excluyendo el mismo sujeto
        S2 = np.where(np.isnan(S) | (suj[:, None] == suj[None]), -np.inf, S)
        res[m] = {"spearman_explicacion_vs_entrada": rho, "pendiente": float(b[0]),
                  "indice_identidad_residual": float(ir), "p_identidad_residual": float((1 + np.sum(nr >= ir)) / 1001),
                  "nulo_residual_p95": float(np.percentile(nr, 95)),
                  "vecino_grupo_sin_mismo_sujeto": float(np.mean(grp[S2.argmax(1)] == grp))}
    S2 = np.where(np.isnan(S_in) | (suj[:, None] == suj[None]), -np.inf, S_in)
    res["entrada"]["vecino_grupo_sin_mismo_sujeto"] = float(np.mean(grp[S2.argmax(1)] == grp))
    res["proporcion_mdd"] = float(grp.mean())
    json.dump(res, open(base / "control_entradas.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
