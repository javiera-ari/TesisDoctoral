"""
Motor genérico de ejecución: no hace falta modificarlo.

- Corre las unidades de `experiment.py` en paralelo (joblib).
- Guarda cada unidad terminada en un checkpoint atómico; si la máquina se apaga, retoma desde la
  última unidad completa (estándar §7).
- Escribe manifest.json (procedencia), progress.json (avance y tiempo restante) y las tablas
  consolidadas con esquema fijo.
- Una excepción no controlada en una unidad se registra como fila de error; la corrida sigue.
"""
import json
import time
import traceback
from pathlib import Path

from .checkpoint import CheckpointStore
from .manifest import build_manifest, write_manifest


def _guarded(run_unit, unit, cfg, tables):
    started = time.time()
    try:
        out = run_unit(unit, cfg)
    except Exception as exc:  # la unidad entera falló: se registra
        first = next(iter(tables))
        out = {first: [{**unit, "status": "error",
                        "error": f"{type(exc).__name__}: {exc} | {traceback.format_exc(limit=2)}"}]}
    elapsed = round(time.time() - started, 3)
    for rows in out.values():
        for row in rows:
            row.setdefault("unit_time_s", elapsed)
    return unit["unit_id"], out


def run(units, run_unit, tables, cfg, run_dir, jobs=1, limit=None, consolidate_every=10):
    from joblib import Parallel, delayed

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "manifest.json").exists():
        manifest = build_manifest(cfg)
        manifest["n_units"] = len(units)
        write_manifest(run_dir, manifest)

    tables = {name: cols + (["unit_time_s"] if "unit_time_s" not in cols else [])
              for name, cols in tables.items()}
    store = CheckpointStore(run_dir, tables)
    units = units[:limit] if limit else units
    pending = [u for u in units if not store.is_done(u["unit_id"])]
    done = len(units) - len(pending)
    print(f"{len(units)} unidades; {done} ya hechas (checkpoint); {len(pending)} pendientes → {run_dir}",
          flush=True)

    started, done_at_start = time.time(), done
    store.write_progress(done, len(units), started, done_at_start)
    for unit_id, out in Parallel(n_jobs=jobs, return_as="generator_unordered")(
            delayed(_guarded)(run_unit, u, cfg, tables) for u in pending):
        store.save(unit_id, out)
        done += 1
        store.write_progress(done, len(units), started, done_at_start)
        if done % consolidate_every == 0 or done == len(units):
            store.consolidate()
            print(f"{done}/{len(units)}", flush=True)
    store.consolidate()
    (run_dir / "DONE").write_text(json.dumps({"units": len(units)}))
