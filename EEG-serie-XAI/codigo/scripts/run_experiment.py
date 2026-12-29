"""
Punto de entrada único (estándar §5):

    PYTHONHASHSEED=0 python scripts/run_experiment.py configs/E1.yaml --jobs 4
    PYTHONHASHSEED=0 python scripts/run_experiment.py configs/E1.yaml --resume latest

Combina configs/preespecificado.yaml con la configuración del experimento y escribe en
results/<experiment_id>/<run_id>/. Si la máquina se apaga, `--resume latest` retoma desde la
última unidad completa.
"""
import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

from proyecto import experiment, runner  # noqa: E402


def load_config(path):
    pre = yaml.safe_load((CODE / "configs" / "preespecificado.yaml").read_text(encoding="utf-8"))
    exp = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {**pre, **exp}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="solo las primeras N unidades")
    parser.add_argument("--out", default=str(CODE / "results"))
    parser.add_argument("--resume", default=None, help="carpeta de una corrida, o 'latest'")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") is None:
        sys.exit("Fijar PYTHONHASHSEED antes de lanzar Python (p. ej. PYTHONHASHSEED=0 python …)")

    cfg = load_config(args.config)
    exp_dir = Path(args.out) / cfg["experiment_id"]
    if args.resume == "latest":
        previous = sorted(p for p in exp_dir.glob("*/") if (p / "manifest.json").exists())
        if not previous:
            sys.exit(f"No hay corridas previas de {cfg['experiment_id']} en {exp_dir}")
        run_dir = previous[-1]
    elif args.resume:
        run_dir = Path(args.resume)
    else:
        run_dir = exp_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runner.run(experiment.units(cfg), experiment.run_unit, experiment.TABLES, cfg, run_dir,
               jobs=args.jobs, limit=args.limit)
    print(f"Resultados en {run_dir}")


if __name__ == "__main__":
    main()
