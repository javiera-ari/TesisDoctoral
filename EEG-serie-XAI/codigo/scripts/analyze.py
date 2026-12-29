"""
Análisis preespecificado de una corrida (plan §6). Las tablas y figuras del paper salen SOLO de aquí.

    python scripts/analyze.py results/E1/<run_id>

Escribe summary.md en la carpeta de la corrida. Reemplazar el cuerpo por el análisis del plan.
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    run_dir = Path(parser.parse_args().run_dir)
    runs = pd.read_csv(run_dir / "runs.csv")
    ok = runs[runs["status"] == "ok"]
    table = ok.groupby(["distribution", "n", "estimator"])["abs_error"].mean().unstack("estimator")
    lines = [f"# Resumen — {run_dir.name}", "",
             f"- Unidades: {runs['unit_id'].nunique()}",
             f"- Filas con error: {(runs['status'] != 'ok').sum()}", "",
             "## Error absoluto medio", "", table.round(4).to_markdown()]
    (run_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
