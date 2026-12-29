"""
Checkpoints a prueba de cortes (luz, reinicio, Ctrl-C).

Cada unidad terminada se guarda en `checkpoints/` con escritura atómica (archivo temporal, fsync
y `os.replace`), y al final se escribe su marcador `.done`. Una unidad sin marcador se considera
no hecha y se recalcula: como todo es determinista, el resultado es el mismo. Las tablas
consolidadas (`runs.csv`, etc.) se reconstruyen desde los checkpoints, nunca se editan a mano.
"""
import json
import os
import re
import time
import zlib
from pathlib import Path

import pandas as pd


def _atomic_write_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class CheckpointStore:
    def __init__(self, run_dir, tables):
        """`tables` = {nombre: columnas}; fija el esquema de cada tabla."""
        self.run_dir = Path(run_dir)
        self.dir = self.run_dir / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tables = tables

    @staticmethod
    def _stem(unit_id):
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", unit_id)[:80]
        return f"{safe}-{zlib.crc32(unit_id.encode()):08x}"

    def is_done(self, unit_id):
        return (self.dir / f"{self._stem(unit_id)}.done").exists()

    def completed(self):
        return {p.read_text(encoding="utf-8") for p in self.dir.glob("*.done")}

    def save(self, unit_id, rows_by_table):
        """Guarda las tablas de una unidad y, al final, su marcador .done."""
        stem = self._stem(unit_id)
        for name, columns in self.tables.items():
            frame = pd.DataFrame(rows_by_table.get(name, [])).reindex(columns=columns)
            _atomic_write_text(self.dir / f"{stem}.{name}.csv", frame.to_csv(index=False))
        _atomic_write_text(self.dir / f"{stem}.done", unit_id)

    def consolidate(self):
        """Reconstruye las tablas de la corrida a partir de las unidades terminadas."""
        stems = sorted(p.stem for p in self.dir.glob("*.done"))
        for name, columns in self.tables.items():
            parts = []
            for stem in stems:
                path = self.dir / f"{stem}.{name}.csv"
                if path.exists() and path.stat().st_size > 0:
                    part = pd.read_csv(path)
                    if len(part):
                        parts.append(part)
            frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
            _atomic_write_text(self.run_dir / f"{name}.csv", frame.reindex(columns=columns).to_csv(index=False))

    def write_progress(self, done, total, started_at, done_at_start):
        elapsed = time.time() - started_at
        new = done - done_at_start
        eta = elapsed / new * (total - done) if new else None
        _atomic_write_text(self.run_dir / "progress.json", json.dumps({
            "done": done, "total": total, "elapsed_h": round(elapsed / 3600, 2),
            "eta_h": round(eta / 3600, 2) if eta is not None else None,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
