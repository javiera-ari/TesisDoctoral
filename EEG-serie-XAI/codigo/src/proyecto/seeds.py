"""Semillas estables entre procesos (estándar §6)."""
import zlib


def scenario_seed(*parts):
    """Semilla derivada de un identificador. No usar hash(): cambia con PYTHONHASHSEED."""
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2**31 - 1)
