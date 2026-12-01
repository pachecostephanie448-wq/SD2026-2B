"""Ejecucion NO distribuida del conjunto de referencia (T_base) y comparacion.

  python3 baseline.py                  corre los 34 trabajos en serie -> resultados/baseline.json
  python3 baseline.py --comparar       compara metricas del sistema (estado/resultados.db) vs baseline
Usalo en el mismo hardware / limites que un nodo:
  docker compose run --rm nodo python3 baseline.py   (mismos limites de CPU y TORCH_THREADS)
"""
import argparse
import importlib
import json
import os
import sqlite3
import tempfile
import time

from cola import TABLAS, Cola
from pipelines.comun import calcular_job_id, normalizar_config, version_datos
from referencia import REFERENCIA

SALIDA = os.getenv("BASELINE", "resultados/baseline.json")
DB = os.getenv("DB_PATH", "estado/resultados.db")


def correr():
    res, tiempos = {}, {}
    t_total = time.time()
    for modelo, (base, grid) in REFERENCIA.items():
        mod = importlib.import_module(f"pipelines.{modelo}")
        t0 = time.time()
        for cfg in Cola.expandir(base, grid):
            jid = calcular_job_id(modelo, cfg)
            m = mod.ejecutar(normalizar_config(cfg), tempfile.mkdtemp())
            res[jid] = {"modelo": modelo, "config": cfg, "metricas": m}
            print(f"  {modelo:<7}{jid}  {time.time() - t0:7.1f} s acumulados", flush=True)
        tiempos[modelo] = time.time() - t0
        print(f"{modelo:<7}: {tiempos[modelo]:8.1f} s")
    total = time.time() - t_total
    print(f"{'TOTAL':<7}: {total:8.1f} s   <- T_base")
    os.makedirs(os.path.dirname(SALIDA) or ".", exist_ok=True)
    with open(SALIDA, "w") as f:
        json.dump({"t_base": total, "tiempos": tiempos, "version_datos": version_datos(),
                   "torch_threads": os.getenv("TORCH_THREADS", "1"), "jobs": res}, f, indent=1)
    print("guardado en", SALIDA)
    print("\nReduccion (%) = (T_base - T_distribuido) / T_base * 100")


def comparar(tol):
    with open(SALIDA) as f:
        base = json.load(f)["jobs"]
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    peor, n, faltan = 0.0, 0, 0
    for modelo, tabla in TABLAS.items():
        for fila in con.execute(f"SELECT * FROM {tabla} WHERE job_id IS NOT NULL"):
            ref = base.get(fila["job_id"])
            if not ref:
                faltan += 1
                continue
            for k, v in ref["metricas"].items():
                if isinstance(v, float) and k in fila.keys() and fila[k] is not None:
                    d = abs(fila[k] - v) / (abs(v) + 1e-12)
                    peor = max(peor, d)
            n += 1
    print(f"{n} trabajos comparados; diferencia relativa maxima = {peor:.2e}")
    print("OK" if peor <= tol else f"FUERA DE TOLERANCIA ({tol})",
          f"| sin referencia: {faltan}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparar", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    comparar(a.tol) if a.comparar else correr()
