"""Utilidades comunes a los tres pipelines.

- Particion POR ESCENA (igual para todos los equipos):
    train = escenas 1-6, val = escenas 7-8, test = escenas 9-10
- Semillas fijas, escritura atomica y job_id determinista.
"""
import hashlib
import json
import os
import random
from functools import lru_cache

import numpy as np
import pandas as pd

DATOS_DIR = os.getenv("DATOS_DIR", "datos")
MODELOS_DIR = os.getenv("MODELOS_DIR", "modelos")
RUTA_CSV = os.path.join(DATOS_DIR, "objetos.csv")
RUTA_NPY = os.path.join(DATOS_DIR, "recortes.npy")
RUTA_FLAG = os.path.join(DATOS_DIR, "DATOS_SINTETICOS.txt")

ESCENAS = {
    "train": {1, 2, 3, 4, 5, 6},
    "val": {7, 8},
    "test": {9, 10},
}

CATEGORIAS = ["bicycle", "bus", "motorcycle", "pedestrian", "vehicle", "obstacle"]
GRUPOS = {                      # agrupacion de categorias para la CNN
    "vehicle": "vehiculo", "bus": "vehiculo",
    "pedestrian": "peaton",
    "bicycle": "otros", "motorcycle": "otros",
    "obstacle": "otros",          # conos y barreras (movable_object.*)
}
CLASES = ["vehiculo", "peaton", "otros"]

BASE = ["distance", "width", "length", "height", "visibility"]


# ---------------------------------------------------------------- datos

def es_sintetico():
    return os.path.exists(RUTA_FLAG)


@lru_cache(maxsize=1)
def version_datos():
    """Hash corto del contenido de los datos: entra en el job_id."""
    h = hashlib.sha1()
    for ruta in (RUTA_CSV, RUTA_NPY):
        with open(ruta, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:10]


def fijar_semilla(seed):
    random.seed(seed)
    np.random.seed(seed)


def preparar_tabla(config):
    """Devuelve ({'train':(X,y),'val':..,'test':..}, nombres_de_variables).

    Variables (segun el PDF): distancia, tamano, categoria y visibilidad.
    Con config['ingenieria'] (por defecto True) se agregan dos variables
    fisicamente motivadas: los puntos lidar de un objeto caen ~ 1/distancia^2
    y crecen con su area frontal.
    """
    df = pd.read_csv(RUTA_CSV)
    objetivo = config.get("objetivo", "lidar_points")

    if objetivo not in df.columns or objetivo in ("category", "scene_id"):
        raise ValueError(f"Objetivo invalido: {objetivo}")

    cols = list(BASE)

    if config.get("ingenieria", True):
        d2 = df["distance"] ** 2 + 1.0
        df["inv_dist2"] = 1000.0 / d2
        df["area_sobre_dist2"] = 1000.0 * df["width"] * df["height"] / d2
        cols += ["inv_dist2", "area_sobre_dist2"]

    for c in CATEGORIAS:
        df["cat_" + c] = (df["category"] == c).astype(float)
        cols.append("cat_" + c)

    cols = [c for c in cols if c != objetivo]

    partes = {}
    for nombre, escenas in ESCENAS.items():
        s = df[df["scene_id"].isin(escenas)]
        partes[nombre] = (s[cols].to_numpy(float), s[objetivo].to_numpy(float))

    if len(partes["train"][1]) == 0:
        raise ValueError("No hay filas de entrenamiento (escenas 1-6)")

    return partes, cols


def cargar_imagenes():
    """(X uint8 [N,64,64,3], y int, escena) alineados fila a fila con objetos.csv."""
    df = pd.read_csv(RUTA_CSV)
    X = np.load(RUTA_NPY)
    if len(X) != len(df):
        raise ValueError("recortes.npy y objetos.csv no tienen el mismo numero de filas")
    y = df["category"].map(GRUPOS).map(CLASES.index).to_numpy(int)
    return X, y, df["scene_id"].to_numpy(int)


def metricas_reg(y, pred):
    if len(y) == 0:
        return None, None
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    var = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - np.sum((y - pred) ** 2) / var) if var > 0 else None
    return rmse, r2


# ------------------------------------------------------- idempotencia

def normalizar_config(config):
    c = dict(config)
    c.setdefault("seed", 42)
    return c


def calcular_job_id(modelo, config):
    """Hash de (modelo, configuracion, version de datos, semilla)."""
    base = json.dumps(
        {"modelo": modelo, "config": normalizar_config(config),
         "datos": version_datos()},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(base.encode()).hexdigest()[:16]


def escribir_atomico(ruta, escribir):
    """escribir(tmp) crea el archivo temporal; luego se renombra."""
    tmp = f"{ruta}.tmp{os.getpid()}"
    escribir(tmp)
    os.replace(tmp, ruta)


def guardar_json_atomico(ruta, obj):
    def _w(tmp):
        with open(tmp, "w") as f:
            json.dump(obj, f)
    escribir_atomico(ruta, _w)
