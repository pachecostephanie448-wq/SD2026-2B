"""Pipeline 1: regresion lineal (Ridge / Lasso)."""
import os

import joblib
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipelines.comun import (escribir_atomico, fijar_semilla, metricas_reg,
                             preparar_tabla)


def ejecutar(config, dir_salida, avance=None):
    os.makedirs(dir_salida, exist_ok=True)
    seed = int(config.get("seed", 42))
    fijar_semilla(seed)

    tipo = config.get("tipo", "ridge")
    alpha = float(config.get("alpha", 1.0))
    normalizar = bool(config.get("normalizar", True))

    if tipo == "ridge":
        reg = Ridge(alpha=alpha)
    elif tipo == "lasso":
        reg = Lasso(alpha=alpha, max_iter=100000, random_state=seed)
    else:
        raise ValueError(f"tipo invalido: {tipo}")

    partes, cols = preparar_tabla(config)

    pasos = ([StandardScaler()] if normalizar else []) + [reg]
    modelo = make_pipeline(*pasos)
    modelo.fit(*partes["train"])

    res = {"variables": cols, "objetivo": config.get("objetivo", "lidar_points")}
    for nombre in ("val", "test"):
        X, y = partes[nombre]
        rmse, r2 = metricas_reg(y, modelo.predict(X) if len(y) else y)
        pref = "" if nombre == "test" else "val_"
        res[pref + "rmse"], res[pref + "r2"] = rmse, r2
        res["n_" + nombre] = int(len(y))

    escribir_atomico(os.path.join(dir_salida, "modelo.joblib"),
                     lambda tmp: joblib.dump(modelo, tmp))
    return res
