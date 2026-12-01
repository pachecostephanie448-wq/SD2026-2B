"""Pipeline 2: MLP (scikit-learn) con checkpoints por job."""
import os

import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from pipelines.comun import (escribir_atomico, fijar_semilla, metricas_reg,
                             preparar_tabla)

CADA = 10   # epocas entre checkpoints


def ejecutar(config, dir_salida, avance=None):
    """avance(epoca, epocas, perdida): lo da el nodo para reportar en vivo; si lanza
    una excepcion (trabajo cancelado) el entrenamiento se detiene."""
    os.makedirs(dir_salida, exist_ok=True)
    seed = int(config.get("seed", 42))
    fijar_semilla(seed)

    capas = tuple(int(c) for c in config.get("capas", [64]))
    tasa = float(config.get("tasa", 0.001))
    epocas = int(config.get("epocas", 100))

    partes, cols = preparar_tabla(config)
    Xtr, ytr = partes["train"]

    ruta_ckpt = os.path.join(dir_salida, "checkpoint.joblib")

    if os.path.exists(ruta_ckpt):                      # reanudar
        est = joblib.load(ruta_ckpt)
        sx, my, sy = est["sx"], est["my"], est["sy"]
        modelo, epoca0 = est["modelo"], est["epoca"]
    else:
        sx = StandardScaler().fit(Xtr)
        my, sy = float(ytr.mean()), float(ytr.std()) or 1.0
        modelo = MLPRegressor(hidden_layer_sizes=capas,
                              learning_rate_init=tasa,
                              batch_size=32, random_state=seed)
        epoca0 = 0

    Xs = sx.transform(Xtr)
    ys = (ytr - my) / sy

    for e in range(epoca0, epocas):
        modelo.partial_fit(Xs, ys)                     # 1 epoca
        if avance:
            avance(e + 1, epocas, float(modelo.loss_))
        if (e + 1) % CADA == 0 and e + 1 < epocas:
            est = {"sx": sx, "my": my, "sy": sy, "modelo": modelo, "epoca": e + 1}
            escribir_atomico(ruta_ckpt, lambda tmp: joblib.dump(est, tmp))

    def predecir(X):
        return modelo.predict(sx.transform(X)) * sy + my

    res = {"variables": cols, "capas": list(capas), "perdida_final": float(modelo.loss_),
           "reanudado_desde_epoca": epoca0}
    for nombre in ("val", "test"):
        X, y = partes[nombre]
        rmse, r2 = metricas_reg(y, predecir(X) if len(y) else y)
        pref = "" if nombre == "test" else "val_"
        res[pref + "rmse"], res[pref + "r2"] = rmse, r2
        res["n_" + nombre] = int(len(y))

    escribir_atomico(os.path.join(dir_salida, "modelo.joblib"),
                     lambda tmp: joblib.dump({"sx": sx, "my": my, "sy": sy,
                                              "modelo": modelo}, tmp))
    if os.path.exists(ruta_ckpt):
        os.remove(ruta_ckpt)
    return res
