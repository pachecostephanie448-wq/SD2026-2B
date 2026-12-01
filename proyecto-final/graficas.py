"""Grafica en vivo los resultados guardados por el coordinador en resultados.db.

Ejecutar en tu maquina. Primero copien la base del volumen de Docker:
  docker compose cp coordinador:/workspace/estado/resultados.db estado/resultados.db
    pip install pandas matplotlib numpy scikit-learn
    python graficas.py
"""
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

plt.ion()
fig = plt.figure(1, figsize=(12, 14))

# (tabla, titulo, columna, etiqueta, color)
PANELES = [
    ("resultados_RL", "Regresion Lineal - R² (test)", "r2", "R²", "blue"),
    ("resultados_RL", "Regresion Lineal - RMSE (test)", "rmse", "RMSE", "green"),
    ("resultados_MLP", "MLP - R² (test)", "r2", "R²", "blue"),
    ("resultados_MLP", "MLP - RMSE (test)", "rmse", "RMSE", "green"),
    ("resultados_CNN", "CNN - Accuracy (test)", "accuracy", "Accuracy", "purple"),
]


def leer(tabla):
    con = sqlite3.connect("file:estado/resultados.db?mode=ro", uri=True, timeout=10)
    try:
        return pd.read_sql(f"SELECT * FROM {tabla} ORDER BY id", con)
    finally:
        con.close()


while True:
    fig.clf()
    try:
        for i, (tabla, titulo, col, etiqueta, color) in enumerate(PANELES, 1):
            df = leer(tabla).dropna(subset=[col])
            ax = fig.add_subplot(len(PANELES), 1, i)
            ax.set_title(titulo)
            ax.set_ylabel(etiqueta)
            ax.grid(True)
            if len(df) == 0:
                ax.text(0.5, 0.5, "sin datos todavia", ha="center", va="center",
                        transform=ax.transAxes)
                continue
            ax.scatter(df["id"], df[col], color=color, label=f"{etiqueta} real")
            if len(df) >= 2:                      # tendencia lineal
                x = df["id"].to_numpy().reshape(-1, 1)
                ax.plot(df["id"], LinearRegression().fit(x, df[col]).predict(x),
                        color="red", linewidth=2, label="Tendencia")
            ax.legend()
        fig.axes[-1].set_xlabel("Trabajo terminado (id)")
        fig.tight_layout()
    except Exception as e:
        print("Esperando datos en resultados.db:", e)
    plt.pause(5)
