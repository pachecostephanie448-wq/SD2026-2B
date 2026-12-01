"""Conjunto de referencia del PDF: 8 lineal + 18 MLP + 8 CNN = 34 trabajos."""

REFERENCIA = {
    "lineal": ({"normalizar": True},
               {"tipo": ["ridge", "lasso"], "alpha": [0.01, 0.1, 1, 10]}),
    "mlp": ({},
            {"capas": [[32], [64], [64, 32]],
             "tasa": [0.001, 0.003, 0.01],
             "epocas": [100, 300]}),
    # Ajusta 'epocas' para que un trabajo de CNN dure >= 1 minuto en tu equipo.
    "cnn": ({"epocas": 24},
            {"filtros": [8, 16], "tasa": [0.001, 0.003], "tam_img": [32, 64]}),
}
