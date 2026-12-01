# Bitácora de experimentos

Todos los trabajos se enviaron **por el sistema distribuido** (`client.py` y `scripts/experimentos.py`).
Las tablas se generaron con `scripts/tabla_bitacora.py` a partir de los resultados del coordinador.

**Contexto común a todos los experimentos**

| Campo | Valor |
|---|---|
| Datos | nuScenes v1.0-mini, preparado con `prepare_data.py` |
| Partición (por escena) | train = escenas 1–6, validación = 7–8, prueba = 9–10 |
| Regresión | variable a predecir `lidar_points` (salvo E4); variables: distancia, tamaño, visibilidad, categoría (one-hot) y, con `ingenieria=true`, `1/d²` y `área/d²` |
| CNN | recortes de cada objeto; clases vehículo / peatón / otros (conos, barreras, bicicletas, motos) |
| Semilla | 42 en todos los trabajos |
| Métricas | regresión: RMSE y R² (validación y prueba); CNN: exactitud y matriz de confusión de prueba (filas = clase real, columnas = predicha, orden vehículo / peatón / otros) |
| Sistema | coordinador + 2 nodos (1 CPU y 2 GB cada uno) |

---

## REF — Conjunto de referencia (34 trabajos)

| Campo | |
|---|---|
| ID | REF |
| Hipótesis | La MLP debería superar a la regresión lineal porque la relación entre distancia y puntos de lidar no es lineal. En la regresión lineal la regularización (α) debería importar poco porque hay pocas variables y muchos datos. |
| Modelo y datos | Los tres modelos, variables con ingeniería (`1/d²`, `área/d²`) |
| Configuración | Lineal: Ridge/Lasso × α ∈ {0.01, 0.1, 1, 10}. MLP: 3 arquitecturas × 3 tasas × épocas ∈ {100, 300}. CNN: filtros ∈ {8, 16} × tasa ∈ {0.001, 0.003} × tamaño ∈ {32, 64}, 24 épocas. Semilla 42 |

**Mejor configuración de cada modelo (elegida por validación)**

| Modelo | Trabajos | Mejor job_id | Configuración | Validación | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|---|---|
| lineal | 8/8 | `8f8204849eea866f` | lasso, α=10, normalizar=True | RMSE=50.72 R²=0.8040 | RMSE=79.88 R²=0.7224 | 1.6 | d084e9bf1cf4 |
| mlp | 18/18 | `b9f547981fbc4025` | capas=[64, 32], épocas=100, tasa=0.003 | RMSE=55.51 R²=0.7652 | RMSE=75.07 R²=0.7548 | 31.8 | fc67eb3f68e9 |
| cnn | 8/8 | `5c36f9ef7e25d576` | épocas=24, filtros=16, tam_img=64, tasa=0.001 | exactitud=0.7811 | exactitud=0.6522 | 65.9 | d084e9bf1cf4 |

Matriz de confusión de prueba de la mejor CNN: `[[913, 64, 94], [218, 814, 416], [95, 53, 36]]`.
Aciertos por clase: vehículo 85.2 % (913/1071), peatón 56.2 % (814/1448), otros 19.6 % (36/184).

**Conclusión.** Se cumple solo en parte. La MLP gana en **prueba** (R² 0.755 contra 0.722), pero en
**validación** gana la regresión lineal (0.804 contra 0.765). La lineal compite tan bien porque ya
recibe `1/d²` y `área/d²`, que capturan casi toda la relación no lineal (ver E1). Las dos pierden
rendimiento de validación a prueba: las escenas de prueba son distintas a las de entrenamiento, y por
eso se particionó por escena. En la CNN, la clase "otros" es la más difícil (solo 19.6 % de aciertos)
porque tiene muy pocos ejemplos, y muchos peatones se confunden con "otros".

---

## E1 — Regresión lineal con y sin las variables físicas

| Campo | |
|---|---|
| ID / job_id | E1 / `ea470c58b4878fd9`, `ebbe8f567f51d4ef` |
| Hipótesis | Los puntos de lidar caen aproximadamente con el cuadrado de la distancia. Sin `1/d²` y `área/d²`, un modelo lineal no puede representar esa relación y el R² debería bajar mucho. |
| Modelo y datos | Ridge, α=1, normalizado |
| Configuración | `{"tipo": "ridge", "alpha": 1, "ingenieria": true / false, "seed": 42}` |

| job_id | Ingeniería | Val RMSE | Val R² | Test RMSE | Test R² | Tiempo (s) | Nodo |
|---|---|---|---|---|---|---|---|
| `ea470c58b4878fd9` | sí | 54.42 | 0.7744 | 76.01 | 0.7487 | 1.4 | 4bbbaf802b04 |
| `ebbe8f567f51d4ef` | no | 129.17 | −0.2711 | 165.23 | −0.1877 | 1.4 | 4bbbaf802b04 |

**Conclusión.** Se cumple, y muy claro. Sin las variables físicas el R² de prueba cae de 0.749 a −0.19:
el modelo queda **peor que predecir siempre el promedio**. Con ellas, un modelo lineal simple explica
75 % de la variación. Para la regresión lineal, la ingeniería de variables importa mucho más que la
regularización.

---

## E2 — MLP sin ingeniería de variables

| Campo | |
|---|---|
| ID / job_id | E2 / `1e79fd3853d422be`, `de8f4d573f777c69` |
| Hipótesis | Una MLP puede aprender sola la relación no lineal, así que quitar `1/d²` y `área/d²` debería afectarle mucho menos que a la regresión lineal (E1). |
| Modelo y datos | MLP [64, 32], tasa 0.003, 300 épocas |
| Configuración | `{"capas": [64, 32], "tasa": 0.003, "epocas": 300, "ingenieria": true / false, "seed": 42}` |

| job_id | Ingeniería | Val RMSE | Val R² | Test RMSE | Test R² | Tiempo (s) | Nodo |
|---|---|---|---|---|---|---|---|
| `1e79fd3853d422be` | sí | 55.96 | 0.7614 | 103.06 | 0.5379 | 26.9 | 4bbbaf802b04 |
| `de8f4d573f777c69` | no | 56.44 | 0.7573 | 104.35 | 0.5263 | 60.4 | 5deb27b7de70 |

**Conclusión.** Se cumple: con o sin las variables físicas la MLP da casi lo mismo (R² de prueba 0.538
contra 0.526), mientras que la regresión lineal pasó de 0.75 a −0.19. La red aprende sola la no
linealidad.

Hallazgo adicional: con **300 épocas** la MLP llega a R² de prueba de solo 0.54, mientras que la mejor
MLP del conjunto de referencia, con la misma arquitectura y tasa pero **100 épocas**, llega a 0.755. En
validación casi no se nota (0.761 contra 0.765), pero en prueba sí: entrenar de más sobreajusta a las
escenas de entrenamiento. (Los tiempos no son comparables entre sí: el segundo trabajo corrió en otro
nodo, compartiendo el CPU con otros trabajos.)

---

## E3 — CNN con más épocas

| Campo | |
|---|---|
| ID / job_id | E3 / `5c36f9ef7e25d576` (reutilizado del conjunto de referencia: el sistema lo reconoció por su job_id y no lo repitió), `b823f65267307929` |
| Hipótesis | Con el doble de épocas (48) la CNN debería mejorar en la clase "otros", la más pequeña, a cambio del doble de tiempo; podría empezar a sobreajustar. |
| Modelo y datos | CNN de 16 filtros, recortes de 64×64, tasa 0.001 |
| Configuración | `{"filtros": 16, "tasa": 0.001, "tam_img": 64, "epocas": 24 / 48, "seed": 42}` |

| job_id | Épocas | Val exactitud | Test exactitud | Matriz de confusión (test) | Tiempo (s) | Nodo |
|---|---|---|---|---|---|---|
| `5c36f9ef7e25d576` | 24 | 0.7811 | 0.6522 | [[913, 64, 94], [218, 814, 416], [95, 53, 36]] | 65.9 | d084e9bf1cf4 |
| `b823f65267307929` | 48 | 0.6987 | 0.6337 | [[723, 130, 218], [71, 931, 446], [58, 67, 59]] | 517.7 | 5deb27b7de70 |

Aciertos por clase en prueba:

| Épocas | Vehículo | Peatón | Otros |
|---|---|---|---|
| 24 | 85.2 % | 56.2 % | 19.6 % |
| 48 | 67.5 % | 64.3 % | 32.1 % |

**Conclusión.** Se cumple en parte. Con 48 épocas la CNN sí reconoce mejor "otros" (de 19.6 % a 32.1 %)
y peatones (de 56.2 % a 64.3 %), pero empeora mucho en vehículos (de 85.2 % a 67.5 %). La exactitud
total baja en prueba (0.652 → 0.634) y sobre todo en validación (0.781 → 0.699): hay **sobreajuste**.
Entrenar más no es mejor; habría que agregar regularización o más datos de "otros". (El tiempo del
trabajo de 48 épocas es mayor de lo esperado porque compartió el CPU con otros trabajos en su nodo.)

---

## E4 — MLP para predecir puntos de radar en vez de lidar

| Campo | |
|---|---|
| ID / job_id | E4 / `6401da675559bb32`, `163de409118534fd` |
| Hipótesis | El radar devuelve muchos menos puntos y depende más del material y la forma del objeto que de su tamaño, así que con las mismas variables el R² debería ser mucho menor que para lidar. |
| Modelo y datos | MLP [64, 32], tasa 0.003, 300 épocas |
| Configuración | `{"capas": [64, 32], "tasa": 0.003, "epocas": 300, "objetivo": "lidar_points" / "radar_points", "seed": 42}` |

| job_id | Variable a predecir | Val RMSE | Val R² | Test RMSE | Test R² | Tiempo (s) | Nodo |
|---|---|---|---|---|---|---|---|
| `6401da675559bb32` | lidar_points | 55.96 | 0.7614 | 103.06 | 0.5379 | 25.2 | 4bbbaf802b04 |
| `163de409118534fd` | radar_points | 2.09 | 0.2055 | 1.43 | 0.0827 | 26.4 | 4bbbaf802b04 |

**Conclusión.** Se cumple. Con las mismas variables, el R² para radar es de solo 0.21 en validación y
0.08 en prueba, contra 0.76 y 0.54 para lidar. El RMSE de radar es pequeño (≈ 2 puntos) solo porque el
radar devuelve muy pocos puntos por objeto, no porque el modelo sea bueno: casi no explica la variación.
Para predecir radar harían falta otras variables, como la velocidad del objeto o el material.

---

## Resumen de aprendizajes

1. Para la regresión lineal, darle las variables físicas correctas (`1/d²`) importa muchísimo más que
   la regularización (E1).
2. La MLP aprende sola esa no linealidad (E2), pero se sobreajusta si se entrena de más: 100 épocas
   generalizan mejor que 300.
3. La CNN también se sobreajusta con más épocas (E3); la clase "otros" es el punto débil por tener pocos
   ejemplos.
4. Validación y prueba pueden dar conclusiones distintas porque son escenas diferentes. Por eso la
   partición se hizo por escena y se reportan ambas.
5. El sistema reconoció y reutilizó un trabajo que ya existía (E3, 24 épocas) gracias a la idempotencia
   por `job_id`.
