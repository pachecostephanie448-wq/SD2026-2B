# Reporte de medición

## Hardware y configuración

| Campo | Valor |
|---|---|
| Máquina | 6 núcleos, Windows con Docker Desktop (WSL 2) — RAM: ___ GB (completar) |
| Límites por nodo | 1 CPU, 2 GB de memoria, `TORCH_THREADS=1`, `OMP_NUM_THREADS=1` |
| Coordinador | 1 CPU, 1 GB; estado en SQLite dentro de un volumen de Docker |
| Datos | nuScenes v1.0-mini preparado con `prepare_data.py`; partición por escena (train 1–6, val 7–8, test 9–10) |
| Conjunto de referencia | 34 trabajos: 8 regresión lineal + 18 MLP + 8 CNN (24 épocas) |

## Método

- **T_base**: los 34 trabajos uno tras otro con `baseline.py`, sin el sistema, en un contenedor con
  **los mismos recursos que un nodo** (`docker run --cpus=1`, 1 hilo de PyTorch y de numpy).
- **T_distribuido**: `scripts/medir.py --modo docker`. Cada corrida parte de estado limpio (se borran
  los volúmenes `estado` y `modelos`; si no, la idempotencia devolvería los resultados anteriores al
  instante). El tiempo **incluye el arranque de los contenedores**, el registro de los nodos y toda la
  comunicación gRPC.
- 2 repeticiones por cada número de nodos (1, 2 y 4).
- Reducción (%) = (T_base − T_distribuido) / T_base × 100.

## Resultados

**T_base = 1089.5 s** (lineal + MLP: 219.7 s; CNN: 869.8 s)

| Nodos | Repeticiones | T promedio (s) | Desv. estándar (s) | Mín–máx (s) | Aceleración | Reducción vs T_base |
|---|---|---|---|---|---|---|
| 1 | 2 | 1383.8 | 18.5 | 1370.7–1396.9 | 0.79× | −27.0 % |
| 2 | 2 | 878.0 | 105.0 | 803.8–952.3 | 1.24× | **19.4 %** |
| 4 | 2 | 761.0 | 64.8 | 715.1–806.8 | 1.43× | **30.2 %** |

![Tiempos por número de nodos](tiempos.png)

### Reasignaciones en cada corrida

| Corrida | Reasignaciones | Tiempo (s) | Reducción |
|---|---|---|---|
| 1 nodo, rep. 1 | 1 | 1396.9 | −28.2 % |
| 1 nodo, rep. 2 | 2 | 1370.7 | −25.8 % |
| 2 nodos, rep. 1 | 0 | 803.8 | 26.2 % |
| 2 nodos, rep. 2 | 5 | 952.3 | 12.6 % |
| 4 nodos, rep. 1 | 0 | 715.1 | 34.4 % |
| 4 nodos, rep. 2 | 2 | 806.8 | 25.9 % |

Las corridas sin reasignaciones son las más rápidas: **26.2 % con 2 nodos y 34.4 % con 4**.

## Interpretación

1. **Con 1 nodo el sistema es más lento que la baseline (−27 %).** Es el costo del sistema: arrancar
   contenedores, registrar el nodo, los latidos y la comunicación gRPC. Además, el nodo corre a la vez
   una CNN, una MLP y lineales (bulkhead) en un solo CPU, y se turnan el procesador. La baseline los
   corre de uno en uno sin esa competencia. Por eso un solo nodo nunca gana.
2. **Agregar nodos sí reduce el tiempo**: 1384 s → 878 s → 761 s.
3. **¿Por qué no llega al ideal (50 % con 2, 75 % con 4)?**
   - **La CNN más larga marca el final.** Con 4 nodos el límite teórico es
     max(T_base / 4, CNN más larga) ≈ max(272 s, 227 s), y dentro del nodo esa CNN tarda más porque
     comparte el CPU con otros trabajos.
   - **Costo fijo por corrida** (contenedores, registro, gRPC), que pesa más cuanto más corto es el total.
   - **Reasignaciones**: cuando un nodo se retrasa en sus latidos o se cae, sus trabajos se repiten
     desde el último checkpoint. Esto explica la diferencia entre repeticiones (desv. estándar de 65–105 s).
4. **Los 34 trabajos terminaron en todas las corridas**, incluidas las que tuvieron reasignaciones: la
   tolerancia a fallos funcionó con fallas reales, no solo inyectadas.

## Hallazgo durante la medición: memoria de la CNN

En la primera medición, 2 y 4 nodos casi no mejoraban (2 nodos: 1103.8 s, −1.3 %; 4 nodos: 1055.7 s,
3.1 %) y hubo hasta **17 reasignaciones** en una corrida. La causa: la CNN convertía todas las imágenes
a decimales de golpe y llegaba a **~2.9 GB**, por encima del límite de 2 GB del nodo, así que Docker
mataba el contenedor. Se corrigió convirtiendo por lotes (pico de ~0.9–1.2 GB). El cambio no altera los
resultados: las métricas siguen siendo idénticas a la baseline. Tras el arreglo, las reasignaciones
bajaron a 0–5 por corrida y aparecieron las reducciones reportadas arriba.

Otros dos ajustes necesarios para una comparación justa:
- La baseline se corrió con `--cpus=1`. `docker compose run` no aplicaba el límite de CPU.
- `OMP_NUM_THREADS=1` en los nodos: con 2 hilos en 1 CPU, numpy y scikit-learn se peleaban por el
  procesador y todo era mucho más lento.

## Métricas correctas (sistema vs referencia)

`scripts/verificar_metricas.py` compara trabajo por trabajo (mismo `job_id`) las métricas del sistema
contra la baseline. Se revisaron una corrida sin reasignaciones (2 nodos, rep. 1) y una con
reasignaciones (4 nodos, rep. 2):

| Modelo | Trabajos | Coinciden (N2 r1) | Coinciden (N4 r2) | Máx. diferencia relativa | Tolerancia |
|---|---|---|---|---|---|
| lineal (RMSE, R² val/test) | 8 | 8/8 | 8/8 | 0 | 1e-06 |
| MLP (RMSE, R² val/test) | 18 | 18/18 | 18/18 | 0 | 1e-03 |
| CNN (exactitud val/test) | 8 | 8/8 | 8/8 | 0 | 1e-03 |

Las métricas son **idénticas**, sin importar en qué nodo corrió cada trabajo ni si fue reasignado y
reanudado desde un checkpoint. Esto se debe a las semillas fijas y a que el checkpoint guarda el estado
completo (pesos, optimizador y generador aleatorio).

## Nota sobre la duración de las CNN

Medidas en la baseline, las CNN duran 34–227 s (promedio de unos 109 s). Las dos configuraciones más
ligeras (8 filtros, imagen de 32×32) duran 34 s y 43 s aisladas, por debajo del minuto. Dentro del
sistema, donde comparten el CPU con otros trabajos, todas tardan más de un minuto.
