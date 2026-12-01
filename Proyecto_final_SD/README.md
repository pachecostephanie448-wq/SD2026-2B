# Servidor distribuido de pipelines de entrenamiento

Coordinador + nodos por gRPC en Docker. Entrena regresión lineal, MLP y CNN sobre nuScenes
mini, reparte los trabajos entre nodos, tolera caídas y guarda cada resultado en
`resultados.db` (en el volumen de Docker `estado`). Incluye dashboard en tiempo real (punto extra).

## Inicio rápido para el equipo

Una laptop es la **principal** (coordinador + dashboard + un nodo); las demás corren **solo nodos**
que se conectan a ella por la red. Guía completa: [`docs/VARIAS_LAPTOPS.md`](docs/VARIAS_LAPTOPS.md).

1. Instalen **Docker Desktop** y ábranlo.
2. Clonen el repositorio:
   ```powershell
   git clone https://github.com/pachecostephanie448-wq/SD2026-2B.git
   cd SD2026-2B/Proyecto_final_SD
   ```
3. Copien la carpeta **`datos/`** que les pase la laptop principal (por USB o Drive) dentro de la
   carpeta del repositorio. No va en git porque pesa más de 100 MB, y debe ser **la misma copia** en
   todas las laptops: el coordinador compara un hash y no le da trabajo a un nodo con datos distintos.
4. Conéctense a la misma red que la laptop principal y levanten su nodo (cambien la IP por la de la
   laptop principal y `lap2` por su número):
   ```powershell
   Test-NetConnection 192.168.1.50 -Port 50051
   $env:COORDINADOR = "192.168.1.50:50051"
   $env:NODO_PREFIJO = "lap2"
   docker compose -f docker-compose.remoto.yml up -d --build --scale nodo=1
   ```
5. Su nodo debe aparecer en el dashboard: http://192.168.1.50:8080

| Archivo | Para qué |
|---|---|
| `docs/VARIAS_LAPTOPS.md` | **Cómo conectar varias laptops** (coordinador en una, nodos en las demás) |
| `docs/CAMBIOS.md` | Qué se corrigió y agregó en esta versión, y por qué |
| `docs/DEMO.md` | Guion de la demostración en vivo |
| `docs/REPORTE_MEDICION.md` | Plantilla del reporte de medición |
| `bitacora.md` | Bitácora de experimentos (llenar con datos reales) |

## Estructura

```
analisis.proto        contrato gRPC (usuario, nodos, avance y flujo de eventos)
coordinador.py        servidor gRPC: peticiones, reparto, avance, flujo de eventos
cola.py               logica del coordinador: cola, heartbeat, timeout, reintentos,
                      idempotencia, circuit breaker; estado en SQLite
eventos.py            bus de eventos acotado para el dashboard
nodo.py               worker: heartbeat, pide trabajo, bulkhead, reporta avance/resultado
pipelines/            lineal.py, mlp.py, cnn.py (misma interfaz) + comun.py
client.py             menu interactivo o comandos (referencia, enviar, estado, mejor, exportar)
referencia.py         conjunto de referencia: 8 lineal + 18 MLP + 8 CNN = 34 trabajos
prepare_data.py       nuScenes -> datos/objetos.csv + datos/recortes.npy
baseline.py           T_base: los 34 trabajos en serie, sin el sistema
dashboard/            app.py (gRPC -> navegador) + static/index.html
scripts/              medir.py, verificar_metricas.py, demo_fallas.py, experimentos.sh,
                      tabla_bitacora.py, local.sh
docker/               Dockerfile.preparacion (Python 3.9 para nuscenes-devkit)
tests/test_cola.py    pruebas de la logica del coordinador
```

Carpetas del host: `datos/` (los datos preparados) y `resultados/` (baseline, mediciones).
La base de datos y los modelos viven en los volúmenes de Docker `estado` y `modelos`:
SQLite en una carpeta de Windows montada es muy lento y traba al coordinador. Para copiar la
base al host: `docker compose cp coordinador:/workspace/estado/resultados.db ./resultados.db`.

## Paso 1. Preparar los datos de nuScenes (una sola vez)

`nuscenes-devkit` no instala en Python 3.11 o más nuevo, así que usen el contenedor de preparación:

```bash
docker build -f docker/Dockerfile.preparacion -t prep-nuscenes .
# Linux / Mac:
docker run --rm -v /ruta/a/nuscenes:/nuscenes:ro -v "$PWD/datos:/salida" prep-nuscenes
# Windows (PowerShell):
docker run --rm -v C:\ruta\a\nuscenes:/nuscenes:ro -v ${PWD}\datos:/salida prep-nuscenes
```

`/ruta/a/nuscenes` es la carpeta que contiene `v1.0-mini/`, `samples/`, `sweeps/` y `maps/`.
Sin Docker: Python 3.9 + `pip install -r docker/requirements-preparacion.txt` +
`python prepare_data.py --dataroot /ruta/a/nuscenes`.

Revisen la salida: deben ser **miles** de objetos repartidos en las escenas 1 a 10
(train = 1–6, val = 7–8, test = 9–10). Si ven 100 o 600 objetos, son datos de prueba.

> Solo para probar el sistema sin nuScenes: `python3 prepare_data.py --sintetico`
> (deja `datos/DATOS_SINTETICOS.txt` y el coordinador avisa). **No reporten esas métricas.**

## Paso 2. Levantar el sistema

```bash
docker compose up -d --build --scale nodo=2       # coordinador + 2 nodos + dashboard
docker compose ps                                 # esperar a que todo diga "healthy"
```

Dashboard: **http://localhost:8080**

![Dashboard](docs/dashboard.png)

## Paso 3. Usar el sistema

```bash
docker compose run --rm cliente                                     # menu interactivo
docker compose run --rm cliente python3 client.py referencia --esperar
docker compose run --rm cliente python3 client.py enviar --modelo mlp \
    --config '{"capas":[64,32]}' --grid '{"tasa":[0.001,0.01]}' --esperar
docker compose run --rm cliente python3 client.py estado
docker compose run --rm cliente python3 client.py mejor
docker compose run --rm cliente python3 client.py exportar resultados/sistema.json
```

Cualquier modelo distinto de `lineal`, `mlp` o `cnn` se rechaza con `INVALID_ARGUMENT`.

Hiperparámetros por modelo (lo que no se manda toma su valor por defecto; `seed` = 42):

| Modelo | Claves |
|---|---|
| lineal | `tipo` (ridge/lasso), `alpha`, `normalizar`, `ingenieria`, `objetivo` |
| mlp | `capas`, `tasa`, `epocas`, `ingenieria`, `objetivo` |
| cnn | `filtros`, `tasa`, `epocas`, `tam_img`, `lote` |

## Paso 4. Medir la reducción de tiempo

En la máquina host (no en un contenedor) necesitan Python con gRPC para los scripts:
```bash
pip install grpcio==1.64.1 grpcio-tools==1.64.1 protobuf==5.27.2 pandas numpy
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. analisis.proto
```

```bash
# 1) Ajusten "epocas" de la CNN en referencia.py para que cada CNN dure >= 1 minuto
#    (vean el tiempo de cada trabajo en el dashboard o con client.py mejor)
docker compose build
# 2) T_base: los 34 trabajos en serie, con los mismos limites que un nodo (1 CPU, 1 hilo)
#    Windows PowerShell:
docker run --rm --cpus=1 -e TORCH_THREADS=1 -e OMP_NUM_THREADS=1 -v "${PWD}\datos:/workspace/datos:ro" -v "${PWD}\resultados:/workspace/resultados" grpc-img python3 baseline.py
#    Linux/Mac: igual, con "$PWD/datos:..." y "$PWD/resultados:..."
# 3) T_distribuido con 1, 2 y 4 nodos (borra los volumenes estado y modelos entre corridas)
python scripts/medir.py --modo docker --nodos 1 2 4 --repeticiones 3
# 4) Las metricas del sistema deben coincidir con la referencia
python scripts/verificar_metricas.py resultados/baseline.json resultados/sistema_N2_r1.json
```

Copien `resultados/resumen_medicion.md` y la tabla de verificación a `docs/REPORTE_MEDICION.md`.
`reducción % = (T_base − T_dist) / T_base · 100`. Importante: nodos × CPUs por nodo (1 en
el compose) no debe pasar de los núcleos de su máquina, y `TORCH_THREADS`/`OMP_NUM_THREADS`
deben ser iguales a las CPUs del nodo (más hilos que CPUs lo hacen mucho más lento).

## Paso 5. Experimentos y bitácora

```bash
python scripts/experimentos.py                       # 4 experimentos; al final imprime sus tablas
python scripts/tabla_bitacora.py --referencia        # tabla del conjunto de referencia
python scripts/tabla_bitacora.py <job_id> <job_id>   # tabla de un experimento
# (tabla_bitacora pide los datos al coordinador por gRPC: el sistema debe estar levantado)
```
Peguen las tablas en `bitacora.md` y escriban hipótesis y conclusión con sus palabras.

## Paso 6. Demostración de fallas

```bash
python scripts/demo_fallas.py --modo docker
```
Envía una CNN dos veces (mismo `job_id`), prueba un modelo inválido, hace `docker kill` del
nodo que la está corriendo y muestra la reasignación y la reanudación desde el checkpoint.
Guion completo en `docs/DEMO.md`.

## Varias laptops

Coordinador en una laptop y nodos en las demás, conectados por gRPC en la red local. En las laptops
extra: `docker compose -f docker-compose.remoto.yml up -d --build` con las variables `COORDINADOR`
(IP:50051 de la laptop principal) y `NODO_PREFIJO` (lap2, lap3…). Los checkpoints viajan por gRPC,
así que un trabajo de una laptop caída sigue en otra desde donde iba. Paso a paso, con firewall y
diagnóstico: `docs/VARIAS_LAPTOPS.md`.

## Sin Docker (pruebas rápidas, Linux/Mac/WSL)

```bash
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 pandas==2.2.2 scikit-learn==1.5.0 joblib==1.4.2 grpcio==1.64.1 grpcio-tools==1.64.1 pytest
python3 prepare_data.py --sintetico
python3 -m pytest -q tests/
bash scripts/local.sh iniciar 2            # coordinador + 2 nodos + dashboard
python3 scripts/demo_fallas.py --modo local
bash scripts/local.sh detener
```

## Arquitectura

```
 cliente ──gRPC──►  COORDINADOR  ◄──gRPC──  nodo 1..N
                    cola + estado          heartbeat cada 2 s, pide trabajo cuando tiene cupo,
                    (volumen estado)       ejecuta lineal/mlp/cnn, reporta avance por epoca
                         │                  └─► volumen modelos/<job_id>/ (checkpoint, modelo, metricas)
                         │ gRPC streaming (Eventos) + ConsultarEstado
                         ▼
                     dashboard ──SSE──► navegador :8080
```

## Patrones

| Patrón | Dónde | Razón |
|---|---|---|
| Coordinador con cola | `cola.py` | genera el grid, mantiene los estados pendiente/corriendo/terminado/fallido y sabe a quién se dio cada trabajo |
| Health check + heartbeat | `nodo.py`, `Cola.revisar` | 3 latidos perdidos → nodo caído y sus trabajos vuelven a la cola; un nodo que no ha verificado sus datos (`listo=false`) no recibe trabajo; health check de Docker con `/tmp/listo` |
| Timeout | `Cola.revisar`, `timeout=` en llamadas gRPC | plazo por modelo (60 / 300 / 900 s); al vencer se reasigna |
| Retry con backoff + jitter | `reintento.py`, `Cola.reportar` | llamadas gRPC pasajeras y trabajos fallidos (máx. 3 intentos); es seguro por la idempotencia |
| Idempotencia | `calcular_job_id`, `Cola.reportar`, `escribir_atomico` | job_id = hash(modelo, config, versión de datos, semilla); un resultado por job_id (`UNIQUE`); escritura atómica (`os.replace`); semillas fijas |
| Bulkhead (recomendado) | `nodo.py`, compose, `eventos.py` | límite por modelo y nodo (2 lineales, 1 MLP, 1 CNN) + límites de CPU/memoria; el dashboard aislado con colas acotadas |
| Consumidores competidores (recomendado) | `PedirTrabajo` | los nodos piden trabajo al quedar libres; los rápidos toman más; CNN primero para no dejarlas al final |
| Circuit breaker (recomendado) | `Cola._fallo_nodo` | 3 fallos o timeouts seguidos → no se le envía nada 30 s |

## Tolerancia a fallos

- **Nodo cae**: `docker kill <nodo>` o desconectar su laptop → sin heartbeat 10 s (5 latidos) →
  trabajos reasignados; el checkpoint (MLP cada 10 épocas, CNN cada época), que el nodo manda al
  coordinador por gRPC, evita empezar de cero aunque el trabajo pase a otra laptop.
- **Datos distintos**: el nodo manda el hash de sus datos en cada latido; si no coincide con el del
  coordinador no recibe trabajos.
- **Nodo lento**: `RETRASO_S=120` en un nodo; vence el plazo y se reasigna. Cuando el nodo lento
  reporta avance, el coordinador le responde que el trabajo ya no es suyo y se detiene; si aun
  así manda un resultado, se descarta.
- **Envío repetido**: mismo trabajo ⇒ mismo job_id ⇒ "ya existía", sin duplicar.
- **Coordinador cae**: todo el estado está en `resultados.db` (volumen `estado`); con `restart: unless-stopped`
  vuelve, devuelve a la cola lo que estaba corriendo y los nodos retoman con sus latidos (los
  checkpoints compartidos evitan empezar de cero).

## Límites conocidos

- Los checkpoints se mandan al coordinador cada ~5 s; si un nodo cae, el trabajo se reanuda desde
  el último checkpoint recibido (puede repetir unas pocas épocas).
- `prepare_data.py` con nuScenes real no se pudo probar en el entorno donde se hicieron estos
  cambios (sin el dataset); revisen el conteo de objetos y escenas al correrlo.
