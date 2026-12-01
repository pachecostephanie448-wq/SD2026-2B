# Cambios de esta versión

## Problemas corregidos

| Problema | Qué pasaba | Arreglo |
|---|---|---|
| Conflicto de git en el README | El archivo tenía las marcas `<<<<<<< HEAD` / `=======` / `>>>>>>>` | README reescrito con los pasos completos |
| Datos de ruido | `objetos.csv` (100 filas) y `recortes.npy` eran aleatorios: `lidar_points` no se relacionaba con nada (correlaciones < 0.15). Los 34 resultados guardados tenían R² negativo y la CNN 31 % | Se borraron los datos, `resultados.db` y `modelos/`. Hay que generar los datos con `prepare_data.py` desde nuScenes |
| `resultados.db` montado como archivo | Si el archivo no existía, Docker creaba una **carpeta** con ese nombre y SQLite no abría | El estado vive en la carpeta `estado/` (`DB_PATH=estado/resultados.db`) |
| Datos copiados dentro de la imagen | `COPY . .` metía `objetos.csv` y `recortes.npy` en la imagen; al cambiar los datos había que reconstruir todo | Los datos van en `datos/`, montados de **solo lectura** en coordinador y nodos; `.dockerignore` los excluye |
| `nuscenes-devkit` no instala en Python 3.11 | Exige matplotlib < 3.6, que no tiene ruedas para 3.11 | `docker/Dockerfile.preparacion` con Python 3.9 y versiones fijas (verificadas) |
| Clase "otros" muy pequeña | Solo bicicletas y motos | Se agregaron conos y barreras (`movable_object.*` → categoría `obstacle` → clase `otros`) |
| `prepare_data.py` lento | Abría la imagen completa por cada anotación | Recorre por cuadro y reutiliza la imagen abierta; muestra avance |
| Versiones sin fijar | `pip install --upgrade pip` y `protobuf` sin versión | `pip==24.2`, `protobuf==5.27.2` |
| Nodo lento seguía entrenando | Tras reasignar, el nodo viejo seguía y escribía el **mismo** checkpoint que el nodo nuevo | Nueva llamada `ReportarAvance`: si el trabajo ya no es suyo, el coordinador responde `aceptado=false` y el nodo se detiene |
| CNN al final | Los trabajos se daban en orden de llegada; las CNN (las más largas) podían quedar al final con los demás nodos ociosos | Prioridad CNN → MLP → lineal (menor tiempo total) |

## Agregado

| Pieza | Archivo |
|---|---|
| Avance por época (MLP y CNN) en vivo | `ReportarAvance` en `analisis.proto`, `nodo.py`, `pipelines/*.py` |
| Dashboard en tiempo real (punto extra): nodos vivos/caídos, cola, avance, métricas, eventos | `dashboard/`, servicio `dashboard` en el compose, RPC de streaming `Eventos`, `eventos.py` |
| Cliente no interactivo (para scripts) | `client.py referencia / enviar / estado / mejor / exportar` |
| Medición automática 1/2/4 nodos con repeticiones, desde estado limpio | `scripts/medir.py` |
| Verificación de métricas por modelo | `scripts/verificar_metricas.py` |
| Demo de fallas e idempotencia | `scripts/demo_fallas.py` |
| Experimentos de la bitácora y generador de tablas | `scripts/experimentos.sh`, `scripts/tabla_bitacora.py` |
| Desde qué época se reanudó un trabajo | métrica `reanudado_desde_epoca` |
| Pruebas de la lógica del coordinador (9) | `tests/test_cola.py` |
| Lanzador sin Docker | `scripts/local.sh` |

## Varias laptops (segunda actualización)

| Cambio | Por qué |
|---|---|
| Checkpoints por gRPC (`Avance.checkpoint` → coordinador → `Trabajo.checkpoint`) | Antes vivían en una carpeta compartida que solo veían los nodos de la misma laptop |
| Hash de los datos en cada latido | Un nodo con otra copia de `datos/` no recibe trabajos (y se avisa en el dashboard) |
| `NODO_PREFIJO` (lap1, lap2…) | Saber en qué laptop corre cada trabajo |
| `docker-compose.remoto.yml` | Levantar solo nodos en las laptops extra, apuntando a la IP del coordinador |
| Tolerancia de 5 latidos (10 s) y latido sin reintentos | Con red WiFi o un nodo muy ocupado, un latido tarde ya no hace que se dé por caído a un nodo vivo |
| CNN por lotes (memoria de ~2.9 GB a ~1 GB) | Docker mataba a los nodos por pasar su límite de 2 GB |
| `demo_fallas.py --modo manual` | Para detener un nodo que está en otra laptop (o desconectarla del WiFi) |

## Cómo se probó

Con datos sintéticos (`prepare_data.py --sintetico`), coordinador y nodos como procesos:
- 9/9 pruebas de `tests/test_cola.py`;
- los 34 trabajos de referencia y los 4 experimentos por el sistema;
- demo de fallas: el nodo se detectó caído en 6 s, el trabajo se reasignó y se reanudó desde
  la época 7; el re-envío devolvió el resultado existente;
- `baseline.py` + `medir.py` con 1 y 2 nodos + `verificar_metricas.py`: las métricas de los 34
  trabajos coinciden exactamente con la referencia;
- dashboard revisado en el navegador.

Lo que **no** se pudo probar ahí: construir las imágenes Docker (sin acceso a Docker Hub) y
`prepare_data.py` con nuScenes real.
