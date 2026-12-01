# Guion de la demostración en vivo (~10 min)

Antes de entrar: datos reales en `datos/`, `docker compose build` hecho, Python con gRPC en el
host (ver README, paso 4), navegador en http://localhost:8080, dos terminales abiertas.

## 1. Levantar (1 min)
```bash
docker compose down
docker compose up -d --scale nodo=3
docker compose ps            # todo "healthy"
```
En el dashboard aparecen 3 nodos VIVO. Mencionar: un nodo solo recibe trabajo cuando está
listo (verificó datos e imagen) y cada contenedor tiene límite de CPU y memoria.

## 2. Validación y conjunto de referencia (2 min)
```bash
docker compose run --rm cliente python3 client.py enviar --modelo svm      # INVALID_ARGUMENT
docker compose run --rm cliente python3 client.py referencia
```
En el dashboard: 34 trabajos; las CNN salen primero; cada nodo corre a la vez como máximo
una CNN, una MLP y dos lineales (bulkhead); época y pérdida avanzan en vivo.

## 3. Falla + idempotencia (3 min)
```bash
python scripts/demo_fallas.py --modo docker
```
Narrar mientras corre:
1. el mismo trabajo enviado dos veces → mismo `job_id`, el segundo "ya existía";
2. `docker kill` del contenedor que corre la CNN;
3. en el dashboard el nodo pasa a **CAÍDO** a los ~10 s (5 latidos perdidos) y aparece el evento
   de reasignación; sube el contador de **reasignados**;
4. otro nodo la retoma desde el checkpoint ("reanudado desde la época k") y queda un solo resultado.

### Con varias laptops
`python scripts/demo_fallas.py --modo manual`: cuando el script lo pida, desconecten del WiFi la
laptop donde corre la CNN (o `docker compose -f docker-compose.remoto.yml kill nodo` en ella). El
trabajo sigue en otra laptop desde el checkpoint. Ver `docs/VARIAS_LAPTOPS.md`.

## 4. Coordinador caído (1 min, opcional)
```bash
docker compose kill coordinador && docker compose up -d coordinador
```
El dashboard muestra "coordinador no disponible" y se reconecta solo; la cola se recupera de
`estado/resultados.db` y los nodos siguen.

## 5. Nodo lento (opcional)
```bash
docker compose run -d -e RETRASO_S=120 nodo
```
Con `TIMEOUT_LINEAL=60`, sus trabajos vencen el plazo y se reasignan; tras 3 timeouts se abre
su circuit breaker (el dashboard lo marca).

## 6. Resultados (1 min)
```bash
docker compose run --rm cliente python3 client.py mejor
```

## Preguntas típicas
- **¿Por qué no se duplica el resultado si el nodo muerto revive?** La tabla de resultados tiene
  `job_id UNIQUE` y `reportar` descarta todo lo que llegue después del primero. Además, cuando el
  nodo viejo reporta avance, el coordinador le dice que el trabajo ya no es suyo y se detiene.
- **¿Cómo saben que el reintento dio lo mismo?** Semillas fijas y checkpoint con el estado completo
  (pesos, optimizador y generador aleatorio); `verificar_metricas.py` compara contra la referencia.
- **¿Y si se cae el dashboard?** Nada: es un contenedor aparte y el coordinador publica los
  eventos sin bloquear, en colas acotadas.
