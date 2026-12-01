# Correr el sistema en varias laptops

Una laptop es la **principal**: corre el coordinador, el dashboard y uno o más nodos. Las demás
corren **solo nodos**, que se conectan al coordinador por la red (gRPC, puerto 50051).

```
          laptop principal (lap1)                       laptop 2 (lap2)        laptop 3 (lap3)
  ┌───────────────────────────────────┐            ┌──────────────┐       ┌──────────────┐
  │ coordinador :50051   dashboard :8080│◄── gRPC ──│ nodo lap2-…  │       │ nodo lap3-…  │
  │ nodo lap1-…                        │◄─────────────────── gRPC ──────── │              │
  └───────────────────────────────────┘            └──────────────┘       └──────────────┘
```

Qué viaja por la red: trabajos, latidos, avance, **checkpoints** (para que un trabajo de una laptop
caída siga en otra desde donde iba) y resultados. Los datos **no** viajan: cada laptop tiene su copia.

## 0. Requisitos en TODAS las laptops

- Docker Desktop instalado y abierto.
- El proyecto: `git clone https://github.com/pachecostephanie448-wq/SD2026-2B.git` y trabajar en
  `SD2026-2B/Proyecto_final_SD`, **con la misma carpeta `datos/`** adentro. Cópienla de la laptop principal (USB,
  Drive, etc.); no la regeneren. El coordinador compara un hash de los datos y no le da trabajo a un
  nodo con datos distintos (verán el aviso en el dashboard).
- Todas conectadas a **la misma red**. Las redes de la escuela suelen bloquear la conexión entre
  equipos; si no funciona, usen el **hotspot de un celular** o un router propio.

## 1. Laptop principal

**a) Averigua su IP** (PowerShell):
```powershell
ipconfig
```
Busca el adaptador que estás usando (Wi-Fi o Ethernet) y anota la **Dirección IPv4**, por ejemplo
`192.168.1.50`. No uses la de "vEthernet (WSL)".

**b) Abre el puerto en el firewall** (una sola vez). Abre PowerShell **como administrador**
(clic derecho → Ejecutar como administrador):
```powershell
New-NetFirewallRule -DisplayName "Proyecto SD gRPC" -Direction Inbound -Protocol TCP -LocalPort 50051 -Action Allow
New-NetFirewallRule -DisplayName "Proyecto SD dashboard" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow
```
Si Windows pregunta si la red es pública o privada, elige **privada**.

**c) Levanta el sistema** (PowerShell normal, en la carpeta del proyecto):
```powershell
docker compose up -d --build --scale nodo=1
```
Dashboard: http://localhost:8080. Debe aparecer el nodo `lap1-…`.

## 2. Cada laptop extra

**a) Comprueba que llega al coordinador** (cambia la IP por la de la laptop principal):
```powershell
Test-NetConnection 192.168.1.50 -Port 50051
```
Debe decir `TcpTestSucceeded : True`. Si dice `False`: revisen que estén en la misma red, el
firewall de la laptop principal (paso 1b) y que el coordinador esté levantado.

**b) Levanta el nodo** (cambia la IP, y `lap2` por `lap3`, `lap4`… en cada laptop):
```powershell
$env:COORDINADOR = "192.168.1.50:50051"
$env:NODO_PREFIJO = "lap2"
docker compose -f docker-compose.remoto.yml up -d --build --scale nodo=1
```
Al minuto debe aparecer `lap2-…` en el dashboard de la laptop principal (http://192.168.1.50:8080 se
puede abrir desde cualquier laptop).

**c) Revisa su log** si no aparece:
```powershell
docker compose -f docker-compose.remoto.yml logs nodo
```
- `coordinador no responde al heartbeat`: problema de red o firewall (paso 2a).
- En el coordinador sale `tiene otra version de datos`: copien de nuevo la carpeta `datos/` de la
  laptop principal.

## 3. Usarlo

Todo se manda desde la laptop principal, igual que antes:
```powershell
docker compose run --rm cliente python3 client.py referencia --esperar
```
En el dashboard verán los trabajos repartidos entre `lap1-…`, `lap2-…`, etc.

## 4. Demostración de falla entre laptops

En la laptop principal:
```powershell
python scripts/demo_fallas.py --modo manual
```
Cuando la CNN vaya por la época 3, el script dice en qué nodo corre y les pide detenerlo. Si está en
otra laptop, en esa laptop:
```powershell
docker compose -f docker-compose.remoto.yml kill nodo
```
…o **desconecten esa laptop del WiFi**, que es lo más vistoso. En unos 10 s el dashboard la marca
**CAÍDO**, el trabajo pasa a otro nodo (quizá en otra laptop) y sigue desde el último checkpoint
("reanudado desde la época k"). Con `--modo docker`, si el nodo está en la laptop principal, el script
lo detiene solo.

Si reconectan la laptop, su nodo vuelve a aparecer VIVO y sigue tomando trabajos; si intenta
continuar el trabajo que ya se reasignó, el coordinador le dice que lo deje.

## 5. Apagar

- Laptops extra: `docker compose -f docker-compose.remoto.yml down`
- Laptop principal: `docker compose down`

## Cosas a tener en cuenta

- Cada nodo usa 1 CPU y hasta 2 GB de RAM; en laptops con 4 núcleos o más pueden usar
  `--scale nodo=2`.
- La medición oficial (`scripts/medir.py`) se hizo en una sola laptop. Con varias laptops el tiempo
  también incluye la red, que en WiFi agrega retrasos.
- Si la IP de la laptop principal cambia (al reconectarse al WiFi), repitan el paso 2b con la IP nueva.
