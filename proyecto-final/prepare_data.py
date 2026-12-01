"""Preparacion de datos (se corre UNA vez, antes de medir).

Genera objetos.csv y recortes.npy con la MISMA fila en ambos archivos.

  python prepare_data.py --dataroot /ruta/a/nuscenes          # datos REALES -> datos/
  python prepare_data.py --sintetico                          # solo para probar

Requiere (solo para datos reales) Python 3.9 y:  pip install -r docker/requirements-preparacion.txt
(nuscenes-devkit 1.1.11 exige matplotlib<3.6, que no instala en Python 3.11+).
Mas facil con Docker:
  docker build -f docker/Dockerfile.preparacion -t prep-nuscenes .
  docker run --rm -v /ruta/a/nuscenes:/nuscenes:ro -v "$PWD/datos:/salida" prep-nuscenes
"""
import argparse
import os

import numpy as np
import pandas as pd

CATEGORIA_NUSCENES = [            # prefijo de nuScenes -> categoria del CSV
    ("human.pedestrian", "pedestrian"),
    ("vehicle.bicycle", "bicycle"),
    ("vehicle.motorcycle", "motorcycle"),
    ("vehicle.bus", "bus"),
    ("vehicle.car", "vehicle"),
    ("vehicle.truck", "vehicle"),
    ("vehicle.trailer", "vehicle"),
    ("vehicle.construction", "vehicle"),
    ("vehicle.emergency", "vehicle"),
    ("movable_object.barrier", "obstacle"),      # conos y barreras -> clase "otros"
    ("movable_object.trafficcone", "obstacle"),
]
TAM = 64


def categoria(nombre):
    for prefijo, cat in CATEGORIA_NUSCENES:
        if nombre.startswith(prefijo):
            return cat
    return None


def datos_reales(dataroot, version):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import view_points
    from PIL import Image

    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    escena_num = {s["token"]: i + 1 for i, s in enumerate(nusc.scene)}
    camaras = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
               "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]

    filas, recortes = [], []
    cache = {}                                   # ultima imagen abierta (muchas anotaciones por imagen)
    # recorrer por muestra (cuadro) para reutilizar la imagen de cada camara
    anotaciones = [nusc.get("sample_annotation", t)
                   for s in nusc.sample for t in s["anns"]]
    total = len(anotaciones)
    for k, ann in enumerate(anotaciones):
        if k % 2000 == 0:
            print(f"  anotacion {k}/{total} ({len(filas)} objetos)", flush=True)
        cat = categoria(nusc.get("category",
                        nusc.get("instance", ann["instance_token"])["category_token"])["name"])
        if cat is None:
            continue
        sample = nusc.get("sample", ann["sample_token"])

        # mejor camara: la que deja el recorte mas grande
        mejor = None
        for cam in camaras:
            sd = nusc.get("sample_data", sample["data"][cam])
            ruta, cajas, K = nusc.get_sample_data(sd["token"],
                                                  selected_anntokens=[ann["token"]])
            if not cajas:
                continue
            pts = view_points(cajas[0].corners(), K, normalize=True)[:2]
            x0, x1 = max(0, int(pts[0].min())), min(sd["width"], int(pts[0].max()))
            y0, y1 = max(0, int(pts[1].min())), min(sd["height"], int(pts[1].max()))
            area = (x1 - x0) * (y1 - y0)
            if x1 - x0 >= 16 and y1 - y0 >= 16 and (mejor is None or area > mejor[0]):
                mejor = (area, ruta, (x0, y0, x1, y1))
        if mejor is None:
            continue

        if mejor[1] not in cache:
            cache.clear()
            cache[mejor[1]] = Image.open(mejor[1]).convert("RGB")
        img = cache[mejor[1]].crop(mejor[2]).resize((TAM, TAM), Image.BILINEAR)

        lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        ego = nusc.get("ego_pose", lidar["ego_pose_token"])["translation"]
        dist = float(np.linalg.norm(np.array(ann["translation"][:2]) - np.array(ego[:2])))
        vel = nusc.box_velocity(ann["token"])
        vel = 0.0 if np.isnan(vel).any() else float(np.linalg.norm(vel[:2]))
        w, l, h = ann["size"]

        filas.append({
            "scene_id": escena_num[sample["scene_token"]], "category": cat,
            "width": w, "length": l, "height": h, "distance": dist,
            "visibility": int(nusc.get("visibility", ann["visibility_token"])["token"]),
            "lidar_points": ann["num_lidar_pts"], "radar_points": ann["num_radar_pts"],
            "velocity": vel})
        recortes.append(np.asarray(img, dtype=np.uint8))

    return pd.DataFrame(filas), np.stack(recortes)


def datos_sinteticos(n_por_escena=60, seed=0):
    """SOLO PARA PROBAR EL SISTEMA. No son datos de nuScenes."""
    rng = np.random.default_rng(seed)
    dims = {"vehicle": ((1.8, .2), (4.5, .5), (1.6, .15)),
            "bus": ((2.5, .1), (11, 1), (3.2, .2)),
            "motorcycle": ((.8, .1), (2.1, .2), (1.4, .1)),
            "bicycle": ((.6, .1), (1.8, .15), (1.3, .1)),
            "pedestrian": ((.7, .1), (.7, .1), (1.75, .1))}
    refl = {"vehicle": 1.0, "bus": 1.1, "motorcycle": .7, "bicycle": .5, "pedestrian": .6}
    forma = {"vehicle": "ancho", "bus": "ancho", "pedestrian": "alto",
             "bicycle": "circulo", "motorcycle": "circulo"}
    yy, xx = np.mgrid[0:TAM, 0:TAM]

    filas, imgs = [], []
    for esc in range(1, 11):
        for _ in range(n_por_escena):
            cat = rng.choice(list(dims))
            (w, ws), (l, ls), (h, hs) = dims[cat]
            w, l, h = rng.normal(w, ws), rng.normal(l, ls), rng.normal(h, hs)
            d = rng.uniform(5, 70)
            vis = int(rng.integers(1, 5))
            lidar = 4000 * refl[cat] * (w * h) / (d ** 2 + 5) * (0.55 + 0.15 * vis)
            lidar = int(max(1, lidar * rng.lognormal(0, 0.12)))
            filas.append({"scene_id": esc, "category": cat, "width": round(w, 2),
                          "length": round(l, 2), "height": round(h, 2),
                          "distance": round(d, 2), "visibility": vis,
                          "lidar_points": lidar,
                          "radar_points": int(rng.poisson(max(1, lidar * 0.1))),
                          "velocity": round(abs(rng.normal(8, 5)), 2)})
            img = rng.normal(90, 25, (TAM, TAM, 3))
            cx, cy = TAM / 2 + rng.integers(-6, 7), TAM / 2 + rng.integers(-6, 7)
            f = forma[cat]
            if f == "ancho":
                m = (abs(xx - cx) < 20) & (abs(yy - cy) < 11)
            elif f == "alto":
                m = (abs(xx - cx) < 7) & (abs(yy - cy) < 22)
            else:
                m = (xx - cx) ** 2 + (yy - cy) ** 2 < 16 ** 2
            img[m] += rng.uniform(60, 110)
            imgs.append(np.clip(img, 0, 255).astype(np.uint8))
    return pd.DataFrame(filas), np.stack(imgs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", help="carpeta de nuScenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--sintetico", action="store_true",
                    help="datos inventados, SOLO para probar el sistema")
    ap.add_argument("--salida", default="datos", help="carpeta de salida (default: datos/)")
    a = ap.parse_args()
    if a.dataroot:
        a.dataroot = os.path.abspath(a.dataroot)
    os.makedirs(a.salida, exist_ok=True)
    os.chdir(a.salida)

    if a.sintetico:
        df, X = datos_sinteticos()
        with open("DATOS_SINTETICOS.txt", "w") as f:
            f.write("Estos datos son sinteticos (prepare_data.py --sintetico).\n"
                    "Sirven para probar el sistema; NO se deben reportar como nuScenes.\n")
    else:
        if not a.dataroot:
            ap.error("indica --dataroot o usa --sintetico")
        df, X = datos_reales(a.dataroot, a.version)
        if os.path.exists("DATOS_SINTETICOS.txt"):
            os.remove("DATOS_SINTETICOS.txt")

    df.insert(0, "object_id", range(1, len(df) + 1))
    df.to_csv("objetos.csv", index=False)
    np.save("recortes.npy", X)
    print(f"{len(df)} objetos | recortes {X.shape} | escenas {sorted(df.scene_id.unique())}")
    print(df.category.value_counts().to_string())
    print("objetos por escena:", df.scene_id.value_counts().sort_index().to_dict())
    print("(particion: train = escenas 1-6, val = 7-8, test = 9-10)")
