# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Clasificación de gestos de mano (piedra, papel, tijera): técnicas clásicas vs. aprendizaje profundo
#
# **Curso:** Procesamiento de Imágenes 2026-2 — Trabajo final
#
# **Sección:** 13974 · **Docente:** Christihan Joel Laurel Bravo
#
# **Integrantes:**
# - Amaro Saravia, Jose Emanuel
# - Cueto Ninaja, Ronal Sebastián
# - Rafael Sosa, Mariana Alexa
#
# **Objetivo.** Resolver la clasificación de tres gestos de mano (*piedra*, *papel*, *tijera*) con
# (1) un enfoque clásico basado en segmentación por color, morfología, contornos, características de forma y un SVM, y
# (2) un enfoque de aprendizaje profundo con *transfer learning* + *fine-tuning* de MobileNetV2.
# Ambos se evalúan **sobre el mismo conjunto de prueba, con las mismas métricas**, bajo cinco condiciones
# (referencia, ruido, iluminación variable, fondo complejo y rotación), y se comparan además en tiempo por imagen,
# recursos, cantidad de datos requerida y esfuerzo de ajuste. El fin no es demostrar que uno gana, sino
# **establecer con evidencia en qué condiciones conviene cada uno**.
#
# **Tarea principal:** clasificación (3 clases).
#
# ---
# ## 0. Instrucciones de ejecución
#
# **Dependencias** (probado con Python 3.13 en CPU, sin GPU; versiones exactas en la primera celda de código):
# ```
# pip install -r requirements.txt
# ```
# Versiones usadas: TensorFlow 2.21 / Keras 3.15, OpenCV 5.1, scikit-learn 1.9.1, scikit-image 0.26, pandas 3.0.
# El código también funciona con OpenCV 4.x (se contempla el cambio de forma de `convexityDefects`). Con GPU basta
# `tensorflow` en lugar de `tensorflow-cpu`. **Importante:** el modelo clásico se guardó con scikit-learn 1.9.1; con otra
# versión, `joblib.load` puede advertir o fallar, en cuyo caso basta poner `FORZAR_ENTRENAMIENTO = True` (el clásico se
# reentrena en ≈2 min).
#
# **Estructura esperada de la carpeta** (el notebook se ejecuta desde la carpeta que lo contiene):
# ```
# TF_gestos_clasico_vs_profundo.ipynb
# requirements.txt
# weights/  clasico_svm.joblib, mobilenetv2_rps.keras
# splits/   particiones.csv
# results/  (se regenera)
# data/     (se descarga sola)
# ```
#
# **Google Colab.** Subir la carpeta completa a Drive y, antes de *Run All*, ejecutar en una celda nueva:
# `from google.colab import drive; drive.mount('/content/drive'); %cd /content/drive/MyDrive/<carpeta>` y
# `!pip install -q scikit-learn==1.9.1`.
#
# **Datos.** El notebook descarga automáticamente el dataset *Rock Paper Scissors* (Laurence Moroney, licencia CC BY 2.0)
# desde `storage.googleapis.com/download.tensorflow.org/data/` en la carpeta `data/` (≈230 MB). No requiere cuenta.
#
# **Pesos.** Los pesos ImageNet de MobileNetV2 se descargan automáticamente por Keras. Los pesos ya entrenados del
# modelo profundo están en `weights/mobilenetv2_rps.keras` y el modelo clásico en `weights/clasico_svm.joblib`.
# Si existen, el notebook **los carga y solo reproduce la evaluación** (≈3–5 min en CPU, incluida la descarga de datos). Para reentrenar todo
# (≈20–30 min en CPU de 4 núcleos), poner `FORZAR_ENTRENAMIENTO = True` en la celda de configuración.
#
# **Particiones.** Se guardan en `splits/particiones.csv` (ruta, clase, secuencia, partición). Si el archivo existe,
# se reutiliza tal cual, de modo que todos los resultados se calculan sobre exactamente las mismas imágenes.
#
# **Orden.** Ejecutar todas las celdas de arriba hacia abajo (*Run All*). Todas las semillas están fijadas (`SEED = 42`).

# %%
import os, sys, time, json, zipfile, platform, urllib.request, warnings, io, pickle
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import skimage
from skimage.feature import hog
import sklearn
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, accuracy_score,
                             precision_recall_fscore_support)
import tensorflow as tf
import keras

# ---------------- Configuración ----------------
SEED = 42
FORZAR_ENTRENAMIENTO = False      # True = reentrena ambos modelos aunque existan pesos
EJECUTAR_CURVA_DATOS = True       # experimento de cantidad de datos (≈2 min)
BASE = Path(".").resolve()
DATA_DIR = BASE / "data"
WEIGHTS_DIR = BASE / "weights"; WEIGHTS_DIR.mkdir(exist_ok=True)
RESULTS_DIR = BASE / "results"; RESULTS_DIR.mkdir(exist_ok=True)
SPLITS_DIR = BASE / "splits"; SPLITS_DIR.mkdir(exist_ok=True)
CLASES = ["paper", "rock", "scissors"]          # orden alfabético = índice de clase
NOMBRES = {"paper": "papel", "rock": "piedra", "scissors": "tijera"}
ETQ = [NOMBRES[c] for c in CLASES]
IMG_DEEP = 160      # resolución de entrada de MobileNetV2
IMG_CLAS = 150      # resolución de trabajo del enfoque clásico

np.random.seed(SEED); keras.utils.set_random_seed(SEED)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": False})

def info_hardware():
    cpu = platform.processor() or ""
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                cpu = l.split(":", 1)[1].strip(); break
    except Exception:
        pass
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except Exception:
        ram = float("nan")
    return {"CPU": cpu, "núcleos lógicos": os.cpu_count(), "RAM (GB)": round(ram, 1),
            "GPU": [d.name for d in tf.config.list_physical_devices("GPU")] or "ninguna",
            "SO": platform.platform(), "Python": platform.python_version(), "TensorFlow": tf.__version__,
            "Keras": keras.__version__, "OpenCV": cv2.__version__, "scikit-learn": sklearn.__version__,
            "scikit-image": skimage.__version__}

HW = info_hardware()
pd.Series(HW, name="valor").to_frame()

# %% [markdown]
# ## 1. Descripción del problema y del dataset
#
# **Problema.** Reconocer qué gesto hace una mano frente a la cámara: *piedra* (puño cerrado), *papel* (mano abierta)
# o *tijera* (índice y medio extendidos). Es un caso reducido de **reconocimiento de gestos**, útil para interfaces sin
# contacto (kioscos, control de presentaciones, juegos, apoyo a lengua de señas). El resultado esperado es una etiqueta
# por imagen.
#
# **Procedencia.** *Rock Paper Scissors Dataset* (Moroney, 2019), publicado por TensorFlow Datasets. Son imágenes
# **generadas por computadora (CGI)** de 300×300 px, RGB, sobre fondo blanco con sombras suaves, de manos con distintos
# tonos de piel, edades, géneros y uñas pintadas o no.
#
# | Conjunto oficial | Imágenes | Clases | Organización |
# |---|---|---|---|
# | `rps` (entrenamiento) | 2 520 (840 por clase) | 3 | 7 **secuencias** por clase × 120 fotogramas; cada secuencia es un modelo de mano distinto que va cambiando de pose |
# | `rps-test-set` (prueba) | 372 (124 por clase) | 3 | 4 secuencias por clase × 31 fotogramas, con manos **distintas** a las de entrenamiento |
#
# **Anotaciones disponibles:** solo la etiqueta de clase por imagen (no hay máscaras ni cajas). El identificador de
# secuencia se obtiene del nombre del archivo (`rock03-017.png` → secuencia `rock03`) y lo usamos para separar por mano.
#
# **¿Alcanzan los datos para responder al objetivo?** Para la comparación planteada, sí, con matices.
# (i) Las clases están perfectamente balanceadas (840/124 por clase). (ii) Hay 21 manos distintas en entrenamiento y 12
# en prueba, que es lo que realmente limita la generalización (las 120 imágenes de cada mano son muy parecidas entre sí).
# 12 manos de prueba (372 imágenes) bastan para detectar diferencias grandes entre enfoques (p. ej. 0.4 de F1), pero no
# diferencias pequeñas: por eso reportamos intervalos de confianza y pruebas de significancia **por mano**, y no sobreinterpretamos
# diferencias de pocas centésimas. (iii) Las imágenes son sintéticas, por lo que las conclusiones se refieren a este
# dominio; las condiciones de §6 simulan, sin sustituir, la variabilidad de fotos reales.
#
# **Alcance.** El dataset ya tiene un fondo controlado (blanco), justamente lo que el enunciado sugiere para que el
# enfoque clásico sea viable. Las condiciones difíciles (fondo complejo, iluminación, ruido, rotación) se introducen de
# forma controlada en la sección 6 para medir su efecto.

# %%
URLS = {"rps": "https://storage.googleapis.com/download.tensorflow.org/data/rps.zip",
        "rps-test-set": "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip"}

def descargar_datos():
    DATA_DIR.mkdir(exist_ok=True)
    for nombre, url in URLS.items():
        if (DATA_DIR / nombre).exists():
            continue
        z = DATA_DIR / f"{nombre}.zip"
        print("Descargando", url)
        urllib.request.urlretrieve(url, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(DATA_DIR)
        z.unlink()

descargar_datos()

registros = []
for origen in ["rps", "rps-test-set"]:
    for c in CLASES:
        for p in sorted((DATA_DIR / origen / c).glob("*.png")):
            registros.append({"ruta": str(p.relative_to(BASE)), "clase": c, "y": CLASES.index(c),
                              "origen": origen,
                              # prefijo "prueba:" para no confundir rps-test-set/testscissors01 con rps/testscissors01
                              "secuencia": ("prueba:" if origen == "rps-test-set" else "") + p.stem.rsplit("-", 1)[0]})
df = pd.DataFrame(registros)
print("Total de imágenes:", len(df))
pd.crosstab(df.origen, df.clase, margins=True)

# %%
pd.crosstab(df.secuencia, df.origen).T

# %%
def leer_rgb(ruta):
    """Lee una imagen como RGB uint8 (300×300). Descarta el canal alfa (siempre 255)."""
    return cv2.cvtColor(cv2.imread(str(BASE / ruta), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

t0 = time.time()
IMGS = np.stack([leer_rgb(r) for r in df.ruta])
print("Arreglo de imágenes:", IMGS.shape, IMGS.dtype, f"({IMGS.nbytes/1e9:.2f} GB, {time.time()-t0:.1f}s)")

fig, axes = plt.subplots(3, 8, figsize=(16, 6.4))
for i, c in enumerate(CLASES):
    sub = df[(df.clase == c)]
    secs = sub.secuencia.unique()
    elegidos = [sub[sub.secuencia == s].index[len(sub[sub.secuencia == s]) // 3] for s in secs][:8]
    for j, ax in enumerate(axes[i]):
        ax.axis("off")
        if j < len(elegidos):
            k = elegidos[j]
            ax.imshow(IMGS[k]); ax.set_title(f"{NOMBRES[c]} · {df.secuencia[k]}\n({df.origen[k]})", fontsize=8)
plt.suptitle("Un ejemplo por secuencia (mano) y clase", y=1.0)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Dificultades observadas en los ejemplos.**
# - **Tonos de piel muy variados**: las manos muy claras tienen poco contraste con el fondo blanco (reto para la
#   umbralización); las muy oscuras contrastan bien pero ocultan detalles internos.
# - **Variación de pose dentro de cada clase**: en *papel* los dedos pueden estar juntos o separados; en *piedra* el puño
#   puede verse de frente o de lado; en *tijera* los dedos pueden cruzarse o apuntar en diagonal.
# - **Antebrazo y manga** entran por el borde inferior y forman parte de la silueta.
# - **Sombras** suaves en el fondo y **uñas pintadas** (colores saturados) en algunas manos.
# - **Cambio de distribución en la prueba**: las manos de `rps-test-set` suelen aparecer más grandes (más cerca de la
#   cámara) y con otros tonos/uñas que las de entrenamiento.
# - Todas las imágenes son **sintéticas**: no hay ruido de sensor, desenfoque ni fondos reales (ver sesgos en §7).

# %% [markdown]
# ## 2. Preparación de datos y particiones
#
# ### 2.1 Unidad de partición: la secuencia (mano)… y el "grupo de pose"
# Cada secuencia de entrenamiento contiene 120 fotogramas **de la misma mano** con poses muy parecidas entre fotogramas
# consecutivos. Si se repartieran imágenes al azar, fotogramas casi idénticos quedarían en entrenamiento y validación,
# y la validación sobreestimaría el desempeño (fuga de datos). Por eso la partición se hace por secuencia.
#
# Al revisar casi-duplicados con *hash* perceptual (dHash de 256 bits sobre la imagen en grises; dos imágenes casi
# idénticas tienen distancia de Hamming ≲ 10) encontramos algo más: **el dataset reutiliza la misma animación de pose
# con distintas manos (otro tono de piel)**. Por ejemplo `paper01`–`paper04` son la misma secuencia de movimientos con
# cuatro pieles distintas, y lo mismo ocurre con `rock01`/`rock02` y `testscissors02`/`testscissors03`. Para un método
# basado en la silueta (el clásico) estas secuencias son prácticamente la misma información. Por eso agrupamos las
# secuencias en **grupos de pose** (componentes conexas del grafo "comparten ≥ 5 pares de casi-duplicados") y
# **un grupo de pose nunca se reparte entre particiones**.

# %%
def dhash(img, n=16):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()

H = np.stack([dhash(im) for im in IMGS]).astype(np.int16)

def hamming(a, b):
    A, B = H[a], H[b]
    return A.sum(1)[:, None] + B.sum(1)[None, :] - 2 * (A @ B.T)

UMBRAL_DUP = 10
secs = sorted(df.secuencia.unique())
pares = {}
for i, s1 in enumerate(secs):
    for s2 in secs[i + 1:]:
        D = hamming(df.index[df.secuencia == s1].to_numpy(), df.index[df.secuencia == s2].to_numpy())
        n = int((D <= UMBRAL_DUP).sum())
        if n >= 5:
            pares[(s1, s2)] = n
print("Pares de secuencias distintas con casi-duplicados (n.º de pares de imágenes con distancia ≤ 10):")
for k, v in sorted(pares.items(), key=lambda kv: -kv[1]):
    print(f"   {k[0]:>24s} ~ {k[1]:<24s} {v}")

# grupos de pose = componentes conexas
padre = {s: s for s in secs}
def raiz(s):
    while padre[s] != s:
        s = padre[s]
    return s
for s1, s2 in pares:
    padre[raiz(s1)] = raiz(s2)
df["grupo_pose"] = df.secuencia.map(lambda s: raiz(s))
gp = df.groupby("grupo_pose").secuencia.unique()
print("\nGrupos de pose con más de una secuencia:")
for g, ss in gp.items():
    if len(ss) > 1:
        print("  ", sorted(ss))

# %%
ej_pose = [("paper01", "paper04"), ("rock01", "rock02"), ("testscissors02", "testscissors03")]
fig, axes = plt.subplots(len(ej_pose), 6, figsize=(13, 6.5))
for r, (s1, s2) in enumerate(ej_pose):
    ia, ib = df.index[df.secuencia == s1].to_numpy(), df.index[df.secuencia == s2].to_numpy()
    D = hamming(ia, ib)
    for j, k in enumerate(np.argsort(D.min(1))[::40][:3]):
        axes[r, 2 * j].imshow(IMGS[ia[k]]); axes[r, 2 * j].set_title(s1, fontsize=8)
        axes[r, 2 * j + 1].imshow(IMGS[ib[D[k].argmin()]]); axes[r, 2 * j + 1].set_title(f"{s2} (d={D[k].min()})", fontsize=8)
for a in axes.ravel(): a.axis("off")
plt.suptitle("Misma animación de pose con distinta mano: secuencias que deben ir a la misma partición")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 2.2 Particiones
# - **Prueba** = `rps-test-set` completo (372 imágenes, 12 manos). Es el conjunto oficial; abajo se verifica que no
#   comparte casi-duplicados con entrenamiento. Se usa **solo una vez**, al final, y es el mismo para ambos enfoques.
# - **Validación** = 2 secuencias por clase (720 imágenes), elegidas al azar (semilla fija) **entre las secuencias que
#   forman un grupo de pose por sí solas**, para que ninguna pose de validación aparezca en entrenamiento con otra piel.
# - **Entrenamiento** = el resto (5 secuencias por clase, 1 800 imágenes).
#
# Distribución ≈ 62 % / 25 % / 13 %. La validación es relativamente grande porque, al agrupar por mano, cada mano pesa
# mucho; con una sola mano por clase la selección de hiperparámetros dependería demasiado de esa mano.
#
# Nota: en `rps/scissors` hay secuencias llamadas `testscissors01…03`, igual que tres secuencias del conjunto de prueba.
# Las inspeccionamos visualmente y con dHash: **son manos y poses distintas**; solo coincide el nombre (por eso las de
# prueba llevan el prefijo `prueba:`).

# %%
ruta_part = SPLITS_DIR / "particiones.csv"
if ruta_part.exists():
    part = pd.read_csv(ruta_part)
    assert set(part.ruta) == set(df.ruta), "particiones.csv no coincide con los archivos descargados"
    df = df.drop(columns=[c for c in ["particion"] if c in df]).merge(part[["ruta", "particion"]], on="ruta")
    print("Particiones cargadas desde", ruta_part)
else:
    rng = np.random.default_rng(SEED)
    val_secs = []
    tam_grupo = df[df.origen == "rps"].groupby("grupo_pose").secuencia.nunique()
    for c in CLASES:
        cand = sorted(df[(df.origen == "rps") & (df.clase == c) & df.grupo_pose.map(tam_grupo).eq(1)].secuencia.unique())
        val_secs += list(rng.choice(cand, size=2, replace=False))
    df["particion"] = np.where(df.origen == "rps-test-set", "prueba",
                               np.where(df.secuencia.isin(val_secs), "validacion", "entrenamiento"))
    df[["ruta", "clase", "secuencia", "grupo_pose", "particion"]].to_csv(ruta_part, index=False)
    print("Particiones creadas y guardadas en", ruta_part)

print("Secuencias de validación:", sorted(df[df.particion == "validacion"].secuencia.unique()))
display(pd.crosstab(df.particion, df.clase, margins=True))
# ningún grupo de pose en más de una partición
assert df.groupby("grupo_pose").particion.nunique().max() == 1

# %% [markdown]
# ### 2.3 Verificación de casi-duplicados entre particiones
# Comparamos la distancia mínima de cada imagen de validación/prueba a **cualquier** imagen de entrenamiento con la
# distancia típica entre fotogramas consecutivos de una misma secuencia (que sí son casi-duplicados).

# %%
idx = {p: df.index[df.particion == p].to_numpy() for p in ["entrenamiento", "validacion", "prueba"]}
dist_min = lambda a, b: hamming(a, b).min(1)
d_val = dist_min(idx["validacion"], idx["entrenamiento"])
d_test = dist_min(idx["prueba"], idx["entrenamiento"])
d_test_val = dist_min(idx["prueba"], idx["validacion"])
consec = []
for s, g in df[df.particion == "entrenamiento"].groupby("secuencia"):
    ii = g.sort_values("ruta").index.to_numpy()
    consec += list((H[ii[1:]] != H[ii[:-1]]).sum(1))
consec = np.array(consec)

resumen_dup = pd.DataFrame({
    "comparación": ["fotogramas consecutivos (misma secuencia)", "validación → entrenamiento",
                    "prueba → entrenamiento", "prueba → validación"],
    "mediana": [np.median(consec), np.median(d_val), np.median(d_test), np.median(d_test_val)],
    "mínimo": [consec.min(), d_val.min(), d_test.min(), d_test_val.min()],
    "# con distancia ≤ 10": [(consec <= 10).sum(), (d_val <= 10).sum(), (d_test <= 10).sum(), (d_test_val <= 10).sum()]})
display(resumen_dup)

plt.figure(figsize=(8, 3))
for v, l in [(consec, "consecutivos misma secuencia"), (d_val, "val → train (mín.)"), (d_test, "prueba → train (mín.)")]:
    plt.hist(v, bins=np.arange(0, 120, 3), alpha=.55, label=l, density=True)
plt.axvline(10, color="k", ls="--", lw=1); plt.xlabel("distancia de Hamming dHash (256 bits)"); plt.legend(); plt.title("Casi-duplicados")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Interpretación.** Los fotogramas consecutivos de una misma mano están muy cerca entre sí (casi-duplicados), lo que
# confirma que una partición aleatoria por imagen habría generado fuga. Con la partición por grupo de pose, **ninguna**
# imagen de validación ni de prueba tiene un casi-duplicado en entrenamiento (todas las distancias mínimas quedan por
# encima del umbral), así que la comparación no está contaminada por fuga.

# %% [markdown]
# ### 2.4 *Data augmentation* (solo entrenamiento) — idéntica para ambos enfoques
# Para que la comparación sea justa, ambos enfoques se entrenan con **exactamente el mismo conjunto aumentado**: cada
# imagen de entrenamiento original + 2 copias aumentadas generadas una sola vez con semilla fija (5 400 imágenes).
# Transformaciones: espejo horizontal (mano izquierda/derecha), rotación ±20°, escala 0.85–1.15, traslación ±8 %,
# brillo ×0.8–1.2 y contraste ×0.85–1.15. Son variaciones plausibles de una cámara frontal; **no** incluyen ruido, fondos
# ni rotaciones grandes, que se reservan para evaluar robustez (§6). Validación y prueba **no** se aumentan.

# %%
def aumentar(img, rng):
    h, w = img.shape[:2]
    out = img[:, ::-1] if rng.random() < 0.5 else img
    ang = rng.uniform(-20, 20); esc = rng.uniform(0.85, 1.15)
    tx, ty = rng.uniform(-0.08, 0.08, 2) * w
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, esc); M[:, 2] += (tx, ty)
    out = cv2.warpAffine(np.ascontiguousarray(out), M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    f = out.astype(np.float32)
    f = (f - f.mean()) * rng.uniform(0.85, 1.15) + f.mean() * rng.uniform(0.8, 1.2)
    return np.clip(f, 0, 255).astype(np.uint8)

N_COPIAS = 2
rng_aug = np.random.default_rng(SEED)
tr_idx = idx["entrenamiento"]
X_tr_raw = [IMGS[i] for i in tr_idx]
y_tr = [df.y[i] for i in tr_idx]
orig_id = list(tr_idx)            # índice de la imagen original (para el experimento de cantidad de datos)
for k in range(N_COPIAS):
    for i in tr_idx:
        X_tr_raw.append(aumentar(IMGS[i], rng_aug)); y_tr.append(df.y[i]); orig_id.append(i)
X_tr_raw = np.stack(X_tr_raw); y_tr = np.array(y_tr); orig_id = np.array(orig_id)
X_va_raw, y_va = IMGS[idx["validacion"]], df.y[idx["validacion"]].to_numpy()
X_te_raw, y_te = IMGS[idx["prueba"]], df.y[idx["prueba"]].to_numpy()
print("Entrenamiento (con aumento):", X_tr_raw.shape, "| validación:", X_va_raw.shape, "| prueba:", X_te_raw.shape)

fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for j in range(6):
    i = tr_idx[j * 300]
    axes[0, j].imshow(IMGS[i]); axes[0, j].set_title("original", fontsize=9)
    axes[1, j].imshow(X_tr_raw[len(tr_idx) + j * 300]); axes[1, j].set_title("aumentada", fontsize=9)
for a in axes.ravel(): a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Enfoque clásico: segmentación + características de forma + SVM
#
# **Idea.** El gesto queda definido por la **forma de la silueta** de la mano: un puño es compacto y convexo; una mano
# abierta tiene muchas concavidades profundas entre dedos; una tijera tiene dos protuberancias y una concavidad profunda.
# El método usa **solo la silueta** (no la textura ni el color de la piel), lo que lo hace independiente del tono de piel
# una vez segmentada la mano.
#
# **Pipeline (técnicas vistas en clase):**
# 1. **Redimensionar** a 150×150 (suficiente para la silueta; acelera todo ≈4×).
# 2. **Espacio de color CIELAB** y **modelo de fondo**: el color del fondo se estima como la mediana de los píxeles del
#    borde (5 px) de la imagen. Se calcula la distancia de color de cada píxel al fondo, ponderando más la cromaticidad
#    (a\*, b\*, peso 2.5) que la luminancia (peso 1) para que las sombras grises del fondo no cuenten como mano y las manos
#    claras (rosadas/amarillentas) sí.
# 3. **Umbralización de Otsu** sobre ese mapa de distancias, con un **tope** `T_MAX`: si Otsu elige un umbral muy alto
#    (ocurre con manos muy claras en imágenes que también tienen zonas oscuras), se usa `T_MAX`.
# 4. **Morfología**: apertura 3×3 (quita puntos sueltos) y cierre 7×7 (une dedos partidos); **componente conexa más grande**
#    y **relleno de agujeros**.
# 5. **Contorno externo** y **envolvente convexa** → características:
#    - *Geométricas*: área relativa, solidez (área/área de la envolvente), circularidad 4πA/P², extensión, relación de
#      aspecto, excentricidad de la elipse equivalente.
#    - *Defectos de convexidad*: número de concavidades con profundidad > 0.10, 0.20 y 0.30·√área, profundidad máxima y
#      media (≈ espacios entre dedos).
#    - *Momentos de Hu* (log), invariantes a traslación, escala y rotación.
#    - *Perfil de líneas de barrido*: número de tramos de mano cortados por 6 líneas horizontales en la mitad superior
#      del rectángulo envolvente (≈ número de dedos visibles).
#    - *HOG de la máscara* (64×64, celdas de 16 px, 9 orientaciones): describe la orientación de los bordes de la silueta.
# 6. **Clasificador**: SVM con kernel RBF sobre características estandarizadas.
#
# **Cómo se eligieron los parámetros.** `T_MAX`, el uso de HOG y `C`, `γ` del SVM se eligieron por búsqueda en rejilla
# con el F1 de validación (§3.1). Los demás (pesos 1/2.5/2.5 de Lab, borde de 5 px, kernels 3×3 y 7×7, celda HOG de
# 16 px, umbrales de profundidad 0.10/0.20/0.30) se fijaron **inspeccionando visualmente máscaras de imágenes de
# entrenamiento**, nunca de prueba, buscando que la silueta de manos muy claras y muy oscuras saliera completa.
#
# **Cuándo debería funcionar:** fondo uniforme y más claro/menos saturado que la piel, una sola mano, poca sombra.
# **Cuándo debería fallar:** fondos con textura o de color parecido a la piel (la segmentación se rompe), iluminación
# muy desigual (el modelo de fondo de los bordes deja de ser válido), y rotaciones grandes (HOG y el perfil de barrido
# asumen dedos hacia arriba).

# %%
def segmentar(rgb, t_max=40, size=IMG_CLAS):
    """Devuelve (imagen reducida, máscara binaria 0/255, umbral usado)."""
    img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(2, size // 30)
    borde = np.concatenate([lab[:b].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    fondo = np.median(borde, 0)
    w = np.array([1.0, 2.5, 2.5], np.float32)
    dist = np.sqrt((((lab - fondo) * w) ** 2).sum(2))
    d8 = cv2.GaussianBlur(np.clip(dist * 2, 0, 255).astype(np.uint8), (5, 5), 0)
    t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = min(t, t_max)
    _, m = cv2.threshold(d8, t, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = np.uint8(lbl == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) * 255
    # relleno de agujeros: todo lo que no es fondo conectado al borde
    inv = cv2.copyMakeBorder(255 - m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    ff = inv.copy(); cv2.floodFill(ff, None, (0, 0), 0)
    m = m | ff[1:-1, 1:-1]
    return img, m, t

GRUPOS_FEAT = {}

def caracteristicas(m, usar_hog=True):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    n_geo, n_def, n_hu, n_scan, n_hog = 6, 5, 7, 6, 324
    if not cs:
        return np.zeros(n_geo + n_def + n_hu + n_scan + (n_hog if usar_hog else 0), np.float32)
    c = max(cs, key=cv2.contourArea)
    A = max(cv2.contourArea(c), 1.0); P = max(cv2.arcLength(c, True), 1.0)
    hull = cv2.convexHull(c); Ah = max(cv2.contourArea(hull), 1.0)
    x, y, w, h = cv2.boundingRect(c)
    mu = cv2.moments(c)
    cov = np.array([[mu["mu20"], mu["mu11"]], [mu["mu11"], mu["mu02"]]]) / max(mu["m00"], 1)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    exc = np.sqrt(1 - ev[1] / ev[0]) if ev[0] > 0 else 0
    geo = [A / m.size, A / Ah, 4 * np.pi * A / P ** 2, A / (w * h), h / max(w, 1), exc]
    # defectos de convexidad
    hidx = cv2.convexHull(c, returnPoints=False)
    prof = np.array([0.0])
    try:
        d = cv2.convexityDefects(c, np.sort(hidx, axis=0))
        if d is not None and len(d):
            prof = d.reshape(-1, 4)[:, 3] / 256.0 / np.sqrt(A)   # OpenCV 4: (n,1,4); OpenCV 5: (n,4)
    except cv2.error:
        pass
    dfx = [(prof > 0.10).sum(), (prof > 0.20).sum(), (prof > 0.30).sum(), prof.max(), prof[prof > 0.05].mean() if (prof > 0.05).any() else 0]
    hu = cv2.HuMoments(mu).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    roi = m[y:y + h, x:x + w] > 0
    scan = []
    for f in np.linspace(0.05, 0.5, 6):
        fila = roi[min(int(f * h), h - 1)].astype(np.int8)
        scan.append(int((np.diff(np.concatenate([[0], fila, [0]])) == 1).sum()))
    feats = geo + dfx + list(hu) + scan
    GRUPOS_FEAT.update({"geometría": (0, 6), "defectos convexidad": (6, 11), "Hu": (11, 18), "barrido": (18, 24)})
    if usar_hog:
        lado = max(w, h)
        cuad = np.zeros((lado, lado), np.uint8)
        cuad[(lado - h) // 2:(lado - h) // 2 + h, (lado - w) // 2:(lado - w) // 2 + w] = m[y:y + h, x:x + w]
        cuad = cv2.resize(cuad, (64, 64), interpolation=cv2.INTER_AREA)
        hg = hog(cuad, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
        feats = feats + list(hg)
        GRUPOS_FEAT["HOG"] = (24, 24 + len(hg))
    return np.asarray(feats, np.float32)

def extraer(X, t_max=40, usar_hog=True):
    return np.stack([caracteristicas(segmentar(im, t_max)[1], usar_hog) for im in X])

# Visualización del pipeline en ejemplos
def dibujar_contorno(img, m, grosor=2):
    ov = img.copy()
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cs:
        c = max(cs, key=cv2.contourArea)
        cv2.drawContours(ov, [c], -1, (255, 0, 0), grosor)
        cv2.drawContours(ov, [cv2.convexHull(c)], -1, (0, 160, 255), 1)
        try:
            d = cv2.convexityDefects(c, np.sort(cv2.convexHull(c, returnPoints=False), axis=0))
            A = cv2.contourArea(c)
            for s, e, f, dd in (d.reshape(-1, 4) if d is not None else []):
                if dd / 256 / np.sqrt(A) > 0.10:
                    cv2.circle(ov, tuple(int(v) for v in c[f][0]), 4, (0, 200, 0), -1)
        except cv2.error:
            pass
    return ov

ej = [idx["entrenamiento"][k] for k in (10, 700, 1300)] + [idx["prueba"][k] for k in (20, 150, 300)]
fig, axes = plt.subplots(4, 6, figsize=(15, 10))
for j, i in enumerate(ej):
    img, m, t = segmentar(IMGS[i])
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    axes[0, j].imshow(img); axes[0, j].set_title(f"{NOMBRES[df.clase[i]]} ({df.particion[i]})", fontsize=9)
    axes[1, j].imshow(lab[..., 1], cmap="magma"); axes[1, j].set_title("canal a* (Lab)", fontsize=9)
    axes[2, j].imshow(m, cmap="gray"); axes[2, j].set_title(f"máscara (umbral={t:.0f})", fontsize=9)
    axes[3, j].imshow(dibujar_contorno(img, m)); axes[3, j].set_title("contorno, envolvente, defectos", fontsize=9)
for a in axes.ravel(): a.axis("off")
plt.suptitle("Pipeline clásico: imagen → color → máscara → contorno y defectos de convexidad (puntos verdes)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 3.1 Ajuste de parámetros (solo con entrenamiento y validación)
# Se buscan en rejilla: el tope del umbral `T_MAX` ∈ {25, 40, 60}, usar o no HOG, y los hiperparámetros del SVM
# `C` ∈ {1, 10, 100} y `γ` ∈ {scale, 0.01, 0.001}. El criterio es el **F1 macro en validación** (manos no vistas).
# El conjunto de prueba no interviene.

# %%
ruta_clasico = WEIGHTS_DIR / "clasico_svm.joblib"
if ruta_clasico.exists() and not FORZAR_ENTRENAMIENTO:
    paquete = joblib.load(ruta_clasico)
    clf_clas, CFG_CLAS, tabla_ajuste_clas, t_ajuste_clas = (paquete["modelo"], paquete["config"],
                                                            paquete["tabla_ajuste"], paquete["t_ajuste"])
    print("Modelo clásico cargado:", CFG_CLAS)
else:
    t0 = time.time(); filas = []; mejor = (-1, None, None)
    for t_max in [25, 40, 60]:
        F_tr_all = extraer(X_tr_raw, t_max, True); F_va_all = extraer(X_va_raw, t_max, True)
        for usar_hog in [False, True]:
            n = F_tr_all.shape[1] if usar_hog else 24
            for C in [1, 10, 100]:
                for gamma in ["scale", 0.01, 0.001]:
                    mdl = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, kernel="rbf", probability=False,
                                                              random_state=SEED))
                    mdl.fit(F_tr_all[:, :n], y_tr)
                    f1 = f1_score(y_va, mdl.predict(F_va_all[:, :n]), average="macro")
                    filas.append({"T_MAX": t_max, "HOG": usar_hog, "C": C, "gamma": gamma, "F1_val": f1})
                    if f1 > mejor[0]:
                        mejor = (f1, dict(t_max=t_max, usar_hog=usar_hog, C=C, gamma=gamma), None)
    t_ajuste_clas = time.time() - t0
    tabla_ajuste_clas = pd.DataFrame(filas)
    CFG_CLAS = mejor[1]
    # modelo final con la mejor configuración (entrenado solo con entrenamiento)
    F_tr = extraer(X_tr_raw, CFG_CLAS["t_max"], CFG_CLAS["usar_hog"])
    clf_clas = make_pipeline(StandardScaler(), SVC(C=CFG_CLAS["C"], gamma=CFG_CLAS["gamma"], kernel="rbf",
                                                   probability=True, random_state=SEED))
    t0 = time.time(); clf_clas.fit(F_tr, y_tr); t_fit_final = time.time() - t0
    joblib.dump({"modelo": clf_clas, "config": CFG_CLAS, "tabla_ajuste": tabla_ajuste_clas,
                 "t_ajuste": t_ajuste_clas}, ruta_clasico)
    print(f"Ajuste en rejilla: {len(filas)} configuraciones en {t_ajuste_clas:.0f}s. Mejor: {CFG_CLAS}")

display(tabla_ajuste_clas.sort_values("F1_val", ascending=False).head(8).round(3))
display(tabla_ajuste_clas.groupby(["T_MAX", "HOG"]).F1_val.max().unstack().round(3)
        .rename_axis(index="T_MAX", columns="usa HOG").style.set_caption("Mejor F1 de validación por T_MAX y uso de HOG"))

# %%
# Características y desempeño en validación del modelo clásico final
F_tr = extraer(X_tr_raw, CFG_CLAS["t_max"], CFG_CLAS["usar_hog"])
F_va = extraer(X_va_raw, CFG_CLAS["t_max"], CFG_CLAS["usar_hog"])
print("Dimensión del vector de características:", F_tr.shape[1])
print("F1 macro en validación (clásico):", round(f1_score(y_va, clf_clas.predict(F_va), average="macro"), 4))

# %% [markdown]
# **Interpretación del ajuste.** La mejor configuración (T_MAX = 40, con HOG, C = 1, γ = 0.001) logra F1 = 0.98 en
# validación. La tabla muestra algo importante para la discusión: el desempeño del clásico **depende fuertemente de un
# parámetro de segmentación** (`T_MAX`), y la interacción con HOG no es monótona (con T_MAX = 25 HOG empeora; con 40 mejora).
# Es decir, el "esfuerzo de ajuste" del clásico está en la segmentación, y un cambio de condiciones de captura obligaría a
# reajustarla. Este ajuste se hizo con 54 configuraciones en ≈2 minutos de CPU.

# %% [markdown]
# ## 4. Enfoque profundo: *transfer learning* + *fine-tuning* de MobileNetV2
#
# **Por qué MobileNetV2.** (i) Está preentrenada en ImageNet, de modo que con ~1 800 imágenes de 15 manos podemos
# reutilizar filtros genéricos de bordes, texturas y partes en lugar de aprenderlos desde cero (una CNN desde cero con
# tan pocas manos distintas tiende a memorizar). (ii) Es liviana (≈2.3 M parámetros en la base), lo que permite
# entrenar en CPU y es realista para una aplicación embebida o móvil. (iii) Es compatible con Grad-CAM (última capa
# convolucional `out_relu`, mapa 5×5).
#
# **Preprocesamiento:** redimensionar 300→160 px (`INTER_AREA`) y escalar a [-1, 1] (capa `Rescaling` dentro del
# modelo, tal como se preentrenó MobileNetV2). Las imágenes entran en RGB.
#
# **Arquitectura:** base MobileNetV2 (sin la capa de clasificación) → *Global Average Pooling* → *Dropout* 0.2 →
# Densa 3 + softmax.
#
# **Entrenamiento en dos etapas** (pérdida: entropía cruzada; *batch* 32; mismo conjunto aumentado que el clásico):
# 1. *Transfer learning*: base congelada, solo se entrena la cabeza (Adam, lr = 1e-3, hasta 8 épocas).
# 2. *Fine-tuning*: se descongelan los bloques 13–16 de la base (las capas de *BatchNormalization* se mantienen en modo
#    inferencia), Adam con lr = 1e-5, hasta 6 épocas.
#
# En ambas etapas: *early stopping* sobre la pérdida de validación (paciencia 2) restaurando los mejores pesos.

# %%
def a_deep(X):
    return np.stack([cv2.resize(im, (IMG_DEEP, IMG_DEEP), interpolation=cv2.INTER_AREA) for im in X])

def construir_modelo():
    base = keras.applications.MobileNetV2(input_shape=(IMG_DEEP, IMG_DEEP, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inp = keras.Input((IMG_DEEP, IMG_DEEP, 3), name="imagen")
    x = keras.layers.Rescaling(1 / 127.5, offset=-1, name="escala")(inp)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(0.2, name="dropout")(x)
    out = keras.layers.Dense(3, activation="softmax", name="clasificador")(x)
    return keras.Model(inp, out, name="mobilenetv2_rps"), base

D_tr, D_va, D_te = a_deep(X_tr_raw), a_deep(X_va_raw), a_deep(X_te_raw)
ruta_deep = WEIGHTS_DIR / "mobilenetv2_rps.keras"
ruta_hist = WEIGHTS_DIR / "historial_entrenamiento.json"   # va junto a los pesos: se necesita para reproducir sin reentrenar

if ruta_deep.exists() and not FORZAR_ENTRENAMIENTO:
    modelo = keras.models.load_model(ruta_deep)
    base = [l for l in modelo.layers if isinstance(l, keras.Model)][0]
    hist = json.load(open(ruta_hist))
    print("Modelo profundo cargado desde", ruta_deep)
else:
    keras.utils.set_random_seed(SEED)
    modelo, base = construir_modelo()
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h1 = modelo.fit(D_tr, y_tr, validation_data=(D_va, y_va), epochs=8, batch_size=32, callbacks=[es], verbose=2)
    t_etapa1 = time.time() - t0
    base.trainable = True
    corte = [l.name for l in base.layers].index("block_13_expand")
    for l in base.layers[:corte]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, keras.layers.BatchNormalization):
            l.trainable = False
    modelo.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h2 = modelo.fit(D_tr, y_tr, validation_data=(D_va, y_va), epochs=6, batch_size=32, callbacks=[es], verbose=2)
    t_etapa2 = time.time() - t0
    modelo.save(ruta_deep)
    hist = {"etapa1": h1.history, "etapa2": h2.history, "t_etapa1": t_etapa1, "t_etapa2": t_etapa2,
            "params_entrenables_ft": int(sum(np.prod(w.shape) for w in modelo.trainable_weights))}
    json.dump(hist, open(ruta_hist, "w"), indent=1)

n_params = modelo.count_params()
print(f"Parámetros totales: {n_params:,} | entrenables en fine-tuning: {hist['params_entrenables_ft']:,}")
print(f"Tiempo de entrenamiento: etapa 1 {hist['t_etapa1']:.0f}s, etapa 2 {hist['t_etapa2']:.0f}s")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
n1 = len(hist["etapa1"]["loss"])
for k, (met, ax) in enumerate(zip(["loss", "accuracy"], axes)):
    for pre, lab in [("", "entrenamiento"), ("val_", "validación")]:
        v = hist["etapa1"][pre + met] + hist["etapa2"][pre + met]
        ax.plot(range(1, len(v) + 1), v, marker="o", label=lab)
    ax.axvline(n1 + 0.5, color="gray", ls="--"); ax.text(n1 + 0.6, ax.get_ylim()[1] * 0.95, "fine-tuning", fontsize=8)
    ax.set_xlabel("época"); ax.set_title({"loss": "pérdida", "accuracy": "exactitud"}[met]); ax.legend()
plt.tight_layout(); plt.show()
print("F1 macro en validación (profundo):", round(f1_score(y_va, modelo.predict(D_va, verbose=0).argmax(1), average="macro"), 4))

# %% [markdown]
# **Interpretación del entrenamiento.** La exactitud de entrenamiento llega a ≈100 % desde la segunda época, mientras la
# de validación se queda en ≈93–95 %: el modelo memoriza rápido las 15 manos de entrenamiento y la brecha refleja la
# generalización a manos nuevas, no un problema de optimización. El *fine-tuning* aportó poco (val. accuracy 0.947 →
# 0.953) y su primera época empeoró la pérdida de validación (lr bajo + bloques recién descongelados); el *early stopping*
# se quedó con la mejor época. Esto ya sugiere que, en este dataset, los rasgos genéricos de ImageNet son casi suficientes.

# %% [markdown]
# ## 5. Evaluación comparativa en el conjunto de prueba (condición de referencia)
# Ambos modelos se entrenaron con el mismo conjunto aumentado y se ajustaron solo con validación. Ahora se evalúan
# **una sola vez** sobre las mismas 372 imágenes de prueba (12 manos no vistas). Métricas: *precision*, *recall* y F1 por
# clase y macro, matriz de confusión y *accuracy* como complemento.
#
# **Predicción del clásico.** La etiqueta del SVM se obtiene siempre con `predict()`, que es la regla de decisión con la
# que se ajustó y validó. `predict_proba()` usa una calibración de Platt aparte (validación cruzada interna) y su
# `argmax` puede no coincidir con `predict()`; por eso las probabilidades se usan **solo para visualizar**, nunca para
# calcular métricas.
#
# **Incertidumbre por mano, no por imagen.** Los 31 fotogramas de cada mano de prueba están fuertemente correlacionados,
# así que la unidad independiente es la mano (12 en total, 4 por clase). Por eso:
# - los intervalos de confianza al 95 % se calculan con un ***bootstrap* por mano** (se remuestrean manos completas,
#   4 por clase con reemplazo, 2 000 veces);
# - la comparación entre enfoques usa una **prueba de permutación pareada por mano**: bajo la hipótesis nula de que
#   ambos enfoques son equivalentes, se intercambian las predicciones de los dos modelos para manos completas; con
#   12 manos hay 2¹² = 4 096 permutaciones, que se enumeran todas (prueba exacta). Se reporta también el IC 95 % de la
#   diferencia de F1 (profundo − clásico) con el mismo *bootstrap* por mano.
#
# Un análisis por imagen (p. ej. McNemar) trataría las 372 imágenes como independientes y subestimaría la incertidumbre.

# %%
def predecir_clasico(X):
    """Devuelve (etiquetas con predict(), probabilidades de Platt solo para visualizar)."""
    F = extraer(X, CFG_CLAS["t_max"], CFG_CLAS["usar_hog"])
    return clf_clas.predict(F), clf_clas.predict_proba(F)

def predecir_profundo(X):
    """Devuelve (argmax de softmax, probabilidades softmax)."""
    p = modelo.predict(a_deep(X), batch_size=64, verbose=0)
    return p.argmax(1), p

def f1m(a, b):
    """F1 macro (equivalente a f1_score(average='macro'), vectorizado para los remuestreos)."""
    cm = np.bincount(a * 3 + b, minlength=9).reshape(3, 3)
    tp = np.diag(cm); den = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))

# --- incertidumbre por mano (grupo) ---
GRUPOS_TE = df.secuencia[idx["prueba"]].to_numpy()          # 12 manos de prueba
_manos = pd.Series(y_te).groupby(GRUPOS_TE).first()          # mano -> clase
MANOS_POR_CLASE = [np.array(_manos[_manos == k].index) for k in range(3)]
IDX_MANO = {g: np.where(GRUPOS_TE == g)[0] for g in _manos.index}

def _remuestras_mano(n, seed):
    r = np.random.default_rng(seed)
    for _ in range(n):
        elegidas = np.concatenate([r.choice(m, len(m), replace=True) for m in MANOS_POR_CLASE])
        yield np.concatenate([IDX_MANO[g] for g in elegidas])

def bootstrap_ic(y, yp, fn=f1m, n=2000, seed=SEED):
    """IC 95 % por bootstrap de manos completas, estratificado por clase."""
    v = [fn(y[s], yp[s]) for s in _remuestras_mano(n, seed)]
    return np.percentile(v, [2.5, 97.5])

def comparar_por_mano(y, a, b, fn=f1m, n=2000, seed=SEED):
    """Diferencia fn(b) - fn(a), su IC 95 % por bootstrap de manos y p exacto de permutación pareada por mano."""
    d_obs = fn(y, b) - fn(y, a)
    ds = [fn(y[s], b[s]) - fn(y[s], a[s]) for s in _remuestras_mano(n, seed)]
    manos = list(IDX_MANO); perm = []
    for mask in range(2 ** len(manos)):
        a2, b2 = a.copy(), b.copy()
        for j, g in enumerate(manos):
            if mask >> j & 1:
                ii = IDX_MANO[g]; a2[ii], b2[ii] = b[ii], a[ii]
        perm.append(fn(y, b2) - fn(y, a2))
    p = float(np.mean(np.abs(perm) >= abs(d_obs) - 1e-12))
    return d_obs, np.percentile(ds, [2.5, 97.5]), p

yp_clas, P_te_clas = predecir_clasico(X_te_raw)
yp_deep, P_te_deep = predecir_profundo(X_te_raw)
print("Imágenes donde argmax(predict_proba) ≠ predict() en el SVM:", int((P_te_clas.argmax(1) != yp_clas).sum()), "de", len(yp_clas))

filas = []
for nombre, yp in [("Clásico (SVM)", yp_clas), ("Profundo (MobileNetV2)", yp_deep)]:
    pr, rc, f1, _ = precision_recall_fscore_support(y_te, yp, average="macro")
    lo, hi = bootstrap_ic(y_te, yp)
    filas.append({"enfoque": nombre, "precision macro": pr, "recall macro": rc, "F1 macro": f1,
                  "IC95 F1 (por mano)": f"[{lo:.3f}, {hi:.3f}]", "accuracy": accuracy_score(y_te, yp)})
tabla_ref = pd.DataFrame(filas).set_index("enfoque")
display(tabla_ref.round(3))
d, (dlo, dhi), p = comparar_por_mano(y_te, yp_clas, yp_deep)
print(f"Diferencia de F1 (profundo − clásico) = {d:+.3f}, IC 95 % por mano [{dlo:+.3f}, {dhi:+.3f}]; "
      f"permutación pareada por mano: p = {p:.3f}")

for nombre, yp in [("Clásico", yp_clas), ("Profundo", yp_deep)]:
    print(f"\n=== {nombre} ===")
    print(classification_report(y_te, yp, target_names=ETQ, digits=3))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (nombre, yp) in zip(axes, [("Clásico (SVM)", yp_clas), ("Profundo (MobileNetV2)", yp_deep)]):
    sns.heatmap(confusion_matrix(y_te, yp), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=ETQ, yticklabels=ETQ)
    ax.set_xlabel("predicción"); ax.set_ylabel("real"); ax.set_title(nombre)
plt.suptitle("Matrices de confusión — prueba, condición de referencia"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Interpretación (referencia).** En condiciones controladas ambos enfoques funcionan bien: F1 macro 0.905 (clásico) vs.
# 0.937 (profundo). La diferencia (+0.03) **no es significativa**: su IC 95 % por mano va de −0.09 a +0.14 y la prueba de
# permutación por mano da p = 0.75. Los intervalos por mano son amplios (≈ ±0.07) porque, con solo 12 manos de prueba,
# basta que una mano difícil entre o salga del remuestreo para mover mucho el F1. En el SVM, `predict()` y el `argmax`
# de las probabilidades de Platt discrepan en 2 de 372 imágenes; usamos `predict()`.
# Ambos cometen **el mismo tipo de error**: *papel* confundido con *piedra* (recall de papel 0.79 y 0.82). Como se ve en §7,
# son manos abiertas con los **dedos juntos**, cuya silueta se parece a la de un puño visto de frente. *Piedra* tiene
# recall 1.0 en ambos: es la clase "por defecto" a la que van las formas compactas o dudosas.

# %% [markdown]
# ### 5.1 Tiempo de procesamiento por imagen y recursos
# Ambos enfoques se miden **en el mismo equipo, en CPU, en el mismo proceso**, partiendo de la imagen RGB original de
# 300×300 ya en memoria (incluye redimensionado, segmentación/extracción y clasificación). Se mide la latencia con
# **una imagen a la vez** (caso de una aplicación interactiva) sobre 120 imágenes de prueba, después de 10 llamadas de
# calentamiento; y el rendimiento por lotes de 64. El hardware se indica en la primera celda.

# %%
def medir_latencia(fn, X, n=120, calentamiento=10):
    for i in range(calentamiento):
        fn(X[i:i + 1])
    ts = []
    for i in range(n):
        t0 = time.perf_counter(); fn(X[i % len(X):i % len(X) + 1]); ts.append(time.perf_counter() - t0)
    return np.array(ts) * 1000

def clasico_1(X):
    return clf_clas.predict(extraer(X, CFG_CLAS["t_max"], CFG_CLAS["usar_hog"]))

def profundo_1(X):
    # predict_on_batch usa el grafo compilado; modelo(x) en modo eager tarda ~10× más por sobrecarga de Python
    return modelo.predict_on_batch(a_deep(X)).argmax(1)

lat_c = medir_latencia(clasico_1, X_te_raw); lat_d = medir_latencia(profundo_1, X_te_raw)
t0 = time.perf_counter(); predecir_clasico(X_te_raw); thr_c = len(X_te_raw) / (time.perf_counter() - t0)
t0 = time.perf_counter(); predecir_profundo(X_te_raw); thr_d = len(X_te_raw) / (time.perf_counter() - t0)

# desglose del tiempo clásico
t_seg = medir_latencia(lambda X: segmentar(X[0], CFG_CLAS["t_max"]), X_te_raw)
masks_tmp = [segmentar(x, CFG_CLAS["t_max"])[1] for x in X_te_raw[:130]]
t_feat = medir_latencia(lambda X: caracteristicas(X[0], CFG_CLAS["usar_hog"]), np.array(masks_tmp)[:, None][:, 0])

buf = io.BytesIO(); joblib.dump(clf_clas, buf); tam_clas = buf.getbuffer().nbytes / 1e6
n_sv = int(clf_clas[-1].n_support_.sum())
recursos = pd.DataFrame({
    "Clásico (SVM)": {
        "latencia mediana 1 img (ms)": np.median(lat_c), "latencia p95 (ms)": np.percentile(lat_c, 95),
        "rendimiento por lotes (img/s)": thr_c,
        "tamaño del modelo en disco (MB)": tam_clas,
        "parámetros": f"{n_sv} vectores de soporte × {F_tr.shape[1]} dims",
        "tiempo de ajuste/entrenamiento (s)": t_ajuste_clas,
        "configuraciones probadas": len(tabla_ajuste_clas),
        "memoria de parámetros (MB)": clf_clas[-1].support_vectors_.nbytes / 1e6,
        "operaciones por imagen": "filtros, morfología y HOG sobre 150×150 (orden de 10⁶)",
        "requiere GPU": "no", "dependencias": "OpenCV, scikit-image, scikit-learn",
        "anotación requerida": "etiqueta por imagen"},
    "Profundo (MobileNetV2)": {
        "latencia mediana 1 img (ms)": np.median(lat_d), "latencia p95 (ms)": np.percentile(lat_d, 95),
        "rendimiento por lotes (img/s)": thr_d,
        "tamaño del modelo en disco (MB)": ruta_deep.stat().st_size / 1e6,
        "parámetros": f"{n_params:,}",
        "tiempo de ajuste/entrenamiento (s)": hist["t_etapa1"] + hist["t_etapa2"],
        "configuraciones probadas": 1,
        "memoria de parámetros (MB)": n_params * 4 / 1e6,
        "operaciones por imagen": "≈0.15 GMAC (MobileNetV2 a 160×160)",
        "requiere GPU": "no (CPU suficiente)", "dependencias": "TensorFlow/Keras (+ pesos ImageNet)",
        "anotación requerida": "etiqueta por imagen"}})
display(recursos)
print(f"Desglose clásico (mediana): segmentación {np.median(t_seg):.2f} ms + características {np.median(t_feat):.2f} ms + SVM")
print("Hardware:", HW["CPU"], "|", HW["núcleos lógicos"], "núcleos | GPU:", HW["GPU"])
recursos.to_csv(RESULTS_DIR / "recursos.csv")

# %% [markdown]
# **Interpretación (costos).** Aquí el clásico sí tiene ventajas reales y medibles:
# - **Latencia** con una imagen: ≈3 ms vs. ≈15 ms del profundo en la misma CPU (≈5× más rápido). Con lotes grandes la
#   diferencia se reduce porque la CNN aprovecha la vectorización.
# - **Tamaño**: ≈3 MB vs. ≈23 MB, y sin depender de TensorFlow ni de pesos preentrenados descargados.
# - **Entrenamiento**: el ajuste completo del clásico (54 configuraciones) toma ≈2 min; el profundo ≈5 min para **una**
#   configuración (en GPU sería mucho menos, pero el clásico no la necesita).
# - **Anotación**: ambos usan solo la etiqueta de clase por imagen; ninguno requirió máscaras ni cajas.
#
# El costo "oculto" del clásico es el **diseño manual** (elegir espacio de color, umbral, morfología y características),
# que es trabajo de ingeniería específico para este fondo y esta cámara.

# %% [markdown]
# ### 5.2 Cantidad de datos necesaria (curva de aprendizaje)
# Se entrena cada enfoque con una fracción de las imágenes **originales** de entrenamiento (con sus copias aumentadas),
# muestreada de forma estratificada, y se evalúa en la prueba de referencia. Se repite con 3 semillas.
# Para que el experimento sea viable en CPU, el profundo se evalúa en su variante de **transfer learning con base
# congelada** (se extraen una vez los *embeddings* de MobileNetV2 y se entrena la cabeza softmax, equivalente a la
# etapa 1); el clásico usa su configuración ya elegida. Así la curva mide la necesidad de **datos etiquetados** de cada
# enfoque, no la del *fine-tuning*.

# %%
ruta_curva = RESULTS_DIR / "curva_datos.csv"
if EJECUTAR_CURVA_DATOS and (FORZAR_ENTRENAMIENTO or not ruta_curva.exists()):
    extractor = keras.Sequential([keras.Input((IMG_DEEP, IMG_DEEP, 3)), keras.layers.Rescaling(1 / 127.5, offset=-1),
                                  keras.applications.MobileNetV2(input_shape=(IMG_DEEP, IMG_DEEP, 3), include_top=False,
                                                                 weights="imagenet", pooling="avg")])
    E_tr = extractor.predict(D_tr, batch_size=64, verbose=0); E_te = extractor.predict(D_te, batch_size=64, verbose=0)
    F_te = extraer(X_te_raw, CFG_CLAS["t_max"], CFG_CLAS["usar_hog"])
    originales = np.unique(orig_id); y_orig = df.y[originales].to_numpy()
    filas = []
    for frac in [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]:
        for s in range(3):
            r = np.random.default_rng(100 + s)
            elegidos = np.concatenate([r.choice(originales[y_orig == k], max(2, int(round(frac * (y_orig == k).sum()))),
                                                replace=False) for k in range(3)])
            sel = np.isin(orig_id, elegidos)
            c = make_pipeline(StandardScaler(), SVC(C=CFG_CLAS["C"], gamma=CFG_CLAS["gamma"])).fit(F_tr[sel], y_tr[sel])
            d = LogisticRegression(C=1.0, max_iter=2000).fit(E_tr[sel], y_tr[sel])
            filas.append({"fraccion": frac, "n_originales": len(elegidos), "semilla": s,
                          "F1 clásico": f1m(y_te, c.predict(F_te)),
                          "F1 profundo (base congelada)": f1m(y_te, d.predict(E_te))})
    curva = pd.DataFrame(filas); curva.to_csv(ruta_curva, index=False)
elif ruta_curva.exists():
    curva = pd.read_csv(ruta_curva)
else:
    curva = None

if curva is not None:
    g = curva.groupby("n_originales")[["F1 clásico", "F1 profundo (base congelada)"]].agg(["mean", "std"])
    plt.figure(figsize=(7, 4))
    for col, mk in [("F1 clásico", "o"), ("F1 profundo (base congelada)", "s")]:
        plt.errorbar(g.index, g[(col, "mean")], yerr=g[(col, "std")], marker=mk, capsize=3, label=col)
    plt.xscale("log"); plt.xlabel("imágenes originales de entrenamiento (escala log)"); plt.ylabel("F1 macro en prueba")
    plt.title("Curva de aprendizaje (media ± desv. est., 3 semillas)"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.show()
    display(g.round(3))

# %% [markdown]
# **Interpretación (cantidad de datos).** Con muy pocos datos el profundo con base congelada es claramente superior:
# con 18 imágenes originales (6 por clase) obtiene F1 ≈ 0.88 frente a ≈ 0.64 del clásico, porque reutiliza
# representaciones aprendidas de 1.2 M imágenes de ImageNet. A partir de ≈450–900 imágenes ambos convergen a
# F1 ≈ 0.89–0.90, y con todo el conjunto el clásico incluso queda ligeramente por encima de la variante congelada
# (0.905 vs. 0.886); el profundo solo supera claramente al clásico en referencia cuando además se hace *fine-tuning*
# (0.937). La alta desviación del clásico con pocos datos muestra que el SVM sobre HOG (348 dimensiones) necesita
# varias manos por clase para estabilizarse.

# %% [markdown]
# ## 6. Experimentos por condición
# Se evalúan ambos modelos (sin reentrenar) en **cinco versiones del mismo conjunto de prueba**. Cada transformación usa
# una semilla fija por imagen, por lo que ambos enfoques reciben exactamente las mismas imágenes:
#
# | Condición | Qué simula | Implementación |
# |---|---|---|
# | **Referencia** | captura controlada | imagen original |
# | **Ruido** | sensor barato / poca luz | ruido gaussiano σ = 25 (sobre 255) |
# | **Iluminación variable** | luz lateral, sombras, dominante de color | gradiente multiplicativo 0.3→1.1 en dirección aleatoria + tinte RGB ×0.85–1.15 + gamma 0.7–1.4 |
# | **Fondo complejo** | escritorio, pared, pasto | la mano se recorta (máscara de la imagen limpia, suavizada) y se pega sobre texturas reales de `skimage.data` (ladrillo, pasto, grava) teñidas con un color aleatorio |
# | **Rotación** | cámara o mano girada | rotación aleatoria de 60°–120° en cualquier sentido (fuera del rango de aumento ±20°), borde replicado |
#
# Limitación declarada: para el fondo complejo, la máscara de recorte se obtiene con la segmentación clásica sobre la
# imagen limpia (no hay máscaras anotadas). Esto **no favorece** al clásico: en la imagen compuesta tiene que volver a
# segmentar la mano desde cero, ahora contra un fondo con textura y color.

# %%
TEXTURAS = [skimage.data.brick(), skimage.data.grass(), skimage.data.gravel()]

def cond_ruido(img, r):
    return np.clip(img.astype(np.float32) + r.normal(0, 25, img.shape), 0, 255).astype(np.uint8)

def cond_iluminacion(img, r):
    h, w = img.shape[:2]
    ang = r.uniform(0, 2 * np.pi); yy, xx = np.mgrid[0:h, 0:w]
    p = (np.cos(ang) * (xx - w / 2) + np.sin(ang) * (yy - h / 2)) / (0.5 * np.hypot(w, h))
    grad = 0.7 + 0.4 * p                      # ≈0.3 … 1.1
    f = img.astype(np.float32) * grad[..., None] * r.uniform(0.85, 1.15, 3)
    f = 255 * (np.clip(f, 0, 255) / 255) ** r.uniform(0.7, 1.4)
    return np.clip(f, 0, 255).astype(np.uint8)

def cond_fondo(img, r):
    _, m, _ = segmentar(img, 40, size=img.shape[0])
    a = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32) / 255, (5, 5), 0)[..., None]
    tex = TEXTURAS[r.integers(len(TEXTURAS))]
    y0, x0 = r.integers(0, tex.shape[0] - 300), r.integers(0, tex.shape[1] - 300)
    t = tex[y0:y0 + 300, x0:x0 + 300].astype(np.float32) / 255
    color = r.uniform(0.35, 1.0, 3)
    fondo = np.clip((0.35 + 0.9 * t[..., None]) * color * 255, 0, 255)
    return (a * img + (1 - a) * fondo).astype(np.uint8)

def cond_rotacion(img, r):
    ang = r.uniform(60, 120) * r.choice([-1, 1])
    M = cv2.getRotationMatrix2D((150, 150), ang, 1.0)
    return cv2.warpAffine(img, M, (300, 300), borderMode=cv2.BORDER_REPLICATE)

CONDICIONES = {"referencia": None, "ruido": cond_ruido, "iluminación variable": cond_iluminacion,
               "fondo complejo": cond_fondo, "rotación": cond_rotacion}

def aplicar(cond, X):
    fn = CONDICIONES[cond]
    if fn is None:
        return X
    return np.stack([fn(im, np.random.default_rng(SEED * 1000 + i)) for i, im in enumerate(X)])

X_cond = {c: aplicar(c, X_te_raw) for c in CONDICIONES}

fig, axes = plt.subplots(3, 5, figsize=(15, 9))
for j, c in enumerate(CONDICIONES):
    for i, k in enumerate([5, 160, 300]):
        axes[i, j].imshow(X_cond[c][k]); axes[i, j].axis("off")
        if i == 0: axes[i, j].set_title(c)
plt.suptitle("Las cinco condiciones de prueba (mismas imágenes)"); plt.tight_layout(); plt.show()

# %%
res_cond, pred_cond, prob_cond = [], {}, {}
for c in CONDICIONES:
    for nombre, fn in [("Clásico", predecir_clasico), ("Profundo", predecir_profundo)]:
        yp, P = fn(X_cond[c])
        pred_cond[(c, nombre)] = yp; prob_cond[(c, nombre)] = P
        lo, hi = bootstrap_ic(y_te, yp)
        rec = precision_recall_fscore_support(y_te, yp, labels=[0, 1, 2], zero_division=0)[1]
        res_cond.append({"condición": c, "enfoque": nombre, "F1 macro": f1m(y_te, yp), "IC95 inf": lo, "IC95 sup": hi,
                         "accuracy": accuracy_score(y_te, yp),
                         **{f"recall {ETQ[k]}": rec[k] for k in range(3)}})
res_cond = pd.DataFrame(res_cond); res_cond.to_csv(RESULTS_DIR / "resultados_por_condicion.csv", index=False)
display(res_cond.round(3))

piv = res_cond.pivot(index="condición", columns="enfoque", values="F1 macro").loc[list(CONDICIONES)]
lo = res_cond.pivot(index="condición", columns="enfoque", values="IC95 inf").loc[list(CONDICIONES)]
hi = res_cond.pivot(index="condición", columns="enfoque", values="IC95 sup").loc[list(CONDICIONES)]
ax = piv.plot.bar(figsize=(9, 4), yerr=[[(piv - lo)[c].values, (hi - piv)[c].values] for c in piv.columns],
                  capsize=3, rot=0, color=["#d9822b", "#2b6cb0"])
ax.set_ylabel("F1 macro (prueba)"); ax.set_ylim(0, 1.05); ax.axhline(1 / 3, color="gray", ls=":", lw=1)
ax.text(4.3, 0.35, "azar", fontsize=8, color="gray")
for cont in ax.containers:
    if hasattr(cont, "patches"):
        ax.bar_label(cont, fmt="%.2f", fontsize=8, padding=2)
ax.set_title("F1 macro por condición (barras de error: IC 95 % bootstrap por mano)"); plt.tight_layout(); plt.show()

filas = []
for c in CONDICIONES:
    a, b = pred_cond[(c, "Clásico")], pred_cond[(c, "Profundo")]
    d, (dlo, dhi), p = comparar_por_mano(y_te, a, b)
    filas.append({"condición": c, "ΔF1 (prof − clás)": d, "IC95 inf": dlo, "IC95 sup": dhi, "p (permutación por mano)": p,
                  "solo clásico acierta (imgs)": int(((a == y_te) & (b != y_te)).sum()),
                  "solo profundo acierta (imgs)": int(((a != y_te) & (b == y_te)).sum())})
comp_cond = pd.DataFrame(filas).set_index("condición"); comp_cond.to_csv(RESULTS_DIR / "comparacion_por_condicion.csv")
display(comp_cond.round(3))

# %%
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
for j, c in enumerate(CONDICIONES):
    for i, nombre in enumerate(["Clásico", "Profundo"]):
        sns.heatmap(confusion_matrix(y_te, pred_cond[(c, nombre)], labels=[0, 1, 2]), annot=True, fmt="d",
                    cmap="Oranges" if i == 0 else "Blues", cbar=False, ax=axes[i, j], xticklabels=ETQ, yticklabels=ETQ)
        axes[i, j].set_title(f"{nombre} · {c}", fontsize=10)
        axes[i, j].set_xlabel("predicción"); axes[i, j].set_ylabel("real")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Interpretación por condición.**
# - **Ruido gaussiano**: es la única variación donde el clásico queda por encima (F1 0.74 vs. 0.71), pero la diferencia
#   no es significativa (ΔF1 −0.03, IC 95 % por mano [−0.14, +0.08], p = 0.84). Ambos **fallan distinto**: el clásico
#   pierde la clase *tijera* (recall 0.48: el ruido rompe los dedos finos de la máscara) y el
#   profundo pierde *papel* (recall 0.27: el ruido de alta frecuencia cambia las texturas que la CNN usa y empuja hacia
#   *piedra*). Por eso hay 85 imágenes que solo acierta el clásico y 88 que solo acierta el profundo.
# - **Iluminación variable**: el clásico colapsa (F1 0.41), el profundo baja poco (0.87; ΔF1 +0.47, IC [+0.30, +0.58],
#   p = 0.007). El IC del profundo es amplio (0.68–0.98): algunas manos sufren mucho más que otras. El modelo de fondo del clásico
#   asume que el borde de la imagen representa todo el fondo; con un gradiente de luz eso deja de ser cierto.
# - **Fondo complejo**: el clásico colapsa (0.42), el profundo se mantiene (0.89). Es la diferencia más clara (ΔF1 +0.47,
#   IC [+0.39, +0.55], p = 0.001; 182 imágenes que solo acierta el profundo vs. 12 que solo acierta el clásico).
# - **Rotación 60°–120°**: ambos fallan, el clásico al nivel del azar (F1 0.17; clasifica todo como *piedra*) y el
#   profundo bastante mejor pero insuficiente (0.48; ΔF1 +0.30, IC [+0.23, +0.37], p = 0.008). Ninguno vio rotaciones grandes en entrenamiento (aumento ±20°); el
#   HOG del clásico y los filtros de la CNN dependen de la orientación. Los momentos de Hu son invariantes a rotación, pero
#   pesan poco en el clasificador (§7.1).

# %% [markdown]
# ### 6.1 ¿Por qué cae el clásico? Calidad de la segmentación por condición
# Como no hay máscaras anotadas, usamos como referencia la máscara de la imagen limpia (válida para ruido, iluminación
# y fondo, que no mueven la mano) y medimos el **IoU** entre esa máscara y la que obtiene el clásico en cada condición.
# Esto separa los errores de **segmentación** de los errores de **clasificación de la forma**.

# %%
M_ref = np.stack([segmentar(x, CFG_CLAS["t_max"])[1] > 0 for x in X_te_raw])
filas = []
for c in ["referencia", "ruido", "iluminación variable", "fondo complejo"]:
    M_c = np.stack([segmentar(x, CFG_CLAS["t_max"])[1] > 0 for x in X_cond[c]])
    iou = (M_c & M_ref).sum((1, 2)) / np.maximum((M_c | M_ref).sum((1, 2)), 1)
    ok = pred_cond[(c, "Clásico")] == y_te
    filas.append({"condición": c, "IoU medio": iou.mean(), "% imágenes con IoU<0.7": 100 * (iou < 0.7).mean(),
                  "accuracy si IoU≥0.7": ok[iou >= 0.7].mean() if (iou >= 0.7).any() else np.nan,
                  "accuracy si IoU<0.7": ok[iou < 0.7].mean() if (iou < 0.7).any() else np.nan})
tabla_iou = pd.DataFrame(filas).set_index("condición"); display(tabla_iou.round(3))

# %% [markdown]
# **Interpretación.** La tabla confirma que **la caída del clásico es de segmentación, no de clasificación**: en
# iluminación variable el IoU medio con la máscara de referencia es 0.34 (ninguna imagen supera 0.7) y en fondo complejo
# 0.46 (84 % de las imágenes con IoU < 0.7). Cuando la segmentación sobrevive (IoU ≥ 0.7), la exactitud vuelve a ser
# razonable (0.86 con ruido); cuando no, cae a 0.40–0.51, cerca del azar. Una mejora directa sería un modelo de fondo más
# robusto (sustracción de fondo con una foto del fondo vacío, o segmentación de piel), pero eso exige controlar la
# escena, que es justamente la restricción del enfoque clásico.

# %% [markdown]
# ## 7. Visualización e interpretación: aciertos, errores, explicabilidad y sesgos
#
# ### 7.1 Enfoque clásico: contornos y defectos de convexidad
# Para el clásico la explicación natural es **la máscara y el contorno** con los que decidió: si la silueta es correcta,
# el error es de forma ambigua; si la silueta está rota, el error es de segmentación.

# %%
def mostrar_casos(cond, nombre, n=6, aciertos=True, titulo=""):
    yp = pred_cond[(cond, nombre)]; P = prob_cond[(cond, nombre)]
    sel = np.where((yp == y_te) if aciertos else (yp != y_te))[0]
    r = np.random.default_rng(SEED); sel = r.choice(sel, min(n, len(sel)), replace=False) if len(sel) else []
    return sel

def panel_clasico(cond, n=6):
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.6))
    for fila, ac in enumerate([True, False]):
        sel = mostrar_casos(cond, "Clásico", n, ac)
        for j in range(n):
            ax = axes[fila, j]; ax.axis("off")
            if j < len(sel):
                k = sel[j]; img, m, _ = segmentar(X_cond[cond][k], CFG_CLAS["t_max"])
                ax.imshow(dibujar_contorno(img, m))
                pred = pred_cond[(cond, "Clásico")][k]
                ax.set_title(f"real {ETQ[y_te[k]]} → {ETQ[pred]}", fontsize=8,
                             color="green" if ac else "red")
    plt.suptitle(f"Clásico · {cond} — fila superior: aciertos, inferior: errores (contorno rojo, envolvente azul, defectos verdes)")
    plt.tight_layout(h_pad=2.5); plt.show()

panel_clasico("referencia")
panel_clasico("fondo complejo")

# %% [markdown]
# **Interpretación.** En referencia, los aciertos del clásico tienen siluetas limpias: el puño es compacto, la tijera
# muestra dos protuberancias con un defecto de convexidad profundo entre ellas. Los errores son casi todos **papel con
# los dedos juntos**: la separación entre dedos es de 1–2 px a 150×150 y el **cierre morfológico 7×7 la rellena**, por
# lo que la silueta queda como un rectángulo con un borde superior ondulado, muy parecida a un puño. Es una limitación
# conocida del diseño: el cierre ayuda a unir dedos partidos pero borra los espacios estrechos.
#
# Con fondo complejo la máscara queda invadida por el fondo (contorno rojo recorriendo la textura). Incluso algunos
# "aciertos" se obtienen con máscaras incorrectas: el clásico acierta **por razones equivocadas** (p. ej. una máscara
# grande y compacta → *piedra*), lo que muestra que la exactitud sola no basta para validar el método.

# %%
# Importancia de cada grupo de características (permutación por grupo, en validación)
def importancia_grupos(n_rep=5):
    base_f1 = f1m(y_va, clf_clas.predict(F_va)); r = np.random.default_rng(SEED); filas = []
    for g, (a, b) in GRUPOS_FEAT.items():
        if b > F_va.shape[1]:
            continue
        caidas = []
        for _ in range(n_rep):
            Fp = F_va.copy(); Fp[:, a:b] = Fp[r.permutation(len(Fp))][:, a:b]
            caidas.append(base_f1 - f1m(y_va, clf_clas.predict(Fp)))
        filas.append({"grupo": g, "n características": b - a, "caída de F1 al permutar": np.mean(caidas)})
    return pd.DataFrame(filas).set_index("grupo").sort_values("caída de F1 al permutar", ascending=False)
imp = importancia_grupos(); display(imp.round(3))

# %% [markdown]
# **Interpretación.** La permutación por grupos muestra que el SVM se apoya casi por completo en **HOG de la silueta**
# (F1 cae 0.63 al permutarlo); las características geométricas, Hu, defectos y barrido aportan poco por separado (en
# parte porque son redundantes con HOG). Esto explica la fragilidad ante la rotación: HOG codifica orientaciones de borde
# absolutas, así que una mano girada 90° produce un descriptor que el SVM nunca vio.

# %% [markdown]
# ### 7.2 Enfoque profundo: Grad-CAM
# Grad-CAM pondera los mapas de la última capa convolucional (`out_relu`, 5×5×1280) por el gradiente de la clase
# predicha y muestra **qué regiones de la imagen empujaron la decisión**. Si el modelo mira los dedos y el contorno de la
# mano, decide por razones correctas; si mira el fondo o el antebrazo, hay un atajo (*shortcut*).

# %%
capa_escala, capa_gap, capa_drop, capa_dense = (modelo.get_layer(n) for n in ["escala", "gap", "dropout", "clasificador"])

def gradcam(img_rgb300):
    x = tf.convert_to_tensor(a_deep(img_rgb300[None]).astype(np.float32))
    with tf.GradientTape() as tape:
        conv = base(capa_escala(x), training=False)
        tape.watch(conv)
        pred = capa_dense(capa_gap(conv))
        k = int(tf.argmax(pred[0])); score = pred[:, k]
    g = tape.gradient(score, conv)[0].numpy(); a = conv[0].numpy()
    cam = np.maximum((a * g.mean((0, 1))).sum(-1), 0)
    cam = cam / (cam.max() + 1e-8)
    return cv2.resize(cam, (300, 300), interpolation=cv2.INTER_CUBIC), pred[0].numpy()

def superponer(img, cam):
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)[..., ::-1]
    return np.uint8(0.55 * img + 0.45 * heat)

def panel_gradcam(cond, n=6):
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.6))
    for fila, ac in enumerate([True, False]):
        sel = mostrar_casos(cond, "Profundo", n, ac)
        for j in range(n):
            ax = axes[fila, j]; ax.axis("off")
            if j < len(sel):
                k = sel[j]; cam, p = gradcam(X_cond[cond][k])
                ax.imshow(superponer(X_cond[cond][k], cam))
                ax.set_title(f"real {ETQ[y_te[k]]} → {ETQ[p.argmax()]} ({p.max():.2f})", fontsize=8,
                             color="green" if ac else "red")
            elif fila == 1 and j == 0:
                ax.text(0.1, 0.5, "sin errores en esta condición", fontsize=9)
    plt.suptitle(f"Profundo (Grad-CAM) · {cond} — fila superior: aciertos, inferior: errores")
    plt.tight_layout(h_pad=2.5); plt.show()

for c in ["referencia", "fondo complejo", "rotación"]:
    panel_gradcam(c)

# %% [markdown]
# **Interpretación de Grad-CAM.**
# - **Aciertos en referencia**: el mapa se concentra en los **dedos y el contorno superior de la mano** (la zona que
#   distingue los gestos); el antebrazo y el fondo aportan poco. El modelo decide por razones razonables.
# - **Errores en referencia** (papel → piedra/tijera): la activación aparece en el **pulgar o en el dorso** y no en los
#   dedos juntos; el modelo "no ve" la mano abierta cuando los dedos están pegados, el mismo caso difícil del clásico.
# - **Fondo complejo**: en los aciertos la atención sigue sobre la mano (la CNN separa figura y fondo por textura y
#   forma); en los errores aparece **atención sobre la textura del fondo** (piedras, ladrillos), lo que indica que el
#   fondo puede actuar como distractor.
# - **Rotación**: cuando la mano rota, la atención se dispersa por el antebrazo o el fondo y la predicción tiende a
#   *piedra*; el modelo aprendió "dedos hacia arriba" como parte del concepto de cada gesto.

# %% [markdown]
# ### 7.3 Errores compartidos y análisis de sesgo por mano
# Cada mano de prueba es una persona/modelo CGI distinto. Desagregar por mano revela si algún enfoque falla
# sistemáticamente con cierto tipo de mano. Como indicador del tono de piel usamos la luminancia media L\* de los
# píxeles de la mano (CIELAB), calculada sobre la máscara de la imagen limpia.

# %%
te = df.loc[idx["prueba"]].reset_index(drop=True)
te["L_piel"] = [cv2.cvtColor(cv2.resize(x, (150, 150), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)[..., 0][m].mean() * 100 / 255
                for x, m in zip(X_te_raw, M_ref)]
for c in CONDICIONES:
    te[f"ok clásico · {c}"] = pred_cond[(c, "Clásico")] == y_te
    te[f"ok profundo · {c}"] = pred_cond[(c, "Profundo")] == y_te
por_mano = te.groupby("secuencia").agg(clase=("clase", "first"), L_piel=("L_piel", "mean"),
                                       **{f"acc {e} · {c}": (f"ok {e} · {c}", "mean")
                                          for c in ["referencia", "fondo complejo", "rotación"] for e in ["clásico", "profundo"]})
display(por_mano.sort_values("L_piel").round(2).style.background_gradient(cmap="RdYlGn", vmin=0, vmax=1,
        subset=[c for c in por_mano.columns if c.startswith("acc")]))

tabla_err = pd.DataFrame({c: {"ambos aciertan": ((pred_cond[(c, "Clásico")] == y_te) & (pred_cond[(c, "Profundo")] == y_te)).sum(),
                              "solo clásico acierta": ((pred_cond[(c, "Clásico")] == y_te) & (pred_cond[(c, "Profundo")] != y_te)).sum(),
                              "solo profundo acierta": ((pred_cond[(c, "Clásico")] != y_te) & (pred_cond[(c, "Profundo")] == y_te)).sum(),
                              "ambos fallan": ((pred_cond[(c, "Clásico")] != y_te) & (pred_cond[(c, "Profundo")] != y_te)).sum()}
                          for c in CONDICIONES})
display(tabla_err)

# %% [markdown]
# **Interpretación (sesgos).** Ordenando las manos de prueba por luminancia de la piel no se observa una tendencia clara:
# las manos más oscuras (`testrock02`, `testpaper02`, `testscissors02`) no tienen peor desempeño en referencia que las
# más claras. Los errores se concentran **por gesto/pose** (las manos *papel* con dedos juntos: `testpaper02/03/04`), no
# por tono de piel. Con solo 12 manos de prueba esta conclusión es débil: no permite afirmar ausencia de sesgo, solo
# que no lo detectamos.
#
# La tabla de errores compartidos muestra que en referencia casi no hay imágenes en las que fallen ambos (3): los
# errores son en gran parte complementarios, por lo que un ensamble o una regla de desacuerdo podría ayudar. En rotación,
# 179 imágenes fallan en ambos: ahí el problema es de datos de entrenamiento, no de método.

# %% [markdown]
# ### 7.4 Demostración: una imagen a través de ambos pipelines
# Función para la exposición: muestra la entrada, cada paso intermedio del clásico, el Grad-CAM del profundo, las
# probabilidades y el tiempo de cada uno. Acepta un índice de prueba y una condición, o la ruta de **cualquier foto
# propia** (`demo(ruta="mi_mano.jpg")`); en ese caso se redimensiona a 300×300.

# %%
def demo(k=0, cond="referencia", ruta=None):
    if ruta is not None:
        img = cv2.resize(cv2.cvtColor(cv2.imread(ruta), cv2.COLOR_BGR2RGB), (300, 300), interpolation=cv2.INTER_AREA)
        real = "?"
    else:
        img = X_cond[cond][k]; real = ETQ[y_te[k]]
    t0 = time.perf_counter(); small, m, t = segmentar(img, CFG_CLAS["t_max"])
    fc = caracteristicas(m, CFG_CLAS["usar_hog"])[None]
    yc = int(clf_clas.predict(fc)[0]); tc = (time.perf_counter() - t0) * 1000
    pc = clf_clas.predict_proba(fc)[0]   # solo para el gráfico (calibración de Platt)
    t0 = time.perf_counter(); pd_ = modelo.predict_on_batch(a_deep(img[None]))[0]; td = (time.perf_counter() - t0) * 1000
    cam, _ = gradcam(img)
    fig, axes = plt.subplots(1, 6, figsize=(19, 3.6))
    axes[0].imshow(img); axes[0].set_title(f"entrada ({cond if ruta is None else 'foto propia'})\nreal: {real}")
    axes[1].imshow(m, cmap="gray"); axes[1].set_title(f"clásico: máscara (umbral {t:.0f})")
    axes[2].imshow(dibujar_contorno(small, m)); axes[2].set_title("clásico: contorno y defectos")
    axes[3].barh(ETQ, pc, color="#d9822b"); axes[3].set_xlim(0, 1); axes[3].set_title(f"clásico → {ETQ[yc]} ({tc:.1f} ms)")
    axes[4].imshow(superponer(img, cam)); axes[4].set_title("profundo: Grad-CAM")
    axes[5].barh(ETQ, pd_, color="#2b6cb0"); axes[5].set_xlim(0, 1); axes[5].set_title(f"profundo → {ETQ[pd_.argmax()]} ({td:.1f} ms)")
    for a in axes[[0, 1, 2, 4]]: a.axis("off")
    plt.tight_layout(); plt.show()

demo(40, "referencia")
demo(40, "fondo complejo")
demo(250, "rotación")

# %%
# Resumen final de números para las conclusiones
resumen = piv.copy(); resumen["diferencia (prof − clás)"] = resumen["Profundo"] - resumen["Clásico"]
display(resumen.round(3))
json.dump({"tabla_ref": tabla_ref.reset_index().to_dict("records"), "por_condicion": res_cond.to_dict("records"),
           "comparacion_por_mano": comp_cond.reset_index().to_dict("records"),
           "recursos": recursos.astype(str).to_dict(), "config_clasico": {k: str(v) for k, v in CFG_CLAS.items()},
           "hardware": {k: str(v) for k, v in HW.items()},
           "config_profundo": {"arquitectura": "MobileNetV2 (ImageNet) + GAP + Dropout 0.2 + Densa 3", "entrada": IMG_DEEP,
                               "etapa1": "base congelada, Adam 1e-3, máx 8 épocas, batch 32",
                               "etapa2": "fine-tuning desde block_13_expand, BN congeladas, Adam 1e-5, máx 6 épocas",
                               "early_stopping": "val_loss, paciencia 2", "semilla": SEED}},
          open(RESULTS_DIR / "resumen.json", "w"), indent=1, ensure_ascii=False, default=str)

# %% [markdown]
# ## 8. Conclusiones, limitaciones y referencias
#
# ### Resumen de resultados (conjunto de prueba, 372 imágenes de 12 manos no vistas)
#
# | Condición | F1 clásico | F1 profundo | ΔF1 [IC 95 % por mano] | p (permutación por mano) |
# |---|---|---|---|---|
# | Referencia | 0.905 | 0.937 | +0.03 [−0.09, +0.14] | 0.75 — no significativa |
# | Ruido σ = 25 | 0.743 | 0.710 | −0.03 [−0.14, +0.08] | 0.84 — no significativa, errores distintos |
# | Iluminación variable | 0.405 | 0.870 | +0.47 [+0.30, +0.58] | 0.007 — a favor del profundo |
# | Fondo complejo | 0.418 | 0.885 | +0.47 [+0.39, +0.55] | 0.001 — a favor del profundo |
# | Rotación 60°–120° | 0.173 | 0.475 | +0.30 [+0.23, +0.37] | 0.008 — a favor del profundo (ambos insuficientes) |
#
# Las conclusiones no cambiaron respecto de la versión que usaba McNemar por imagen, pero la incertidumbre por mano es
# mayor y es la que corresponde, porque los fotogramas de una misma mano no son independientes.
#
# | Costo | Clásico | Profundo |
# |---|---|---|
# | Latencia 1 imagen (CPU) | ≈3 ms | ≈15 ms |
# | Tamaño del modelo | ≈3 MB | ≈23 MB (+ TensorFlow) |
# | Entrenamiento / ajuste | ≈2 min (54 configuraciones) | ≈5 min (1 configuración) |
# | F1 con 6 imágenes por clase | ≈0.64 | ≈0.88 (base congelada) |
#
# ### Respuestas a las preguntas del enunciado
#
# **1. ¿En qué condiciones funciona mejor el enfoque clásico?** En **ninguna** de las condiciones evaluadas obtiene un
# F1 significativamente mayor. Empata en *referencia* (fondo blanco, luz uniforme) y en *ruido*, donde incluso queda
# ligeramente arriba (0.74 vs. 0.71) sin que la diferencia sea significativa. No inventamos ventajas
# de exactitud que no existen; sus ventajas reales son de **costo**: ≈5× menor latencia por imagen en CPU, modelo ≈7×
# más pequeño, sin dependencia de pesos preentrenados ni de un *framework* de deep learning, y totalmente
# **interpretable** (cada decisión se explica con una máscara y unas pocas medidas de forma). Con ruido, además, falla en
# imágenes distintas que el profundo, lo que lo hace útil como segunda opinión.
#
# **2. ¿En qué condiciones funciona mejor el modelo profundo?** En todas las variaciones que alteran la **separación
# figura-fondo**: iluminación variable (+0.47 de F1) y fondo complejo (+0.47), y también con **pocos datos** de
# entrenamiento (0.88 vs. 0.64 con 6 imágenes por clase) gracias al *transfer learning*. También degrada menos con la
# rotación, aunque sin llegar a un nivel útil.
#
# **3. ¿Qué errores comete cada uno y por qué?**
# - Clásico: (a) *papel con dedos juntos → piedra*, porque el cierre morfológico borra los espacios entre dedos;
#   (b) colapso con iluminación y fondo complejo por **fallo de segmentación** (IoU 0.34–0.46), no por el clasificador;
#   (c) *tijera* con ruido, porque los dedos finos se fragmentan; (d) rotación: todo → *piedra*, porque HOG no es
#   invariante a la rotación.
# - Profundo: (a) el mismo caso *papel con dedos juntos* (Grad-CAM mira el pulgar/dorso); (b) con ruido, *papel → piedra*
#   (sensibilidad a texturas de alta frecuencia, nunca vistas en datos sintéticos limpios); (c) en fondo complejo, algunos
#   errores con atención sobre la textura del fondo; (d) rotación: aprendió "dedos hacia arriba" como parte del gesto.
#
# **4. ¿Qué enfoque recomendaríamos para una aplicación real?**
# - **Recomendación general: el modelo profundo** (MobileNetV2 con *transfer learning*), porque es el único que mantiene
#   un desempeño aceptable cuando cambian la luz o el fondo, que es lo normal fuera del laboratorio, y porque necesita
#   menos datos etiquetados. Para uso real habría que **ampliar el aumento** (rotaciones de 360°, ruido, fondos y
#   variaciones de luz) y, sobre todo, **agregar fotos reales**, ya que todo el entrenamiento es sintético.
# - **El clásico es razonable solo bajo restricciones fuertes**: escena controlada (fondo liso y claro, luz fija,
#   cámara fija con la mano en orientación vertical), hardware muy limitado (microcontrolador o CPU sin aceleración,
#   donde 3 ms vs. 15 ms importa), o cuando se requiere explicar cada decisión. Por ejemplo, un kiosco con fondo y
#   luz controlados.
#
# ### Limitaciones y posibles sesgos
# - **Datos sintéticos (CGI)**: manos renderizadas, fondo blanco y sin ruido de sensor. Las condiciones de §6 son
#   simulaciones; el desempeño con fotos reales de cámara probablemente será menor para ambos enfoques (no evaluado). La
#   función `demo(ruta=...)` permite probar fotos propias.
# - **Pocas manos**: 15 en entrenamiento, 6 en validación y 12 en prueba. Los intervalos de confianza son amplios
#   (±0.06–0.10 al remuestrear por mano) y la evaluación por mano no tiene potencia para detectar sesgos por tono de piel.
# - **Reutilización de poses** en el dataset: detectamos que varias secuencias comparten la misma animación con
#   distinta piel; las agrupamos para evitar fuga, lo que reduce la diversidad efectiva de poses (p. ej. *papel* tiene
#   en realidad 4 animaciones distintas en entrenamiento, no 7).
# - **Máscara del fondo complejo** generada con la segmentación clásica de la imagen limpia (no hay máscaras anotadas);
#   en algunas imágenes quedan restos de fondo blanco junto a la muñeca.
# - **Comparación de costos en CPU**: con GPU la latencia y el entrenamiento del profundo bajarían mucho; con
#   cuantización (TFLite int8) también. Reportamos el escenario sin aceleración, indicado en la celda de hardware.
# - **Un solo modelo profundo y un solo clasificador clásico**: no se exploraron CNN desde cero, otros clasificadores
#   (Random Forest, k-NN) ni mejoras de segmentación (sustracción de fondo, detección de piel).
# - **Variabilidad del entrenamiento**: aunque las semillas están fijadas, TensorFlow en CPU puede dar pequeñas
#   diferencias entre equipos; por eso se entregan los pesos y el notebook evalúa con ellos por defecto.
#
# ### Referencias
# 1. Moroney, L. (2019). *Rock Paper Scissors Dataset*. Laurence Moroney Datasets. https://laurencemoroney.com/datasets.html
#    (distribuido por TensorFlow Datasets: `rock_paper_scissors`). Licencia CC BY 2.0.
# 2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear
#    Bottlenecks. *CVPR*.
# 3. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*.
# 4. Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. *IEEE Trans. SMC*, 9(1), 62–66.
# 5. Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. *CVPR*.
# 6. Hu, M.-K. (1962). Visual Pattern Recognition by Moment Invariants. *IRE Trans. Information Theory*, 8(2), 179–187.
# 7. Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. *Machine Learning*, 20, 273–297.
# 8. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson. (segmentación, morfología, descriptores de forma)
# 9. Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press. (bootstrap por grupos)
# 10. Good, P. I. (2005). *Permutation, Parametric, and Bootstrap Tests of Hypotheses* (3rd ed.). Springer.
# 11. Bibliotecas: OpenCV, scikit-image, scikit-learn, TensorFlow/Keras, pandas, matplotlib, seaborn.
