# Trabajo final — Procesamiento de Imágenes 2026-2
## Clasificación de gestos (piedra, papel, tijera): técnicas clásicas vs. aprendizaje profundo

Sección 13974 · Docente: Christihan Joel Laurel Bravo

Integrantes: Amaro Saravia, Jose Emanuel · Cueto Ninaja, Ronal Sebastián · Rafael Sosa, Mariana Alexa

| Archivo | Contenido |
|---|---|
| `TF_gestos_clasico_vs_profundo.ipynb` | Notebook entregable, **ya ejecutado** (con todas las salidas y figuras) |
| `TF_gestos_clasico_vs_profundo.py` | Mismo notebook en texto (formato jupytext), útil para revisar diferencias |
| `weights/clasico_svm.joblib` | Modelo clásico entrenado (SVM + configuración de segmentación elegida) |
| `weights/mobilenetv2_rps.keras` | Modelo profundo entrenado (MobileNetV2 fine-tuned) |
| `weights/historial_entrenamiento.json` | Curvas y tiempos de entrenamiento del modelo profundo (necesario para evaluar sin reentrenar) |
| `splits/particiones.csv` | Partición exacta usada (ruta, clase, secuencia, grupo de pose, partición) |
| `results/` | Tablas de resultados (por condición, comparación por mano, recursos, curva de datos, resumen.json) |
| `presentacion/presentacion_gestos.pptx` | 18 diapositivas para la exposición (6 por integrante, con notas del expositor) |
| `informe/Informe_TF_gestos_APA7.docx` | Informe en formato APA 7 |
| `REVISION_RUBRICA.md` | Revisión del trabajo contra el enunciado y la rúbrica |
| `requirements.txt` | Dependencias |

### Cómo ejecutar
```bash
pip install -r requirements.txt
jupyter notebook TF_gestos_clasico_vs_profundo.ipynb   # Run All
```
- El dataset (~230 MB) se descarga solo en `data/` desde storage.googleapis.com.
- Con `weights/` presente, el notebook **carga los modelos y reproduce la evaluación** (~3 min en CPU, incluida la descarga; verificado en una carpeta limpia).
- Para reentrenar todo: `FORZAR_ENTRENAMIENTO = True` en la celda de configuración (~20–30 min en CPU de 4 núcleos).
- Hardware usado para todas las mediciones: Intel Xeon 2.1 GHz, 4 núcleos lógicos, 16 GB RAM, sin GPU.

### Resultados principales (F1 macro en prueba, 372 imágenes de 12 manos no vistas)
| Condición | Clásico | Profundo | ΔF1 [IC 95 %] | p |
|---|---|---|---|---|
| Referencia | 0.905 | 0.937 | +0.03 [−0.09, 0.14] | .75 (no significativa) |
| Ruido | 0.743 | 0.710 | −0.03 [−0.14, 0.08] | .84 (no significativa) |
| Iluminación variable | 0.405 | 0.870 | +0.47 [0.30, 0.58] | .007 |
| Fondo complejo | 0.418 | 0.885 | +0.47 [0.39, 0.55] | .001 |
| Rotación 60–120° | 0.173 | 0.475 | +0.30 [0.23, 0.37] | .008 |

Las etiquetas del SVM salen de `predict()` (Platt/`predict_proba` solo para gráficos). Los IC son *bootstrap* por mano (2,000 remuestreos, estratificado por clase) y *p* es una permutación exacta pareada por mano (4,096 combinaciones), porque los 31 fotogramas de cada mano no son independientes. Detalle en `results/comparacion_por_condicion.csv`.

Latencia por imagen en CPU: clásico ≈3 ms, profundo ≈15 ms. Tamaño: 3 MB vs. 23 MB.
