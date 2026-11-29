# Revisión del trabajo final contra el enunciado y la rúbrica

Revisión hecha el 28/11/2026 sobre el notebook, los pesos, las particiones y la presentación.
Leyenda: ✅ cumple · 🔧 se corrigió en esta revisión · ⚠️ depende del equipo el día de la exposición.

## 1. Enunciado, sección por sección

| Requisito del enunciado | Estado | Dónde está |
|---|---|---|
| Problema de la lista (opción 9, gestos de mano) con una tarea principal | ✅ | Notebook §1 · Diap. 3 |
| Procedencia, cantidad, categorías y anotaciones | ✅ | §1 · Diap. 4 |
| Ejemplos representativos y dificultades | ✅ | §1 · Diap. 4 |
| Justificar si los datos alcanzan para responder al objetivo | 🔧 añadido | §1 ("¿Alcanzan los datos…?") |
| Train/val/test justificado | ✅ | §2.2 · Diap. 5 |
| Sin duplicados o casi-duplicados entre particiones; separar por persona/objeto | ✅ | §2.1–2.3 (por mano y por grupo de pose; dHash = 0 casos) |
| Data augmentation solo en entrenamiento | ✅ | §2.4 · Diap. 6 |
| Clásico: qué información usa, cómo se eligieron parámetros, cuándo funciona | 🔧 completado | §3 (se explicitó qué parámetros se fijaron a mano y con qué imágenes) · Diap. 7–8 |
| Profundo: justificar modelo, preprocesamiento, configuración, entrenamiento | ✅ | §4 · Diap. 9 |
| Misma tarea, mismo test, criterios equivalentes; test solo al final | ✅ | §5 · Diap. 6, 10 |
| Métricas de clasificación (P, R, F1, matriz; accuracy complemento) | ✅ | §5 (con IC 95 % y permutación, ambos por mano) |
| Tiempo por imagen en condiciones comparables + hardware | ✅ | §5.1 · Diap. 11 |
| Recursos computacionales | 🔧 ampliado | §5.1 (se añadió memoria de parámetros y operaciones por imagen) |
| Cantidad de datos y anotaciones requeridas | ✅ | §5.2 (curva de aprendizaje) · Diap. 12 |
| Esfuerzo de preparación/ajuste/entrenamiento | ✅ | §3.1, §5.1 |
| ≥ 3 condiciones (referencia + 2) con resultados separados | ✅ (5) | §6 · Diap. 13–14 |
| Responder las 4 preguntas | ✅ | §8 · Diap. 18 |
| No inventar ventajas del enfoque perdedor | ✅ | §8 lo dice explícitamente |
| Aciertos y errores de ambos; Grad-CAM; visualizaciones interpretadas | ✅ | §7.1–7.2 · Diap. 15–16 |
| Sesgos, limitaciones, situaciones de falla | ✅ | §7.3, §8 · Diap. 18 |
| Notebook con las 8 secciones pedidas | ✅ | Título/integrantes/objetivo → conclusiones y referencias |
| Instrucciones de ejecución, dependencias, acceso a datos y pesos | 🔧 completado | §0 (versiones exactas, estructura de carpeta, Colab) |
| Reproducir evaluación cargando pesos | 🔧 corregido y verificado | ver §3 abajo |
| Integrantes en el notebook | 🔧 completado | Encabezado (+ sección y docente) |

## 2. Rúbrica (20 puntos)

| Criterio | Pts | Evaluación | Comentario |
|---|---|---|---|
| Notebook: organización y documentación | 2 | ✅ Excelente | Todas las secciones, decisiones explicadas, datos, dependencias y referencias. |
| Notebook: ejecución y reproducibilidad | 3 | ✅ Excelente (tras corrección) | Verificado desde una carpeta limpia: descarga datos, carga pesos y reproduce **exactamente** las mismas métricas (diferencia 0.000) en ≈3 min. |
| Exposición: dominio técnico | 3 | ⚠️ | Cada integrante debe poder explicar ambos enfoques, no solo su parte. Ver preguntas probables abajo. |
| Exposición: claridad y demostración | 3 | ✅ / ⚠️ | 18 diapositivas, expositor en cada una y notas. Practicar la demo en vivo (`demo(...)`, §7.4). |
| Exposición: defensa de conclusiones | 2 | ✅ / ⚠️ | Conclusiones respaldadas con IC y pruebas por mano; limitaciones reconocidas. |
| Resultados: validez de la comparación | 3 | ✅ Excelente | Misma tarea y test, mismo aumento, sin fuga verificada, métricas apropiadas, resultados en CSV. |
| Resultados: condiciones y costo | 2 | ✅ Excelente | 5 condiciones; tiempo, tamaño, memoria, entrenamiento y datos. |
| Resultados: análisis crítico y explicabilidad | 2 | ✅ Excelente | Grad-CAM y máscaras interpretadas, IoU para separar errores, sesgo por mano, recomendaciones. |

## 3. Problemas encontrados y corregidos

1. **Reproducibilidad (importante):** al ejecutar el notebook desde una carpeta nueva con solo `weights/` y `splits/`, fallaba porque el historial de entrenamiento estaba en `results/`. Se movió a `weights/historial_entrenamiento.json`. Re-ejecutado desde cero: 26/26 celdas sin errores y resultados idénticos.
2. Integrantes, sección y docente faltaban (había marcadores).
3. Las versiones de dependencias en la celda de instrucciones no coincidían con las usadas (OpenCV 5.1, scikit-image 0.26). Se corrigieron y se añadió una advertencia sobre la versión de scikit-learn al cargar el modelo clásico.
4. Faltaba justificar explícitamente si los datos alcanzan y cómo se fijaron los parámetros no ajustados en validación.
5. La presentación pasó de 15 diapositivas para 4 personas a 18 para 3 (6 cada uno).

## 4. Riesgos que quedan (para el equipo)

- **Validación del problema con el docente:** el enunciado pide que el docente valide el alcance. Confirmar que la opción 9 con este dataset está aprobada.
- **Datos sintéticos:** es la crítica más probable. Respuesta preparada en Diap. 18; si hay tiempo, probar `demo(ruta="foto.jpg")` con una foto real antes de la exposición para saber qué pasa.
- **Versión de scikit-learn** si el docente ejecuta en Colab: instalar `scikit-learn==1.9.1` o usar `FORZAR_ENTRENAMIENTO = True`.
- **Tiempos**: dependen del equipo; en otra máquina cambiarán los milisegundos pero no la proporción.

## 5. Preguntas probables en la defensa (y dónde está la respuesta)

| Pregunta | Respuesta corta | Quién |
|---|---|---|
| ¿Por qué no partieron las imágenes al azar? | Fotogramas consecutivos y poses repetidas con otra piel son casi-duplicados → fuga (§2). | Jose |
| ¿El aumento favorece a algún enfoque? | No: el mismo conjunto aumentado entrena a ambos (§2.4). | Jose |
| ¿Por qué Otsu con tope? | Con manos muy claras Otsu elige un umbral alto y corta la mano; el tope se eligió en validación (§3.1). | Ronal |
| ¿Por qué falla papel con dedos juntos? | El cierre 7×7 tapa los espacios entre dedos; la CNN mira el pulgar (§7.1–7.2). | Ronal / Mariana |
| ¿La diferencia en referencia es real? | No: ΔF1 = 0.03, IC [−0.09, 0.14], p = .75 por mano (§5). | Ronal |
| ¿Por qué el profundo falla con rotación? | El aumento solo cubría ±20°; aprendió "dedos hacia arriba" (§6, §7.2). | Mariana |
| ¿Hay sesgo por tono de piel? | No se detectó tendencia, pero con 12 manos la evidencia es débil (§7.3). | Mariana |
| ¿Qué usarían en producción? | MobileNetV2 con más aumento y fotos reales; el clásico solo en escena controlada (§8). | Mariana |

## 6. Corrección del 29/11/2026 (observación de Jose)

1. **Predicción del SVM.** Las métricas usaban el `argmax` de `predict_proba()` (Platt), que no siempre coincide con `predict()` (2/372 imágenes en referencia, 15/372 con ruido). Ahora todas las métricas usan `predict()`; las probabilidades solo se muestran en gráficos.
2. **Incertidumbre por mano.** Los IC por imagen trataban 31 fotogramas correlacionados como independientes. Ahora: *bootstrap* por mano estratificado por clase (2,000) e IC de ΔF1, y permutación exacta pareada por mano (2¹² = 4,096) en lugar de McNemar.
3. **Efecto.** Referencia 0.900 → 0.905 (clásico); ruido 0.710 → 0.743 (clásico, ahora levemente arriba del profundo, p = .84). Los IC se ensanchan (±0.06–0.10). Iluminación, fondo y rotación siguen siendo significativos a favor del profundo; las conclusiones no cambian.
4. Actualizados: notebook (re-ejecutado y verificado en carpeta limpia), `results/`, README, presentación (diap. 6, 10, 14, 15, 18) e informe APA (método, Tablas 3 y 5, Figura 8, referencias).
