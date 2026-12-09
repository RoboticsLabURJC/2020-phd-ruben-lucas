---
title: Paper refinement and major revision addressal (December week 2)
excerpt: Refinamiento del paper y plan de respuesta a revisores tras major revision
---

Expected goals:

- **Correcciones de redacción, consistencia y aclaraciones metodológicas:**
  - Clarificación del pipeline de percepción (`yolop_sac`): aclarar que se entrenó con observaciones reales de YOLOP desde el inicio (usando Ground Truth únicamente en la función de recompensa).
  - Explicación de la diferencia entre Tabla 4 y Tabla 6: recortado de tramos con intersecciones sin señalizar en Fase 2 (eliminando rectas de Town06) y regeneración de la Fig. 15 fiel a la Tabla 6.
  - Rebajar pretensiones de "mundo real" y pulir Abstract/Conclusiones: control en bucle cerrado 100% en CARLA, TuLane como validación offline, y matizar velocidades máximas de GT vs YOLOP.
  - Explicar métricas de percepción en TuLane (balance IoU líneas vs mIoU global y conversión de error de 20 píxeles a metros).
  - Fórmulas y justificación teórica: ecuación de cálculo de $v_{\text{goal}}$ por curvatura, justificación de pesos de recompensa e inclusión de referencias pertinentes.

- **Análisis estadístico y reproducibilidad (Código y Datos):**
  - Cuadrar tamaños de muestra y unidades: homogeneizar $N$ y aclarar episodios vs intervalos de evaluación.
  - Completar estadística e incorporar fallos: añadir desviaciones estándar en Tablas 4, 5 y 6, y métricas considerando intentos fallidos.
  - Latencias de ROS y repositorio público: cálculo de percentiles P95/P99 de latencia ROS y preparación de repositorio público reproducible.

- **Puntos metodológicos y experimentos adicionales:**
  - Fuga validación-test: justificar selección mediante último checkpoint de convergencia antes de Early Stopping.
  - Baseline de control clásico (PID / Pure Pursuit): calibración rigurosa de parámetros del PID para comparativa frente a DRL.
  - Matizar conclusiones del estudio de ablación (Tabla 5).

More details in [this link](https://docs.google.com/presentation/d/1fieIf375K7ZcB1YAcB-CISfKfJsaEGiojw_icErBnMM/edit?slide=id.h4ac838614b4bda7a_0_11#slide=id.h4ac838614b4bda7a_0_11).
