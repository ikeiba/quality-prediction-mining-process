# Plan de la parte 3: Ingeniería de características

Desarrolla el diseño de [diseno_ingenieria_caracteristicas.md](diseno_ingenieria_caracteristicas.md). Rama: `caracteristicas`.

Son cuatro pasos grandes. Cada uno deja código en `src/caracteristicas.py`, sus celdas en la sección 3 del notebook y unos resultados que Asier revisa antes de seguir, porque las decisiones del paso siguiente dependen de ellos.

## Paso 1. Hora limpia, dosificación, medias móviles y la vara de medir
- `src/caracteristicas.py`: constantes (sensores, cortes, margen, retraso), estadísticos de la hora sin lecturas marcadas, dosificación relativa, medias móviles por tramo, partición con margen, pliegues, persistencia y `evaluar_capas()` (Ridge + LightGBM fijos).
- Primer `caracteristicas.parquet` con las capas 0–3.
- Notebook: 3.0 punto de control, 3.1 suposiciones y partición, 3.2 hora limpia (antes/después), 3.3 dosificación, 3.4 medias móviles.
- **Resultados a revisar:** cuánto cambian las medias al limpiar, cuántos `NaN` salen, y el error de las capas 0 → 3 frente a la persistencia.

## Paso 2. Estacionariedad, PACF y capa del laboratorio
- Funciones `pacf_horas_reales()` y `ultimos_analisis(k)` (con el corte de 24 h).
- Notebook: 3.5 estacionariedad y PACF, 3.6 capa 4.
- **Resultados a revisar:** la PACF, el *k* elegido y si la capa 4 supera la persistencia.

## Paso 3. PCA y selección
- `transformador_pca()` (para el pipeline), análisis del PCA ajustado solo con entrenamiento, filtro de redundancia e importancia por permutación.
- Notebook: 3.7 PCA, 3.8 error por capa (todas), 3.9 selección.
- **Resultados a revisar:** varianza explicada y cargas, si el PCA pierde algo, y la lista `SELECCION_RECOMENDADA`.

## Paso 4. Cierre e integración
- Notebook: 3.10 tabla resumen de decisiones y guardado final.
- `CLAUDE.md`: §3.2 (contrato FE → Modelos), §5 (partición, pliegues, margen, retraso) y §8 (peticiones para el panel).
- Funciones para el panel y para David comprobadas: `objetivo_a_horizonte()`, `pliegues_validacion()`, `particion_test()`, `persistencia()`.
- Ejecutar el notebook entero de principio a fin y regenerar el parquet desde cero.
- Borradores de los mensajes para David, Iker y Álvaro.
