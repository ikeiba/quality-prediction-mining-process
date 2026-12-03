# Diseño de la parte 3: Ingeniería de características

Asier · 3 de diciembre de 2026 · Estado: **aprobado e implementado** (ver los cambios al final)

## 1. Para qué es esta parte

Convertir la tabla horaria de Iker (`horario.parquet`) en una **matriz de características** que use David para entrenar los modelos y que Álvaro muestre en el panel. El enunciado pide para esta fase: crear variables (retardos, estadísticos), estandarizar, seleccionar variables o aplicar PCA, y que en Streamlit se vea **el impacto de cada transformación**. La rúbrica valora sobre todo la justificación de cada decisión y la integración notebook ↔ Streamlit.

**Idea central (opción C, elegida):** construimos las características **por capas**, y cada capa se mide con la misma vara (un modelo sencillo fijo, validación temporal y comparación con la persistencia). Así cada decisión queda respaldada por un número, y las capas son directamente los grupos que se activan y desactivan en el panel.

### Objetivos
- Que cada característica responda a una conclusión del EDA (apartado 2.9 del notebook) y que su utilidad se mida.
- Que la matriz sirva para **cualquier horizonte** *h* (objetivo 2): ninguna característica usa información posterior a la hora *t*.
- Que la matriz sirva para la comparativa del objetivo 3 (añadir el `% Iron Concentrate` de la misma hora) sin trabajo extra.
- Dejar en `src/caracteristicas.py` todo lo que reutilizan David y Álvaro.

### Lo que no hacemos (no-objetivos)
- **No comparamos modelos ni ajustamos hiperparámetros**: eso es de David. Los dos modelos de la "vara de medir" van siempre con la misma configuración y solo sirven para comparar capas.
- **No tocamos el test** (agosto y septiembre).
- **No modificamos `src/preparacion.py`** ni la parte de Iker.
- **No guardamos datos escalados ni componentes PCA en el parquet** (ver §3).
- No usamos retardos cortos de los sensores: el EDA (2.7) muestra que su correlación con la sílice es igual con cualquier desfase, así que aportan lo mismo que las medias móviles. Lo explicamos en el notebook.

### Lo que lo estropearía (anti-objetivos)
- Cualquier característica que mire al futuro: medias móviles centradas, rellenos hacia atrás (`bfill`) o valores de sílice interpolados.
- Ajustar el escalado, el PCA o la selección con datos de validación o de test.
- Retardos o ventanas que crucen el hueco de marzo (siempre dentro de cada `tramo`).
- Cientos de columnas que nadie sabe justificar en la defensa.

## 2. Decisiones ya tomadas

| Decisión | Valor | Por qué |
|---|---|---|
| Retraso del laboratorio | **1 h fija**: a la hora *t* se conoce el análisis real más reciente hasta *t-1* | El dataset no dice cuánto tarda el laboratorio; es lo mismo que supone la persistencia de Iker (`ffill().shift(1)` por tramo). El caso de un laboratorio más lento lo cubre el objetivo 2 (horizonte). Se escribe como suposición en el notebook |
| Estadísticos de la hora | Se recalculan **desde los datos de 20 s quitando las lecturas marcadas** (`sin_medir_<variable>` y `bloque_congelado`) | Las medias de `horario.parquet` incluyen lecturas que no son medidas (p. ej. caudal de pulpa el 3-ago 20:00: 401,8 con todas, 382,1 solo con las reales) y un sensor congelado tiene desviación 0 |
| Aire de las columnas 04 y 05 | **Fuera** | Sin medir el 36 % del tiempo, y sobre todo en agosto y septiembre (test) |
| Alimentación | Solo `% Silica Feed` + `horas_desde_cambio_alimentacion` | `% Iron Feed` es casi el complementario (correlación ≈ −1); la antigüedad dice cuánto fiarse del valor |
| Partición | Entrenamiento: mar–jul. Test: 1-ago → 9-sep | ~78 % / 22 % de las horas reales (2.621 / 757) |
| Validación | 3 pliegues temporales dentro del entrenamiento: valida mayo, junio y julio entrenando con todo lo anterior | Como el Lab 10 (varios cortes). La sílice cambia por meses, así que una mejora tiene que mantenerse en varias épocas |
| Margen | Se mira **la hora del objetivo** (la de la sílice que se predice, *t + h*): las filas cuyo objetivo cae en las **24 h siguientes a un corte** no se usan ni para entrenar ni para evaluar. Sus sensores y sus análisis **sí se usan como entradas** (medias móviles, últimos análisis) de las filas siguientes | El objetivo desplazado a *h* horas (hasta 12) de las últimas horas de entrenamiento caería en validación/test |
| Escalado y PCA | **En el pipeline de sklearn** (se ajustan solo con entrenamiento), no en el parquet | Ajustarlos con todos los datos sería fuga de información |
| Horizonte | La matriz describe la hora *t*; la función `objetivo_a_horizonte(df, h)` desplaza la sílice *h* horas dentro de cada tramo. Un modelo por horizonte (lo hace David) | Lo más sencillo de explicar; es lo mismo que `etiquetar(horizonte_h)` del Lab 10 |

## 3. Las capas

Cada capa **se suma** a las anteriores. Columnas aproximadas entre paréntesis (17 sensores = 19 variables de proceso menos el aire de 04 y 05).

| Capa | Qué añade | Por qué (EDA) | Columnas |
|---|---|---|---|
| **0. Base (Iker)** | Medias horarias de `horario.parquet` + alimentación | Punto de partida, para medir el efecto de limpiar | ~19 |
| **1. Hora limpia** | Media, desviación, mínimo y máximo de cada sensor **sin las lecturas marcadas**. Sustituye a las medias de la capa 0 | Sensores sin medir (1.5); el E3 prometió estos cuatro estadísticos | ~68 + 2 |
| **2. Dosificación relativa** | `Amina Flow / Ore Pulp Flow`, `Starch Flow / Ore Pulp Flow`, `Starch Flow / Amina Flow` | Hipótesis del E3: lo que importa es la dosis de reactivo por cantidad de mineral, no el caudal absoluto | 3 |
| **3. Medias móviles** | Media móvil de 6, 12 y 24 h de la media limpia de cada sensor y de las de dosificación, dentro de cada tramo | La correlación de los sensores es plana con el desfase (2.7): cambios lentos de operación | ~60 |
| **4. Laboratorio** | Los *k* últimos análisis reales de sílice conocidos a la hora *t* (con *k* elegido por la PACF) y las horas desde el último | Memoria de unas pocas horas (2.6); es lo que sabe el operario | *k* + 1 |
| **5. PCA de grupos redundantes** | Sustituye cada grupo redundante por sus primeras componentes: aire 01–03, aire 06–07, niveles 01–03, niveles 04–07 | Bloques muy correlacionados (2.5). Mide si con menos columnas se pierde algo | (transformación) |

Al final, **selección**: importancia por permutación con LightGBM en los pliegues de validación (más fiable que la importancia del árbol, ver el resumen del Lab 4) + filtro de redundancia (de dos columnas con |correlación| > 0,95 en entrenamiento, nos quedamos con una). Resultado: una lista `SELECCION_RECOMENDADA` y su error frente al de todas las columnas.

### La vara de medir
- Dos modelos fijos, `random_state=42`: **Ridge** (pipeline `SimpleImputer(mediana)` → `StandardScaler` → `Ridge`) y **LightGBM** con parámetros por defecto (acepta `NaN`).
- Sobre los 3 pliegues, solo filas con sílice real, horizonte 0 (la hora actual).
- Métricas: MAE (principal) y RMSE, media de los 3 pliegues y el valor de cada pliegue.
- Siempre al lado de la **persistencia** (último análisis real con 1 h de retraso) en los mismos pliegues.
- Resultado: una tabla y un gráfico de "error por capa" para cada modelo, con la persistencia como línea horizontal.

## 4. La PACF (para elegir *k*, el número de análisis anteriores)

1. **Estacionariedad**: gráfico de la media y la desviación móviles de la sílice en entrenamiento y test ADF (`statsmodels.tsa.stattools.adfuller`) sobre los tramos continuos largos de horas reales (≥ 200 h). Es una comprobación orientativa: Iker ya vio cambios por meses.
2. **PACF solo con horas reales**: para cada *k* de 1 a 12, con la rejilla horaria de cada tramo, montamos las columnas *y_t, y_{t-1} … y_{t-k}*, nos quedamos con las filas en las que todas son reales (no rellenamos nada) y ajustamos la regresión de *y_t* sobre las *k* anteriores. El coeficiente de *y_{t-k}* es la PACF(*k*). Banda de significancia ±1,96/√n.
3. Gráfico de barras ACF (la de Iker) junto a la PACF.
4. Los retardos significativos dan el *k* candidato, y la capa 4 confirma con los pliegues si usar *k* o menos mejora el error (paso 7 de la receta de la imagen).

**Matiz que se explica en el notebook:** como el operario no tiene un análisis en todas las horas, la característica no es "la sílice exacta de *t-2*" (que podría ser `NaN`), sino "los *k* últimos análisis reales conocidos" y "las horas desde el último". Esto evita `NaN` y es lo que de verdad sabe la planta.

**Análisis muy antiguos:** dentro de cada tramo, el último análisis real tiene como mucho 73 h (1–3 de agosto, el análisis repetido 72 h). Tiene más de 12 h en 173 horas y más de 24 h en 74. Si el último análisis tiene **más de 24 h**, ponemos los *k* análisis a `NaN` y dejamos solo las horas desde el último. Con un día de antigüedad la autocorrelación ya es la de fondo (~0,17), así que el valor no dice nada de la sílice actual, y así un modelo lineal no se fía de él (el `SimpleImputer` lo sustituye por la mediana).

## 5. Qué se entrega

### `src/caracteristicas.py` (mismo patrón que `preparacion.py`)
- Constantes: `SENSORES` (17), `GRUPOS` (diccionario capa → columnas), `FIN_ENTRENAMIENTO`, `PLIEGUES` (fechas de los 3 cortes), `MARGEN_H = 24`, `RETRASO_LAB_H = 1`, `GRUPOS_PCA`.
- Construcción: `estadisticos_hora(datos_20s)`, `dosificacion(df)`, `medias_moviles(df, columnas, ventanas)`, `ultimos_analisis(horario, k)`, `construir_caracteristicas()`, `cargar_caracteristicas(regenerar=False)`.
- Para David y el panel: `objetivo_a_horizonte(df, h)`, `pliegues_validacion(df)` (devuelve los pares entrenamiento/validación ya con el margen), `particion_test(df)`, `transformador_pca(grupos)` (un `ColumnTransformer` para meter en el pipeline), `persistencia(df)`.
- Para el análisis: `pacf_horas_reales(serie, tramo, k_max)`, `evaluar_capas(df)`.
- Se puede lanzar suelto: `uv run python src/caracteristicas.py` regenera el parquet.

### `data/processed/caracteristicas.parquet`
Las 4.097 horas (también las que no tienen etiqueta), índice `date`, todas las columnas de `horario.parquet` (objetivo, calidad, `tramo`) más las nuevas, **sin escalar**. Se sube en el mismo commit que el código.

### Sección 3 del notebook
3.0 Punto de control → 3.1 Suposiciones y partición (retraso, cortes, margen) → 3.2 Capa 1: hora limpia (antes/después) → 3.3 Capa 2: dosificación → 3.4 Capa 3: medias móviles → 3.5 Estacionariedad y PACF → 3.6 Capa 4: laboratorio → 3.7 Capa 5: PCA (varianza explicada y cargas, ajustado solo con entrenamiento) → 3.8 Error por capa → 3.9 Selección → 3.10 Resumen de decisiones (tabla como la de 1.10) y guardado.

Estilo según el `CLAUDE.md`: ver → diagnosticar → decidir → aplicar → documentar, castellano, primera persona del plural, `assert` tras cada paso que cambie filas o columnas.

### Peticiones para el panel (se añaden al §8 del `CLAUDE.md`)
- **Antes y después de limpiar**: elegir sensor y fechas; media horaria de Iker frente a la media limpia, con las lecturas marcadas sombreadas.
- **Medias móviles**: elegir sensor y ventana (slider 1–48 h) y verla junto a la sílice.
- **PACF**: slider de *k* máximo, con la ACF al lado.
- **PCA**: elegir grupo; varianza explicada y cargas de cada sensor.
- **Error por capa**: casillas para activar capas (= `GRUPOS`) y el gráfico de MAE frente a la persistencia.
- **Importancia de las variables**: ranking de la selección.

### Otras actualizaciones
- `CLAUDE.md`: §3.2 (contrato FE → Modelos con las columnas y funciones), §5 (partición, pliegues, margen, retraso de 1 h) y §8.
- Avisar a Iker de que las medias de `horario.parquet` incluyen las lecturas marcadas, para que lo diga en una frase en su 1.11.

## 6. Comunicar al resto del grupo
- **A David**: la partición, los pliegues, el margen y el retraso de 1 h (§2) los decide esta parte y son **comunes** a la suya. Se le explican y se dejan escritos en el §5 del `CLAUDE.md`; él los usa a través de `pliegues_validacion()`, `particion_test()` y `objetivo_a_horizonte()`. También que el escalado y el PCA van dentro de su pipeline (`transformador_pca()`).
- **A Iker**: que las medias de `horario.parquet` incluyen las lecturas marcadas.
- **A Álvaro**: las peticiones del §8.

## 7. Decisiones que deja el diseño a quien lo programe
- El mínimo de lecturas reales para calcular los estadísticos de una hora: **propuesta, 90 (media hora)**, coherente con el criterio "> 50 %" que usa Iker para `n_sensores_sin_medir`. Por debajo, `NaN`.
- El mínimo de horas válidas en una media móvil: la mitad de la ventana.
- Cuántas componentes guardar en cada grupo de PCA: las que expliquen ≥ 90 % de la varianza en entrenamiento.
- Los colores y el formato de los gráficos, siguiendo los de la sección 2 de Iker.

## 8. Cambios respecto al diseño (decididos al ver los resultados)
- **Métrica**: se decide con el **RMSE** y se muestran MAE y RMSE. Con los análisis de laboratorio el modelo empata con la persistencia en MAE pero la mejora un 11 % en RMSE.
- **Alimentación**: misma regla de 24 h que el laboratorio (`silice_alimentacion` a `NaN` y `antiguedad_alimentacion_h` limitada a 24). Sin ella, Ridge extrapolaba en mayo (MAE 4,6).
- **Referencia extra**: la media del entrenamiento, además de la persistencia.
- **PCA**: componentes que explican ≥ 90 % de la varianza de cada grupo (12 columnas → 6).
- **Resultado de la selección**: ninguna capa de sensores mejora a los análisis; `SELECCION_RECOMENDADA` son las 4 columnas del laboratorio. La matriz completa se guarda para comparar.
- **Añadido**: apartado 3.10 de comparación con otros trabajos públicos del mismo dataset.
