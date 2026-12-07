# CLAUDE.md — Proyecto final ADI: predicción de la sílice en una planta de flotación

Guía común del repositorio para el grupo 7 (Analítica de Datos para la Industria, Universidad de Deusto, curso 2026/27) y para Claude. Leedla antes de tocar nada.

## 1. Qué estamos haciendo

Un **sensor virtual** que estima el **% de sílice del concentrado** (`% Silica Concentrate`) de una planta de flotación inversa de mineral de hierro a partir de las variables de proceso, sin esperar al laboratorio. Dataset: *Quality Prediction in a Mining Process* (Kaggle, E. M. Oliveira), en `data/`.

- Enunciado: [ejemplos/enunciado/ProyectoInstrucciones2627.pdf](ejemplos/enunciado/ProyectoInstrucciones2627.pdf)
- Primera iteración (E3: problema, hipótesis, objetivos y metodología): [ejemplos/e3/E3_Grupo07.pdf](ejemplos/e3/E3_Grupo07.pdf). Es un **punto de partida, no un contrato**: si los datos contradicen algo del E3, se cambia y se documenta el porqué.

### Objetivos (del E3)
1. Estimar la sílice de la hora actual con variables de proceso (sensor virtual) y compararlo con la referencia de persistencia.
2. Horizonte: ¿con cuántas horas de antelación se puede predecir y cómo crece el error?
3. Medir cuánto mejora *en apariencia* el modelo si le **añadimos** el `% Iron Concentrate` **de la misma hora**. Sale del mismo análisis de laboratorio que la sílice, así que usarlo es ***data leakage***. El modelo principal va **sin** él, y el experimento consiste en añadirlo, no en quitarlo.

Enfoques: regresión (principal), clasificación (alarma por encima de un umbral, priorizando recall) y no supervisado (modos de operación / anomalías).

## 2. Entregables (fecha = la del examen) y reparto

| Entregable | Qué es |
|---|---|
| Notebook Jupyter (`.ipynb`), uno solo | Documentación completa: código + explicaciones + conclusiones de todo el flujo. Se trabaja en local (el "Colab" del enunciado es simplemente el notebook) |
| Aplicación Streamlit (`.py`) | Exploración interactiva (EDA), entrenamiento/evaluación/comparación de modelos, predicción vía API |
| Scripts BentoML | Empaquetado del modelo y API local consumida desde Streamlit |
| Defensa oral | **Individual**: cada uno debe dominar su parte y entender el flujo entero |

| Persona | Parte |
|---|---|
| Iker | Preparación de datos y EDA |
| Asier | Ingeniería de características |
| David | Creación y evaluación de modelos |
| Álvaro | BentoML y Streamlit |

La rúbrica valora sobre todo la **integración** (notebook ↔ Streamlit ↔ BentoML), la justificación de cada decisión y la interpretación industrial de los resultados. Todo lo que se haga en el notebook debe tener reflejo interactivo en Streamlit.

## 3. Estructura del repositorio

```
data/                         CSV original (Git LFS). No modificar nunca.
data/processed/               Salidas intermedias de cada parte (parquet). Se suben por Git LFS.
notebooks/                    Notebook único del proyecto (las partes en orden, ver §3.1)
src/                          Código compartido (funciones). El notebook y la app usan LO MISMO.
app/                          Aplicación Streamlit
bentoml/                      service.py y bentofile.yaml para servir y empaquetar el modelo
models/                       Modelos serializados. No se suben.
ejemplos/                     Material de la asignatura (labs, E3, enunciado). Solo lectura.
```

En `src/` están `preparacion.py` (parte 1), `exploracion.py` (cálculos del panel de la parte 2), `caracteristicas.py` (parte 3) y `modelado.py` (parte 4); `docs/` guarda el diseño y el plan de la parte 3. `bentoml/` contiene el servicio y su configuración de empaquetado. `src/modelado.py` entrena y guarda el modelo de regresión en el almacén local de BentoML (ver §3.2). `app/app.py` es el punto de entrada: monta el menú superior con `st.navigation` y una página por archivo en `app/app_pages/` (`inicio.py`, `prediccion.py`, `exploracion.py`, `ingenieria.py` y `modelos.py`). Lo que comparten las páginas (carga de datos en caché, etiquetas, colores por serie y formato de los gráficos) está en `app/comun.py`, y el tema en `app/.streamlit/config.toml`. El flujo del notebook se pasa a funciones (`preparacion.py`, `modelado.py`, …) que importan tanto la app como el script de entrenamiento, con caché en parquet.

### 3.1 Cómo se trabaja en el notebook

- **Un único notebook** para todo el proyecto. Las partes se hacen **en orden** (preparación y EDA → características → modelos → despliegue) y cada una tiene su sección.
- **Nadie tiene que ejecutar las partes anteriores.** Cada parte empieza con una celda de **punto de control** que carga la salida intermedia de la anterior desde `data/processed/` llamando a su función de `src/` (por ejemplo `preparacion.cargar_horario()`), y termina guardando la suya.
- Los parquet de `data/processed/` **se suben al repo** (Git LFS), así que quien llega a su parte ya los tiene.
- Patrón de las funciones de carga (como `cargar_caracteristicas()` del Lab 10): `cargar_...(regenerar=False)` lee el parquet si existe; si no existe o se pasa `regenerar=True`, lo reconstruye llamando a las funciones del pipeline y lo guarda. Cada módulo de `src/` se puede lanzar suelto para regenerar su salida: `uv run python src/preparacion.py`.
- **Regla**: si cambias una función de `src/` que afecta a una salida, regenérala y sube el parquet nuevo **en el mismo commit**. Si no, el repo tiene datos que no corresponden al código.
- El código que se reutiliza (en la app, el entrenamiento o la parte siguiente) está en `src/` y **el notebook lo llama**: el detalle del código se explica en su `.py` (docstrings y comentarios), y el notebook explica **qué hace y por qué se ha decidido así**. El análisis que justifica cada decisión (diagnósticos, gráficos del EDA) sí va escrito directamente en el notebook.
- Importar `src` desde el notebook (que está en `notebooks/`): en la primera celda, `sys.path.insert(0, str(Path.cwd().parent))` y después `from src import preparacion`.

### 3.2 Contrato entre partes (acordarlo y mantenerlo aquí)
- **Preparación → FE** (`src/preparacion.py`, salidas en `data/processed/`):
  - **Datos de 20 s limpios y marcados**: las 737.453 filas originales (no se borra ninguna), con los tipos correctos y las **columnas de calidad** (ver §4). Sirven para calcular estadísticos dentro de la hora (desviación, mínimo, máximo…).
  - **Tabla horaria**: una fila por hora (4.097), la media de cada variable de proceso, el objetivo (`NaN` en las horas interpoladas o con el análisis repetido: quedan 3.378 horas con etiqueta real) y las columnas de calidad resumidas por hora.
  - Columnas de calidad. En los datos de 20 s: `bloque_congelado`, `sin_medir_<variable>` (una por variable de proceso), `silice_interpolada`, `hierro_interpolado` y `fila_en_hora`. En la tabla horaria: `silice_interpolada`, `hierro_interpolado`, `analisis_repetido`, `n_filas`, `pct_bloque_congelado`, `n_sensores_sin_medir`, `horas_desde_cambio_alimentacion` y `tramo`. Están explicadas en la sección 1 del notebook.
- **FE → Modelos** (`src/caracteristicas.py`, salida `data/processed/caracteristicas.parquet`):
  - La matriz tiene las 4.097 horas (también las que no tienen análisis real), todas las columnas de la tabla horaria y las nuevas, **sin escalar**. Se carga con `fe.cargar_caracteristicas()`.
  - Columnas por grupo en `fe.GRUPOS` (alimentación, medias sin limpiar, hora limpia: media y variabilidad, dosificación relativa, medias móviles de 6/12/24 h, laboratorio) y por capa en `fe.CAPAS`. Las de la hora limpia se llaman `<sensor>_media`, `_desv`, `_min`, `_max`; las móviles, `<columna>_movil_<v>h`; las del laboratorio, `silice_analisis_1..3` y `horas_desde_analisis`.
  - **Selección recomendada**: `fe.SELECCION_RECOMENDADA` = las 4 columnas del laboratorio. Ninguna capa de sensores mejora a los análisis (sección 3 del notebook).
  - Funciones para los modelos: `fe.objetivo_a_horizonte(df, h)`, `fe.pliegues_validacion(df, h)`, `fe.particion_test(df, h)`, `fe.persistencia(df)`, `fe.transformador_pca()` (paso de pipeline) y `fe.evaluar_capas()` (la vara de medir de la parte 3).
  - El escalado y el PCA van **dentro del pipeline** y se ajustan solo con el entrenamiento.
- **Modelos → BentoML/Streamlit** (`src/modelado.py`, sección 4 del notebook):
  - **Regresión**: SVR (`C = 1`, `epsilon = 0,3`) con las 4 columnas de `fe.SELECCION_RECOMENDADA`. Pipeline completo de sklearn (relleno con la mediana + escalado + SVR) entrenado de marzo a julio y guardado con `bentoml.sklearn.save_model` como **`silice_regresion`** en el almacén local de BentoML (`~/bentoml/models`, no en el repo). Se carga con `bentoml.sklearn.load_model("silice_regresion:latest")`; sus metadatos llevan `columnas`, `umbral_alarma` (3 %), `corte_alarma` (2,2 %) y el error del test. Test: RMSE 0,73 frente a 0,80 de la persistencia.
  - El almacén de BentoML es **de cada ordenador**: tras clonar, `uv run python src/modelado.py` vuelve a entrenar y guardar el modelo (unos segundos, mismo resultado) y regenera los modos.
  - **Modos de operación (clustering)**: HDBSCAN sobre las 17 medias limpias de los sensores. HDBSCAN no predice horas nuevas, así que se guarda el resultado: el modo de cada hora en **`data/processed/modos_operacion.parquet`** (Git LFS; `-1` = ruido). Se carga con `md.cargar_modos()` y se describe con `md.perfil_modos()`.
  - Constantes elegidas en el notebook: `md.MEJOR_MODELO`, `md.MEJORES_PARAMETROS`, `md.CORTE_ALARMA`, `md.TAMANO_MIN_MODO` y `md.MIN_MUESTRAS_MODO`.

### 3.3 Cómo usar el modelo SVR y los modos de operación (para Álvaro)

**1. Preparar el ordenador (una sola vez, y otra si cambia `src/modelado.py`).** El modelo no está en el repo, hay que generarlo en el almacén de BentoML de cada ordenador:

```bash
git pull && git lfs pull        # trae src/modelado.py y data/processed/modos_operacion.parquet
uv sync
uv run python src/modelado.py   # entrena el SVR (unos segundos) y lo guarda como silice_regresion
uv run bentoml models list      # debe aparecer silice_regresion
```

**2. Qué espera y qué devuelve el modelo.**
- Entrada: un DataFrame con **4 columnas, en este orden**: `silice_analisis_1`, `silice_analisis_2`, `silice_analisis_3` (los tres últimos análisis reales de sílice conocidos, en %, el 1 el más reciente) y `horas_desde_analisis` (horas desde el último, como mucho 24). Pueden ser `NaN`: el pipeline los rellena.
- Salida: la sílice estimada de la hora actual, en %.
- Alarma: `prediccion > corte_alarma` (2,2 %). El corte es más bajo que el umbral del 3 % porque el modelo se queda corto en los picos (sección 4.5 del notebook).
- Metadatos (`ref.info.metadata`): `columnas`, `corte_alarma`, `umbral_alarma`, `modelo`, `parametros` y `test` (MAE, RMSE y R² del test).

**3. Usarlo desde Python o Streamlit:**

```python
import bentoml
import pandas as pd
from src import caracteristicas as fe

ref = bentoml.models.get("silice_regresion:latest")
modelo = bentoml.sklearn.load_model(ref)
meta = ref.info.metadata

# Todas las horas del dataset (para gráficos de real frente a predicha)
df = fe.cargar_caracteristicas()
prediccion = modelo.predict(df[meta["columnas"]])
alarma = prediccion > meta["corte_alarma"]

# Una hora introducida a mano (sliders de la app)
nueva = pd.DataFrame([{"silice_analisis_1": 3.1, "silice_analisis_2": 2.8,
                       "silice_analisis_3": 2.5, "horas_desde_analisis": 1}])
modelo.predict(nueva[meta["columnas"]])          # -> 2,83 %: alarma, porque 2,83 > 2,2
```

Para comparar con la referencia, la persistencia es `fe.persistencia(df)`, y las horas del test salen de `fe.particion_test(df)`.

**4. Servicio de BentoML** ([`bentoml/service.py`](bentoml/service.py)). Desde la raíz del repositorio:

```bash
uv run bentoml serve service:SensorSilice --working-dir bentoml --host 127.0.0.1 --port 3001
```

En `http://127.0.0.1:3001` se puede probar `POST /predecir`. Enviamos `{"silice_analisis_1": 3.1, "silice_analisis_2": 2.8, "silice_analisis_3": 2.5, "horas_desde_analisis": 1}` y obtenemos una `silice_predicha` de aproximadamente `2.83` y `alarma: true`. Si un valor falta, lo enviamos como `null` para que lo impute el pipeline.

Para empaquetar el servicio y el modelo con [`bentoml/bentofile.yaml`](bentoml/bentofile.yaml), ejecutamos `uv run bentoml build bentoml`. En Windows se puede añadir `--platform windows` para generar las dependencias de ese sistema.

**5. Modos de operación (clustering).** No hay modelo que cargar: HDBSCAN no sabe asignar un modo a horas nuevas, así que se usa el resultado guardado para las horas del dataset:

```python
from src import caracteristicas as fe, modelado as md

df = fe.cargar_caracteristicas()
modos = md.cargar_modos()               # Serie con el modo de cada hora (índice = hora; -1 = ruido)
perfil = md.perfil_modos(df, modos)     # por modo: horas, sílice media, % de horas > 3 % y media de cada sensor
```

- `modos` tiene 3.915 horas: faltan las de los cortes del sistema (menos del 80 % de los sensores con dato).
- Para la app: la línea temporal del modo de cada hora, la tabla `perfil` y la sílice por modo. Al interpretarlo, los modos coinciden con épocas del año: son una **asociación** con la sílice, no una causa.

## 4. Los datos: lo que hay que saber

Lectura correcta (el CSV usa **coma decimal**; sin `decimal=","` todo se carga como texto):

```python
df = pd.read_csv(RUTA, decimal=",", parse_dates=["date"])
```

- 737.453 filas × 24 columnas, del 2017-03-10 01:00 al 2017-09-09 23:00. Sin nulos.
- `date` solo tiene **resolución horaria**: cada hora tiene ~180 filas (una cada ~20 s) sin marca propia. Dos horas incompletas (2017-03-10 01:00 con 174 filas y 2017-04-10 00:00 con 179).
- **Hueco de ~13 días** (de 2017-03-16 a 2017-03-29 12:00): es un corte de la serie, no se rellena.
- **Unidad de análisis: la hora** (4.097 horas). La sílice es un análisis de laboratorio horario; las ~180 filas de la hora repiten la misma etiqueta.

Hallazgos de calidad verificados sobre el CSV (detalle y figuras en las secciones 1 y 2 del notebook). Afectan a **todas** las partes:

| Hallazgo | Dónde | Implicación |
|---|---|---|
| **Etiqueta interpolada**: en 310 horas (84 tramos, hasta 27 h seguidas) la sílice cambia dentro de la hora con pendiente constante. No es un análisis real, es una interpolación lineal. `% Iron Concentrate`: 216 horas | Sobre todo abril–mayo | **Decidido**: se elimina la etiqueta de esas horas (objetivo = `NaN`, no entran ni en entrenamiento ni en evaluación), pero **la fila horaria se conserva** porque los datos de proceso son válidos y borrarla rompería lags y ventanas. Lags del objetivo / "último valor de laboratorio": solo a partir de horas reales (la interpolación **contiene el valor futuro**) |
| **Análisis repetido**: en 409 horas el hierro y la sílice del concentrado repiten exactamente los de la hora anterior (rachas de hasta 72 h). Es el último análisis copiado, sobre todo durante cortes del sistema de datos | Todo el periodo | Mismo tratamiento que las interpoladas (`analisis_repetido`, objetivo `NaN`, fila conservada). Si no se quitan, la persistencia acierta exactamente en esas horas y parece mejor de lo que es |
| **Bloques congelados del sistema**: las 1.171 "filas duplicadas" son el sistema de adquisición repitiendo la última fila (p. ej. 668 filas el 11-jul 06–10 h, 342 el 13-jul) | Jun–jul | No es un `drop_duplicates`: se marca `bloque_congelado` |
| **Sensores sin medir**: tramos de ≥ 1 h en los que una variable sigue una recta, ya sea con valor fijo (congelada) o como hueco rellenado con una interpolación lineal. En 133 horas hay ≥ 10 sensores a la vez (cortes del sistema) | Todo el periodo | Se marca `sin_medir_<variable>`. Excluir esas lecturas al calcular estadísticos dentro de la hora |
| **Aire de las columnas 04 y 05**: sin medir el 36 % del tiempo (100 % en marzo, 78 % en abril, ~50-70 % en agosto y septiembre) | Mar–abr, ago–sep | Recomendación: no usarlas como entradas del modelo |
| **Alimentación obsoleta**: `% Iron/Silica Feed` se analiza 3 veces al día (01:00, 07:00, 16:00), pero en ~1.300 horas tiene más de 24 h de antigüedad (792 h seguidas del 13-may al 15-jun) | May–jun, jul–ago | Es un "último valor conocido": usar `horas_desde_cambio_alimentacion` |
| Densidad y pH pegados a su mínimo (1,52 y 8,75) en un 4,6 % y un 1,2 % de las lecturas | Varios | Probable saturación del sensor: el valor real puede ser menor |
| `Starch Flow` < 100 en ~4.000 lecturas sueltas de 20 s | Varios días | Oscilaciones de la dosificación; se suavizan en la media horaria. No se recortan |

Regla general (Lab 1.0): **etiquetar en lugar de borrar o imputar**, para que la decisión sea reversible y cada parte filtre según lo que necesite.

## 5. Decisiones metodológicas comunes

- **Partición cronológica** (entrenar con el pasado, evaluar con el futuro). Nunca `train_test_split` aleatorio: en el E3 el R² pasaba de 0,93 (aleatorio + Fe concentrado) a 0,05 (cronológico, solo proceso). **Decidido** (constantes en `src/caracteristicas.py`):
  - Entrenamiento: marzo–julio. Test: 1-ago → 9-sep, solo para la evaluación final.
  - Validación: 3 pliegues dentro del entrenamiento (valida mayo, junio y julio entrenando con todo lo anterior).
  - Se separa por **la hora del objetivo** (*t + h*), con un margen de 24 h tras cada corte en el que no se entrena ni se evalúa.
- **Retraso del laboratorio**: suponemos que el análisis de una hora se conoce al empezar la siguiente. Ninguna característica de la hora *t* usa información posterior a *t*.
- **Referencia obligatoria**: persistencia (repetir el último valor de laboratorio conocido). Un modelo que no la mejora no sirve. Segunda referencia: la media del entrenamiento.
- El `% Iron Concentrate` **de la misma hora no es una entrada válida**; solo se añade en el experimento del objetivo 3. Los de horas anteriores sí son válidos, pero aportan casi lo mismo que la sílice de horas anteriores (la suma de los dos es casi constante), así que no merece la pena incluirlos.
- Métricas: MAE, RMSE, R² (regresión); recall, F1, matriz de confusión (alarma). **Se decide con el RMSE** (castiga los errores grandes, que son los de los episodios de sílice alta) y se muestran siempre MAE y RMSE.
- Semilla fija en todo lo aleatorio (`random_state=42` salvo acuerdo distinto).

## 6. Estilo (tomado de los laboratorios de la asignatura)

Los notebooks de `ejemplos/` son la referencia de estilo, **tanto del código como de las explicaciones**. Antes de escribir, mirad cómo lo hacen ellos y haced algo parecido.

### Código: sencillo, como en los labs
- **No complicar el código si no hace falta.** Lo que hacemos (preparación, exploración) no es complejo y el código tampoco debe parecerlo: pandas directo, bucles `for` sencillos, funciones cortas con un solo propósito. Nada de clases, decoradores, *type hints* elaborados, configuraciones genéricas ni abstracciones "por si acaso".
- La complejidad solo se justifica en dos casos: para hacer **mejores figuras** y cuando lo que queremos hacer **es complejo de verdad**. Esto no es una excusa para recortar el análisis: se hace todo lo acordado, incluidas mejoras complejas, pero con el código más limpio y legible posible.
- **Comentarios en primera persona del plural** ("Agrupamos por hora...", "Nos quedamos solo con las horas reales porque..."), para explicar cosas concretas e importantes: el porqué de una decisión, un detalle que no es obvio, una trampa. No comentar lo evidente.
- Separadores del estilo `# --- 1) Paso ---` en las celdas largas y docstrings breves (una o dos frases) en las funciones de `src/`.

### Celdas de markdown: como en los labs y en primera persona del plural
- **Todo en castellano**: markdown, comentarios, títulos y ejes de gráficos, nombres de variables nuevas (`horario`, `marcar_sensores_sin_medir`). Las columnas originales del CSV se mantienen tal cual.
- **Primera persona del plural** y un lenguaje natural y directo, como el del E3: frases claras, sin rodeos ni tono grandilocuente ("Como vemos, ...", "Por eso decidimos ...", "Es decir, ...").
- Se usan donde las usan los labs: **antes** de un bloque de código, para decir qué vamos a hacer y por qué; **después**, para explicar **qué significa el resultado** en la planta (no solo describir el gráfico). Si un resultado no necesita comentario, no se fuerza. Pasos numerados (`> 1.`, `> 2.`) en las secciones largas.
- Proceso explícito: **ver → diagnosticar → decidir → aplicar → documentar**. Cada decisión de limpieza se justifica y se recoge en una tabla resumen.
- Distinguir **límite estadístico** (IQR, z-score: "es raro") de **límite físico** (dominio: "es imposible").
- **Redes de seguridad** con `assert` tras pasos destructivos (parseo de fechas, filtrados) e impresiones del tipo "filas antes | después".
- Bloques destacados con `>` para las ideas clave ("Lo que hay que recordar").
- Celda inicial con imports, `warnings.filterwarnings("ignore")`, semilla y rutas con `pathlib` relativas a la raíz del repo (nada de rutas absolutas de un ordenador concreto). Los labs traen un bloque LOCAL/COLAB para Google Drive: aquí no hace falta, trabajamos en local.
- Gráficos con título, ejes con unidades y leyenda. matplotlib/seaborn en el notebook; plotly vale en Streamlit.

### Qué lab mirar para cada cosa
| Tema | Referencia |
|---|---|
| Calidad del dato industrial (congelados, centinelas, físico vs. estadístico) | Lab 1.0 |
| EDA, correlaciones, gráficos temporales | Lab 1, Lab 2 (`Lab2_tutorial_completo.py`) |
| Ventanas, características temporales, preparación de datasets | Lab 3 |
| Relevancia y selección de características, PCA | Lab 4 |
| Entrenamiento, evaluación, umbrales, validación | Lab 5 |
| Paneles de entrenamiento en Streamlit | Lab 6 (PDF) |
| BentoML | Lab 7 (PDF + `ficheros_despliegue/`) |
| Flujo completo de regresión / clasificación | Lab 9 (RUL) / Lab 10 (notebook + `.py` + app + servicio) |

## 7. Entorno y git

- Entorno gestionado con **uv en modo bare**: solo `pyproject.toml`, `uv.lock` y `.venv/` (no se sube). Python 3.12 (`requires-python = ">=3.12,<3.13"`).
  - Crear/sincronizar el entorno: `uv sync`
  - Ejecutar: `uv run python ...`, `uv run streamlit run app/...`, `uv run bentoml serve ...`
  - Añadir una librería: `uv add <paquete>` (actualiza `pyproject.toml` y `uv.lock`; subid los dos). Nada de `pip install` suelto.
  - En VS Code/Jupyter, elegir el kernel de `.venv` (lleva `ipykernel`).
- Librerías: pandas, numpy, scipy, statsmodels, matplotlib, seaborn, plotly, scikit-learn, xgboost, lightgbm, pyarrow, streamlit, bentoml.
- **pandas 3**: parte del código de los labs ya no funciona tal cual (frecuencias `"h"` y no `"H"`, `.ffill()`/`.bfill()` y no `fillna(method=...)`). Antes de entregar, ejecutar el notebook completo de principio a fin.
- El CSV y los `data/processed/*.parquet` están en **Git LFS** (ver `.gitattributes`): tras clonar, `git lfs install && git lfs pull`.
- No subir `models/` ni salidas pesadas de notebooks (limpiar outputs grandes antes de commit).
- Trabajar en ramas por parte y fusionar a `main` cuando funcione.

## 8. Qué debe mostrar la app (peticiones de cada parte a Álvaro)

Cada parte apunta aquí lo que quiere ver en Streamlit. Los cálculos los pone quien hace la parte, en `src/`; Álvaro los importa y monta la interfaz (selectores, sliders, gráficos plotly). Al montar algo, marcadlo con `[x]`.

### Predicción con BentoML

- [x] **Formulario de predicción** con los tres últimos análisis y las horas desde el último. Al pulsar «Predecir sílice», Streamlit envía los cuatro valores a `POST /predecir` y muestra la estimación y el estado de la alarma.
- [x] **Hora del histórico**. Elegimos una hora del test, rellenamos el formulario con sus valores y comparamos la estimación con el análisis real.
- [x] **Inicio**. Resumen del proyecto: indicadores del SVR en el test, flujo entre las partes y estado del modelo en BentoML y de la API.

Arrancamos BentoML en una terminal (ver §3.3) y lanzamos el panel en otra, desde la raíz del proyecto.

```bash
uv run streamlit run app/app.py --server.address 127.0.0.1
```

Con el entorno activado también se puede ejecutar `streamlit run app/app.py --server.address 127.0.0.1`. El panel se abre en `http://127.0.0.1:8501`. Con el ejemplo que viene cargado esperamos **2,83 %** y la alarma activada. Cada página tiene su URL (`/prediccion`, `/exploracion`, `/ingenieria`, `/modelos`).

### Preparación y EDA (Iker)

Abrimos **Exploración de datos** en Streamlit. Esta página usa los Parquet preparados por Iker y funciona con el panel de Streamlit abierto.

- [x] **Evolución temporal**. Elegimos una o varias variables y un rango de fechas. Podemos sombrear u ocultar las horas con avisos de calidad. Conservamos los huecos en la gráfica.
- [x] **Distribución de la sílice**. El umbral indica qué porcentaje de horas con análisis real queda por encima. A 3 % son 648 de 3.378 horas (19,2 %), igual que en el apartado 2.1 del notebook.
- [x] **Diagramas de caja por mes** de la variable elegida para comparar cómo cambia su distribución a lo largo del periodo.
- [x] **Mapa de correlaciones**. Elegimos Pearson o Spearman y el bloque de variables (alimentación, reactivos y pulpa, columnas o calidad del concentrado).
- [x] **Correlación con desfase**. Comparamos la sílice en cada hora con la variable hasta `k` horas antes y después. Para la amina, con el rango inicial el máximo aparece en `+3 h`.
- [x] **Resumen de calidad del dato**. Por cada hallazgo mostramos la primera y última hora afectada y el número de horas o lecturas marcadas.

### Ingeniería de características (Asier)

Abrimos **Ingeniería de características** en Streamlit. El panel carga la matriz preparada por Asier y usa las funciones de `src/caracteristicas.py`.

- [x] **Antes y después de limpiar**. Elegimos un sensor y unas fechas. Las lecturas de 20 s marcadas se ven en rojo, junto con la media horaria de Iker y la media limpia calculada con `fe.estadisticos_hora()`.
- [x] **Medias móviles**. Ajustamos la ventana de 1 a 48 h con `fe.medias_moviles()` y comparamos la evolución del sensor con la sílice medida.
- [x] **ACF y PACF**. Elegimos el retardo máximo y visualizamos la banda aproximada del 95 % siguiendo el notebook (`fe.acf_pacf_horas_reales()`).
- [x] **PCA**. Elegimos un grupo de `fe.GRUPOS_PCA` y vemos la varianza explicada y el peso de cada sensor. Ajustamos `fe.transformador_pca()` con el periodo de entrenamiento.
- [x] **Error por capa**. Al pulsar «Comparar capas», `fe.evaluar_capas()` calcula MAE y RMSE para las capas del notebook, el laboratorio solo y la combinación opcional de grupos seleccionados. Comparamos también con la persistencia y la media del entrenamiento.
- [x] **Importancia por permutación**. Al pulsar «Calcular importancia», `fe.importancia_permutacion()` ordena las entradas según cuánto aumenta el RMSE de LightGBM al desordenarlas. Destacamos las del laboratorio y mostramos la variación entre pliegues.

### Modelos y evaluación (David)

Abrimos **Modelos y evaluación** en Streamlit para reproducir los experimentos de la sección 4 del notebook con la matriz de características.

- [x] **Comparativa**. Elegimos entre Ridge, SVR, XGBoost y LightGBM. Al pulsar «Entrenar y comparar», buscamos los parámetros de cada uno con los tres periodos de validación. Comparamos el MAE o el RMSE por mes y en promedio, frente a la persistencia y la media de entrenamiento.
- [x] **SVR en el test**. Mostramos los errores de agosto y septiembre de 2017, las series real y predicha en las fechas elegidas y la dispersión de todo el test. Podemos desplegar la curva por horas de antelación y el experimento con el hierro de la misma hora para ver el *data leakage*.
- [x] **Alarma**. Probamos distintos cortes en validación. En el test mostramos los errores y aciertos con el corte de 2,2 % fijado para el SVR y con las dos referencias de persistencia del notebook.
- [x] **Modos de operación**. Filtramos las horas históricas por fecha y modo. Vemos cuándo aparece cada modo, la distribución de sílice y el perfil de sensores con `md.cargar_modos()` y `md.perfil_modos()`.
