# CLAUDE.md — Proyecto final ADI: predicción de la sílice en una planta de flotación

Guía común del repositorio para el grupo 7 (Analítica de Datos para la Industria, Universidad de Deusto, curso 2026/27) y para Claude. Leedla antes de tocar nada.

## 1. Qué estamos haciendo

Un **sensor virtual** que estima el **% de sílice del concentrado** (`% Silica Concentrate`) de una planta de flotación inversa de mineral de hierro a partir de las variables de proceso, sin esperar al laboratorio. Dataset: *Quality Prediction in a Mining Process* (Kaggle, E. M. Oliveira), en `data/`.

- Enunciado: [ejemplos/enunciado/ProyectoInstrucciones2627.pdf](ejemplos/enunciado/ProyectoInstrucciones2627.pdf)
- Primera iteración (E3: problema, hipótesis, objetivos y metodología): [ejemplos/e3/E3_Grupo07.pdf](ejemplos/e3/E3_Grupo07.pdf). Es un **punto de partida, no un contrato**: si los datos contradicen algo del E3, se cambia y se documenta el porqué.

### Objetivos (del E3)
1. Estimar la sílice de la hora actual con variables de proceso (sensor virtual) y compararlo con la referencia de persistencia.
2. Horizonte: ¿con cuántas horas de antelación se puede predecir y cómo crece el error?
3. Comparar modelos **con y sin** `% Iron Concentrate` (sale del mismo análisis de laboratorio que la sílice: usarlo es **fuga de información**).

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
bentoml/                      service.py, script de entrenar y guardar el modelo, bentofile
models/                       Modelos serializados. No se suben.
ejemplos/                     Material de la asignatura (labs, E3, enunciado). Solo lectura.
```

`src/`, `app/`, `bentoml/` y `models/` están por crear; si se cambia esta estructura, actualizad esta sección. El patrón a seguir es el del [Lab 10](ejemplos/10_lab/): el flujo del notebook se pasa a funciones (`preparacion.py`, `modelado.py`, …) que importan tanto la app como el script de entrenamiento, con caché en parquet.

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
  - **Tabla horaria**: una fila por hora (4.097), la media de cada variable de proceso, el objetivo (`NaN` en las horas interpoladas) y las columnas de calidad resumidas por hora.
- **FE → Modelos**: la FE **parte de la tabla horaria y la amplía**, no la rehace: le añade columnas (estadísticos dentro de la hora calculados desde los datos de 20 s, retardos, medias móviles, PCA…) unidas por la hora, y guarda la matriz de características en `data/processed/`. Incluye la lista de columnas por grupo (como `GRUPOS` en el Lab 10) para poder elegirlas desde el panel.
- **Modelos → BentoML/Streamlit**: pipeline completo de sklearn (preprocesado + modelo) guardado con BentoML, con la lista de columnas en los metadatos.

## 4. Los datos: lo que hay que saber

Lectura correcta (el CSV usa **coma decimal**; sin `decimal=","` todo se carga como texto):

```python
df = pd.read_csv(RUTA, decimal=",", parse_dates=["date"])
```

- 737.453 filas × 24 columnas, del 2017-03-10 01:00 al 2017-09-09 23:00. Sin nulos.
- `date` solo tiene **resolución horaria**: cada hora tiene ~180 filas (una cada ~20 s) sin marca propia. Dos horas incompletas (2017-03-10 01:00 con 174 filas y 2017-04-10 00:00 con 179).
- **Hueco de ~13 días** (de 2017-03-16 a 2017-03-29 12:00): es un corte de la serie, no se rellena.
- **Unidad de análisis: la hora** (4.097 horas). La sílice es un análisis de laboratorio horario; las ~180 filas de la hora repiten la misma etiqueta.

Hallazgos de calidad verificados sobre el CSV (diciembre 2026). Afectan a **todas** las partes:

| Hallazgo | Dónde | Implicación |
|---|---|---|
| **Etiqueta interpolada**: en 310 horas (84 tramos, hasta 27 h seguidas) la sílice cambia dentro de la hora con pendiente constante. No es un análisis real, es una interpolación lineal. `% Iron Concentrate`: 216 horas | Sobre todo abril–mayo y sept. | **Decidido**: se elimina la etiqueta de esas horas (objetivo = `NaN`, no entran ni en entrenamiento ni en evaluación), pero **la fila horaria se conserva** porque los datos de proceso son válidos y borrarla rompería lags y ventanas. Lags del objetivo / "último valor de laboratorio": solo a partir de horas reales (la interpolación **contiene el valor futuro**) |
| **Bloques congelados del sistema**: las 1.171 "filas duplicadas" son el sistema de adquisición repitiendo la última fila (p. ej. 668 filas el 11-jul 06–10 h, 342 el 13-jul) | Jun–jul | No es un `drop_duplicates`: marcar como dato malo |
| **Sensores congelados**: `Flotation Column 04/05 Air Flow` no cambian ni un decimal desde el inicio hasta el 2017-04-11 11:00 (~82.800 filas) | Mar–abr | Etiquetar; su desviación global (2,6–3,6) es engañosa |
| **Alimentación obsoleta**: `% Iron/Silica Feed` se actualiza cada ~9 h (mediana), pero hay un valor que no cambia en 792 h (13-may → 15-jun) | May–jun | Es un "último valor conocido", no una medida instantánea |
| `Starch Flow` < 100 en ~4.000 filas (mediana ≈ 3.000) | Varios días | ¿Parada real de dosificación o fallo? Investigar, no recortar |

Regla general (Lab 1.0): **etiquetar en lugar de borrar o imputar**, para que la decisión sea reversible y cada parte filtre según lo que necesite.

## 5. Decisiones metodológicas comunes

- **Partición cronológica** (entrenar con el pasado, evaluar con el futuro). Nunca `train_test_split` aleatorio: en el E3 el R² pasaba de 0,93 (aleatorio + Fe concentrado) a 0,05 (cronológico, solo proceso). Dejar un margen entre train y test si hay ventanas solapadas.
- **Referencia obligatoria**: persistencia (repetir el último valor de laboratorio conocido). Un modelo que no la mejora no sirve.
- `% Iron Concentrate` **no es una entrada válida** del modelo final; solo se usa para el objetivo 3 (comparativa con/sin).
- Métricas: MAE, RMSE, R² (regresión); recall, F1, matriz de confusión (alarma).
- Semilla fija en todo lo aleatorio (`random_state=42` salvo acuerdo distinto).

## 6. Estilo (tomado de los laboratorios de la asignatura)

Los notebooks de `ejemplos/` son la referencia de estilo, **tanto del código como de las explicaciones**. Antes de escribir, mirad cómo lo hacen ellos y haced algo parecido.

### Código: sencillo, como en los labs
- **No complicar el código si no hace falta.** Lo que hacemos (preparación, exploración) no es complejo y el código tampoco debe parecerlo: pandas directo, bucles `for` sencillos, funciones cortas con un solo propósito. Nada de clases, decoradores, *type hints* elaborados, configuraciones genéricas ni abstracciones "por si acaso".
- La complejidad solo se justifica en dos casos: para hacer **mejores figuras** y cuando lo que queremos hacer **es complejo de verdad**. Esto no es una excusa para recortar el análisis: se hace todo lo acordado, incluidas mejoras complejas, pero con el código más limpio y legible posible.
- **Comentarios en primera persona del plural** ("Agrupamos por hora...", "Nos quedamos solo con las horas reales porque..."), para explicar cosas concretas e importantes: el porqué de una decisión, un detalle que no es obvio, una trampa. No comentar lo evidente.
- Separadores del estilo `# --- 1) Paso ---` en las celdas largas y docstrings breves (una o dos frases) en las funciones de `src/`.

### Celdas de markdown: como en los labs y en primera persona del plural
- **Todo en castellano**: markdown, comentarios, títulos y ejes de gráficos, nombres de variables nuevas (`df_horario`, `marcar_congelados`). Las columnas originales del CSV se mantienen tal cual.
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

### Preparación y EDA (Iker)
- [ ] **Evolución temporal**: elegir una o varias variables y un rango de fechas. Con un interruptor para sombrear u ocultar los tramos marcados como malos (bloques congelados, sensores congelados, horas con sílice interpolada).
- [ ] **Distribución de la sílice** con un slider de umbral que muestre el % de horas por encima (base para la alarma de clasificación).
- [ ] **Boxplots por mes** de la variable elegida: cambios de régimen a lo largo del periodo (justifican la partición cronológica).
- [ ] **Mapa de calor de correlaciones**: elegir Pearson o Spearman y el bloque de variables (alimentación, reactivos y pulpa, columnas, calidad).
- [ ] **Correlación con desfase**: elegir una variable y un slider de k horas (en los dos sentidos) frente a la sílice. Debe dejar ver que la amina *reacciona* a la sílice (lazo de control de los operarios).
- [ ] **Resumen de calidad del dato**: tabla con cada hallazgo, el periodo afectado y el número de horas o filas marcadas.

### Ingeniería de características (Asier)
- (pendiente)

### Modelos y evaluación (David)
- (pendiente)
