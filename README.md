# Sensor virtual de la sílice en una planta de flotación de mineral de hierro

**Analítica de Datos para la Industria · Proyecto final · Grupo 7**

En este proyecto trabajamos con datos reales de una planta de flotación de mineral de hierro (*Quality Prediction in a Mining Process*, Kaggle). El **% de sílice del concentrado**, que es lo que determina la calidad del producto, solo se conoce cuando llega el análisis del laboratorio, una vez por hora y con retraso. Nuestro objetivo es construir un **sensor virtual**: un modelo que estime la sílice de la hora actual sin esperar a ese análisis, para poder corregir la planta antes.

El proyecto tiene tres piezas que usan el mismo código:

| Pieza | Qué contiene |
|---|---|
| Notebook | La documentación completa: preparación de datos, análisis exploratorio, ingeniería de características, modelos y despliegue, con el porqué de cada decisión |
| Servicio de BentoML | El modelo entrenado, publicado como una API local (`POST /predecir`) |
| Panel de Streamlit | La exploración interactiva de cada parte del notebook y un formulario que consulta la API |

## Lo que hemos encontrado

| Pregunta | Respuesta |
|---|---|
| ¿Se puede estimar la sílice de la hora actual mejor que repitiendo el último análisis? | Sí, con los tres últimos análisis de laboratorio: un SVR tiene un RMSE de **0,73** en el test (agosto y septiembre), frente a 0,80 de la persistencia. Las variables de proceso, a resolución horaria, no mejoran a un valor fijo |
| ¿Con cuántas horas de antelación? | Hasta **2 o 3 horas**. Más allá, el modelo no mejora a predecir la media |
| ¿Cuánto mejora *en apariencia* con el hierro del concentrado de la misma hora? | Un 15 % (RMSE de 0,62). Es ***data leakage***: llega en el mismo análisis que la sílice, así que el modelo va **sin** él |
| ¿Sirve como alarma de sílice alta (> 3 %)? | Con un corte de **2,2 %** en la predicción detecta 121 de las 145 horas de sílice alta del test, a cambio de bastantes falsas alarmas |

Los detalles, las figuras y la justificación de cada paso están en el notebook.

## Estructura

```
data/
  MiningProcess_Flotation_Plant_Database.csv   CSV original (se descarga de Kaggle, ver «Puesta en marcha»)
  processed/                                   Salidas intermedias de cada parte (parquet, se generan en la puesta en marcha)
notebooks/
  proyecto_silice.ipynb                        Notebook del proyecto, ya ejecutado
src/
  preparacion.py                               Parte 1: limpieza, marcas de calidad y tabla horaria
  exploracion.py                               Cálculos del análisis exploratorio para el panel
  caracteristicas.py                           Parte 3: características, partición y validación
  modelado.py                                  Parte 4: modelos, alarma, modos de operación y guardado en BentoML
bentoml/
  service.py                                   Servicio de la API
  bentofile.yaml                               Configuración para empaquetar el servicio
app/
  app.py                                       Punto de entrada del panel (menú superior)
  comun.py                                     Carga de datos, colores y formato que comparten las páginas
  app_pages/                                   Una página por archivo
  .streamlit/config.toml                       Tema del panel
pyproject.toml, uv.lock                        Entorno de Python
```

El código que reutilizamos está en `src/`, y **el notebook y el panel lo llaman**: así los dos muestran exactamente los mismos resultados. Cada parte del notebook empieza con un **punto de control** que carga la salida de la anterior desde `data/processed/`, así que se puede ejecutar cualquier parte sin ejecutar las previas.

## Puesta en marcha

Necesitamos [uv](https://docs.astral.sh/uv/getting-started/installation/), que instala Python 3.12 y todas las librerías en un entorno propio. Todos los comandos se ejecutan **desde la raíz del proyecto**.

> 1. Creamos el entorno (solo la primera vez):

```bash
uv sync
```

> 2. Descargamos el dataset de [Kaggle](https://www.kaggle.com/datasets/edumagalhaes/quality-prediction-in-a-mining-process), lo descomprimimos y dejamos el CSV en `data/` con su nombre original:

```
data/MiningProcess_Flotation_Plant_Database.csv
```

Por el límite de tamaño de la entrega no incluimos el CSV (184 MB) ni las salidas intermedias de cada parte (los parquet de `data/processed/`), que se generan a partir de él.

> 3. Generamos todo lo necesario a partir del CSV. Este script aplica la preparación de datos y la ingeniería de características, guarda sus salidas en `data/processed/`, entrena el modelo y lo guarda en BentoML, y calcula los modos de operación. Tarda menos de un minuto y da siempre el mismo resultado:

```bash
uv run python src/modelado.py
uv run bentoml models list        # debe aparecer silice_regresion
```

Ejecutar el notebook completo una vez hace lo mismo, pero tarda varios minutos. El almacén de modelos de BentoML está en la carpeta del usuario (`~/bentoml/models`), no en el proyecto, así que este paso hay que hacerlo una vez en cada ordenador. Con esto ya funciona todo: el notebook y todas las páginas del panel.

> 4. Arrancamos la API de BentoML en una terminal y la dejamos abierta:

```bash
uv run bentoml serve service:SensorSilice --working-dir bentoml --host 127.0.0.1 --port 3001
```

En `http://127.0.0.1:3001` está la documentación de la API, desde la que también se puede probar `POST /predecir`.

> 5. En otra terminal, lanzamos el panel de Streamlit:

```bash
uv run streamlit run app/app.py --server.address 127.0.0.1
```

El panel se abre en `http://127.0.0.1:8501`. Solo la página de predicción necesita la API; el resto funciona sin ella.

### El notebook

Abrimos `notebooks/proyecto_silice.ipynb` en VS Code o Jupyter y elegimos como kernel el Python de `.venv`, el entorno que crea `uv sync`. El notebook ya está ejecutado, así que se puede leer sin volver a ejecutarlo.

## Cómo usar la API

La API recibe los tres últimos análisis de sílice conocidos (en %, el 1 es el más reciente) y las horas desde el último (como mucho 24), y devuelve la sílice estimada de la hora actual y si salta la alarma.

La forma más sencilla de probarla es la página **Predicción** del panel, que envía los valores del formulario a la API y muestra la respuesta. También se puede probar desde la documentación de `http://127.0.0.1:3001`: desplegamos `POST /predecir`, pulsamos «Try it out», escribimos los valores y pulsamos «Execute». Por ejemplo, enviamos:

```json
{"silice_analisis_1": 3.1, "silice_analisis_2": 2.8, "silice_analisis_3": 2.5, "horas_desde_analisis": 1}
```

y obtenemos una `silice_predicha` de aproximadamente 2,83 y `"alarma": true`. La alarma salta porque 2,83 supera el corte de 2,2 %. El corte es más bajo que el umbral del 3 % porque el modelo se queda corto en los picos (apartado 4.5 del notebook). Si falta un valor, lo enviamos como `null` y el pipeline lo rellena.

## Qué muestra el panel

| Página | Contenido |
|---|---|
| Inicio | Indicadores del modelo en el test, flujo del proyecto y estado del modelo y de la API |
| Predicción | Formulario que consulta la API. Podemos cargar una hora del test y comparar la estimación con su análisis real |
| Exploración de datos | Evolución de las variables con las horas con avisos de calidad marcadas, distribución de la sílice, correlaciones (también con desfase) y resumen de calidad del dato |
| Ingeniería de características | Limpieza dentro de la hora, medias móviles, ACF y PACF, PCA, error por capa de entradas e importancia por permutación |
| Modelos y evaluación | Comparativa de Ridge, SVR, XGBoost y LightGBM en validación, SVR en el test, ajuste de la alarma y modos de operación |

Algunos cálculos del panel tardan la primera vez, porque entrenan modelos (la comparativa de modelos, casi un minuto). Después se guardan en caché y salen al instante.

## Los datos

El dataset es [Quality Prediction in a Mining Process](https://www.kaggle.com/datasets/edumagalhaes/quality-prediction-in-a-mining-process) (Kaggle): 737.453 lecturas, una cada 20 segundos, del 10 de marzo al 9 de septiembre de 2017. El CSV usa **coma decimal**.

Los parquet de `data/processed/` son las salidas de cada parte. Si falta alguno, la función que lo carga lo vuelve a generar a partir del CSV y lo guarda, y el resultado es siempre el mismo. También podemos regenerarlos parte a parte, en este orden:

```bash
uv run python src/preparacion.py       # datos de 20 s marcados y tabla horaria
uv run python src/caracteristicas.py   # matriz de características
uv run python src/modelado.py          # modelo en BentoML y modos de operación
```
