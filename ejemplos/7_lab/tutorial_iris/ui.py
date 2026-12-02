"""
Laboratorio 7 - Tutorial Iris
Panel de Streamlit que consume la API de BentoML.
La parte de predicción no sabe nada del modelo: solo envía JSON a una URL y
muestra la respuesta.

La barra lateral añade un reentrenamiento "de laboratorio": entrena una versión
nueva, la guarda en el Model Store y pide al servidor que la cargue, sin pararlo.
En una planta real eso lo haría un pipeline de entrenamiento aparte, no la interfaz.

Lanzar con:  streamlit run ui.py
(el servicio de BentoML tiene que estar ya en marcha en otra terminal)
"""
import requests
import streamlit as st

from train_model import train_model

# Dirección del servicio de BentoML
BENTO_URL = "http://localhost:3000"


def llamar(endpoint, payload=None, timeout=10):
    """POST a un endpoint del servicio. Devuelve la respuesta, o None si no hay conexión."""
    try:
        return requests.post(f"{BENTO_URL}/{endpoint}", json=payload or {}, timeout=timeout)
    except requests.exceptions.ConnectionError:
        st.error("No se pudo conectar con la API. ¿Está en marcha `bentoml serve`?")
        return None


st.title("Clasificación de Iris - BentoML")

# --- Barra lateral: versión servida y reentrenamiento ---
st.sidebar.write("**API de BentoML:** ejecutándose en `localhost:3000`")
# El hueco se rellena al final, para que muestre la versión DESPUÉS de un reentrenamiento
hueco_version = st.sidebar.empty()

st.sidebar.header("Reentrenar el modelo")
n_arboles = st.sidebar.slider("Número de árboles", 1, 200, 100)
if st.sidebar.button("Entrenar y publicar"):
    # 1. Entrenar y guardar una versión nueva en el Model Store
    with st.spinner("Entrenando..."):
        tag, acc = train_model(n_estimators=n_arboles)
    st.sidebar.write(f"Nueva versión `{tag}` (accuracy {acc:.2f})")
    # 2. Pedir al servidor que cargue la ":latest" sin reiniciarse
    r = llamar("recargar")
    if r is not None and r.status_code == 200:
        st.sidebar.success(f"El servidor ya sirve `{r.json()['version']}`")

r = llamar("version")
if r is not None and r.status_code == 200:
    hueco_version.markdown(f"**Versión servida:** `{r.json()['version']}`")

# --- Entrada de datos ---
st.header("Introduce características para la predicción")
sepal_length = st.slider("Longitud del sépalo (cm)", 4.0, 8.0, 5.1)
sepal_width = st.slider("Anchura del sépalo (cm)", 2.0, 4.5, 3.5)
petal_length = st.slider("Longitud del pétalo (cm)", 1.0, 7.0, 1.4)
petal_width = st.slider("Anchura del pétalo (cm)", 0.1, 2.5, 0.2)

input_data = [[sepal_length, sepal_width, petal_length, petal_width]]

# Botón de predicción
if st.button("Predecir"):
    # El cuerpo de la petición es un JSON cuyas claves son los nombres de los
    # argumentos del método del servicio (aquí, "input_series")
    response = llamar("classify", {"input_series": input_data})
    if response is not None:
        if response.status_code == 200:
            prediction = response.json()[0]
            st.success(f"Clase predicha: **{prediction}**")
        else:
            st.error(f"Error de la API (código {response.status_code}): {response.text}")
