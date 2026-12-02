"""
Laboratorio 7 - Regresión RUL
Panel de Streamlit que consume la API de BentoML.
La parte de predicción no sabe nada de scikit-learn, de los .pkl ni del
StandardScaler: solo envía JSON a una URL y muestra la respuesta.

La barra lateral añade un reentrenamiento "de laboratorio": entrena una versión
nueva, la guarda en el Model Store y pide al servidor que la cargue, sin pararlo.
En una planta real eso lo haría un pipeline de entrenamiento aparte, no la interfaz.

Lanzar con:  streamlit run ui_simple.py
(el servicio de BentoML tiene que estar ya en marcha en otra terminal)
"""
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from reentrenar import reentrenar_y_registrar

# --- Configuración ---
BENTO_URL = "http://localhost:3000"
TEST_DATA_PATH = Path(__file__).resolve().parent / "test_FD001.txt"

# Las 5 features que necesita el modelo (en el mismo orden que en el Colab)
TOP_5_FEATURES = ["s_11", "s_4", "s_12", "s_7", "s_9"]

# Nombres de las 26 columnas del dataset (estándar NASA)
SETTINGS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSORES = [f"s_{i}" for i in range(1, 22)]
ALL_COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORES
# ---------------------


@st.cache_data
def load_data(path):
    """Carga los datos de test desde el .txt (separado por espacios, sin cabecera)."""
    try:
        return pd.read_csv(path, sep=r"\s+", header=None, names=ALL_COLUMNS)
    except FileNotFoundError:
        st.error(f"Error: no se encuentra el archivo '{path}'")
        return None


def llamar(endpoint, payload=None, timeout=30):
    """POST a un endpoint del servicio. Devuelve la respuesta, o None si no hay conexión."""
    try:
        return requests.post(f"{BENTO_URL}/{endpoint}", json=payload or {}, timeout=timeout)
    except requests.exceptions.ConnectionError:
        st.error("Error de conexión: no se pudo conectar a la API.")
        st.info("Aseguraos de que el servidor de BentoML está en marcha:\n"
                "`bentoml serve service:RULPredictor`")
        return None


# --- UI de Streamlit ---
st.title("Predicción de RUL (ciclos remanentes)")
st.write("Consumiendo un modelo desde BentoML")

# --- Barra lateral: versión servida y reentrenamiento ---
# El hueco se rellena al final, para que muestre la versión DESPUÉS de un reentrenamiento
hueco_version = st.sidebar.empty()

st.sidebar.header("Reentrenar el modelo")
n_arboles = st.sidebar.slider("Número de árboles", 10, 200, 100, step=10)
profundidad = st.sidebar.selectbox("Profundidad máxima", ["sin límite", 5, 10, 15, 20])
st.sidebar.caption("Cada versión se guarda entera en el Model Store. Sin límite de "
                   "profundidad, cada una ocupa más de 100 MB.")
if st.sidebar.button("Entrenar y publicar"):
    max_depth = None if profundidad == "sin límite" else profundidad
    # 1. Entrenar y guardar modelo + scaler como versión nueva en el Model Store
    with st.spinner("Entrenando..."):
        tag_modelo, tag_scaler, metricas = reentrenar_y_registrar(n_arboles, max_depth)
    st.sidebar.write(f"Nueva versión `{tag_modelo}`  \n"
                     f"RMSE {metricas['rmse']:.2f} ciclos · R² {metricas['r2']:.3f}")
    # 2. Pedir al servidor que cargue las ":latest" sin reiniciarse
    r = llamar("recargar", timeout=120)
    if r is not None and r.status_code == 200:
        st.sidebar.success(f"El servidor ya sirve `{r.json()['modelo']}`")

r = llamar("version")
if r is not None and r.status_code == 200:
    hueco_version.markdown(f"**Modelo servido:** `{r.json()['modelo']}`  \n"
                           f"**Scaler servido:** `{r.json()['scaler']}`")

test_df = load_data(TEST_DATA_PATH)

if test_df is not None:
    st.header("Datos de test (FD001)")
    st.dataframe(test_df.head())

    # 1. Selector de fila
    row_index = st.number_input(
        f"Selecciona un índice de fila (0 a {len(test_df) - 1}):",
        min_value=0,
        max_value=len(test_df) - 1,
        value=10,
    )
    selected_row = test_df.iloc[[row_index]]
    st.write("Fila seleccionada (datos completos):")
    st.dataframe(selected_row)

    # 2. Filtrar solo las 5 características
    data_for_prediction = selected_row[TOP_5_FEATURES]
    st.write(f"Datos que se enviarán a la API (solo {len(TOP_5_FEATURES)} features):")
    st.dataframe(data_for_prediction)

    # 3. Botón para llamar a la API
    if st.button("Predecir RUL"):
        # El JSON lleva como clave el nombre del argumento del endpoint ("input_data")
        payload = {"input_data": data_for_prediction.to_numpy().tolist()}
        response = llamar("predict_rul", payload)
        if response is not None:
            if response.status_code == 200:
                # La API devuelve una lista con una predicción por fila, p. ej. [112.3]
                rul_prediction = response.json()[0]
                st.success(f"Ciclos remanentes predichos (RUL): "
                           f"**{rul_prediction:.2f}**")
            else:
                st.error(f"Error de la API (código {response.status_code}): {response.text}")
