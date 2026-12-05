"""Aplicación de Streamlit para explorar y predecir la sílice del concentrado."""

import os
import sys
from pathlib import Path

import requests
import streamlit as st

RAIZ = str(Path(__file__).resolve().parents[1])
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from exploracion import mostrar_exploracion


API_URL = os.environ.get("SILICE_API_URL", "http://127.0.0.1:3001").rstrip("/")
COMANDO_API = "bentoml serve service:SensorSilice --working-dir bentoml --host 127.0.0.1 --port 3001"


def mostrar_prediccion():
    st.header("Predicción de sílice")
    st.caption("Estimación del porcentaje de sílice del concentrado en la hora actual.")

    # Cargamos el ejemplo de David para poder probar el recorrido al abrir el panel.
    with st.form("prediccion"):
        st.subheader("Análisis de laboratorio")
        st.write("Introduce los tres últimos análisis conocidos, del más reciente al más antiguo.")
        col1, col2, col3 = st.columns(3)
        silice_1 = col1.number_input("Último análisis (%)", 0.0, 100.0, 3.1, step=0.1, format="%.2f")
        silice_2 = col2.number_input("Penúltimo análisis (%)", 0.0, 100.0, 2.8, step=0.1, format="%.2f")
        silice_3 = col3.number_input("Antepenúltimo análisis (%)", 0.0, 100.0, 2.5, step=0.1, format="%.2f")
        horas = st.number_input("Horas desde el último análisis", 1, 24, 1)
        enviar = st.form_submit_button("Predecir sílice", type="primary")

    if not enviar:
        return

    # Mandamos los valores a BentoML y mostramos lo que devuelve el modelo.
    datos = {
        "silice_analisis_1": silice_1,
        "silice_analisis_2": silice_2,
        "silice_analisis_3": silice_3,
        "horas_desde_analisis": horas,
    }
    try:
        with st.spinner("Consultando a BentoML…"):
            respuesta = requests.post(f"{API_URL}/predecir", json=datos, timeout=(2, 10))
            respuesta.raise_for_status()
            resultado = respuesta.json()
    except requests.ConnectionError:
        st.error("No hay conexión con BentoML. Activa el entorno y arranca la API en otra terminal.")
        st.code(COMANDO_API, language="powershell")
    except requests.RequestException:
        st.error("BentoML no completó la predicción. Comprueba el servicio y vuelve a intentarlo.")
    else:
        porcentaje = f"{resultado['silice_predicha']:.2f}".replace(".", ",")
        st.metric("Sílice estimada", f"{porcentaje} %")
        if resultado["alarma"]:
            st.warning("Alarma de sílice alta activada")
        else:
            st.success("Alarma de sílice alta desactivada")


st.set_page_config(page_title="Sensor virtual de sílice", layout="wide")
prediccion, exploracion, ingenieria, modelos = st.tabs(
    ["Predicción", "Exploración de datos", "Ingeniería de características", "Modelos y evaluación"],
    key="pestana", on_change="rerun",
)

if prediccion.open:
    with prediccion, st.container(width=760):
        mostrar_prediccion()
if exploracion.open:
    with exploracion:
        mostrar_exploracion()
if ingenieria.open:
    from ingenieria import mostrar_ingenieria

    with ingenieria:
        mostrar_ingenieria()
if modelos.open:
    from modelos import mostrar_modelos

    with modelos:
        mostrar_modelos()
