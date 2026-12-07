"""Página de predicción: consulta la sílice de la hora actual a la API de BentoML."""

import pandas as pd
import requests
import streamlit as st
from pyarrow import ArrowInvalid

from comun import (API_URL, COMANDO_API, MENSAJE_LFS, api_disponible, cargar_matriz, modelo_guardado,
                   numero, predecir)
from src import caracteristicas as fe
from src import modelado as md

CAMPOS = {
    "silice_analisis_1": "Último análisis (%)",
    "silice_analisis_2": "Penúltimo análisis (%)",
    "silice_analisis_3": "Antepenúltimo análisis (%)",
    "horas_desde_analisis": "Horas desde el último análisis",
}
# Cargamos el ejemplo de David para poder probar el recorrido al abrir el panel.
EJEMPLO = {"silice_analisis_1": 3.1, "silice_analisis_2": 2.8, "silice_analisis_3": 2.5, "horas_desde_analisis": 1}
for columna, valor in EJEMPLO.items():
    st.session_state.setdefault(f"pred_{columna}", valor)


@st.cache_data(show_spinner=False)
def horas_historico():
    """Horas del test con análisis real y los cuatro valores de entrada conocidos."""
    matriz = cargar_matriz()
    _, test = fe.particion_test(matriz)
    return matriz.loc[test, md.COLUMNAS + [md.OBJETIVO]].dropna()


def cargar_hora(hora):
    """Rellena el formulario con los valores que tenía la planta en esa hora."""
    fila = horas_historico().loc[hora]
    cargados = {col: round(float(fila[col]), 2) for col in md.COLUMNAS}
    cargados["horas_desde_analisis"] = int(cargados["horas_desde_analisis"])
    for columna, valor in cargados.items():
        st.session_state[f"pred_{columna}"] = valor
    st.session_state["pred_cargados"] = {"hora": hora, "valores": cargados}


st.caption("Introducimos los últimos análisis de laboratorio conocidos y la API de BentoML devuelve la "
           "sílice estimada de la hora actual, mientras esperamos su análisis.")

with st.container(horizontal=True, vertical_alignment="center"):
    if api_disponible():
        st.badge("API conectada", icon=":material/check_circle:", color="green")
    else:
        st.badge("API sin conexión", icon=":material/cloud_off:", color="orange")
    st.caption(f"Servicio de BentoML en `{API_URL}`")

entrada, salida = st.columns([3, 2], gap="medium")

# --- Entrada: una hora del histórico o valores a mano ---
with entrada:
    with st.container(border=True):
        st.subheader("Cargar una hora del histórico", icon=":material/history:", anchor=False)
        st.caption("Elegimos una hora del test (agosto y septiembre) para rellenar el formulario con sus valores "
                   "y comparar la estimación con el análisis real.")
        try:
            historico = horas_historico()
        except (OSError, ArrowInvalid):
            st.error(MENSAJE_LFS)
        else:
            dias = historico.index.normalize()
            with st.container(horizontal=True, vertical_alignment="bottom"):
                dia = st.date_input("Día", dias[0].date(), min_value=dias.min().date(),
                                    max_value=dias.max().date(), format="DD/MM/YYYY", key="pred_dia")
                horas_dia = historico.index[dias == pd.Timestamp(dia)]
                hora = st.selectbox("Hora", horas_dia, format_func=lambda h: f"{h:%H:%M}", key="pred_hora",
                                    placeholder="Sin horas con análisis real")
                st.button("Cargar valores", icon=":material/download:", on_click=cargar_hora, args=(hora,),
                          disabled=hora is None, key="pred_cargar")

    with st.form("prediccion"):
        st.subheader("Análisis de laboratorio", icon=":material/science:", anchor=False)
        st.caption("Los tres últimos análisis conocidos, del más reciente al más antiguo.")
        columnas = st.columns(3)
        valores = {}
        for col, columna in zip(columnas, list(CAMPOS)[:3]):
            valores[columna] = col.number_input(CAMPOS[columna], 0.0, 100.0, step=0.1, format="%.2f",
                                                key=f"pred_{columna}")
        valores["horas_desde_analisis"] = st.number_input(CAMPOS["horas_desde_analisis"], 1, 24,
                                                          key="pred_horas_desde_analisis")
        enviar = st.form_submit_button("Predecir sílice", type="primary", icon=":material/send:")

if enviar:
    # Mandamos los valores a BentoML y guardamos la respuesta para que no se pierda al cambiar otro control.
    cargados = st.session_state.get("pred_cargados")
    hora_real = cargados["hora"] if cargados and cargados["valores"] == valores else None
    try:
        with st.spinner("Consultando a BentoML…"):
            respuesta = predecir(valores)
    except requests.ConnectionError:
        st.session_state["pred_resultado"] = {"error": "conexion"}
    except requests.RequestException:
        st.session_state["pred_resultado"] = {"error": "servicio"}
    else:
        st.session_state["pred_resultado"] = {"datos": valores, "respuesta": respuesta, "hora": hora_real}

# --- Salida: resultado de la API ---
with salida.container(border=True, height="stretch"):
    st.subheader("Resultado", icon=":material/insights:", anchor=False)
    resultado = st.session_state.get("pred_resultado")
    guardado = modelo_guardado()
    corte = guardado["metadatos"]["corte_alarma"] if guardado else md.CORTE_ALARMA

    if resultado is None:
        st.caption("Pulsamos «Predecir sílice» para consultar la API.")
    elif resultado.get("error") == "conexion":
        st.error("Activamos el entorno y arrancamos la API en otra terminal, desde la raíz del proyecto.",
                 title="No hay conexión con BentoML", icon=":material/cloud_off:")
        st.code(COMANDO_API, language="bash")
    elif resultado.get("error"):
        st.error("Comprobamos el servicio y volvemos a intentarlo.",
                 title="BentoML no completó la predicción", icon=":material/error:")
    else:
        silice = resultado["respuesta"]["silice_predicha"]
        datos = resultado["datos"]
        st.metric("Sílice estimada", f"{numero(silice)} %", delta=numero(silice - datos["silice_analisis_1"]),
                  delta_color="inverse", delta_description="puntos frente al último análisis")
        if resultado["respuesta"]["alarma"]:
            st.error(f"La estimación supera el corte de {numero(corte, 1)} %. Revisamos el proceso y los "
                     "últimos análisis.", title="Alarma de sílice alta", icon=":material/warning:")
        else:
            st.success(f"La estimación queda por debajo del corte de {numero(corte, 1)} %.",
                       title="Sin alarma", icon=":material/check_circle:")
        st.caption(f"El corte es más bajo que el umbral del {numero(md.UMBRAL_ALARMA, 0)} % porque el modelo "
                   "se queda corto en los picos (sección 4.5 del notebook).")

        if resultado["hora"] is not None:
            real = horas_historico().at[resultado["hora"], md.OBJETIVO]
            st.metric(f"Análisis real del {resultado['hora']:%d/%m/%Y a las %H:%M}", f"{numero(real)} %",
                      delta=numero(silice - real), delta_color="off",
                      delta_description="puntos de error de la estimación")

        with st.expander("Petición y respuesta de la API", icon=":material/data_object:"):
            st.caption(f"POST {API_URL}/predecir")
            st.json(datos)
            st.json(resultado["respuesta"])
