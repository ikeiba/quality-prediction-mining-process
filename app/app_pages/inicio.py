"""Página de inicio: resumen del proyecto, resultado del SVR y estado de la integración."""

import streamlit as st
from pyarrow import ArrowInvalid

from comun import COMANDO_API, MENSAJE_LFS, api_disponible, cargar_horario, evaluar_svr, modelo_guardado, numero
from src import modelado as md
from src import preparacion as prep

st.caption("Sensor virtual que estima el % de sílice del concentrado de una planta de flotación a partir de "
           "los últimos análisis de laboratorio, sin esperar al análisis de la hora actual.")

try:
    horario = cargar_horario()
    tabla, serie = evaluar_svr()
except (OSError, ArrowInvalid):
    st.error(MENSAJE_LFS)
    st.stop()

# --- Indicadores principales ---
reales = horario[prep.OBJETIVO].notna().sum()
rmse_svr = tabla.at["Modelo", "RMSE"]
rmse_persistencia = tabla.at["Persistencia", "RMSE"]
altas = serie["real"] > md.UMBRAL_ALARMA
detectadas = (altas & (serie["prediccion"] > md.CORTE_ALARMA)).sum()

with st.grid(4, gap="medium"):
    st.metric("Horas registradas", numero(len(horario), 0), border=True, height="stretch",
              help="Del 10 de marzo al 9 de septiembre de 2017, con un corte de 13 días en marzo.")
    st.metric("Horas con análisis real", numero(reales, 0), border=True, height="stretch",
              help="Quitamos la etiqueta de las horas interpoladas o con el análisis repetido (sección 1 del notebook).")
    st.metric(f"RMSE del {md.MEJOR_MODELO} en el test", numero(rmse_svr, 3),
              delta=numero(rmse_svr - rmse_persistencia, 3), delta_color="inverse",
              delta_description="frente a la persistencia", border=True, height="stretch",
              help="Agosto y septiembre, en puntos porcentuales de sílice. Un valor negativo mejora la referencia.")
    st.metric("Horas de sílice alta detectadas", f"{detectadas} de {altas.sum()}", border=True, height="stretch",
              help=f"Horas del test con más de un {numero(md.UMBRAL_ALARMA, 0)} % de sílice en las que la alarma "
                   f"(predicción > {numero(md.CORTE_ALARMA, 1)} %) se activó.")

flujo, estado = st.columns([3, 2])

# --- Flujo del proyecto ---
with flujo.container(border=True, height="stretch"):
    st.subheader("Flujo del proyecto", icon=":material/account_tree:", anchor=False)
    st.mermaid_chart(
        """
flowchart LR
    A[CSV de Kaggle<br/>lecturas cada 20 s] --> B[Preparación y EDA<br/>Iker]
    B --> C[Ingeniería de<br/>características<br/>Asier]
    C --> D[Modelos y<br/>evaluación<br/>David]
    D --> E[(Almacén de<br/>BentoML)]
    E --> F[API<br/>POST /predecir]
    F --> G[Panel de<br/>Streamlit<br/>Álvaro]
    B -. parquet .-> G
    C -. parquet .-> G
""",
        alt="Flujo del proyecto: los datos pasan por preparación, características y modelos; "
            "el SVR se guarda en BentoML y el panel lo consulta a través de la API.",
    )
    st.caption("El notebook y el panel usan las mismas funciones de `src/`. Los parquet de `data/processed/` "
               "guardan la salida de cada parte, y el SVR se guarda en BentoML.")

# --- Estado de la integración ---
with estado.container(border=True, height="stretch"):
    st.subheader("Estado de la integración", icon=":material/hub:", anchor=False)

    guardado = modelo_guardado()
    st.markdown("**Modelo en BentoML**")
    if guardado is None:
        st.badge("No encontrado", icon=":material/error:", color="red")
        st.caption("Entrenamos y guardamos el SVR desde la raíz del proyecto:")
        st.code("uv run python src/modelado.py", language="bash")
    else:
        st.badge("Guardado", icon=":material/check_circle:", color="green")
        test = guardado["metadatos"].get("test", {})
        st.caption(f"`{guardado['etiqueta']}`, guardado el {guardado['fecha']:%d/%m/%Y a las %H:%M}. "
                   f"RMSE del test en sus metadatos: {numero(test.get('RMSE', float('nan')), 3)}.")

    st.markdown("**API de predicción**")
    if api_disponible():
        st.badge("Conectada", icon=":material/check_circle:", color="green")
        st.caption("La página Predicción puede consultar el modelo.")
    else:
        st.badge("Sin conexión", icon=":material/cloud_off:", color="orange")
        st.caption("La necesita solo la página Predicción. La arrancamos en otra terminal, desde la raíz:")
        st.code(COMANDO_API, language="bash")

# --- Guía de las páginas ---
with st.container(border=True):
    st.subheader("Qué muestra cada página", icon=":material/menu_book:", anchor=False)
    st.table(
        {
            ":material/online_prediction: Predicción": "Consulta a la API de BentoML con los últimos análisis o con una hora del histórico.",
            ":material/query_stats: Exploración de datos": "Series, distribución de la sílice, correlaciones y resumen de calidad del dato.",
            ":material/tune: Ingeniería de características": "Limpieza dentro de la hora, medias móviles, ACF y PACF, PCA y error por capa de entradas.",
            ":material/model_training: Modelos y evaluación": "Comparativa en validación, SVR en el test, ajuste de la alarma y modos de operación.",
        },
        border="horizontal",
        alt="Contenido de cada página del panel",
    )
