"""Panel interactivo de preparación y exploración de los datos de Iker."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from pyarrow import ArrowInvalid

from src import exploracion as eda
from src import preparacion as prep


VARIABLES = prep.ALIMENTACION + prep.PROCESO + prep.CONCENTRADO
BLOQUES = {
    "Alimentación": prep.ALIMENTACION,
    "Reactivos y pulpa": prep.REACTIVOS_PULPA,
    "Columnas de flotación": prep.AIRE + prep.NIVEL,
    "Calidad del concentrado": prep.CONCENTRADO,
}
ETIQUETAS = {
    "% Iron Feed": "Hierro en la alimentación (%)",
    "% Silica Feed": "Sílice en la alimentación (%)",
    "Starch Flow": "Caudal de almidón",
    "Amina Flow": "Caudal de amina",
    "Ore Pulp Flow": "Caudal de pulpa",
    "Ore Pulp pH": "pH de la pulpa",
    "Ore Pulp Density": "Densidad de la pulpa",
    "% Iron Concentrate": "Hierro en el concentrado (%)",
    prep.OBJETIVO: "Sílice en el concentrado (%)",
    **{col: f"Aire, columna {i:02}" for i, col in enumerate(prep.AIRE, 1)},
    **{col: f"Nivel, columna {i:02}" for i, col in enumerate(prep.NIVEL, 1)},
}


@st.cache_data(show_spinner="Cargando los datos por hora…")
def cargar_horario():
    return prep.cargar_horario()


@st.cache_data(show_spinner="Contando los avisos de calidad…")
def cargar_resumen_calidad():
    return eda.resumen_calidad(cargar_horario(), prep.cargar_datos_20s())


def mostrar_evolucion(horario):
    st.subheader("Evolución temporal")
    variables = st.multiselect("Variables", VARIABLES, default=[prep.OBJETIVO], format_func=ETIQUETAS.get,
                               key="variables_eda", persist_state="session")
    inicio = horario.index.min().date()
    fin = horario.index.max().date()
    fechas = st.date_input("Rango de fechas", (inicio, fin), min_value=inicio, max_value=fin,
                           format="DD/MM/YYYY", key="fechas_eda", persist_state="session")
    calidad = st.radio("Horas marcadas por calidad", ["Sombrear", "Ocultar"], horizontal=True,
                       key="marcas_eda", persist_state="session")
    if not variables or not fechas or len(fechas) != 2:
        st.info("Selecciona al menos una variable y las dos fechas del periodo.")
        return

    desde, hasta = fechas
    periodo = horario.loc[str(desde):str(hasta)]
    if periodo.empty:
        st.info("En estas fechas no hay horas registradas.")
        return

    # Conservamos los huecos de la serie y ponemos cada variable en su propia escala.
    marcadas = eda.horas_marcadas(periodo)
    valores = periodo[variables].asfreq("h")
    if calidad == "Ocultar":
        valores.loc[marcadas.index[marcadas]] = float("nan")

    fig = make_subplots(rows=len(variables), cols=1, shared_xaxes=True,
                        subplot_titles=[ETIQUETAS[col] for col in variables])
    for i, col in enumerate(variables, 1):
        fig.add_trace(go.Scatter(x=valores.index, y=valores[col], mode="lines+markers",
                                 marker_size=2, connectgaps=False, name=ETIQUETAS[col]), row=i, col=1)
    if calidad == "Sombrear":
        franjas = [
            dict(type="rect", xref="x", yref="paper", x0=desde, x1=hasta, y0=0, y1=1,
                 fillcolor="rgba(237, 129, 32, 0.22)", line_width=0, layer="below")
            for desde, hasta in eda.tramos_marcados(marcadas)
        ]
        fig.update_layout(shapes=franjas)

    fig.update_xaxes(title_text="Fecha y hora", row=len(variables), col=1)
    fig.update_layout(height=max(340, 225 * len(variables)), margin_t=35, showlegend=False)
    st.plotly_chart(fig, width="stretch", key="eda_evolucion")
    st.caption("Marcamos horas con lecturas congeladas, sensores sin medir más de media hora "
               "o análisis de laboratorio interpolados o repetidos. Los huecos quedan visibles.")


def mostrar_distribuciones(horario):
    st.subheader("Distribución de la sílice")
    silice = horario[prep.OBJETIVO].dropna()
    umbral = st.slider("Umbral de sílice (%)", 0.0, 6.0, 3.0, step=0.1,
                       key="umbral_eda", persist_state="session")
    encima = silice.gt(umbral)
    porcentaje = f"{100 * encima.mean():.1f}".replace(".", ",")
    st.metric("Horas por encima del umbral", f"{porcentaje} %")
    st.caption(f"{encima.sum()} de {len(silice)} horas con análisis real de sílice.")
    fig = px.histogram(silice.rename("Sílice en el concentrado (%)"),
                       x="Sílice en el concentrado (%)", nbins=50)
    fig.add_vline(x=umbral, line_color="#d96d17", line_width=2)
    fig.update_yaxes(title_text="Horas con análisis real")
    st.plotly_chart(fig, width="stretch", key="eda_distribucion")

    st.subheader("Distribución por mes")
    variable = st.selectbox("Variable para los diagramas de caja", VARIABLES,
                            index=VARIABLES.index(prep.OBJETIVO), format_func=ETIQUETAS.get,
                            key="variable_mensual_eda", persist_state="session")
    mensual = horario[[variable]].dropna().assign(Mes=lambda df: df.index.strftime("%m/%Y"))
    fig = px.box(mensual, x="Mes", y=variable, points="outliers", labels={variable: ETIQUETAS[variable]})
    st.plotly_chart(fig, width="stretch", key="eda_meses")
    st.caption("Compara las medianas y la dispersión de cada mes para ver cómo cambia la planta con el tiempo.")


def mostrar_correlaciones(horario):
    st.subheader("Mapa de correlaciones")
    col1, col2 = st.columns(2)
    metodo = col1.selectbox("Método", ["Pearson", "Spearman"], index=1,
                           key="metodo_eda", persist_state="session")
    bloque = col2.selectbox("Bloque de variables", BLOQUES, index=1,
                           key="bloque_eda", persist_state="session")
    columnas = list(dict.fromkeys(BLOQUES[bloque] + [prep.OBJETIVO]))
    matriz = horario[columnas].corr(method=metodo.lower()).rename(index=ETIQUETAS, columns=ETIQUETAS)
    fig = px.imshow(matriz, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    labels={"color": f"Correlación de {metodo}"}, aspect="auto")
    fig.update_xaxes(tickangle=-35)
    st.plotly_chart(fig, width="stretch", key="eda_mapa")
    st.caption("Pearson mide relaciones lineales. Spearman compara el orden de los valores.")

    st.subheader("Correlación con desfase")
    variables = prep.ALIMENTACION + prep.PROCESO
    variable = st.selectbox("Variable frente a la sílice", variables,
                            index=variables.index("Amina Flow"), format_func=ETIQUETAS.get,
                            key="variable_desfase_eda", persist_state="session")
    maximo = st.slider("Desfase máximo (horas)", 1, 48, 8, key="desfase_eda", persist_state="session")
    correlaciones = eda.correlacion_desfase(horario, variable, maximo)
    fig = px.line(correlaciones, x="Desfase (h)", y="Correlación", markers=True,
                  labels={"Correlación": "Correlación de Pearson"})
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    fig.add_hline(y=0, line_color="gray")
    st.plotly_chart(fig, width="stretch", key="eda_desfase")
    st.caption("Un desfase negativo mide la variable antes que la sílice. Un desfase positivo la mide después.")
    if variable == "Amina Flow":
        st.caption("La correlación más alta cuando la amina se mide después es compatible con que los operarios "
                   "ajusten la dosis tras conocer un resultado alto de sílice.")


def mostrar_exploracion():
    st.header("Exploración de datos")
    series, relaciones, calidad = st.tabs(
        ["Series y distribución", "Correlaciones", "Calidad del dato"],
        key="apartado_eda", on_change="rerun",
    )
    try:
        if series.open:
            with series:
                horario = cargar_horario()
                mostrar_evolucion(horario)
                mostrar_distribuciones(horario)
        if relaciones.open:
            with relaciones:
                mostrar_correlaciones(cargar_horario())
        if calidad.open:
            with calidad:
                st.subheader("Resumen de calidad del dato")
                st.dataframe(cargar_resumen_calidad(), hide_index=True, width="stretch")
                st.caption("La primera y última hora indican cuándo aparece cada hallazgo. "
                           "Puede haber varios hallazgos en una misma hora.")
    except (OSError, ArrowInvalid):
        st.error("No se pudieron leer los datos. Desde la raíz del proyecto, ejecuta `git lfs pull`.")
