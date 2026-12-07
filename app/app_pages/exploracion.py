"""Página de exploración: preparación de los datos y EDA de Iker."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from pyarrow import ArrowInvalid

from comun import AVISO, CRITICO, ETIQUETAS, MENSAJE_LFS, etiqueta, cargar_horario, colores, escala_divergente, estilo, numero
from src import exploracion as eda
from src import preparacion as prep

VARIABLES = prep.ALIMENTACION + prep.PROCESO + prep.CONCENTRADO
BLOQUES = {
    "Alimentación": prep.ALIMENTACION,
    "Reactivos y pulpa": prep.REACTIVOS_PULPA,
    "Columnas de flotación": prep.AIRE + prep.NIVEL,
    "Calidad del concentrado": prep.CONCENTRADO,
}


@st.cache_data(show_spinner="Contando los avisos de calidad…")
def cargar_resumen_calidad():
    return eda.resumen_calidad(cargar_horario(), prep.cargar_datos_20s())


def mostrar_evolucion(horario):
    with st.container(border=True):
        st.subheader("Evolución temporal", icon=":material/show_chart:", anchor=False)
        inicio, fin = horario.index.min().date(), horario.index.max().date()
        with st.container(horizontal=True, vertical_alignment="bottom"):
            variables = st.multiselect("Variables", VARIABLES, default=[prep.OBJETIVO], format_func=etiqueta,
                                       key="variables_eda", persist_state="session", width=520)
            fechas = st.date_input("Rango de fechas", (inicio, fin), min_value=inicio, max_value=fin,
                                   format="DD/MM/YYYY", key="fechas_eda", persist_state="session", width=240)
            calidad = st.segmented_control("Horas con avisos de calidad", ["Sombrear", "Ocultar"], default="Sombrear",
                                           required=True, key="marcas_eda", persist_state="session")
        if not variables or not fechas or len(fechas) != 2:
            st.info("Selecciona al menos una variable y las dos fechas del periodo.", icon=":material/info:")
            return

        desde, hasta = fechas
        periodo = horario.loc[str(desde):str(hasta)]
        if periodo.empty:
            st.info("En estas fechas no hay horas registradas.", icon=":material/info:")
            return

        # Conservamos los huecos de la serie y ponemos cada variable en su propia escala.
        marcadas = eda.horas_marcadas(periodo)
        valores = periodo[variables].asfreq("h")
        if calidad == "Ocultar":
            valores.loc[marcadas.index[marcadas]] = float("nan")

        color = colores()["Análisis real"] if variables == [prep.OBJETIVO] else colores()["Serie"]
        fig = make_subplots(rows=len(variables), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                            subplot_titles=[ETIQUETAS[col] for col in variables])
        for i, col in enumerate(variables, 1):
            fig.add_trace(go.Scatter(x=valores.index, y=valores[col], mode="lines+markers", marker_size=2,
                                     line=dict(width=1.5, color=color), connectgaps=False, name=ETIQUETAS[col]),
                          row=i, col=1)
        if calidad == "Sombrear":
            franjas = [
                dict(type="rect", xref="x", yref="paper", x0=ini, x1=fin_tramo, y0=0, y1=1,
                     fillcolor=AVISO, opacity=0.25, line_width=0, layer="below")
                for ini, fin_tramo in eda.tramos_marcados(marcadas)
            ]
            fig.update_layout(shapes=franjas)
        fig.update_xaxes(title_text="Fecha y hora", row=len(variables), col=1)
        fig.update_layout(hovermode="x unified")
        estilo(fig, alto=max(340, 225 * len(variables)), leyenda=False)
        pct = numero(100 * marcadas.mean(), 1)
        st.plotly_chart(fig, key="eda_evolucion",
                        alt=f"Evolución por hora de {', '.join(ETIQUETAS[c] for c in variables)}; "
                            f"el {pct} % de las horas del periodo tiene algún aviso de calidad.")
        st.caption(f"Las franjas amarillas marcan horas con lecturas congeladas, sensores sin medir más de media "
                   f"hora o análisis interpolados o repetidos ({pct} % de las horas del periodo). "
                   "Los huecos de la serie quedan visibles.")


def mostrar_distribuciones(horario):
    with st.container(border=True):
        st.subheader("Distribución de la sílice", icon=":material/bar_chart:", anchor=False)
        silice = horario[prep.OBJETIVO].dropna()
        controles, grafico = st.columns([1, 3], gap="medium")
        with controles:
            umbral = st.slider("Umbral de sílice (%)", 0.0, 6.0, 3.0, step=0.1,
                               key="umbral_eda", persist_state="session")
            encima = silice.gt(umbral)
            st.metric("Horas por encima del umbral", f"{numero(100 * encima.mean(), 1)} %", border=True,
                      help="Calculado solo sobre las horas con análisis real de sílice.")
            st.caption(f"{numero(encima.sum(), 0)} de {numero(len(silice), 0)} horas con análisis real.")
        fig = px.histogram(silice.rename("Sílice en el concentrado (%)"), x="Sílice en el concentrado (%)",
                           nbins=50, color_discrete_sequence=[colores()["Serie"]])
        fig.add_vline(x=umbral, line_color=CRITICO, line_width=2, line_dash="dash",
                      annotation_text=f"Umbral {numero(umbral, 1)} %", annotation_position="top right")
        fig.update_yaxes(title_text="Horas con análisis real")
        fig.update_layout(bargap=0.05)
        grafico.plotly_chart(estilo(fig, alto=380, leyenda=False), key="eda_distribucion",
                             alt=f"Histograma de la sílice por hora: el {numero(100 * encima.mean(), 1)} % de las "
                                 f"horas con análisis real supera el {numero(umbral, 1)} %.")

    with st.container(border=True):
        st.subheader("Distribución por mes", icon=":material/calendar_month:", anchor=False)
        variable = st.selectbox("Variable para los diagramas de caja", VARIABLES,
                                index=VARIABLES.index(prep.OBJETIVO), format_func=etiqueta,
                                key="variable_mensual_eda", persist_state="session", width=420)
        mensual = horario[[variable]].dropna().assign(Mes=lambda df: df.index.strftime("%m/%Y"))
        fig = px.box(mensual, x="Mes", y=variable, points="outliers", labels={variable: ETIQUETAS[variable]},
                     color_discrete_sequence=[colores()["Serie"]])
        st.plotly_chart(estilo(fig, alto=400, leyenda=False), key="eda_meses",
                        alt=f"Diagramas de caja por mes de {ETIQUETAS[variable]} para comparar medianas y dispersión.")
        st.caption("Comparamos las medianas y la dispersión de cada mes para ver cómo cambia la planta con el tiempo.")


def mostrar_correlaciones(horario):
    with st.container(border=True):
        st.subheader("Mapa de correlaciones", icon=":material/grid_on:", anchor=False)
        with st.container(horizontal=True, vertical_alignment="bottom"):
            metodo = st.segmented_control("Método", ["Pearson", "Spearman"], default="Spearman", required=True,
                                          key="metodo_eda", persist_state="session")
            bloque = st.segmented_control("Bloque de variables", list(BLOQUES), default="Reactivos y pulpa",
                                          required=True, key="bloque_eda", persist_state="session")
        columnas = list(dict.fromkeys(BLOQUES[bloque] + [prep.OBJETIVO]))
        matriz = horario[columnas].corr(method=metodo.lower()).rename(index=ETIQUETAS, columns=ETIQUETAS)
        fig = px.imshow(matriz, color_continuous_scale=escala_divergente(), zmin=-1, zmax=1, text_auto=".2f",
                        labels={"color": f"Correlación de {metodo}"}, aspect="auto")
        fig.update_xaxes(tickangle=-35)
        silice = matriz[ETIQUETAS[prep.OBJETIVO]].drop(ETIQUETAS[prep.OBJETIVO])
        mayor = silice.abs().idxmax()
        st.plotly_chart(estilo(fig, alto=520), key="eda_mapa",
                        alt=f"Correlaciones de {metodo} del bloque {bloque}; la más fuerte con la sílice es "
                            f"{mayor} ({numero(silice[mayor])}).")
        st.caption("Pearson mide relaciones lineales. Spearman compara el orden de los valores.")

    with st.container(border=True):
        st.subheader("Correlación con desfase", icon=":material/compare_arrows:", anchor=False)
        variables = prep.ALIMENTACION + prep.PROCESO
        with st.container(horizontal=True, vertical_alignment="bottom"):
            variable = st.selectbox("Variable frente a la sílice", variables,
                                    index=variables.index("Amina Flow"), format_func=etiqueta,
                                    key="variable_desfase_eda", persist_state="session", width=320)
            maximo = st.slider("Desfase máximo (horas)", 1, 48, 8, key="desfase_eda", persist_state="session",
                               width=360)
        correlaciones = eda.correlacion_desfase(horario, variable, maximo)
        pico = correlaciones.loc[correlaciones["Correlación"].abs().idxmax()]
        fig = px.line(correlaciones, x="Desfase (h)", y="Correlación", markers=True,
                      labels={"Correlación": "Correlación de Pearson"}, color_discrete_sequence=[colores()["Serie"]])
        fig.add_vline(x=0, line_dash="dash", line_color="gray")
        fig.add_hline(y=0, line_color="gray")
        st.plotly_chart(estilo(fig, alto=360, leyenda=False), key="eda_desfase",
                        alt=f"Correlación de la sílice con {ETIQUETAS[variable]} según el desfase; el máximo en "
                            f"valor absoluto está en {int(pico['Desfase (h)']):+d} h.")
        st.caption("Un desfase negativo mide la variable antes que la sílice. Un desfase positivo la mide después.")
        if variable == "Amina Flow":
            st.caption("La correlación más alta cuando la amina se mide después es compatible con que los operarios "
                       "ajusten la dosis tras conocer un resultado alto de sílice.")


def mostrar_calidad():
    with st.container(border=True):
        st.subheader("Resumen de calidad del dato", icon=":material/fact_check:", anchor=False)
        with st.skeleton(height=530):
            resumen = cargar_resumen_calidad()
            st.dataframe(
                resumen, hide_index=True, height=530, key="eda_calidad",
                column_config={
                    "Hallazgo": st.column_config.TextColumn(pinned=True),
                    "Primera hora": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
                    "Última hora": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
                    "Cantidad": st.column_config.NumberColumn(format="localized"),
                },
                alt="Hallazgos de calidad del dato con su primera y última hora y el número de horas o lecturas afectadas.",
            )
        st.caption("La primera y última hora indican cuándo aparece cada hallazgo. "
                   "Puede haber varios hallazgos en una misma hora.")


st.caption("Datos horarios preparados en la sección 1 del notebook. Las horas con avisos de calidad se marcan "
           "en lugar de borrarse.")
series, relaciones, calidad = st.tabs(
    [":material/show_chart: Series y distribución", ":material/grid_on: Correlaciones",
     ":material/fact_check: Calidad del dato"],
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
            mostrar_calidad()
except (OSError, ArrowInvalid):
    st.error(MENSAJE_LFS)
