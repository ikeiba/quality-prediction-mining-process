"""Panel de Streamlit para la ingeniería de características de Asier."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from pyarrow import ArrowInvalid

from exploracion import ETIQUETAS, cargar_horario
from src import caracteristicas as fe
from src import preparacion as prep


@st.cache_data(show_spinner="Cargando la matriz de características…")
def cargar_matriz():
    return fe.cargar_caracteristicas()


@st.cache_data(show_spinner=False, max_entries=4)
def cargar_lecturas(sensor, desde, hasta):
    columnas = ["date", "fila_en_hora", sensor, f"sin_medir_{sensor}", "bloque_congelado"]
    if prep.CACHE_20S.exists():
        return pd.read_parquet(prep.CACHE_20S, columns=columnas,
                               filters=[("date", ">=", desde), ("date", "<", hasta)])
    datos = prep.cargar_datos_20s()
    return datos.loc[datos["date"].ge(desde) & datos["date"].lt(hasta), columnas]


def muestra_lecturas(lecturas, max_puntos=12_000):
    """Reduce el número de puntos del gráfico cuando se eligen periodos largos."""
    paso = max(1, (len(lecturas) + max_puntos - 1) // max_puntos)
    return lecturas.iloc[::paso]


def mostrar_sensores():
    horario = cargar_horario()
    primero, ultimo = horario.index.min().date(), horario.index.max().date()
    ejemplo = pd.Timestamp("2017-08-03").date()
    col1, col2 = st.columns(2)
    sensor = col1.selectbox("Sensor", fe.SENSORES, index=fe.SENSORES.index("Ore Pulp Flow"),
                            format_func=ETIQUETAS.get, key="sensor_fe", persist_state="session")
    fechas = col2.date_input("Rango de fechas", (ejemplo, ejemplo), min_value=primero,
                             max_value=ultimo, format="DD/MM/YYYY", key="fechas_fe", persist_state="session")
    if not fechas or len(fechas) != 2:
        st.info("Selecciona las dos fechas del periodo.")
        return

    desde, hasta = pd.Timestamp(fechas[0]), pd.Timestamp(fechas[1]) + pd.Timedelta(days=1)
    periodo = horario.loc[(horario.index >= desde) & (horario.index < hasta)]
    if periodo.empty:
        st.info("En estas fechas no hay horas registradas.")
        return

    st.subheader("Antes y después de limpiar")
    datos = cargar_lecturas(sensor, desde, hasta)
    marcadas = datos[f"sin_medir_{sensor}"] | datos["bloque_congelado"]
    limpias = fe.estadisticos_hora(datos, sensores=[sensor])[f"{sensor}_media"]
    horas = pd.date_range(desde, hasta, freq="h", inclusive="left")
    fig = go.Figure()
    # Reconstruimos el instante aproximado a partir del orden dentro de cada hora.
    for lecturas, nombre, color in [(datos, "Lecturas de 20 s", "#84909b"),
                                   (datos[marcadas], "Lecturas marcadas", "#d6534d")]:
        muestra = muestra_lecturas(lecturas)
        instante = muestra["date"] + pd.to_timedelta(muestra["fila_en_hora"] * 20, unit="s")
        fig.add_scattergl(x=instante, y=muestra[sensor], mode="markers", name=nombre,
                          marker=dict(size=4, color=color))
    fig.add_scatter(x=horas, y=periodo[sensor].reindex(horas), name="Media horaria de Iker",
                    line=dict(shape="hv", color="#c27818", width=2))
    fig.add_scatter(x=horas, y=limpias.reindex(horas), name="Media limpia de Asier",
                    line=dict(shape="hv", color="#2582aa", width=3))
    fig.update_layout(xaxis_title="Fecha y hora", yaxis_title=ETIQUETAS[sensor])
    st.plotly_chart(fig, width="stretch", key="fe_limpieza")
    st.caption(f"Las lecturas en rojo se excluyen al calcular la media limpia. Dejamos un hueco si quedan "
               f"menos de {fe.N_MIN_LECTURAS} lecturas válidas en una hora.")
    if len(datos) > 12_000:
        st.caption("En fechas amplias mostramos una muestra de los puntos. Las medias usan todas las lecturas que corresponden.")

    st.subheader("Medias móviles y sílice")
    ventana = st.slider("Ventana de la media móvil (horas)", 1, 48, 12,
                        key="ventana_fe", persist_state="session")
    columna = f"{sensor}_media"
    matriz = cargar_matriz()
    # Calculamos la ventana antes de recortar para conservar el historial previo al rango elegido.
    movil = fe.medias_moviles(matriz, [columna], ventanas=[ventana]).iloc[:, 0]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1)
    fig.add_scatter(x=horas, y=matriz[columna].reindex(horas), name="Media limpia", line_color="#84909b", row=1, col=1)
    fig.add_scatter(x=horas, y=movil.reindex(horas), name=f"Media móvil de {ventana} h",
                    line_color="#2582aa", row=1, col=1)
    fig.add_scatter(x=horas, y=matriz[fe.OBJETIVO].reindex(horas), name="Sílice medida",
                    line_color="#c27818", row=2, col=1)
    fig.update_yaxes(title_text=ETIQUETAS[sensor], row=1, col=1)
    fig.update_yaxes(title_text="Sílice (%)", row=2, col=1)
    fig.update_xaxes(title_text="Fecha y hora", row=2, col=1)
    st.plotly_chart(fig, width="stretch", key="fe_moviles")


def mostrar_memoria_pca():
    matriz = cargar_matriz()
    st.subheader("Memoria de la sílice")
    maximo = st.slider("Retardo máximo (horas)", 1, 48, 12,
                       key="retardo_fe", persist_state="session")
    memoria = fe.acf_pacf_horas_reales(matriz, k_max=maximo)
    k = memoria.index.tolist()
    banda = memoria["banda"].tolist()
    bordes = [k[0] - 0.5, *k, k[-1] + 0.5]
    alturas = [banda[0], *banda, banda[-1]]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                        subplot_titles=["Autocorrelación (ACF)", "Autocorrelación parcial (PACF)"])
    for i, columna in enumerate(["acf", "pacf"], 1):
        fig.add_scatter(x=bordes + bordes[::-1], y=alturas + [-b for b in alturas[::-1]],
                        fill="toself", fillcolor="rgba(231, 122, 91, 0.28)", line_width=0,
                        name="Banda aproximada del 95 %", showlegend=i == 1, hoverinfo="skip", row=1, col=i)
        fig.add_bar(x=k, y=memoria[columna], name=columna.upper(),
                    marker_color="#2582aa", showlegend=False, row=1, col=i)
    fig.update_xaxes(title_text="Retardo (h)")
    fig.update_yaxes(title_text="Correlación", row=1, col=1)
    st.plotly_chart(fig, width="stretch", key="fe_memoria")
    st.caption("La ACF compara la sílice con la de horas pasadas. La PACF estima qué añade cada retardo "
               "una vez conocidas las horas intermedias. Usamos el periodo de entrenamiento.")

    st.subheader("Componentes principales (PCA)")
    grupo = st.selectbox("Grupo de sensores", fe.GRUPOS_PCA, key="pca_fe", persist_state="session")
    columnas = fe.GRUPOS_PCA[grupo]
    entrenamiento = matriz.loc[matriz.index < fe.INICIO_TEST, columnas]
    transformador = fe.transformador_pca({grupo: columnas}).fit(entrenamiento)
    pca = transformador.named_transformers_[grupo].named_steps["pca"]
    componentes = [f"CP {i}" for i in range(1, pca.n_components_ + 1)]
    varianza = 100 * pca.explained_variance_ratio_
    st.metric("Varianza conservada", f"{varianza.sum():.1f} %".replace(".", ","))
    var, pesos = st.columns(2)
    fig = px.bar(x=componentes, y=varianza, labels={"x": "Componente", "y": "Varianza explicada (%)"})
    var.plotly_chart(fig, width="stretch", key="fe_pca_varianza")
    etiquetas = [ETIQUETAS[col.removesuffix("_media")] for col in columnas]
    fig = px.imshow(pca.components_, x=etiquetas, y=componentes, text_auto=".2f",
                    labels={"x": "Sensor", "y": "Componente", "color": "Carga"},
                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    pesos.plotly_chart(fig, width="stretch", key="fe_pca_cargas")
    st.caption("Ajustamos el PCA con los datos anteriores al test. El mapa indica cuánto pesa cada sensor en cada componente.")


@st.cache_data(show_spinner="Comparando capas en los tres periodos de validación…", max_entries=8)
def comparar_capas(grupos):
    capas = {**fe.CAPAS, "Solo laboratorio": fe.COLUMNAS_LABORATORIO}
    columnas = fe.columnas_de(grupos)
    if columnas and columnas not in capas.values():
        capas["Selección del panel"] = columnas
    resultados = fe.evaluar_capas(cargar_matriz(), capas)
    return resultados.groupby(["capa", "modelo"], sort=False, as_index=False)[["MAE", "RMSE"]].mean()


@st.cache_data(show_spinner="Calculando qué cambia al desordenar cada entrada…")
def calcular_importancia():
    matriz = cargar_matriz()
    elegidas, _ = fe.filtro_redundancia(matriz, fe.CAPAS["4. + Laboratorio"])
    return fe.importancia_permutacion(matriz, elegidas)


def mostrar_evaluacion():
    st.subheader("Error por capa")
    st.write("Comparamos las capas del notebook y la opción de usar solo el laboratorio. "
             "Marca los grupos que quieras probar en una combinación adicional.")
    with st.form("grupos_fe"):
        columnas = st.columns(3)
        grupos = []
        for i, grupo in enumerate(fe.GRUPOS):
            if columnas[i % 3].checkbox(grupo, key=f"grupo_fe_{i}", persist_state="session"):
                grupos.append(grupo)
        comparar = st.form_submit_button("Comparar capas", type="primary")
    if comparar:
        st.session_state["comparacion_fe"] = tuple(grupos)
    if "comparacion_fe" in st.session_state:
        seleccion = st.session_state["comparacion_fe"]
        if seleccion:
            st.caption("Grupos evaluados en la selección · " + ", ".join(seleccion))
        resultados = comparar_capas(seleccion)
        grafico = resultados.melt(id_vars=["capa", "modelo"], var_name="Métrica", value_name="Error")
        fig = px.bar(grafico, x="Error", y="capa", color="modelo", facet_col="Métrica",
                     barmode="group", labels={"capa": "Entradas", "modelo": "Modelo o referencia",
                                             "Error": "Error (puntos porcentuales)"})
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=480)
        st.plotly_chart(fig, width="stretch", key="fe_capas")
        st.caption("La persistencia repite el último análisis conocido. La otra referencia predice siempre la media del entrenamiento.")

    st.subheader("Importancia por permutación")
    if st.button("Calcular importancia", key="calcular_importancia_fe"):
        st.session_state["importancia_fe"] = True
    if st.session_state.get("importancia_fe"):
        importancia = calcular_importancia().head(15)
        orden = importancia.index.tolist()
        importancia = importancia.rename_axis("Entrada").reset_index()
        importancia["Grupo"] = importancia["Entrada"].isin(fe.COLUMNAS_LABORATORIO).map(
            {True: "Laboratorio", False: "Otras entradas"})
        fig = px.bar(importancia, x="subida_rmse", y="Entrada", color="Grupo", error_x="desviacion",
                     color_discrete_map={"Laboratorio": "#d6534d", "Otras entradas": "#2582aa"},
                     category_orders={"Entrada": orden},
                     labels={"subida_rmse": "Subida del RMSE (puntos porcentuales)"})
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=540)
        st.plotly_chart(fig, width="stretch", key="fe_importancia")
    st.caption("Medimos cuánto cambia el error de LightGBM al desordenar cada entrada. "
               "Las barras de error muestran cuánto varía el resultado entre los tres periodos de validación.")


def mostrar_ingenieria():
    st.header("Ingeniería de características")
    sensores, memoria, evaluacion = st.tabs(
        ["Sensores y ventanas", "Memoria y PCA", "Evaluación de entradas"], key="apartado_fe", on_change="rerun",
    )
    try:
        if sensores.open:
            with sensores:
                mostrar_sensores()
        if memoria.open:
            with memoria:
                mostrar_memoria_pca()
        if evaluacion.open:
            with evaluacion:
                mostrar_evaluacion()
    except (OSError, ArrowInvalid):
        st.error("No se pudieron leer los datos. Desde la raíz del proyecto, ejecuta `git lfs pull`.")
