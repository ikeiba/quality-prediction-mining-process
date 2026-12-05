"""Panel de Streamlit para la comparación y evaluación de los modelos de David."""

import pandas as pd
import plotly.express as px
import streamlit as st
from pyarrow import ArrowInvalid

from exploracion import ETIQUETAS
from ingenieria import cargar_matriz
from src import caracteristicas as fe
from src import modelado as md


REFERENCIAS = ["Persistencia", "Media de entrenamiento"]
COLORES = {"Análisis real": "#2e3740", md.MEJOR_MODELO: "#2582aa",
           "Persistencia": "#c27818", "Media de entrenamiento": "#84909b"}
COLORES_MODOS = {"Ruido": "#84909b", "Modo 0": "#c27818", "Modo 1": "#c35249",
                 "Modo 2": "#2582aa", "Modo 3": "#278975"}


def numero(valor, decimales=2):
    return f"{valor:.{decimales}f}".replace(".", ",")


@st.cache_data(show_spinner=False)
def comparar_modelo(nombre):
    matriz = cargar_matriz()
    parametros = md.buscar_hiperparametros(matriz, nombre).iloc[0]["parametros"]
    modelo = md.crear_modelo(nombre).set_params(**parametros)
    resultados, _ = md.validar(matriz, modelo)
    return resultados.assign(modelo=nombre), parametros


@st.cache_data(show_spinner=False)
def referencias_validacion():
    return md.referencias_validacion(cargar_matriz())


def mostrar_comparativa():
    st.subheader("Comparar modelos en validación")
    st.write("Entrenamos con los meses anteriores y validamos por separado en mayo, junio y julio. "
             "Elegimos la configuración de cada modelo por el menor RMSE medio.")
    with st.form("comparativa_david"):
        modelos = st.multiselect("Modelos candidatos", md.MODELOS, default=md.MODELOS,
                                 key="candidatos_david", persist_state="session")
        entrenar = st.form_submit_button("Entrenar y comparar", type="primary")
    if entrenar:
        st.session_state["comparados_david"] = tuple(modelos)
    seleccion = st.session_state.get("comparados_david")
    if seleccion is None:
        return
    if not seleccion:
        st.info("Selecciona al menos un modelo para comparar.")
        return

    filas = [referencias_validacion()]
    ajustes = {}
    with st.spinner("Probando las configuraciones en los tres periodos de validación…"):
        for nombre in seleccion:
            errores, parametros = comparar_modelo(nombre)
            filas.append(errores)
            ajustes[nombre] = ", ".join(f"{clave.split('__')[-1]} = {valor}" for clave, valor in parametros.items())
    comparacion = pd.concat(filas, ignore_index=True)
    resumen = comparacion.groupby("modelo", sort=False)[["MAE", "RMSE"]].mean().sort_values("RMSE")
    mejor = resumen.loc[list(seleccion), "RMSE"].idxmin()
    st.metric("Menor RMSE medio entre los modelos seleccionados",
              f"{mejor} · {numero(resumen.at[mejor, 'RMSE'], 3)}")

    col1, col2 = st.columns(2)
    metrica = col1.radio("Métrica", ["RMSE", "MAE"], horizontal=True,
                         key="metrica_validacion_david", persist_state="session")
    periodos = {"Media de validación": None, "Mayo": "mayo", "Junio": "junio", "Julio": "julio"}
    periodo = col2.selectbox("Periodo", periodos, key="periodo_validacion_david", persist_state="session")
    datos = (resumen.reset_index() if periodos[periodo] is None
             else comparacion.loc[comparacion["mes"].eq(periodos[periodo])])
    fig = px.bar(datos, x="modelo", y=metrica, color="modelo", text_auto=".3f",
                 labels={"modelo": "Modelo o referencia", metrica: f"{metrica} (puntos porcentuales)"},
                 category_orders={"modelo": [*seleccion, *REFERENCIAS]}, color_discrete_map=COLORES)
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch", key="david_comparativa")
    tabla = resumen.rename_axis("Modelo o referencia").rename(columns={"MAE": "MAE medio", "RMSE": "RMSE medio"})
    tabla["Configuración elegida"] = tabla.index.map(ajustes).fillna("—")
    st.dataframe(tabla.round(4), width="stretch")
    st.caption("La persistencia repite el último análisis disponible. La media de entrenamiento usa siempre el mismo valor en cada periodo.")


@st.cache_data(show_spinner="Evaluando el SVR en el periodo de test…")
def evaluar_svr():
    matriz = cargar_matriz()
    return md.evaluar_test(matriz, md.entrenar_final(matriz))


@st.cache_data(show_spinner="Calculando el error para cada horizonte…")
def evaluar_horizontes():
    return md.curva_horizonte(cargar_matriz()).replace({"método": {"Modelo": md.MEJOR_MODELO}})


@st.cache_data(show_spinner="Reproduciendo el experimento sobre el hierro…")
def evaluar_fuga():
    matriz = cargar_matriz()
    filas = []
    for entrada, columnas in [("Entradas disponibles", md.COLUMNAS),
                              ("Añadiendo hierro de la misma hora", md.COLUMNAS + [md.HIERRO])]:
        modelo = md.crear_modelo(md.MEJOR_MODELO).set_params(**md.MEJORES_PARAMETROS)
        validacion, _ = md.validar(matriz, modelo, columnas)
        definitivo = md.entrenar_final(matriz, columnas=columnas)
        test, _ = md.evaluar_test(matriz, definitivo, columnas)
        filas.append({"Entradas": entrada, "RMSE en validación": validacion["RMSE"].mean(),
                      "RMSE en test": test.at["Modelo", "RMSE"], "R² en test": test.at["Modelo", "R2"]})
    return pd.DataFrame(filas)


def mostrar_test():
    st.subheader("Evaluación final con datos históricos")
    tabla, serie = evaluar_svr()
    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE del SVR", numero(tabla.at["Modelo", "RMSE"], 3))
    col2.metric("RMSE de la persistencia", numero(tabla.at["Persistencia", "RMSE"], 3))
    col3.metric("Horas evaluadas", len(serie))
    st.caption("El test cubre agosto y septiembre. El RMSE y el MAE se expresan en puntos porcentuales de sílice.")
    st.dataframe(tabla.rename(index={"Modelo": md.MEJOR_MODELO}, columns={"R2": "R²"}).round(3), width="stretch")

    comparacion, dispersion = st.columns([3, 2])
    dias = comparacion.date_input("Fechas de la comparación", (pd.Timestamp("2017-08-20").date(),
                                                              pd.Timestamp("2017-08-29").date()),
                                   min_value=serie.index.min().date(), max_value=serie.index.max().date(),
                                   format="DD/MM/YYYY", key="fechas_test_david", persist_state="session")
    if dias and len(dias) == 2:
        tramo = serie.loc[str(dias[0]):str(dias[1])].asfreq("h")
        if tramo.empty:
            comparacion.info("En estas fechas no hay horas evaluadas.")
        else:
            tramo = tramo.rename(columns={"real": "Análisis real", "prediccion": md.MEJOR_MODELO,
                                          "persistencia": "Persistencia"})
            fig = px.line(tramo, x=tramo.index, y=tramo.columns, markers=True, color_discrete_map=COLORES,
                          labels={"date": "Fecha y hora", "value": "Sílice (%)", "variable": "Serie"})
            fig.add_hline(y=md.UMBRAL_ALARMA, line_dash="dot", line_color="#c27818")
            comparacion.plotly_chart(fig, width="stretch", key="david_serie_test")
    else:
        comparacion.info("Selecciona las dos fechas del periodo.")

    dispersion.write("Predicciones y análisis reales de todo el test")
    fig = px.scatter(serie, x="real", y="prediccion", opacity=0.55,
                     labels={"real": "Sílice real (%)", "prediccion": "Sílice predicha (%)"})
    valores = serie[["real", "prediccion"]]
    minimo, maximo = valores.min().min(), valores.max().max()
    fig.add_shape(type="line", x0=minimo, y0=minimo, x1=maximo, y1=maximo, line_dash="dash", line_color="gray")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    dispersion.plotly_chart(fig, width="stretch", key="david_dispersion")

    with st.expander("Error según las horas de antelación"):
        curva = evaluar_horizontes()
        metrica = st.radio("Métrica del horizonte", ["RMSE", "MAE"], horizontal=True,
                           key="metrica_horizonte_david", persist_state="session")
        fig = px.line(curva, x="h", y=metrica, color="método", markers=True, color_discrete_map=COLORES,
                       labels={"h": "Horas de antelación", metrica: f"{metrica} (puntos porcentuales)", "método": "Método"})
        fig.update_xaxes(tickvals=md.HORIZONTES)
        st.plotly_chart(fig, width="stretch", key="david_horizontes")
        st.caption("Cada horizonte se entrena por separado. Con 6 horas de antelación, la media de entrenamiento ya obtiene un RMSE menor.")

    with st.expander("Qué ocurre al añadir el hierro de la misma hora"):
        st.dataframe(evaluar_fuga().round(3), width="stretch", hide_index=True)
        st.write("El hierro y la sílice de esa hora llegan en el mismo análisis de laboratorio. "
                 "Por eso la mejora obtenida con el hierro solo se puede observar en un experimento con datos históricos.")


@st.cache_data(show_spinner="Calculando los cortes con las predicciones de validación…")
def cortes_validacion():
    matriz = cargar_matriz()
    modelo = md.crear_modelo(md.MEJOR_MODELO).set_params(**md.MEJORES_PARAMETROS)
    _, predicciones = md.validar(matriz, modelo)
    reales = matriz.loc[predicciones.index, md.OBJETIVO]
    cortes_svr = md.tabla_cortes(reales, predicciones)
    referencia = md.tabla_cortes(reales, fe.persistencia(matriz).loc[predicciones.index])
    return cortes_svr, md.elegir_corte(referencia)


def mostrar_alarma():
    st.subheader("Ajuste de la alarma en validación")
    st.write(f"Una hora se considera de sílice alta si el análisis real supera el {numero(md.UMBRAL_ALARMA, 0)} %. "
             "El corte es el porcentaje predicho a partir del que activamos el aviso.")
    cortes, corte_ref = cortes_validacion()
    corte = st.select_slider("Corte de la predicción (%)", options=cortes.index.tolist(), value=md.CORTE_ALARMA,
                             format_func=lambda valor: numero(valor, 1), key="corte_david", persist_state="session")
    fila = cortes.loc[corte]
    col1, col2 = st.columns(2)
    col1.metric("Horas de sílice alta detectadas", f"{numero(100 * fila['recall'], 1)} %")
    col2.metric("Avisos que fueron correctos", f"{numero(100 * fila['precision'], 1)} %")
    metricas = {"recall": "Detección (recall)", "precision": "Precisión", "F2": "F₂"}
    curva = cortes[list(metricas)].rename(columns=metricas)
    fig = px.line(curva, x=curva.index, y=curva.columns, markers=True,
                   labels={"corte": "Corte de la predicción (%)", "value": "Valor de la métrica", "variable": "Métrica"})
    fig.add_vline(x=corte, line_dash="dot", line_color="#c27818")
    st.plotly_chart(fig, width="stretch", key="david_cortes")

    st.subheader("Resultados de la alarma en el test")
    st.caption(f"Para el test usamos el corte de {numero(md.CORTE_ALARMA, 1)} % que David fijó en validación.")
    _, serie = evaluar_svr()
    alarmas = {
        f"SVR · corte {numero(md.CORTE_ALARMA, 1)} %": serie["prediccion"] > md.CORTE_ALARMA,
        f"Persistencia · corte {numero(md.UMBRAL_ALARMA, 1)} %": serie["persistencia"] > md.UMBRAL_ALARMA,
        f"Persistencia · corte validado {numero(corte_ref, 1)} %": serie["persistencia"] > corte_ref,
    }
    medidas = pd.DataFrame({nombre: md.metricas_alarma(serie["real"], alarma)
                            for nombre, alarma in alarmas.items()}).T
    medidas = medidas.rename(columns={"recall": "Detección (%)", "precision": "Precisión (%)"})
    medidas[["Detección (%)", "Precisión (%)"]] *= 100
    st.dataframe(medidas.round(2), width="stretch")
    metodo = st.selectbox("Método para la matriz de confusión", alarmas,
                          key="matriz_alarma_david", persist_state="session")
    matriz = md.matriz_confusion(serie["real"], alarmas[metodo])
    fig = px.imshow(matriz, text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Aviso", "y": "Análisis real", "color": "Horas"}, aspect="auto")
    st.plotly_chart(fig, width="stretch", key="david_matriz_alarma")
    st.caption("La matriz cuenta las horas según el resultado real y si se activó el aviso.")


@st.cache_data(show_spinner="Cargando los modos de operación del histórico…")
def cargar_modos():
    return md.cargar_modos()


def nombre_modo(modo):
    return "Ruido" if modo == -1 else f"Modo {modo}"


def mostrar_modos():
    st.subheader("Modos del histórico de la planta")
    todos = cargar_modos()
    codigos = sorted(todos.unique())
    col1, col2 = st.columns(2)
    elegidos = col1.multiselect("Modos", codigos, default=codigos, format_func=nombre_modo,
                                 key="modos_david", persist_state="session")
    inicio, fin = todos.index.min().date(), todos.index.max().date()
    fechas = col2.date_input("Rango de fechas de los modos", (inicio, fin), min_value=inicio, max_value=fin,
                             format="DD/MM/YYYY", key="fechas_modos_david", persist_state="session")
    if not elegidos or not fechas or len(fechas) != 2:
        st.info("Selecciona al menos un modo y las dos fechas del periodo.")
        return
    modos = todos.loc[str(fechas[0]):str(fechas[1])]
    modos = modos[modos.isin(elegidos)]
    if modos.empty:
        st.info("En estas fechas no hay horas de los modos seleccionados.")
        return

    datos = cargar_matriz()
    horas = datos.loc[modos.index, [md.OBJETIVO]].assign(Modo=modos.map(nombre_modo))
    orden = [nombre_modo(codigo) for codigo in elegidos]
    fig = px.scatter(horas, x=horas.index, y="Modo", color="Modo",
                     category_orders={"Modo": orden}, color_discrete_map=COLORES_MODOS,
                     labels={"date": "Fecha y hora"})
    fig.update_traces(marker=dict(symbol="line-ns", size=9))
    fig.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig, width="stretch", key="david_linea_modos")
    st.caption("Cada marca representa una hora. En «Ruido» aparecen las horas que quedaron fuera de los grupos de HDBSCAN.")

    st.subheader("Sílice por modo")
    fig = px.box(horas.dropna(subset=[md.OBJETIVO]), x="Modo", y=md.OBJETIVO, color="Modo",
                 category_orders={"Modo": orden}, color_discrete_map=COLORES_MODOS,
                 labels={md.OBJETIVO: "Sílice medida (%)"})
    st.plotly_chart(fig.update_layout(showlegend=False), width="stretch", key="david_silice_modos")

    perfil = md.perfil_modos(datos, modos)
    nombres = {col: ETIQUETAS[col.removesuffix("_media")] for col in md.COLUMNAS_MODOS}
    st.dataframe(perfil.rename(index=nombre_modo, columns=nombres).round(2), width="stretch")
    st.caption("Los modos describen periodos del histórico. Sus diferencias de sílice muestran asociaciones entre las mediciones.")


def mostrar_modelos():
    st.header("Modelos y evaluación")
    comparativa, test, alarma, modos = st.tabs(
        ["Comparativa", "SVR en el test", "Alarma", "Modos de operación"], key="apartado_david", on_change="rerun",
    )
    try:
        if comparativa.open:
            with comparativa:
                mostrar_comparativa()
        if test.open:
            with test:
                mostrar_test()
        if alarma.open:
            with alarma:
                mostrar_alarma()
        if modos.open:
            with modos:
                mostrar_modos()
    except (OSError, ArrowInvalid):
        st.error("No se pudieron leer los datos. Desde la raíz del proyecto, ejecuta `git lfs pull`.")
