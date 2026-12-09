"""Página de modelos: comparación y evaluación de los modelos de David."""

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st
from pyarrow import ArrowInvalid

from comun import (CRITICO, ETIQUETAS, MENSAJE_LFS, cargar_matriz, cargar_modos, colores, colores_modos, estilo,
                   evaluar_svr, numero)
from src import caracteristicas as fe
from src import modelado as md

REFERENCIAS = ["Persistencia", "Media de entrenamiento"]
FORMATO_ERROR = st.column_config.NumberColumn(format="%.3f")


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
    with st.container(border=True):
        st.subheader("Comparar modelos en validación", icon=":material/compare:", anchor=False)
        st.caption("Entrenamos con los meses anteriores y validamos por separado en mayo, junio y julio. "
                   "Elegimos la configuración de cada modelo por el menor RMSE medio.")
        with st.form("comparativa_david", border=False):
            with st.container(horizontal=True, vertical_alignment="bottom"):
                modelos = st.pills("Modelos candidatos", md.MODELOS, selection_mode="multi", default=md.MODELOS,
                                   key="candidatos_david", persist_state="session")
                entrenar = st.form_submit_button("Entrenar y comparar", type="primary", icon=":material/play_arrow:")
        if entrenar:
            st.session_state["comparados_david"] = tuple(modelos)
        seleccion = st.session_state.get("comparados_david")
        if seleccion is None:
            st.caption("La primera vez tarda alrededor de un minuto: XGBoost y LightGBM prueban varias configuraciones.")
            return
        if not seleccion:
            st.info("Selecciona al menos un modelo para comparar.", icon=":material/info:")
            return

        # Mostramos el avance modelo a modelo: la búsqueda completa tarda casi un minuto.
        filas = [referencias_validacion()]
        ajustes = {}
        with st.status("Probando las configuraciones en los tres periodos de validación…") as estado:
            for nombre in seleccion:
                estado.update(label=f"Buscando la configuración de {nombre}…")
                errores, parametros = comparar_modelo(nombre)
                filas.append(errores)
                ajustes[nombre] = ", ".join(f"{clave.split('__')[-1]} = {valor}" for clave, valor in parametros.items())
                st.write(f":material/check: **{nombre}**: {ajustes[nombre]}")
            estado.update(label="Configuraciones elegidas en validación", state="complete")

    comparacion = pd.concat(filas, ignore_index=True)
    resumen = comparacion.groupby("modelo", sort=False)[["MAE", "RMSE"]].mean().sort_values("RMSE")
    mejor = resumen.loc[list(seleccion), "RMSE"].idxmin()

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.metric("Menor RMSE medio entre los modelos seleccionados",
                      f"{mejor} · {numero(resumen.at[mejor, 'RMSE'], 3)}", border=True, width="content",
                      delta=numero(resumen.at[mejor, "RMSE"] - resumen.at["Persistencia", "RMSE"], 3),
                      delta_color="inverse", delta_description="frente a la persistencia")
            metrica = st.segmented_control("Métrica", ["RMSE", "MAE"], default="RMSE", required=True,
                                           key="metrica_validacion_david", persist_state="session")
            periodos = {"Media de validación": None, "Mayo": "mayo", "Junio": "junio", "Julio": "julio"}
            periodo = st.segmented_control("Periodo", list(periodos), default="Media de validación", required=True,
                                           key="periodo_validacion_david", persist_state="session")
        datos = (resumen.reset_index() if periodos[periodo] is None
                 else comparacion.loc[comparacion["mes"].eq(periodos[periodo])])
        fig = px.bar(datos, x="modelo", y=metrica, color="modelo", text_auto=".3f",
                     labels={"modelo": "Modelo o referencia", metrica: f"{metrica} (puntos porcentuales)"},
                     category_orders={"modelo": [*seleccion, *REFERENCIAS]}, color_discrete_map=colores())
        st.plotly_chart(estilo(fig, alto=400, leyenda=False), key="david_comparativa",
                        alt=f"{metrica} de cada modelo y de las referencias en {periodo.lower()}; "
                            f"{mejor} tiene el menor RMSE medio.")
        tabla = resumen.rename_axis("Modelo o referencia").rename(columns={"MAE": "MAE medio", "RMSE": "RMSE medio"})
        tabla["Configuración elegida"] = tabla.index.map(ajustes).fillna("—")
        st.dataframe(tabla, key="david_tabla_validacion",
                     column_config={"MAE medio": FORMATO_ERROR, "RMSE medio": FORMATO_ERROR},
                     alt="Errores medios en validación y configuración elegida de cada modelo, ordenados por RMSE.")
        st.caption("La persistencia repite el último análisis disponible. La media de entrenamiento usa siempre "
                   "el mismo valor en cada periodo.")


@st.cache_data(show_spinner="Calculando el error para cada horizonte…")
def evaluar_horizontes():
    return md.curva_horizonte(cargar_matriz()).replace({"método": {"Modelo": md.MEJOR_MODELO}})


@st.cache_data(show_spinner="Reproduciendo el experimento con el hierro de la misma hora…")
def evaluar_hierro_misma_hora():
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
    tabla, serie = evaluar_svr()
    rmse = tabla["RMSE"]
    with st.grid(4, gap="medium"):
        st.metric(f"RMSE del {md.MEJOR_MODELO}", numero(rmse["Modelo"], 3), border=True, height="stretch",
                  delta=numero(rmse["Modelo"] - rmse["Persistencia"], 3), delta_color="inverse",
                  delta_description="frente a la persistencia")
        st.metric("RMSE de la persistencia", numero(rmse["Persistencia"], 3), border=True, height="stretch")
        st.metric("RMSE de la media de entrenamiento", numero(rmse["Media de entrenamiento"], 3), border=True,
                  height="stretch")
        st.metric("Horas evaluadas", numero(len(serie), 0), border=True, height="stretch")
    st.caption("El test cubre agosto y septiembre de 2017. El RMSE y el MAE se expresan en puntos porcentuales de sílice.")

    with st.container(border=True):
        st.subheader("Errores en el test", icon=":material/table_chart:", anchor=False)
        st.dataframe(tabla.rename(index={"Modelo": md.MEJOR_MODELO}, columns={"R2": "R²"}).rename_axis("Método"),
                     key="david_tabla_test",
                     column_config={col: FORMATO_ERROR for col in ["MAE", "RMSE", "R²"]},
                     alt=f"MAE, RMSE y R² del {md.MEJOR_MODELO} y de las dos referencias en el test.")

    comparacion, dispersion = st.columns([3, 2], gap="medium")
    with comparacion.container(border=True, height="stretch"):
        st.subheader("Real frente a predicha", icon=":material/show_chart:", anchor=False)
        dias = st.date_input("Fechas de la comparación", (date(2017, 8, 20), date(2017, 8, 29)),
                             min_value=serie.index.min().date(), max_value=serie.index.max().date(),
                             format="DD/MM/YYYY", key="fechas_test_david", persist_state="session", width=260)
        if dias and len(dias) == 2:
            tramo = serie.loc[str(dias[0]):str(dias[1])].asfreq("h")
            if tramo.empty:
                st.info("En estas fechas no hay horas evaluadas.", icon=":material/info:")
            else:
                tramo = tramo.rename(columns={"real": "Análisis real", "prediccion": md.MEJOR_MODELO,
                                              "persistencia": "Persistencia"})
                fig = px.line(tramo, x=tramo.index, y=tramo.columns, markers=True, color_discrete_map=colores(),
                              labels={"date": "Fecha y hora", "value": "Sílice (%)", "variable": "Serie"})
                fig.update_traces(marker_size=4)
                fig.add_hline(y=md.UMBRAL_ALARMA, line_dash="dot", line_color=CRITICO,
                              annotation_text=f"Umbral {numero(md.UMBRAL_ALARMA, 0)} %", annotation_position="top left")
                fig.update_layout(hovermode="x unified")
                st.plotly_chart(estilo(fig, alto=420), key="david_serie_test",
                                alt=f"Sílice real, predicha por el {md.MEJOR_MODELO} y de persistencia entre el "
                                    f"{dias[0]:%d/%m} y el {dias[1]:%d/%m}.")
        else:
            st.info("Selecciona las dos fechas del periodo.", icon=":material/info:")

    with dispersion.container(border=True, height="stretch"):
        st.subheader("Dispersión del test", icon=":material/scatter_plot:", anchor=False)
        fig = px.scatter(serie, x="real", y="prediccion", opacity=0.55, color_discrete_sequence=[colores()["SVR"]],
                         labels={"real": "Sílice real (%)", "prediccion": "Sílice predicha (%)"})
        valores = serie[["real", "prediccion"]]
        minimo, maximo = valores.min().min(), valores.max().max()
        fig.add_shape(type="line", x0=minimo, y0=minimo, x1=maximo, y1=maximo, line_dash="dash", line_color="gray")
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        st.plotly_chart(estilo(fig, alto=420, leyenda=False), key="david_dispersion",
                        alt="Sílice predicha frente a la real en todo el test: las predicciones se quedan por "
                            "debajo de la diagonal en los picos.")
        st.caption("La diagonal marca la predicción perfecta.")

    # Las dos secciones plegables solo calculan al abrirlas: juntas tardan unos 5 s.
    horizontes = st.expander("Error según las horas de antelación", icon=":material/schedule:",
                             key="expander_horizontes_david", on_change="rerun")
    if horizontes.open:
        with horizontes:
            curva = evaluar_horizontes()
            metrica = st.segmented_control("Métrica del horizonte", ["RMSE", "MAE"], default="RMSE", required=True,
                                           key="metrica_horizonte_david", persist_state="session")
            fig = px.line(curva, x="h", y=metrica, color="método", markers=True, color_discrete_map=colores(),
                          labels={"h": "Horas de antelación", metrica: f"{metrica} (puntos porcentuales)",
                                  "método": "Método"})
            fig.update_xaxes(tickvals=md.HORIZONTES)
            st.plotly_chart(estilo(fig, alto=380), key="david_horizontes",
                            alt=f"{metrica} en el test según las horas de antelación: el error del "
                                f"{md.MEJOR_MODELO} crece con el horizonte.")
            st.caption("Cada horizonte se entrena por separado. Con 6 horas de antelación, la media de "
                       "entrenamiento ya obtiene un RMSE menor.")

    hierro = st.expander("Qué ocurre al añadir el hierro de la misma hora (data leakage)", icon=":material/science:",
                         key="expander_hierro_david", on_change="rerun")
    if hierro.open:
        with hierro:
            st.dataframe(evaluar_hierro_misma_hora(), hide_index=True, key="david_tabla_hierro",
                         column_config={col: FORMATO_ERROR for col in ["RMSE en validación", "RMSE en test", "R² en test"]},
                         alt="Errores del SVR con y sin el hierro del concentrado de la misma hora.")
            st.caption("El hierro y la sílice de esa hora llegan en el mismo análisis de laboratorio, así que usarlo "
                       "es *data leakage*. La mejora solo se puede observar en un experimento con datos históricos.")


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
    with st.container(border=True):
        st.subheader("Ajuste de la alarma en validación", icon=":material/tune:", anchor=False)
        st.caption(f"Una hora es de sílice alta si el análisis real supera el {numero(md.UMBRAL_ALARMA, 0)} %. "
                   "El corte es el porcentaje predicho a partir del que activamos el aviso.")
        cortes, corte_ref = cortes_validacion()
        corte = st.select_slider("Corte de la predicción (%)", options=cortes.index.tolist(), value=md.CORTE_ALARMA,
                                 format_func=lambda valor: numero(valor, 1), key="corte_david",
                                 persist_state="session", width=520)
        fila = cortes.loc[corte]
        with st.container(horizontal=True):
            st.metric("Horas de sílice alta detectadas", f"{numero(100 * fila['recall'], 1)} %", border=True,
                      help="Recall: de las horas con sílice alta, cuántas activan el aviso.")
            st.metric("Avisos que fueron correctos", f"{numero(100 * fila['precision'], 1)} %", border=True,
                      help="Precisión: de los avisos, cuántos corresponden a horas con sílice alta.")
            st.metric("Horas con alarma", f"{numero(fila['% horas con alarma'], 1)} %", border=True)
        metricas = {"recall": "Detección (recall)", "precision": "Precisión", "F2": "F₂"}
        curva = cortes[list(metricas)].rename(columns=metricas)
        fig = px.line(curva, x=curva.index, y=curva.columns, markers=True,
                      labels={"corte": "Corte de la predicción (%)", "value": "Valor de la métrica", "variable": "Métrica"})
        fig.add_vline(x=corte, line_dash="dot", line_color=CRITICO)
        st.plotly_chart(estilo(fig, alto=380), key="david_cortes",
                        alt=f"Recall, precisión y F2 según el corte; con {numero(corte, 1)} % se detecta el "
                            f"{numero(100 * fila['recall'], 1)} % de las horas de sílice alta.")

    with st.container(border=True):
        st.subheader("Resultados de la alarma en el test", icon=":material/notifications_active:", anchor=False)
        st.caption(f"Para el test usamos el corte de {numero(md.CORTE_ALARMA, 1)} % que fijamos en validación.")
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
        porcentaje = st.column_config.NumberColumn(format="%.1f %%")
        st.dataframe(medidas.rename_axis("Método"), key="david_tabla_alarma",
                     column_config={"Detección (%)": porcentaje, "Precisión (%)": porcentaje,
                                    "% horas con alarma": porcentaje, "F1": FORMATO_ERROR, "F2": FORMATO_ERROR},
                     alt="Detección, precisión, F1, F2 y porcentaje de horas con alarma de cada método en el test.")
        metodo = st.selectbox("Método para la matriz de confusión", alarmas, key="matriz_alarma_david",
                              persist_state="session", width=420)
        matriz = md.matriz_confusion(serie["real"], alarmas[metodo])
        fig = px.imshow(matriz, text_auto=True, labels={"x": "Aviso", "y": "Análisis real", "color": "Horas"},
                        aspect="auto")
        st.plotly_chart(estilo(fig, alto=340), key="david_matriz_alarma",
                        alt=f"Matriz de confusión de {metodo}: {matriz.iat[1, 1]} horas de sílice alta con aviso "
                            f"y {matriz.iat[0, 1]} falsas alarmas.")
        st.caption("La matriz cuenta las horas según el resultado real y si se activó el aviso.")


def nombre_modo(modo):
    return "Ruido" if modo == -1 else f"Modo {modo}"


def mostrar_modos():
    todos = cargar_modos()
    codigos = sorted(todos.unique())
    inicio, fin = todos.index.min().date(), todos.index.max().date()
    with st.container(horizontal=True, vertical_alignment="bottom"):
        elegidos = st.pills("Modos", codigos, selection_mode="multi", default=codigos, format_func=nombre_modo,
                            key="modos_david", persist_state="session")
        fechas = st.date_input("Rango de fechas de los modos", (inicio, fin), min_value=inicio, max_value=fin,
                               format="DD/MM/YYYY", key="fechas_modos_david", persist_state="session", width=240)
    if not elegidos or not fechas or len(fechas) != 2:
        st.info("Selecciona al menos un modo y las dos fechas del periodo.", icon=":material/info:")
        return
    modos = todos.loc[str(fechas[0]):str(fechas[1])]
    modos = modos[modos.isin(elegidos)]
    if modos.empty:
        st.info("En estas fechas no hay horas de los modos seleccionados.", icon=":material/info:")
        return

    datos = cargar_matriz()
    horas = datos.loc[modos.index, [md.OBJETIVO]].assign(Modo=modos.map(nombre_modo))
    orden = [nombre_modo(codigo) for codigo in sorted(elegidos)]

    with st.container(border=True):
        st.subheader("Modos del histórico de la planta", icon=":material/timeline:", anchor=False)
        fig = px.scatter(horas, x=horas.index, y="Modo", color="Modo", category_orders={"Modo": orden},
                         color_discrete_map=colores_modos(), labels={"date": "Fecha y hora"})
        fig.update_traces(marker=dict(symbol="line-ns", size=9, line_width=2))
        # El símbolo line-ns solo tiene borde: le damos el color de cada modo para que no salga gris
        fig.for_each_trace(lambda t: t.update(marker_line_color=t.marker.color))
        st.plotly_chart(estilo(fig, alto=320, leyenda=False), key="david_linea_modos",
                        alt="Modo de operación de cada hora a lo largo del histórico: los modos coinciden con épocas del año.")
        st.caption("Cada marca representa una hora. En «Ruido» aparecen las horas que quedaron fuera de los grupos "
                   "de HDBSCAN.")

    with st.container(border=True):
        st.subheader("Sílice por modo", icon=":material/bar_chart:", anchor=False)
        con_silice = horas.dropna(subset=[md.OBJETIVO])
        fig = px.box(con_silice, x="Modo", y=md.OBJETIVO, color="Modo", category_orders={"Modo": orden},
                     color_discrete_map=colores_modos(), labels={md.OBJETIVO: "Sílice medida (%)"})
        medianas = con_silice.groupby("Modo")[md.OBJETIVO].median()
        st.plotly_chart(estilo(fig, alto=380, leyenda=False), key="david_silice_modos",
                        alt=f"Sílice medida en cada modo; la mediana más alta es la de {medianas.idxmax()} "
                            f"({numero(medianas.max())} %).")

        perfil = md.perfil_modos(datos, modos)
        nombres = {col: ETIQUETAS[col.removesuffix("_media")] for col in md.COLUMNAS_MODOS}
        st.dataframe(perfil.rename(index=nombre_modo, columns=nombres).rename_axis("Modo"), key="david_perfil_modos",
                     column_config={col: st.column_config.NumberColumn(format="%.2f")
                                    for col in perfil.rename(columns=nombres).columns if col != "horas"},
                     alt="Perfil de cada modo: horas, sílice media, porcentaje de horas de sílice alta y media de cada sensor.")
        st.caption("Los modos describen periodos del histórico. Sus diferencias de sílice muestran asociaciones "
                   "entre las mediciones, no causas.")


st.caption("Modelos de la sección 4 del notebook, entrenados con la matriz de características y las funciones "
           "de `src/modelado.py`.")
comparativa, test, alarma, modos = st.tabs(
    [":material/compare: Comparativa", ":material/fact_check: SVR en el test",
     ":material/notifications_active: Alarma", ":material/hub: Modos de operación"],
    key="apartado_david", on_change="rerun",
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
    st.error(MENSAJE_LFS)
