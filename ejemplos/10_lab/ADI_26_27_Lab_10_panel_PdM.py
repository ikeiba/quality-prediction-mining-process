"""
Laboratorio 10 - Proyecto de ejemplo: mantenimiento predictivo (Azure PdM)
Panel de Streamlit con tres secciones:
    1. Exploración de los datos
    2. Entrenar y comparar modelos
    3. Predicción con la API de BentoML

Lanzar con:  streamlit run ADI_26_27_Lab_10_panel_PdM.py
Para la sección 3, el servicio de BentoML tiene que estar en marcha en otra
terminal:  bentoml serve service:MantenimientoPredictivo
"""
import io
import json
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

import modelado as m
from preparacion import (CLASES, COMPONENTES, GRUPOS, SENSORES, cargar_caracteristicas,
                         cargar_crudos, etiquetar)

API_URL = os.environ.get("PDM_API_URL", "http://localhost:3000")
COLUMNAS = [c for grupo in GRUPOS.values() for c in grupo]   # todas las características
# Cada clase tiene siempre el mismo color en todo el panel
COLORES = {"none": "#8c8c8c", "comp1": "#257de0", "comp2": "#f47230",
           "comp3": "#00b894", "comp4": "#f2a600"}

st.set_page_config(page_title="Mantenimiento predictivo", page_icon="🛠️", layout="wide")


@st.cache_resource(show_spinner="Cargando los datos (la primera vez tarda unos segundos)...")
def cargar_datos():
    """Lee los CSV y la matriz de características ya etiquetada (horizonte 24 h)."""
    telemetry, errors, maint, failures, machines = cargar_crudos()
    datos = etiquetar(cargar_caracteristicas(), failures, horizonte_h=24)
    return telemetry, failures, machines, datos


telemetry, failures, machines, datos = cargar_datos()

st.sidebar.title("🛠️ Mantenimiento predictivo")
seccion = st.sidebar.radio("Sección", ["1. Exploración", "2. Modelos", "3. Predicción (BentoML)"])
st.sidebar.caption("Pregunta: ¿qué máquinas van a fallar en las próximas 24 h, "
                   "y por qué componente?")

# =============================================================================
# 1. EXPLORACIÓN
# =============================================================================
if seccion == "1. Exploración":
    st.title("Exploración de los datos")
    st.markdown("100 máquinas con telemetría horaria durante 2015, más sus registros de "
                "errores, mantenimiento y fallos (dataset Azure PdM).")

    c = st.columns(4)
    c[0].metric("Máquinas", machines["machineID"].nunique())
    c[1].metric("Horas de telemetría", f"{len(telemetry):,}".replace(",", "."))
    c[2].metric("Fallos en 2015", len(failures))
    c[3].metric("Registros con fallo próximo", f"{(datos['failure'] != 'none').mean():.1%}",
                help="Clases muy desbalanceadas: la accuracy no sirve para evaluar.")

    # --- Telemetría de una máquina con sus fallos ---
    st.subheader("Telemetría de una máquina")
    c1, c2 = st.columns(2)
    maquina = c1.selectbox("Máquina", machines["machineID"], index=98)
    sensor = c2.selectbox("Sensor", SENSORES)
    serie = (telemetry[telemetry["machineID"] == maquina]
             .set_index("datetime")[sensor].resample("D").mean())
    fig = px.line(serie, labels={"value": f"{sensor} (media diaria)", "datetime": ""})
    fig.update_traces(line_color="#257de0", showlegend=False)
    for _, f in failures[failures["machineID"] == maquina].iterrows():
        fig.add_vline(x=f["datetime"], line_dash="dash", line_color=COLORES[str(f["failure"])])
    st.plotly_chart(fig, width="stretch")
    st.caption("Líneas discontinuas: fallos, con el color de su componente "
               "(azul comp1, naranja comp2, verde comp3, amarillo comp4).")

    # --- Fallos por mes y componente ---
    st.subheader("Fallos por mes y componente")
    por_mes = (failures.assign(mes=failures["datetime"].dt.to_period("M").dt.to_timestamp(),
                               componente=failures["failure"].astype(str))
               .groupby(["mes", "componente"]).size().reset_index(name="fallos"))
    fig = px.bar(por_mes, x="mes", y="fallos", color="componente",
                 color_discrete_map=COLORES, labels={"mes": ""})
    st.plotly_chart(fig, width="stretch")

    # --- Qué cambia antes de un fallo ---
    st.subheader("¿Qué cambia antes de un fallo?")
    numericas = [c for c in COLUMNAS if c != "model"]
    variable = st.selectbox("Variable", numericas, index=numericas.index("voltmean_24h"))
    # Todos los registros de fallo y una muestra de los normales (para que sea rápido)
    muestra = pd.concat([datos[datos["failure"] == "none"].sample(20_000, random_state=0),
                         datos[datos["failure"] != "none"]])
    fig = px.box(muestra, x="failure", y=variable, color="failure", points=False,
                 color_discrete_map=COLORES, category_orders={"failure": CLASES},
                 labels={"failure": "Clase (24 h antes del fallo)"})
    st.plotly_chart(fig.update_layout(showlegend=False), width="stretch")
    st.caption("Probad voltmean_24h, rotatemean_24h, pressuremean_24h y vibrationmean_24h: "
               "cada componente se delata por un sensor distinto. Los conteos de error "
               "(error1count...) separan todavía más.")

    # --- Correlaciones ---
    st.subheader("Correlación entre las características")
    corr = datos[numericas].corr()
    fig = px.imshow(corr, color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto")
    st.plotly_chart(fig.update_layout(height=600), width="stretch")
    st.caption("Las únicas correlaciones fuertes son las de cada sensor con su propia media "
               "de 3 h y de 24 h: el resto de variables aportan información distinta.")

# =============================================================================
# 2. MODELOS
# =============================================================================
elif seccion == "2. Modelos":
    st.title("Entrenar y comparar modelos")
    st.markdown(
        "Clasificación **multiclase**: para cada máquina, cada 3 horas, ¿fallará en las "
        "próximas 24 h y por qué componente? (`none`, `comp1`…`comp4`).  \n"
        f"Partición **temporal**: se entrena hasta el {m.FIN_ENTRENAMIENTO} y se evalúa "
        f"desde el {m.INICIO_TEST}, como si el modelo se pusiera en marcha en octubre.")

    with st.form("entrenar"):
        c1, c2 = st.columns(2)
        nombre = c1.selectbox("Algoritmo", ["Random Forest", "Árbol de decisión",
                                            "Regresión logística"])
        n_arboles = c1.slider("Número de árboles (solo Random Forest)", 10, 200, 100, 10)
        profundidad = c1.slider("Profundidad máxima (árboles; 0 = sin límite)", 0, 30, 0)
        C = c1.select_slider("C (solo regresión logística)", [0.01, 0.1, 1.0, 10.0], 1.0)
        equilibrar = c1.checkbox("Compensar el desbalanceo (class_weight='balanced')")
        grupos = c2.multiselect("Grupos de variables", list(GRUPOS), default=list(GRUPOS))
        c2.caption("Quitad grupos para ver qué información es la que predice.")
        entrenar = st.form_submit_button("Entrenar", type="primary")

    experimentos = st.session_state.setdefault("experimentos", [])
    if entrenar and grupos:
        modelo = m.crear_modelo(nombre, max_depth=profundidad or None,
                                n_estimators=n_arboles, C=C, equilibrar=equilibrar)
        columnas = [c for g in grupos for c in GRUPOS[g]]
        with st.spinner(f"Entrenando {nombre}..."):
            res = m.entrenar_y_evaluar(datos, modelo, columnas)
        detalle = {"Random Forest": f"{n_arboles} árboles", "Árbol de decisión": "",
                   "Regresión logística": f"C={C}"}[nombre]
        if nombre != "Regresión logística":
            detalle += f" prof. {profundidad or 'sin límite'}"
        quitados = [g for g in GRUPOS if g not in grupos]
        res.update(id=f"E{len(experimentos) + 1}", modelo=nombre,
                   parametros=detalle + (" · balanced" if equilibrar else ""),
                   variables="todas" if not quitados else "todas menos " + ", ".join(quitados))
        experimentos.append(res)
    elif entrenar:
        st.error("Elegid al menos un grupo de variables.")

    if not experimentos:
        st.info("Entrenad un modelo para ver sus resultados. Para empezar: Random Forest con "
                "todas las variables (es el modelo del Colab).")
        st.stop()

    # --- Comparativa de todos los experimentos de la sesión ---
    st.subheader("Comparativa")
    tabla = pd.DataFrame([{k: e[k] for k in ["id", "modelo", "parametros", "variables",
                                             "macro_f1", "recall_fallos", "precision_fallos"]}
                          for e in experimentos])
    st.dataframe(tabla, hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.3f")
                                for k in ["macro_f1", "recall_fallos", "precision_fallos"]})
    st.caption("**recall_fallos**: de los fallos que hubo, cuántos detecta (un fallo no "
               "detectado es una avería). **precision_fallos**: de las alarmas que da, cuántas "
               "son ciertas (una falsa alarma es una visita inútil del técnico).")

    # --- Detalle de un experimento ---
    st.subheader("Detalle")
    elegido = st.selectbox("Experimento", [e["id"] for e in experimentos],
                           index=len(experimentos) - 1)
    exp = next(e for e in experimentos if e["id"] == elegido)
    c1, c2 = st.columns(2)
    # Matriz de confusión normalizada por fila: qué % de cada clase real acaba en cada predicción
    matriz = pd.DataFrame(exp["matriz"], index=CLASES, columns=CLASES)
    normalizada = matriz.div(matriz.sum(axis=1), axis=0)
    fig = px.imshow(normalizada, text_auto=".0%", color_continuous_scale="Blues",
                    labels=dict(x="Predicha", y="Real", color="% de la fila"))
    c1.plotly_chart(fig.update_layout(title="Matriz de confusión"), width="stretch")
    imp = m.importancias(exp["pipeline"])
    if imp is not None:
        top = imp.head(10).sort_values()
        fig = px.bar(x=top.values, y=top.index, orientation="h",
                     labels={"x": "Importancia", "y": ""})
        c2.plotly_chart(fig.update_layout(title="Las 10 variables más importantes"),
                        width="stretch")

# =============================================================================
# 3. PREDICCIÓN CON LA API DE BENTOML
# =============================================================================
else:
    st.title("Predicción con la API de BentoML")
    st.markdown(f"Esta sección no carga ningún modelo: envía los datos a la API "
                f"(`{API_URL}/predecir`) y muestra lo que responde.")

    def predecir(df):
        """Manda las filas a la API y devuelve sus respuestas como DataFrame."""
        registros = json.loads(df[COLUMNAS].to_json(orient="records"))
        r = requests.post(f"{API_URL}/predecir", json={"registros": registros}, timeout=60)
        r.raise_for_status()
        return pd.DataFrame(r.json(), index=df.index)

    try:
        requests.get(f"{API_URL}/readyz", timeout=3)
    except requests.exceptions.ConnectionError:
        st.error("No hay conexión con la API. Lanzad el servicio en otra terminal:  \n"
                 "`bentoml serve service:MantenimientoPredictivo`")
        st.stop()

    # --- Estado de la flota en un momento dado ---
    st.subheader("Estado de la flota")
    instantes = [pd.Timestamp(t) for t in
                 sorted(datos.loc[datos["datetime"] >= m.INICIO_TEST, "datetime"].unique())]
    c1, c2 = st.columns([3, 1])
    momento = c1.select_slider("Momento (periodo de test)", instantes,
                               value=pd.Timestamp("2015-10-16 09:00"),
                               format_func=lambda t: pd.Timestamp(t).strftime("%d/%m/%Y %H:%M"))
    umbral = c2.slider("Umbral de alarma", 0.05, 0.95, 0.5, 0.05,
                       help="Se da la alarma si la probabilidad de fallo lo supera. Más bajo: "
                            "se escapan menos fallos, pero hay más visitas inútiles.")

    filas = datos[datos["datetime"] == momento]
    estado = filas.drop_duplicates("machineID").set_index("machineID")
    pred = predecir(estado)
    flota = estado[["model", "age"]].join(pred[["prob_fallo", "componente"]])
    flota["estado"] = flota["prob_fallo"].map(lambda p: "🔴 Intervenir" if p >= umbral
                                              else "🟢 Normal")
    # Lo que pasó de verdad (en planta no se sabe; aquí sirve para juzgar el modelo)
    flota["fallo real en 24 h"] = filas.groupby("machineID")["failure"].agg(
        lambda s: ", ".join(sorted(set(s) - {"none"})) or "—")

    alarmas = flota[flota["prob_fallo"] >= umbral].sort_values("prob_fallo", ascending=False)
    st.metric("Máquinas con alarma", len(alarmas))
    for maq, a in alarmas.iterrows():
        st.markdown(f"🔴 **Máquina {maq}** ({a['model']}, {a['age']} años): revisar "
                    f"**{a['componente']}** en las próximas 24 h · P(fallo) = {a['prob_fallo']:.0%}")
    mostrar = ["estado", "prob_fallo", "componente", "model", "age"]
    if st.toggle("Mostrar qué pasó de verdad"):
        mostrar.append("fallo real en 24 h")
    st.dataframe(flota.sort_values("prob_fallo", ascending=False)[mostrar], height=280,
                 width="stretch",
                 column_config={"prob_fallo": st.column_config.ProgressColumn(
                     "P(fallo)", format="percent", min_value=0, max_value=1)})

    # --- Formulario: un caso concreto ---
    st.subheader("Probar un caso: ¿y si...?")
    st.markdown("Se parte del estado real de una máquina en el momento elegido arriba y se "
                "cambian los errores de las últimas 24 h.")
    maq = st.number_input("Máquina", 1, 100, 1)
    base = estado.loc[[maq]].copy()
    with st.form("caso"):
        cols = st.columns(5)
        for i, col in enumerate(cols, start=1):
            clave = f"error{i}count"
            base[clave] = col.number_input(f"error{i}", 0, 20, int(base[clave].iloc[0]))
        enviar = st.form_submit_button("Consultar a la API")
    if enviar:
        r = predecir(base).iloc[0]
        probs = pd.DataFrame({"clase": CLASES, "probabilidad": [r[f"prob_{c}"] for c in CLASES]})
        fig = px.bar(probs, x="clase", y="probabilidad", color="clase", text_auto=".0%",
                     color_discrete_map=COLORES, range_y=[0, 1])
        st.plotly_chart(fig.update_layout(showlegend=False), width="stretch")

    # --- Subir un CSV ---
    st.subheader("Puntuar un CSV")
    st.download_button("Descargar una plantilla (la flota en el momento elegido)",
                       estado.reset_index()[["machineID", "datetime"] + COLUMNAS]
                       .to_csv(sep=";", decimal=",", index=False).encode("utf-8-sig"),
                       "plantilla_flota.csv", "text/csv")
    fichero = st.file_uploader("CSV separado por «;» con coma decimal (como lo guarda Excel)",
                               type="csv")
    if fichero is not None:
        subido = pd.read_csv(io.BytesIO(fichero.getvalue()), sep=";", decimal=",")
        faltan = [c for c in COLUMNAS if c not in subido.columns]
        if faltan:
            st.error(f"Faltan columnas: {faltan}")
        else:
            resultado = subido.drop(columns=COLUMNAS).join(predecir(subido))
            st.dataframe(resultado, hide_index=True, width="stretch")
            st.download_button("Descargar las predicciones",
                               resultado.to_csv(sep=";", decimal=",", index=False)
                               .encode("utf-8-sig"), "predicciones.csv", "text/csv")
