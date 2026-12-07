"""Piezas que comparten las páginas del panel: datos en caché, etiquetas, colores y formato."""

import os

import requests
import streamlit as st

from src import caracteristicas as fe
from src import modelado as md
from src import preparacion as prep


API_URL = os.environ.get("SILICE_API_URL", "http://127.0.0.1:3001").rstrip("/")
COMANDO_API = "uv run bentoml serve service:SensorSilice --working-dir bentoml --host 127.0.0.1 --port 3001"
MENSAJE_LFS = "No se pudieron leer los datos. Desde la raíz del proyecto, ejecuta `git lfs pull`."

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



def etiqueta(columna):
    """Nombre en castellano de una columna del CSV, para los selectores."""
    return ETIQUETAS[columna]


# --- Colores ---
# Paleta categórica validada para daltonismo (skill de visualización), con un tono
# por modo de la app. Cada serie conserva su color en todas las páginas.
CATEGORICOS = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
NEUTROS = {
    "light": {"tinta": "#191919", "gris": "#666666", "centro": "#efefef"},
    "dark": {"tinta": "#efefef", "gris": "#9c9c9c", "centro": "#383838"},
}
AVISO = "#fbb315"       # horas con avisos de calidad (color de estado, no de serie)
CRITICO = "#dc3c3d"     # lecturas descartadas y umbral de la alarma


def modo():
    """Modo de color activo ("light" o "dark"). En la primera ejecución puede no saberse."""
    return "dark" if st.context.theme.type == "dark" else "light"


def colores():
    """Color de cada serie que se repite entre páginas."""
    c, n = CATEGORICOS[modo()], NEUTROS[modo()]
    return {
        "Serie": c[0],                      # una sola serie, sin comparar con otras
        "Análisis real": n["tinta"],
        md.MEJOR_MODELO: c[0],
        "Persistencia": c[1],
        "Media de entrenamiento": n["gris"],
        "Ridge": c[2],
        "XGBoost": c[3],
        "LightGBM": c[4],
    }


def colores_modos():
    c = CATEGORICOS[modo()]
    return {"Ruido": NEUTROS[modo()]["gris"], "Modo 0": c[0], "Modo 1": c[1], "Modo 2": c[2], "Modo 3": c[3]}


def escala_divergente():
    """Azul (negativo) - gris (cero) - rojo (positivo), para correlaciones y cargas."""
    return [[0, "#1757ac"], [0.5, NEUTROS[modo()]["centro"]], [1, "#c42b2c"]]


# --- Formato ---

def numero(valor, decimales=2):
    """Número con coma decimal y punto de miles, como en el notebook."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "_").replace(".", ",").replace("_", ".")


def estilo(fig, alto=None, leyenda=True):
    """Formato común de los gráficos de Plotly: coma decimal, márgenes y leyenda arriba."""
    fig.update_layout(separators=",.", margin=dict(t=40, b=10, l=10, r=10), hoverlabel_namelength=-1,
                      showlegend=leyenda,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""))
    if alto:
        fig.update_layout(height=alto)
    return fig


# --- Datos en caché ---

@st.cache_data(show_spinner="Cargando los datos por hora…")
def cargar_horario():
    return prep.cargar_horario()


@st.cache_data(show_spinner="Cargando la matriz de características…")
def cargar_matriz():
    return fe.cargar_caracteristicas()


@st.cache_data(show_spinner="Cargando los modos de operación del histórico…")
def cargar_modos():
    return md.cargar_modos()


@st.cache_data(show_spinner="Evaluando el SVR en el periodo de test…")
def evaluar_svr():
    """Tabla de errores del test y serie real, predicha y de persistencia (sección 4 del notebook)."""
    matriz = cargar_matriz()
    return md.evaluar_test(matriz, md.entrenar_final(matriz))


# --- BentoML ---

@st.cache_data(show_spinner=False, ttl="1m")
def modelo_guardado():
    """Etiqueta, fecha y metadatos del SVR guardado en el almacén local de BentoML (o None)."""
    import bentoml

    try:
        ref = bentoml.models.get(f"{md.NOMBRE_BENTO}:latest")
    except bentoml.exceptions.NotFound:
        return None
    return {"etiqueta": str(ref.tag), "fecha": ref.info.creation_time, "metadatos": ref.info.metadata}


@st.cache_data(show_spinner=False, ttl="10s")
def api_disponible():
    """Comprueba si el servicio de BentoML responde."""
    try:
        return requests.get(f"{API_URL}/readyz", timeout=1).ok
    except requests.RequestException:
        return False


def predecir(datos):
    """Envía los cuatro valores a POST /predecir y devuelve la respuesta de BentoML."""
    respuesta = requests.post(f"{API_URL}/predecir", json=datos, timeout=(2, 10))
    respuesta.raise_for_status()
    return respuesta.json()
