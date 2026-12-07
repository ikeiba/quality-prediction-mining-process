"""Panel de Streamlit del sensor virtual de sílice: punto de entrada y navegación.

Desde la raíz del proyecto: uv run streamlit run app/app.py --server.address 127.0.0.1
"""

import sys
from pathlib import Path

import streamlit as st

# Añadimos la raíz para importar src/ desde las páginas.
RAIZ = str(Path(__file__).resolve().parents[1])
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

st.set_page_config(page_title="Sensor virtual de sílice", page_icon=":material/precision_manufacturing:",
                   layout="wide")

pagina = st.navigation(
    [
        st.Page("app_pages/inicio.py", title="Inicio", icon=":material/home:", default=True,
                help="Resumen del proyecto: datos, resultado del SVR en el test, flujo de trabajo "
                     "y estado del modelo en BentoML."),
        st.Page("app_pages/prediccion.py", title="Predicción", icon=":material/online_prediction:",
                help="Estima la sílice de la hora actual con la API de BentoML, a partir de los últimos "
                     "análisis o de una hora del histórico."),
        st.Page("app_pages/exploracion.py", title="Exploración de datos", icon=":material/query_stats:",
                help="Series, distribuciones, correlaciones y avisos de calidad de la tabla horaria (parte de Iker)."),
        st.Page("app_pages/ingenieria.py", title="Ingeniería de características", icon=":material/tune:",
                help="Limpieza dentro de la hora, medias móviles, memoria de la sílice, PCA y evaluación "
                     "de las capas de entradas (parte de Asier)."),
        st.Page("app_pages/modelos.py", title="Modelos y evaluación", icon=":material/model_training:",
                help="Comparativa en validación, SVR en el test, ajuste de la alarma y modos de operación "
                     "(parte de David)."),
    ],
    position="top",
)
st.title(pagina.title, icon=pagina.icon, anchor=False)
pagina.run()
