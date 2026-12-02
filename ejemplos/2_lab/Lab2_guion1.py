# import module
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="Lab2",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título de la app
st.title("Laboratorio 2 - Agrupación por tiempo y filtro de fechas")



# Función para cargar los datos
@st.cache_data #Para almacenar el resultado en caché y evitar recargas innecesarias
def load_data():
    # Ajusta el camino del archivo según tu dataset
    data = pd.read_csv('./scada_data.csv')
    # Convertir la columna DateTime a formato datetime
    data['DateTime'] = pd.to_datetime(data['DateTime'])
    return data


# Función para mostrar el gráfico de la serie temporal con Plotly
def plot_time_series(data, x_var, y_vars):
    # Crear un gráfico interactivo con Plotly
    fig = go.Figure()

    for y_var in y_vars:
        fig.add_trace(go.Scatter(x=data[x_var], y=data[y_var], mode='lines', name=y_var)) #añade las variables como un trazo

    # Etiquetas y diseño del gráfico
    fig.update_layout(
        title=f"Visualización de {', '.join(y_vars)}",  # Título con las variables seleccionadas
        xaxis_title=x_var,  # Etiqueta del eje X
        yaxis_title=', '.join(y_vars),  # Etiqueta del eje Y con el nombre de las variables
        template="plotly_dark",
        hovermode="x unified",
        xaxis=dict(
            showgrid=True,
            tickformat="%m-%d",  # Formato de fecha (mes-día)
        ),
        yaxis=dict(showgrid=True)
    )

    # Mostrar el gráfico en Streamlit
    st.plotly_chart(fig, use_container_width=True)

# Cargar los datos
scada_data = load_data()

# Colocar los elementos de selección en la barra lateral (izquierda)
with st.sidebar:
    st.sidebar.header("Selecciona las variables que quieres visualizar:")
    # Seleccionar las variables a visualizar en el gráfico
    variables = st.multiselect(
        'Selector',
        options=scada_data.columns[3:],  # Excluye la columna de tiempo
        default=scada_data.columns[3]  # Selecciona una por defecto
    )
    

#Mostrar la representación de los datos mediante Ploty
st.write(f'Mostrando datos para las variables: {", ".join(variables)}')
if variables:
    plot_time_series(scada_data, 'DateTime', variables)
else:
    st.write('Por favor, selecciona al menos una variable para visualizar.')


