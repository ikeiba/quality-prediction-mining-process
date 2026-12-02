import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

st.set_page_config(
    page_title="Lab2",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Definir contenido en la barra lateral
st.sidebar.title("Barra lateral")
st.sidebar.header("Esta es la barra lateral del proyecto tutorial del Lab 2")
st.sidebar.text("Puede usarse para añadir botones")
st.sidebar.button('Clic aquí', key='boton_barra')

# Título de la app
st.title("Laboratorio 2")
# Contenido
st.write("hola mundo!")

col1, col2= st.columns(2)
with col1:
    st.header("Columna 1")
    st.write("Esta es la columna 1")
    st.button("Clic aquí")
    st.checkbox("Selecciona esta opción")
    st.radio("Elige una opción", ["Opción 1", "Opción 2"])
    st.metric("Temperatura", "24 °C", "1.2 °C")
    st.metric("Viento", "9 Km/h", "-8%")
    st.metric("Humedad", "86%", "4%")
	
with col2:
    st.header("Columna 2")
    st.write("Esta es la columna 2")
    st.selectbox('Elige una opción', ['Opción A', 'Opción B', 'Opción C'])
    opciones = st.multiselect(
    'Elige una o más opciones', 
    ['Opción 1', 'Opción 2', 'Opción 3', 'Opción 4'])
    st.write(f"Has seleccionado: {', '.join(opciones)}")
    st.metric("Humedad", "86%", "4%")
    st.metric("Presión atmosferica", "1008 mbar", "-1 mbar")
    
    # Crear un DataFrame simulando temperaturas
df = pd.DataFrame(
    np.random.uniform(low=-10, high=40, size=(10, 10)),  
    columns=('Ciudad %d' % i for i in range(1, 11))  
)
df['Día'] = range(1, 11) # Crear un índice para simular los días (del 1 al 10)
df.set_index('Día', inplace=True)


# Mostrar DataFrame con los valores máximos resaltados por columna
st.header("Simulación de Temperaturas en Diferentes Ciudades ")
st.dataframe(df)
st.dataframe(df.style.highlight_max(axis=0))

# Gráfico de líneas utilizando el gráfico nativo de Streamlit
st.write("### Gráfico de líneas (Streamlit)")
st.line_chart(df)



# Gráfico de líneas utilizando Ploty
st.write("### Gráfico de líneas (Ploty)")
df['Día'] = range(1, 11) 
fig = px.line(df, x='Día', y=df.columns[:-1], title='Temperaturas en Diferentes Ciudades (Ploty)')
st.plotly_chart(fig, use_container_width=True)


# Gráfico de líneas utilizando Matplotlib
st.write("### Gráfico de líneas (Matplotlib)")

fig, ax = plt.subplots()
for col in df.columns.drop('Día'):
    ax.plot(df.index, df[col], label=col)

ax.set_xlabel("Día")
ax.set_ylabel("Temperatura (°C)")
ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1))
ax.set_title("Temperaturas en diferentes ciudades (Matplotlib)")
st.pyplot(fig)
