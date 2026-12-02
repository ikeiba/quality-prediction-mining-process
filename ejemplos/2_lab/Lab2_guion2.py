import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="Lab2",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título de la app
st.title("Laboratorio 2 - Análisis de la Producción de Energía")

# Función para cargar los datos
@st.cache_data
def load_data(ruta):
    data = pd.read_csv(ruta)
    data['DateTime'] = pd.to_datetime(data['DateTime'])
    return data

# Cargar los datos
scada_data = load_data('./scada_data.csv')
fault_data = load_data('./fault_data.csv')





# Seleccionar el rango de fechas
st.sidebar.header("Selecciona el rango de fechas para el análisis:")
min_date = scada_data['DateTime'].min().date()
max_date = scada_data['DateTime'].max().date()

# Mostrar el selector de fechas
date_range = st.sidebar.date_input(
    'Selecciona el rango de fechas',
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Tabla de significados de los fallos
fault_info = pd.DataFrame({
    'Fault': ['Feeding Fault', 'Mains Failure Fault', 'Air Cooling Fault', 'Excitation Fault', 'Generator Heating Fault'],
    'Abbrev.': ['FF', 'MF', 'AF', 'EF', 'GF']
})

# Mostrar la tabla en la barra lateral
st.sidebar.subheader("Significado de Fallos")
st.sidebar.table(fault_info)


# Verificar si ambas fechas están seleccionadas
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    st.warning("Por favor, selecciona un rango de fechas completo.")
    start_date, end_date = None, None

# Solo continuar si el usuario seleccionó un rango de fechas válido
if start_date and end_date:
    # Filtrar los datos por el rango de fechas seleccionado
    filtered_data = scada_data[(scada_data['DateTime'] >= start_date) & (scada_data['DateTime'] <= end_date)]
    
    # -------------------- Producción energía --------------------

    selected_mean_power = filtered_data['WEC: ava. Power'].mean()
    total_mean_power = scada_data['WEC: ava. Power'].mean()
    deviation = selected_mean_power - total_mean_power

    # -------------------- Viento medio --------------------
    selected_mean_windspeed = filtered_data['WEC: ava. windspeed'].mean()
    total_mean_windspeed = scada_data['WEC: ava. windspeed'].mean()
    deviation_windspeed = selected_mean_windspeed - total_mean_windspeed
    
    # -------------------- Horas Operativas --------------------
    scada_data['Date'] = scada_data['DateTime'].dt.date
    daily_operating_hours = scada_data.groupby('Date')['WEC: Operating Hours'].max().reset_index()
    daily_operating_hours['Daily Operating Hours'] = daily_operating_hours['WEC: Operating Hours'].diff().fillna(0)

    filtered_daily_operating_hours = daily_operating_hours[
        (daily_operating_hours['Date'] >= start_date.date()) & (daily_operating_hours['Date'] <= end_date.date())
    ]

    selected_mean_operating_hours = filtered_daily_operating_hours['Daily Operating Hours'].mean()
    total_mean_operating_hours = daily_operating_hours['Daily Operating Hours'].mean()
    deviation_operating_hours = selected_mean_operating_hours - total_mean_operating_hours

    # -------------------- Mostrar las métricas en paralelo --------------------
    st.subheader(f"Rango de fechas seleccionado: {start_date.date()} a {end_date.date()}")
    col1, col2, col3 = st.columns(3)

    # Métrica de producción de energía
    with col1:
        st.subheader(f"Análisis de la producción de energía")
        st.metric(
            label=" ",
            value=f"{selected_mean_power:.2f} kW",
            delta=f"{deviation:.2f} kW" if deviation >= 0 else f"{deviation:.2f} kW"
        )
        st.write(f"La media total de 'WEC: ava. Power' en todo el dataset es: **{total_mean_power:.2f} kW**.")

    # Métrica de horas operativas
    with col2:
        st.subheader("Análisis de Horas Operativas Diarias")
        st.metric(
            label=" ",
            value=f"{selected_mean_operating_hours:.2f} horas",
            delta=f"{deviation_operating_hours:.2f} horas" if deviation_operating_hours >= 0 else f"{deviation_operating_hours:.2f} horas"
        )
        st.write(f"La media total de horas operativas diarias en todo el dataset es: **{total_mean_operating_hours:.2f} horas**.")

    # Análisis de Velocidad Media del Viento y Gráfico de Tarta de Fallos
    with col3:
        # Velocidad Media del Viento
        st.subheader("Análisis de Velocidad Media del Viento")
        st.metric(
            label=" ",
            value=f"{selected_mean_windspeed:.2f} m/s",
            delta=f"{deviation_windspeed:.2f} m/s" if deviation_windspeed >= 0 else f"{deviation_windspeed:.2f} m/s"
        )
        st.write(f"La media total de 'WEC: ava. windspeed' en todo el dataset es: **{total_mean_windspeed:.2f} m/s**.")

    # Header para Análisis de Fallos
    
    st.markdown("""---""")
    st.subheader("Análisis de Fallos (Fault data)")
    col1, col2 = st.columns(2)

    # Gráfico de tarta en col1
    with col1:
        # Contar la cantidad de fallos por tipo
        fault_counts = fault_data['Fault'].value_counts().reset_index()
        fault_counts.columns = ['Fault', 'Count']

        # Crear el gráfico de tarta
        fig = px.pie(fault_counts, values='Count', names='Fault', title="Distribución de Fallos")
        
        # Mostrar el gráfico
        st.plotly_chart(fig)

    # Gráfico de barras apiladas en col2
    with col2:
        # Añadir columna para el mes
        fault_data['Month'] = fault_data['DateTime'].dt.strftime('%b')  # Extraer el mes como abreviatura
        # Agrupar por mes y tipo de fallo, contar ocurrencias
        faults_by_month = fault_data.groupby(['Month', 'Fault']).size().reset_index(name='Counts')

        # Crear gráfico de barras apiladas
        fig_bar = px.bar(faults_by_month, x='Month', y='Counts', color='Fault', 
                         title='Fallos por Tipo y Mes', labels={'Counts':'Número de Fallos', 'Month':'Mes'})
        
        # Mostrar el gráfico
        st.plotly_chart(fig_bar)