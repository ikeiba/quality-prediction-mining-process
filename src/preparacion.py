"""
Preparación de los datos de la planta de flotación.

Recoge en funciones los pasos de la sección 1 del notebook (preparación de datos),
para que los usen el resto de partes del notebook, la app de Streamlit y el
script de entrenamiento. En el notebook explicamos qué hacemos y por qué; aquí
está el detalle de cómo.

Genera dos ficheros en data/processed/ (se suben al repo por Git LFS):
  - datos_20s.parquet: las 737.453 filas originales, sin borrar ninguna, con
    columnas de calidad que marcan los datos dudosos.
  - horario.parquet: una fila por hora con la media de cada variable, el objetivo
    y la calidad resumida de esa hora.

Si cambiamos algo de este fichero, hay que regenerarlos y subirlos:
    uv run python src/preparacion.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "MiningProcess_Flotation_Plant_Database.csv"
PROCESADOS = RAIZ / "data" / "processed"
CACHE_20S = PROCESADOS / "datos_20s.parquet"
CACHE_HORARIO = PROCESADOS / "horario.parquet"

# --- Bloques de variables, según su papel en la planta ---
ALIMENTACION = ["% Iron Feed", "% Silica Feed"]
REACTIVOS_PULPA = ["Starch Flow", "Amina Flow", "Ore Pulp Flow", "Ore Pulp pH", "Ore Pulp Density"]
AIRE = [f"Flotation Column {i:02d} Air Flow" for i in range(1, 8)]
NIVEL = [f"Flotation Column {i:02d} Level" for i in range(1, 8)]
CONCENTRADO = ["% Iron Concentrate", "% Silica Concentrate"]

PROCESO = REACTIVOS_PULPA + AIRE + NIVEL   # las que se miden cada 20 s
OBJETIVO = "% Silica Concentrate"

BLOQUES = {
    "Alimentación": ALIMENTACION,
    "Reactivos y pulpa": REACTIVOS_PULPA,
    "Caudal de aire": AIRE,
    "Nivel de espuma": NIVEL,
    "Concentrado (laboratorio)": CONCENTRADO,
}

# Un sensor que mide de verdad cambia casi en cada lectura, y de forma irregular.
# Si una variable sigue una recta (valor fijo o interpolación lineal) durante una
# hora entera (180 lecturas de 20 s), consideramos que en ese tiempo no se midió
N_MIN_SIN_MEDIR = 180


# =============================================================================
# 1) Carga
# =============================================================================

def cargar_crudos():
    """Lee el CSV original (usa coma decimal) y numera las filas dentro de cada hora."""
    df = pd.read_csv(CSV, decimal=",", parse_dates=["date"])

    # El CSV solo trae la hora, no el instante de cada lectura. Numeramos las
    # filas de cada hora (0, 1, ..., ~179) para no perder su orden
    df["fila_en_hora"] = df.groupby("date").cumcount()
    return df


# =============================================================================
# 2) Marcado de calidad (etiquetamos, no borramos)
# =============================================================================

def rachas_constantes(serie):
    """Para cada muestra, tamaño de la racha de valores idénticos consecutivos a la
    que pertenece (la misma función que en el Lab 1.0)."""
    cambio = serie.diff().ne(0)      # True en cada muestra en la que el valor cambia
    grupo = cambio.cumsum()          # un identificador distinto por cada racha
    return grupo.map(grupo.value_counts())


def marcar_bloques_congelados(df):
    """Marca las filas en las que se repiten TODAS las variables de proceso respecto
    a la fila anterior: el sistema de adquisición volvió a escribir la última fila."""
    df["bloque_congelado"] = (df[PROCESO].diff() == 0).all(axis=1)
    return df


def marcar_sensores_sin_medir(df, n_min=N_MIN_SIN_MEDIR):
    """Añade una columna 'sin_medir_<variable>' por cada variable de proceso, que vale
    True cuando la variable lleva al menos n_min lecturas seguidas sobre una recta:
    con el mismo valor (sensor congelado) o cambiando siempre lo mismo (hueco
    rellenado con una interpolación lineal)."""
    for col in PROCESO:
        # Sobre una recta, la diferencia entre dos lecturas seguidas es siempre la misma
        # (0 si el valor está congelado). Redondeamos para quitar el ruido de los decimales
        diferencia = df[col].diff().round(6)
        df["sin_medir_" + col] = rachas_constantes(diferencia) >= n_min
    return df


def marcar_objetivo_interpolado(df):
    """Marca las horas en las que la sílice o el hierro del concentrado cambian
    dentro de la hora. El laboratorio da un único valor por hora, así que esos
    valores no son análisis reales sino una interpolación entre dos análisis."""
    valores_por_hora = df.groupby("date")[CONCENTRADO].transform("nunique")
    df["silice_interpolada"] = valores_por_hora["% Silica Concentrate"] > 1
    df["hierro_interpolado"] = valores_por_hora["% Iron Concentrate"] > 1
    return df


def construir_datos_20s():
    """Pipeline completo a nivel de fila: carga el CSV y añade las columnas de calidad."""
    df = cargar_crudos()
    df = marcar_bloques_congelados(df)
    df = marcar_sensores_sin_medir(df)
    df = marcar_objetivo_interpolado(df)
    return df


# =============================================================================
# 3) Agregación horaria
# =============================================================================

def agregar_por_hora(df):
    """Resume los datos de 20 s en una fila por hora: media de cada variable,
    objetivo (NaN en las horas interpoladas) y calidad de la hora."""
    por_hora = df.groupby("date")
    horario = por_hora[ALIMENTACION + PROCESO + CONCENTRADO].mean()

    # --- Objetivo: quitamos la etiqueta de las horas que no tienen un análisis real,
    #     pero no la fila, porque los datos de proceso de esas horas sí son válidos ---
    horario["silice_interpolada"] = por_hora["silice_interpolada"].first()
    horario["hierro_interpolado"] = por_hora["hierro_interpolado"].first()

    # Si el hierro y la sílice repiten exactamente el valor de la hora anterior, el
    # análisis no se actualizó: es una copia del anterior, no un análisis nuevo
    horario["analisis_repetido"] = (horario[CONCENTRADO].diff() == 0).all(axis=1)

    horario.loc[horario["silice_interpolada"], "% Silica Concentrate"] = np.nan
    horario.loc[horario["hierro_interpolado"], "% Iron Concentrate"] = np.nan
    horario.loc[horario["analisis_repetido"], CONCENTRADO] = np.nan

    # --- Calidad de la hora ---
    horario["n_filas"] = por_hora.size()
    horario["pct_bloque_congelado"] = por_hora["bloque_congelado"].mean() * 100

    # Contamos cuántos sensores estuvieron sin medir más de media hora
    columnas_sin_medir = ["sin_medir_" + col for col in PROCESO]
    fraccion_sin_medir = por_hora[columnas_sin_medir].mean()
    horario["n_sensores_sin_medir"] = (fraccion_sin_medir > 0.5).sum(axis=1)

    # Horas que lleva sin cambiar el análisis de la alimentación: guardamos cuándo
    # cambió por última vez y lo restamos a la hora actual
    horas = horario.index.to_series()
    cambio = horario[ALIMENTACION].diff().ne(0).any(axis=1)
    ultimo_cambio = horas.where(cambio).ffill()
    horario["horas_desde_cambio_alimentacion"] = (horas - ultimo_cambio).dt.total_seconds() / 3600

    # --- Tramos continuos: cada salto de más de una hora (el hueco de marzo)
    #     empieza un tramo nuevo, para que los lags no unan horas no consecutivas ---
    horario["tramo"] = (horas.diff() > pd.Timedelta("1h")).cumsum() + 1

    return horario


# =============================================================================
# 4) Carga con caché (lo que se llama desde el notebook y la app)
# =============================================================================

def cargar_datos_20s(regenerar=False):
    """Datos de 20 s con columnas de calidad. Lee el parquet si existe; si no existe
    o regenerar=True, lo construye desde el CSV y lo guarda."""
    if CACHE_20S.exists() and not regenerar:
        return pd.read_parquet(CACHE_20S)

    df = construir_datos_20s()
    PROCESADOS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_20S, index=False)
    return df


def cargar_horario(regenerar=False):
    """Tabla horaria. Lee el parquet si existe; si no existe o regenerar=True, la
    construye a partir de los datos de 20 s y la guarda."""
    if CACHE_HORARIO.exists() and not regenerar:
        return pd.read_parquet(CACHE_HORARIO)

    horario = agregar_por_hora(cargar_datos_20s(regenerar=regenerar))
    PROCESADOS.mkdir(parents=True, exist_ok=True)
    horario.to_parquet(CACHE_HORARIO)
    return horario


if __name__ == "__main__":
    # Regeneramos las dos salidas desde el CSV (cargar_horario con regenerar=True
    # rehace también los datos de 20 s)
    horario = cargar_horario(regenerar=True)
    datos_20s = cargar_datos_20s()
    print(f"datos_20s.parquet: {datos_20s.shape[0]} filas x {datos_20s.shape[1]} columnas")
    print(f"horario.parquet:   {horario.shape[0]} filas x {horario.shape[1]} columnas")
