"""Cálculos del análisis exploratorio de la tabla horaria de la planta."""

import pandas as pd

from . import preparacion as prep


def horas_marcadas(horario):
    """Detecta las horas con al menos un aviso de calidad en la tabla de Iker."""
    return (
        horario["pct_bloque_congelado"].gt(0)
        | horario["n_sensores_sin_medir"].gt(0)
        | horario["silice_interpolada"]
        | horario["hierro_interpolado"]
        | horario["analisis_repetido"]
    )


def tramos_marcados(mascara):
    """Agrupa avisos de horas consecutivas para sombrear un solo tramo."""
    horas = mascara.index[mascara].to_series()
    una_hora = pd.Timedelta(hours=1)
    grupos = horas.diff().ne(una_hora).cumsum()
    return [(grupo.min(), grupo.max() + una_hora) for _, grupo in horas.groupby(grupos)]


def correlacion_desfase(horario, variable, maximo):
    """Correlaciona la sílice en t con la variable en t + k, en horas de reloj."""
    continuo = horario[[prep.OBJETIVO, variable]].asfreq("h")
    desfases = range(-maximo, maximo + 1)
    correlaciones = [continuo[prep.OBJETIVO].corr(continuo[variable].shift(-k)) for k in desfases]
    return pd.DataFrame({"Desfase (h)": desfases, "Correlación": correlaciones})


def resumen_calidad(horario, datos_20s):
    """Cuenta las horas o lecturas afectadas y localiza su primera y última aparición."""
    calendario = horario.asfreq("h").index
    fechas = datos_20s["date"]
    # Los mínimos de densidad y pH se describen con dos decimales en el notebook.
    densidad = datos_20s["Ore Pulp Density"].round(2)
    ph = datos_20s["Ore Pulp pH"].round(2)
    hallazgos = [
        ("Hueco en el registro", calendario.difference(horario.index), "Horas"),
        ("Horas con menos de 180 lecturas", horario.index[horario["n_filas"].lt(180)], "Horas"),
        ("Bloques congelados", fechas[datos_20s["bloque_congelado"]], "Lecturas"),
        ("Sílice del laboratorio interpolada", horario.index[horario["silice_interpolada"]], "Horas"),
        ("Hierro del laboratorio interpolado", horario.index[horario["hierro_interpolado"]], "Horas"),
        ("Análisis de laboratorio repetido", horario.index[horario["analisis_repetido"]], "Horas"),
        ("Algún sensor sin medir más de media hora", horario.index[horario["n_sensores_sin_medir"].gt(0)], "Horas"),
        ("Diez o más sensores sin medir", horario.index[horario["n_sensores_sin_medir"].ge(10)], "Horas"),
        ("Aire de la columna 04 sin medir", fechas[datos_20s["sin_medir_" + prep.AIRE[3]]], "Lecturas"),
        ("Aire de la columna 05 sin medir", fechas[datos_20s["sin_medir_" + prep.AIRE[4]]], "Lecturas"),
        ("Análisis de alimentación con más de 24 h", horario.index[horario["horas_desde_cambio_alimentacion"].gt(24)], "Horas"),
        ("Densidad redondeada al mínimo (1,52)", fechas[densidad.eq(densidad.min())], "Lecturas"),
        ("pH redondeado al mínimo (8,75)", fechas[ph.eq(ph.min())], "Lecturas"),
        ("Caudal de almidón por debajo de 100", fechas[datos_20s["Starch Flow"].lt(100)], "Lecturas"),
    ]
    return pd.DataFrame([
        {"Hallazgo": nombre, "Primera hora": horas.min(), "Última hora": horas.max(),
         "Cantidad": len(horas), "Unidad": unidad}
        for nombre, horas, unidad in hallazgos
    ])
