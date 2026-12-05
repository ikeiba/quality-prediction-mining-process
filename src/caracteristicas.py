"""
Ingeniería de características de la planta de flotación.

Recoge en funciones los pasos de la sección 3 del notebook, para que los usen
la parte de modelos, la app de Streamlit y el script de entrenamiento. Parte de
la tabla horaria de la preparación y la amplía por capas:

  0. Base: las medias horarias de la preparación y la alimentación.
  1. Hora limpia: media, desviación, mínimo y máximo de cada sensor, calculados
     desde los datos de 20 s sin las lecturas marcadas como sin medir.
  2. Dosificación relativa: reactivos por caudal de pulpa.
  3. Medias móviles de 6, 12 y 24 h, dentro de cada tramo.
  4. Laboratorio: los últimos análisis reales de sílice conocidos en cada hora.

Genera data/processed/caracteristicas.parquet (se sube al repo por Git LFS).
Las características se guardan SIN escalar: el escalado y el PCA se ajustan
dentro del pipeline de cada modelo, solo con los datos de entrenamiento.

Si cambiamos algo de este fichero, hay que regenerar el parquet y subirlo:
    uv run python src/caracteristicas.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src import preparacion as prep

CACHE = prep.PROCESADOS / "caracteristicas.parquet"
OBJETIVO = prep.OBJETIVO
SEMILLA = 42

# --- Variables de entrada ---
# El aire de las columnas 04 y 05 está sin medir más de un tercio del tiempo,
# sobre todo en agosto y septiembre (el test), así que lo dejamos fuera
AIRE_SIN_MEDIR = ["Flotation Column 04 Air Flow", "Flotation Column 05 Air Flow"]
SENSORES = [col for col in prep.PROCESO if col not in AIRE_SIN_MEDIR]

# De la alimentación nos basta la sílice (el hierro es casi su complementario),
# junto con lo antiguo que es su análisis
ALIMENTACION = ["silice_alimentacion", "antiguedad_alimentacion_h"]

# Un análisis de laboratorio de hace más de un día ya no describe lo que entra
# ahora (la autocorrelación de la sílice a 24 h es la de fondo)
MAX_ANTIGUEDAD_H = 24

# Mínimo de lecturas reales (de 180) para calcular los estadísticos de una hora:
# media hora, el mismo criterio que usa la preparación para n_sensores_sin_medir
N_MIN_LECTURAS = 90
ESTADISTICOS = {"mean": "media", "std": "desv", "min": "min", "max": "max"}

DOSIFICACION = ["amina_por_pulpa", "almidon_por_pulpa", "almidon_por_amina"]
VENTANAS = [6, 12, 24]

# --- Partición (común a la parte de modelos) ---
# Entrenamiento de marzo a julio y test de agosto y septiembre. Dentro del
# entrenamiento, tres pliegues que validan mayo, junio y julio con todo lo anterior
INICIO_TEST = pd.Timestamp("2017-08-01")
FIN_DATOS = pd.Timestamp("2017-09-10")
CORTES_VALIDACION = [pd.Timestamp("2017-05-01"), pd.Timestamp("2017-06-01"),
                     pd.Timestamp("2017-07-01"), INICIO_TEST]
MARGEN_H = 24
MESES = {3: "marzo", 4: "abril", 5: "mayo", 6: "junio", 7: "julio", 8: "agosto", 9: "septiembre"}

# Suponemos que el análisis de una hora se conoce al empezar la siguiente
RETRASO_LAB_H = 1

# Número de análisis anteriores que usamos como entrada (lo elige la PACF)
K_ANALISIS = 3
COLUMNAS_LABORATORIO = [f"silice_analisis_{j}" for j in range(1, K_ANALISIS + 1)] + ["horas_desde_analisis"]

# Resultado de la selección (apartado 3.9): los sensores no mejoran a los análisis
SELECCION_RECOMENDADA = COLUMNAS_LABORATORIO


def columnas_estadistico(nombre):
    """Columnas de la hora limpia de un estadístico ('media', 'desv', 'min' o 'max')."""
    return [f"{col}_{nombre}" for col in SENSORES]


def columnas_moviles(ventana):
    """Columnas de las medias móviles de una ventana (en horas)."""
    return [f"{col}_movil_{ventana}h" for col in columnas_estadistico("media") + DOSIFICACION]


# Grupos de columnas: el panel deja elegir cuáles usar (como GRUPOS en el Lab 10)
GRUPOS = {
    "Alimentación": ALIMENTACION,
    "Medias horarias sin limpiar": SENSORES,
    "Hora limpia: media": columnas_estadistico("media"),
    "Hora limpia: variabilidad": columnas_estadistico("desv") + columnas_estadistico("min")
                                 + columnas_estadistico("max"),
    "Dosificación relativa": DOSIFICACION,
    "Medias móviles 6 h": columnas_moviles(6),
    "Medias móviles 12 h": columnas_moviles(12),
    "Medias móviles 24 h": columnas_moviles(24),
    "Laboratorio": COLUMNAS_LABORATORIO,
}

# Grupos de sensores muy correlacionados entre sí (apartado 2.5), candidatos al PCA
GRUPOS_PCA = {
    "Aire columnas 01-03": [f"Flotation Column {i:02d} Air Flow_media" for i in [1, 2, 3]],
    "Aire columnas 06-07": [f"Flotation Column {i:02d} Air Flow_media" for i in [6, 7]],
    "Nivel columnas 01-03": [f"Flotation Column {i:02d} Level_media" for i in [1, 2, 3]],
    "Nivel columnas 04-07": [f"Flotation Column {i:02d} Level_media" for i in [4, 5, 6, 7]],
}
VARIANZA_PCA = 0.90


def columnas_de(grupos):
    """Lista de columnas de una lista de nombres de GRUPOS."""
    return [col for grupo in grupos for col in GRUPOS[grupo]]


# Capas: cada una suma grupos a la anterior (la 1 sustituye las medias sin limpiar).
# Guardamos los nombres de los grupos y, en CAPAS, sus columnas
GRUPOS_CAPA = {
    "0. Base": ["Alimentación", "Medias horarias sin limpiar"],
    "1. Hora limpia": ["Alimentación", "Hora limpia: media", "Hora limpia: variabilidad"],
}
GRUPOS_CAPA["2. + Dosificación"] = GRUPOS_CAPA["1. Hora limpia"] + ["Dosificación relativa"]
GRUPOS_CAPA["3. + Medias móviles"] = GRUPOS_CAPA["2. + Dosificación"] + [
    "Medias móviles 6 h", "Medias móviles 12 h", "Medias móviles 24 h"]
GRUPOS_CAPA["4. + Laboratorio"] = GRUPOS_CAPA["3. + Medias móviles"] + ["Laboratorio"]
CAPAS ={capa: columnas_de(grupos) for capa, grupos in GRUPOS_CAPA.items()}


# =============================================================================
# 1) Construcción de las características
# =============================================================================

def alimentacion_vigente(horario, max_h=MAX_ANTIGUEDAD_H):
    """Sílice de la alimentación solo cuando su análisis tiene como mucho max_h horas
    (si no, NaN) y su antigüedad limitada a max_h, para que un modelo lineal no
    extrapole con antigüedades que no vio al entrenar (hay una de 792 h)."""
    antiguedad = horario["horas_desde_cambio_alimentacion"]
    nuevas = pd.DataFrame(index=horario.index)
    nuevas["silice_alimentacion"] = horario["% Silica Feed"].where(antiguedad <= max_h)
    nuevas["antiguedad_alimentacion_h"] = antiguedad.clip(upper=max_h)
    return nuevas


def estadisticos_hora(datos_20s, n_min=N_MIN_LECTURAS, sensores=SENSORES):
    """Media, desviación, mínimo y máximo de los sensores elegidos en cada hora, sin las
    lecturas marcadas como sin medir ni las de los bloques congelados."""
    partes = []
    for col in sensores:
        # Quitamos las lecturas que no son medidas reales (las dejamos en NaN)
        marcadas = datos_20s["sin_medir_" + col] | datos_20s["bloque_congelado"]
        reales = datos_20s[col].where(~marcadas)

        est = reales.groupby(datos_20s["date"]).agg(list(ESTADISTICOS) + ["count"])
        # Con menos de media hora de lecturas reales no nos fiamos de la hora
        est.loc[est["count"] < n_min, list(ESTADISTICOS)] = np.nan
        est = est[list(ESTADISTICOS)]
        est.columns = [f"{col}_{nombre}" for nombre in ESTADISTICOS.values()]
        partes.append(est)
    return pd.concat(partes, axis=1)


def dosificacion(df):
    """Dosis de reactivo por caudal de pulpa y proporción entre los dos reactivos,
    a partir de las medias limpias de la hora."""
    nuevas = pd.DataFrame(index=df.index)
    nuevas["amina_por_pulpa"] = df["Amina Flow_media"] / df["Ore Pulp Flow_media"]
    nuevas["almidon_por_pulpa"] = df["Starch Flow_media"] / df["Ore Pulp Flow_media"]
    nuevas["almidon_por_amina"] = df["Starch Flow_media"] / df["Amina Flow_media"]
    return nuevas


def medias_moviles(df, columnas, ventanas=VENTANAS):
    """Media de las últimas v horas (incluida la actual) de cada columna, dentro de
    cada tramo para no mezclar horas de los dos lados del hueco de marzo."""
    partes = []
    for v in ventanas:
        # Exigimos al menos la mitad de la ventana con datos (las horas sin
        # lecturas reales son NaN y rolling las ignora)
        movil = df.groupby("tramo")[columnas].transform(
            lambda s: s.rolling(v, min_periods=v // 2).mean())
        movil.columns = [f"{col}_movil_{v}h" for col in columnas]
        partes.append(movil)
    return pd.concat(partes, axis=1)


def ultimos_analisis(horario, k=K_ANALISIS, max_h=MAX_ANTIGUEDAD_H):
    """Los k últimos análisis reales de sílice conocidos en cada hora (el 1 es el más
    reciente) y las horas desde el último, dentro de cada tramo. Si el último tiene
    más de max_h horas, los análisis pasan a NaN y la antigüedad se limita a max_h."""
    nuevas = pd.DataFrame(index=horario.index)
    horas = horario.index.to_series()

    for _, grupo in horario.groupby("tramo"):
        reales = grupo[OBJETIVO].dropna()
        for j in range(1, k + 1):
            # En cada hora con análisis, el análisis real que va j-1 puestos antes; lo
            # arrastramos hasta el siguiente análisis y lo retrasamos lo que tarda el laboratorio
            valor = reales.shift(j - 1).reindex(grupo.index).ffill().shift(RETRASO_LAB_H)
            nuevas.loc[grupo.index, f"silice_analisis_{j}"] = valor

        hora_ultimo = horas[grupo.index].where(grupo[OBJETIVO].notna()).ffill().shift(RETRASO_LAB_H)
        nuevas.loc[grupo.index, "horas_desde_analisis"] = (
            (horas[grupo.index] - hora_ultimo).dt.total_seconds() / 3600)

    antiguo = nuevas["horas_desde_analisis"] > max_h
    nuevas.loc[antiguo, [f"silice_analisis_{j}" for j in range(1, k + 1)]] = np.nan
    nuevas["horas_desde_analisis"] = nuevas["horas_desde_analisis"].clip(upper=max_h)
    return nuevas


def construir_caracteristicas():
    """Matriz de características completa: la tabla horaria más todas las capas."""
    horario = prep.cargar_horario()
    datos_20s = prep.cargar_datos_20s()

    df = horario.join(alimentacion_vigente(horario))
    df = df.join(estadisticos_hora(datos_20s))
    df = df.join(dosificacion(df))
    df = df.join(medias_moviles(df, columnas_estadistico("media") + DOSIFICACION))
    df = df.join(ultimos_analisis(horario))
    return df


def cargar_caracteristicas(regenerar=False):
    """Matriz de características. Lee el parquet si existe; si no existe o
    regenerar=True, la construye y la guarda."""
    if CACHE.exists() and not regenerar:
        return pd.read_parquet(CACHE)

    df = construir_caracteristicas()
    df.to_parquet(CACHE)
    return df


# =============================================================================
# 2) Objetivo, partición y referencia
# =============================================================================

def objetivo_a_horizonte(df, h=0):
    """Sílice h horas después de cada fila, dentro de su tramo (NaN si no hay
    análisis real). Con h=0 es la sílice de la propia hora."""
    return df.groupby("tramo")[OBJETIVO].shift(-h)


def separar(df, inicio_eval, fin_eval, h=0):
    """Máscaras de entrenamiento y de evaluación para un corte. Miramos la hora del
    objetivo (t + h): entrenamos con los objetivos anteriores al corte y evaluamos
    con los del periodo, salvo las primeras MARGEN_H horas."""
    hora_objetivo = df.index + pd.Timedelta(hours=h)
    con_objetivo = objetivo_a_horizonte(df, h).notna()

    entrena = con_objetivo & (hora_objetivo < inicio_eval)
    evalua = (con_objetivo
              & (hora_objetivo >= inicio_eval + pd.Timedelta(hours=MARGEN_H))
              & (hora_objetivo < fin_eval))
    return entrena, evalua


def pliegues_validacion(df, h=0):
    """Los tres pliegues de validación (mayo, junio y julio), cada uno como un par
    de máscaras (entrenamiento, validación)."""
    pliegues = []
    for inicio, fin in zip(CORTES_VALIDACION[:-1], CORTES_VALIDACION[1:]):
        pliegues.append(separar(df, inicio, fin, h))
    return pliegues


def particion_test(df, h=0):
    """Máscaras de entrenamiento (marzo-julio) y de test (agosto-septiembre)."""
    return separar(df, INICIO_TEST, FIN_DATOS, h)


def ultimo_analisis(df):
    """Último análisis real de sílice conocido en cada hora: el de la hora anterior
    o, si no lo hay, el más reciente, siempre dentro del tramo."""
    return df.groupby("tramo")[OBJETIVO].transform(lambda s: s.ffill().shift(RETRASO_LAB_H))


def persistencia(df, h=0):
    """Referencia: predecir para t + h el último análisis conocido en t."""
    return ultimo_analisis(df)


# =============================================================================
# 3) Memoria de la sílice: estacionariedad y PACF
# =============================================================================

def rachas_reales(serie, hasta=INICIO_TEST, min_horas=72):
    """Tramos de horas seguidas con análisis real anteriores a 'hasta' y de al menos
    min_horas, como lista de series (sirven para el test ADF, que no admite huecos)."""
    serie = serie[serie.index < hasta]
    real = serie.notna()
    # Las horas seguidas comparten identificador hasta que cambia de real a no real.
    # La rejilla horaria es continua dentro de cada tramo, y el hueco de marzo corta la racha
    salto = serie.index.to_series().diff() != pd.Timedelta("1h")
    racha = (real.ne(real.shift()) | salto).cumsum()
    rachas = [s for _, s in serie[real].groupby(racha[real])]
    return [s for s in rachas if len(s) >= min_horas]


def pacf_horas_reales(df, k_max=12, hasta=INICIO_TEST):
    """PACF de la sílice calculada como regresión, solo con horas reales y sin rellenar
    nada: para cada k, regresión de y_t sobre y_(t-1)...y_(t-k) con las filas en las que
    todas son análisis reales (dentro de cada tramo). La PACF(k) es el coeficiente de y_(t-k)."""
    entrena = df.index < hasta
    retardos = pd.DataFrame({j: df.groupby("tramo")[OBJETIVO].shift(j) for j in range(k_max + 1)})
    filas = []
    for k in range(1, k_max + 1):
        datos = retardos.loc[entrena, list(range(k + 1))].dropna()
        X = np.column_stack([np.ones(len(datos))] + [datos[j] for j in range(1, k + 1)])
        coeficientes = np.linalg.lstsq(X, datos[0].to_numpy(), rcond=None)[0]
        filas.append({"k": k, "pacf": coeficientes[k], "filas": len(datos),
                      "banda": 1.96 / np.sqrt(len(datos))})
    return pd.DataFrame(filas).set_index("k")


def acf_pacf_horas_reales(df, k_max=12, hasta=INICIO_TEST):
    """Compara la ACF y la PACF del entrenamiento con la banda del notebook."""
    memoria = pacf_horas_reales(df, k_max, hasta)
    # Conservamos los huecos para que cada retardo corresponda a horas de reloj.
    silice = df.loc[df.index < hasta, OBJETIVO].asfreq("h")
    memoria["acf"] = [silice.autocorr(k) for k in memoria.index]
    return memoria


# =============================================================================
# 4) Evaluación de las capas con una vara de medir fija
# =============================================================================

def transformador_pca(grupos=GRUPOS_PCA, varianza=VARIANZA_PCA):
    """Paso de pipeline que sustituye cada grupo de columnas por las componentes
    principales que explican 'varianza' (rellenando y escalando antes), y deja pasar
    el resto de columnas tal cual. Se ajusta solo con los datos de entrenamiento."""
    pasos = []
    for nombre, columnas in grupos.items():
        pca = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            PCA(n_components=varianza, random_state=SEMILLA))
        pasos.append((nombre, pca, columnas))
    return ColumnTransformer(pasos, remainder="passthrough")


def modelos_vara(pca=False):
    """Los dos modelos fijos con los que comparamos las capas (no se ajustan). Con
    pca=True, los grupos de GRUPOS_PCA se resumen antes con transformador_pca()."""
    ridge = [SimpleImputer(strategy="median"), StandardScaler(), Ridge()]
    lightgbm = [LGBMRegressor(random_state=SEMILLA, verbose=-1)]
    if pca:
        ridge = [transformador_pca()] + ridge
        lightgbm = [transformador_pca()] + lightgbm
    return {"Ridge": make_pipeline(*ridge), "LightGBM": make_pipeline(*lightgbm)}


def errores(y, pred):
    """MAE y RMSE."""
    error = y - pred
    return {"MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean())}


def evaluar_capas(df, capas=CAPAS, h=0, pca=False):
    """Error de cada capa con cada modelo de la vara y de la persistencia, en cada
    pliegue de validación. 'capas' es un diccionario nombre -> lista de columnas, y
    con pca=True los modelos resumen antes los grupos de GRUPOS_PCA.
    Devuelve una tabla larga (una fila por combinación)."""
    y = objetivo_a_horizonte(df, h)
    pred_persistencia = persistencia(df, h)
    filas = []

    for n, (entrena, valida) in enumerate(pliegues_validacion(df, h), start=1):
        mes = MESES[df.index[valida].min().month]
        # La persistencia necesita un análisis anterior: evaluamos todos con las
        # mismas horas para que la comparación sea justa
        valida = valida & pred_persistencia.notna()
        filas.append({"capa": "Persistencia", "modelo": "Persistencia", "pliegue": n, "mes": mes,
                      **errores(y[valida], pred_persistencia[valida])})
        # Segunda referencia: predecir siempre la media del entrenamiento
        filas.append({"capa": "Media de entrenamiento", "modelo": "Media de entrenamiento",
                      "pliegue": n, "mes": mes, **errores(y[valida], y[entrena].mean())})

        for capa, columnas in capas.items():
            for nombre, modelo in modelos_vara(pca).items():
                modelo.fit(df.loc[entrena, columnas], y[entrena])
                pred = modelo.predict(df.loc[valida, columnas])
                filas.append({"capa": capa, "modelo": nombre, "pliegue": n, "mes": mes,
                              **errores(y[valida], pred)})
    return pd.DataFrame(filas)


# =============================================================================
# 5) Selección de características
# =============================================================================

def filtro_redundancia(df, columnas, umbral=0.95, hasta=INICIO_TEST):
    """Recorre las columnas en orden y se queda con cada una solo si su correlación
    (en valor absoluto, con el entrenamiento) con todas las ya elegidas es menor que
    el umbral. Devuelve las elegidas y un diccionario descartada -> con la que se parece."""
    correlacion = df.loc[df.index < hasta, columnas].corr().abs()
    elegidas, descartadas = [], {}
    for col in columnas:
        parecidas = correlacion.loc[col, elegidas]
        if (parecidas >= umbral).any():
            descartadas[col] = parecidas.idxmax()
        else:
            elegidas.append(col)
    return elegidas, descartadas


def importancia_permutacion(df, columnas, modelo="LightGBM", repeticiones=5, h=0):
    """Importancia por permutación en los pliegues de validación: cuánto sube el RMSE
    al desordenar cada columna. Devuelve la media y la desviación de los tres pliegues."""
    from sklearn.inspection import permutation_importance

    y = objetivo_a_horizonte(df, h)
    por_pliegue = []
    for entrena, valida in pliegues_validacion(df, h):
        valida = valida & persistencia(df, h).notna()
        m = modelos_vara()[modelo].fit(df.loc[entrena, columnas], y[entrena])
        resultado = permutation_importance(m, df.loc[valida, columnas], y[valida],
                                           scoring="neg_root_mean_squared_error",
                                           n_repeats=repeticiones, random_state=SEMILLA)
        por_pliegue.append(pd.Series(resultado.importances_mean, index=columnas))
    por_pliegue = pd.concat(por_pliegue, axis=1)
    return pd.DataFrame({"subida_rmse": por_pliegue.mean(axis=1),
                         "desviacion": por_pliegue.std(axis=1)}).sort_values("subida_rmse", ascending=False)


if __name__ == "__main__":
    df = cargar_caracteristicas(regenerar=True)
    print(f"caracteristicas.parquet: {df.shape[0]} filas x {df.shape[1]} columnas")
