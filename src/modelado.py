"""
Modelos de la sílice del concentrado.

Recoge en funciones los pasos de la sección 4 del notebook, para que los usen la
app de Streamlit y el servicio de BentoML:

  1. Regresión: los modelos candidatos, la búsqueda de hiperparámetros con los
     pliegues de validación de la parte 3 y la evaluación final en el test.
  2. Alarma: convertir la predicción en un aviso de sílice alta y elegir el corte.
  3. Modos de operación: agrupar las horas por sus sensores con HDBSCAN.

Los modelos usan las columnas recomendadas por la ingeniería de características
(fe.SELECCION_RECOMENDADA). El mejor modelo y sus hiperparámetros, elegidos en
el notebook, están en MEJOR_MODELO y MEJORES_PARAMETROS.

Para volver a entrenar el modelo final, guardarlo en BentoML y regenerar los
modos de operación:
    uv run python src/modelado.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix, fbeta_score, precision_score, r2_score, recall_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src import preparacion as prep
from src import caracteristicas as fe

SEMILLA = 42
OBJETIVO = prep.OBJETIVO

# Entradas: los tres últimos análisis reales y las horas desde el último (parte 3)
COLUMNAS = fe.SELECCION_RECOMENDADA
# Solo para el experimento del objetivo 3: el hierro sale del mismo análisis que la sílice
HIERRO = "% Iron Concentrate"

HORIZONTES = [0, 1, 2, 3, 6, 12, 24]

# --- Modelos candidatos y sus rejillas de hiperparámetros ---
MODELOS = ["Ridge", "SVR", "XGBoost", "LightGBM"]

REJILLAS = {
    "Ridge": {"ridge__alpha": [0.01, 0.1, 1, 10, 100]},
    "SVR": {"svr__C": [0.1, 1, 10], "svr__epsilon": [0.1, 0.2, 0.3, 0.5]},
    "XGBoost": {"xgbregressor__n_estimators": [50, 100, 300],
                "xgbregressor__max_depth": [2, 3, 5],
                "xgbregressor__learning_rate": [0.03, 0.1]},
    "LightGBM": {"lgbmregressor__n_estimators": [50, 100, 300],
                 "lgbmregressor__num_leaves": [4, 8, 31],
                 "lgbmregressor__learning_rate": [0.03, 0.1]},
}

# Resultado de la comparación del apartado 4.1: el menor RMSE medio en validación
MEJOR_MODELO = "SVR"
MEJORES_PARAMETROS = {"svr__C": 1, "svr__epsilon": 0.3}

# --- Alarma ---
UMBRAL_ALARMA = 3.0                                   # % de sílice a partir del que avisamos
CORTES = np.round(np.arange(1.8, 3.01, 0.1), 2)      # cortes de la predicción que probamos
# Resultado del apartado 4.5: el corte con mayor F2 en validación
CORTE_ALARMA = 2.2

# --- Modos de operación ---
COLUMNAS_MODOS = fe.columnas_estadistico("media")    # las 17 medias limpias de los sensores
MIN_SENSORES_MODOS = 0.8                             # fracción mínima de sensores con dato
# Resultado del apartado 4.6: un modo tiene al menos 96 horas (4 días de operación)
TAMANO_MIN_MODO = 96
MIN_MUESTRAS_MODO = 5
CACHE_MODOS = prep.PROCESADOS / "modos_operacion.parquet"

NOMBRE_BENTO = "silice_regresion"


# =============================================================================
# 1) Regresión
# =============================================================================

def crear_modelo(nombre):
    """Pipeline de un modelo candidato. Los lineales y el SVR necesitan rellenar
    los NaN y escalar; los árboles tratan los NaN por su cuenta."""
    if nombre == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
    if nombre == "SVR":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR())
    if nombre == "XGBoost":
        return make_pipeline(XGBRegressor(random_state=SEMILLA, n_jobs=1))
    if nombre == "LightGBM":
        return make_pipeline(LGBMRegressor(random_state=SEMILLA, verbose=-1))
    raise ValueError(f"Modelo desconocido: {nombre}")


def errores(y, pred):
    """MAE, RMSE y R²."""
    return {**fe.errores(y, pred), "R2": r2_score(y, pred)}


def validar(df, modelo, columnas=COLUMNAS, h=0):
    """Entrena el modelo en cada pliegue de validación. Devuelve los errores de cada
    pliegue y las predicciones de validación de los tres juntas."""
    y = fe.objetivo_a_horizonte(df, h)
    ref = fe.persistencia(df, h)
    filas, predicciones = [], []
    for n, (entrena, valida) in enumerate(fe.pliegues_validacion(df, h), start=1):
        # Evaluamos en las mismas horas que la persistencia, para que la comparación sea justa
        valida = valida & ref.notna()
        modelo.fit(df.loc[entrena, columnas], y[entrena])
        pred = pd.Series(modelo.predict(df.loc[valida, columnas]), index=df.index[valida])
        filas.append({"pliegue": n, "mes": fe.MESES[pred.index.min().month], **errores(y[valida], pred)})
        predicciones.append(pred)
    return pd.DataFrame(filas), pd.concat(predicciones)


def buscar_hiperparametros(df, nombre, columnas=COLUMNAS, h=0):
    """Prueba cada combinación de la rejilla del modelo en los tres pliegues y las
    ordena por el RMSE medio."""
    filas = []
    for parametros in ParameterGrid(REJILLAS[nombre]):
        modelo = crear_modelo(nombre).set_params(**parametros)
        por_pliegue, _ = validar(df, modelo, columnas, h)
        filas.append({"parametros": parametros, "MAE": por_pliegue["MAE"].mean(),
                      "RMSE": por_pliegue["RMSE"].mean()})
    return pd.DataFrame(filas).sort_values("RMSE").reset_index(drop=True)


def referencias_validacion(df, h=0):
    """Errores de la persistencia y de la media del entrenamiento en cada pliegue."""
    tabla = fe.evaluar_capas(df, capas={}, h=h)
    return tabla.drop(columns="capa")


def entrenar_final(df, nombre=MEJOR_MODELO, parametros=MEJORES_PARAMETROS, columnas=COLUMNAS, h=0):
    """Entrena el modelo con todo el entrenamiento (marzo-julio)."""
    entrena, _ = fe.particion_test(df, h)
    y = fe.objetivo_a_horizonte(df, h)
    modelo = crear_modelo(nombre).set_params(**parametros)
    return modelo.fit(df.loc[entrena, columnas], y[entrena])


def evaluar_test(df, modelo, columnas=COLUMNAS, h=0):
    """Errores del modelo y de las dos referencias en el test (agosto-septiembre),
    todos en las mismas horas. Devuelve la tabla y la serie real y predicha."""
    entrena, test = fe.particion_test(df, h)
    y = fe.objetivo_a_horizonte(df, h)
    ref = fe.persistencia(df, h)
    test = test & ref.notna()

    pred = pd.Series(modelo.predict(df.loc[test, columnas]), index=df.index[test])
    tabla = pd.DataFrame({
        "Modelo": errores(y[test], pred),
        "Persistencia": errores(y[test], ref[test]),
        "Media de entrenamiento": errores(y[test], pd.Series(y[entrena].mean(), index=pred.index)),
    }).T
    return tabla, pd.DataFrame({"real": y[test], "prediccion": pred, "persistencia": ref[test]})


def curva_horizonte(df, nombre=MEJOR_MODELO, parametros=MEJORES_PARAMETROS, columnas=COLUMNAS,
                    horizontes=HORIZONTES):
    """RMSE y MAE en el test del modelo y de las referencias para cada horizonte h.
    Para cada h se vuelve a entrenar el modelo con el objetivo desplazado."""
    filas = []
    for h in horizontes:
        modelo = entrenar_final(df, nombre, parametros, columnas, h)
        tabla, _ = evaluar_test(df, modelo, columnas, h)
        for referencia, fila in tabla.iterrows():
            filas.append({"h": h, "método": referencia, **fila.to_dict()})
    return pd.DataFrame(filas)


# =============================================================================
# 2) Alarma de sílice alta
# =============================================================================

def metricas_alarma(y, alarma, umbral=UMBRAL_ALARMA):
    """Recall, precisión, F1 y F2 de una alarma frente a la sílice real por encima del umbral."""
    real = y > umbral
    return {"recall": recall_score(real, alarma, zero_division=0),
            "precision": precision_score(real, alarma, zero_division=0),
            "F1": fbeta_score(real, alarma, beta=1, zero_division=0),
            "F2": fbeta_score(real, alarma, beta=2, zero_division=0),
            "% horas con alarma": 100 * np.mean(alarma)}


def tabla_cortes(y, pred, cortes=CORTES, umbral=UMBRAL_ALARMA):
    """Métricas de la alarma 'pred > corte' para cada corte."""
    filas = [{"corte": c, **metricas_alarma(y, pred > c, umbral)} for c in cortes]
    return pd.DataFrame(filas).set_index("corte")


def elegir_corte(tabla):
    """El corte con mayor F2 (pesa el recall el doble que la precisión)."""
    return tabla["F2"].idxmax()


def matriz_confusion(y, alarma, umbral=UMBRAL_ALARMA):
    """Matriz de confusión de la alarma con nombres legibles."""
    matriz = confusion_matrix(y > umbral, alarma, labels=[False, True])
    return pd.DataFrame(matriz, index=["Real ≤ umbral", "Real > umbral"],
                        columns=["Sin alarma", "Alarma"])


# =============================================================================
# 3) Modos de operación (no supervisado)
# =============================================================================

def datos_modos(df, columnas=COLUMNAS_MODOS, min_sensores=MIN_SENSORES_MODOS):
    """Medias limpias de los sensores en las horas con datos suficientes (quitamos
    los cortes del sistema, en los que casi todos los sensores están sin medir)."""
    datos = df[columnas]
    return datos[datos.notna().mean(axis=1) >= min_sensores]


def preparar_modos(datos):
    """Rellena, escala y resume con PCA (90 % de la varianza) las medias de los
    sensores: HDBSCAN mide densidades, que con muchas columnas redundantes se diluyen."""
    preparar = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             PCA(n_components=fe.VARIANZA_PCA, random_state=SEMILLA))
    return preparar.fit_transform(datos)


def agrupar_modos(Z, index, tamano_min=TAMANO_MIN_MODO, min_muestras=MIN_MUESTRAS_MODO):
    """Agrupa las horas con HDBSCAN. Devuelve el modo de cada hora
    (-1 = ruido: horas que no encajan en ningún modo)."""
    etiquetas = HDBSCAN(min_cluster_size=tamano_min, min_samples=min_muestras, copy=True).fit_predict(Z)
    return pd.Series(etiquetas, index=index, name="modo")


def perfil_modos(df, modos, columnas=COLUMNAS_MODOS, umbral=UMBRAL_ALARMA):
    """Media de cada sensor en cada modo, con el número de horas y la sílice."""
    tabla = df.loc[modos.index, columnas].groupby(modos).mean()
    silice = df.loc[modos.index, OBJETIVO].groupby(modos)
    tabla.insert(0, "horas", modos.value_counts().sort_index())
    tabla.insert(1, "sílice media", silice.mean())
    tabla.insert(2, f"% horas > {umbral:g} %", 100 * silice.apply(lambda s: (s.dropna() > umbral).mean()))
    return tabla


def cargar_modos(regenerar=False):
    """Modo de operación de cada hora. Lee el parquet si existe; si no existe o
    regenerar=True, lo calcula y lo guarda."""
    if CACHE_MODOS.exists() and not regenerar:
        return pd.read_parquet(CACHE_MODOS)["modo"]
    datos = datos_modos(fe.cargar_caracteristicas())
    modos = agrupar_modos(preparar_modos(datos), datos.index)
    modos.to_frame().to_parquet(CACHE_MODOS)
    return modos


# =============================================================================
# 4) Guardado del modelo para BentoML
# =============================================================================

def guardar_bentoml(modelo, nombre=MEJOR_MODELO, parametros=MEJORES_PARAMETROS,
                    columnas=COLUMNAS, metricas_test=None, corte_alarma=CORTE_ALARMA):
    """Guarda el pipeline completo en el almacén local de BentoML, con las columnas
    de entrada y lo necesario para usarlo en los metadatos."""
    import bentoml

    metadatos = {"modelo": nombre, "parametros": {k: str(v) for k, v in parametros.items()},
                 "columnas": list(columnas), "horizonte_h": 0,
                 "umbral_alarma": UMBRAL_ALARMA, "corte_alarma": float(corte_alarma)}
    if metricas_test is not None:
        metadatos["test"] = {k: float(v) for k, v in metricas_test.items()}
    return bentoml.sklearn.save_model(NOMBRE_BENTO, modelo, metadata=metadatos)


if __name__ == "__main__":
    df = fe.cargar_caracteristicas()
    modelo = entrenar_final(df)
    tabla, _ = evaluar_test(df, modelo)
    print(tabla.round(3))
    print("Guardado en BentoML:", guardar_bentoml(modelo, metricas_test=tabla.loc["Modelo"]).tag)
    modos = cargar_modos(regenerar=True)
    print("modos_operacion.parquet:", modos.value_counts().sort_index().to_dict())
