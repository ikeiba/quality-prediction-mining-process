"""
Laboratorio 7 - Regresión RUL
Registra el modelo rf_top5_model.pkl en el Model Store de BentoML.

Ejecutar con:  python save_model.py
"""
import pickle
from pathlib import Path

import bentoml

# --- Configuración ---
CARPETA = Path(__file__).resolve().parent
MODEL_PATH = CARPETA / "rf_top5_model.pkl"
MODEL_NAME = "rul_regression_model"          # nombre que tendrá en BentoML
TOP_5_FEATURES = ["s_11", "s_4", "s_12", "s_7", "s_9"]
# ---------------------

if not MODEL_PATH.exists():
    print(f"Error: no se encuentra el modelo en '{MODEL_PATH}'")
    print("Descargad el .pkl de vuestro Colab o generadlo con: python entrenar_top5.py")
else:
    # 1. Cargar el modelo .pkl desde el disco
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    # 2. Guardarlo en el Model Store de BentoML, junto con sus metadatos.
    #    El orden de las features importa: es el orden en que el modelo espera las columnas.
    bento_model = bentoml.sklearn.save_model(
        MODEL_NAME,
        model,
        metadata={
            "model_type": "RandomForestRegressor",
            "feature_names": TOP_5_FEATURES,
        },
    )
    print(f"Modelo guardado en BentoML: {bento_model.tag}")
