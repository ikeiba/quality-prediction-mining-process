"""
Laboratorio 7 - Regresión RUL
Registra el scaler scaler_top5.pkl en el Model Store de BentoML.

Ejecutar con:  python save_scaler.py
"""
import pickle
from pathlib import Path

import bentoml

CARPETA = Path(__file__).resolve().parent
SCALER_PATH = CARPETA / "scaler_top5.pkl"
SCALER_NAME = "rul_scaler_top5"

if not SCALER_PATH.exists():
    print(f"Error: no se encuentra '{SCALER_PATH}'")
else:
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    # El StandardScaler también es un objeto de scikit-learn, así que se guarda
    # igual que el modelo. Al cargarlo en el servicio recuperamos el objeto tal cual,
    # con su método .transform() disponible.
    bento_scaler = bentoml.sklearn.save_model(
        SCALER_NAME,
        scaler,
        metadata={"feature_names": list(scaler.feature_names_in_)},
    )
    print(f"Scaler guardado en BentoML: {bento_scaler.tag}")
