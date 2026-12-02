"""
Laboratorio 7 - Regresión RUL
Reproduce en local la celda del Colab que genera rf_top5_model.pkl y scaler_top5.pkl.

Usadlo si no tenéis los .pkl del Colab o si, al registrarlos, aparece el aviso
InconsistentVersionWarning (el .pkl se creó con otra versión de scikit-learn).
Así el modelo se entrena con la MISMA versión de scikit-learn con la que se va a servir.

Ejecutar con:  python entrenar_top5.py

La función entrenar() la reutiliza reentrenar.py (y la interfaz ui_simple.py).
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CARPETA = Path(__file__).resolve().parent
TRAIN_PATH = CARPETA / "train_FD001.txt"
TOP_5_FEATURES = ["s_11", "s_4", "s_12", "s_7", "s_9"]

# Nombres de las 26 columnas del dataset C-MAPSS (estándar NASA)
SETTINGS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSORES = [f"s_{i}" for i in range(1, 22)]
ALL_COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORES


def entrenar(n_estimators=100, max_depth=None):
    """Entrena scaler + Random Forest. Devuelve (modelo, scaler, métricas)."""
    # 1. Cargar los datos y calcular el RUL (ciclos que le quedan a cada motor)
    data = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None, names=ALL_COLUMNS)
    data["RUL"] = data.groupby("unit")["cycle"].transform("max") - data["cycle"]

    X = data[TOP_5_FEATURES]
    y = data["RUL"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 2. Ajustar el scaler SOLO con los datos de train
    scaler_top5 = StandardScaler()
    scaler_top5.fit(X_train)

    # 3. Entrenar el Random Forest con los datos escalados
    rf_top5 = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        max_features="sqrt", random_state=42,
    )
    rf_top5.fit(scaler_top5.transform(X_train), y_train)

    y_pred = rf_top5.predict(scaler_top5.transform(X_test))
    metricas = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }
    return rf_top5, scaler_top5, metricas


if __name__ == "__main__":
    rf_top5, scaler_top5, metricas = entrenar()
    print(f"RMSE: {metricas['rmse']:.2f} ciclos")
    print(f"R²:   {metricas['r2']:.3f}")

    # 4. Guardar AMBOS artefactos
    with open(CARPETA / "rf_top5_model.pkl", "wb") as f:
        pickle.dump(rf_top5, f)
    with open(CARPETA / "scaler_top5.pkl", "wb") as f:
        pickle.dump(scaler_top5, f)
    print("Guardados rf_top5_model.pkl y scaler_top5.pkl")
