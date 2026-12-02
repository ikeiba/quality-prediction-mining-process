"""
Laboratorio 7 - Regresión RUL
Reentrena el modelo y lo registra directamente en el Model Store, sin pasar por
los .pkl: hace en un paso lo que entrenar_top5.py + save_model.py + save_scaler.py.

Ejecutar con:  python reentrenar.py
Después, para que un servidor ya arrancado use la versión nueva:
    curl -X POST http://localhost:3000/recargar -H "Content-Type: application/json" -d "{}"

La interfaz ui_simple.py usa la función reentrenar_y_registrar() desde su barra lateral.
"""
from datetime import datetime

import bentoml

from entrenar_top5 import TOP_5_FEATURES, entrenar

MODEL_NAME = "rul_regression_model"
SCALER_NAME = "rul_scaler_top5"


def reentrenar_y_registrar(n_estimators=100, max_depth=None):
    """Entrena modelo + scaler y guarda los dos en el Model Store como versión nueva."""
    modelo, scaler, metricas = entrenar(n_estimators=n_estimators, max_depth=max_depth)
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # El scaler se guarda primero: el servicio recarga los dos a la vez, pero así
    # nunca hay un modelo nuevo registrado sin su scaler correspondiente.
    bento_scaler = bentoml.sklearn.save_model(
        SCALER_NAME,
        scaler,
        metadata={"feature_names": list(scaler.feature_names_in_), "trained_at": fecha},
    )
    bento_model = bentoml.sklearn.save_model(
        MODEL_NAME,
        modelo,
        metadata={
            "model_type": "RandomForestRegressor",
            "feature_names": TOP_5_FEATURES,
            "n_estimators": n_estimators,
            "max_depth": max_depth if max_depth is not None else "sin límite",
            "rmse": round(metricas["rmse"], 2),
            "r2": round(metricas["r2"], 3),
            "scaler": str(bento_scaler.tag),   # con qué scaler va emparejado
            "trained_at": fecha,
        },
    )
    return str(bento_model.tag), str(bento_scaler.tag), metricas


if __name__ == "__main__":
    tag_modelo, tag_scaler, metricas = reentrenar_y_registrar()
    print(f"RMSE: {metricas['rmse']:.2f} ciclos   R²: {metricas['r2']:.3f}")
    print(f"Modelo guardado en BentoML: {tag_modelo}")
    print(f"Scaler guardado en BentoML: {tag_scaler}")
