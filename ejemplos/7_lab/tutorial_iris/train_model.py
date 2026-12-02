"""
Laboratorio 7 - Tutorial Iris
Entrena un clasificador de Iris y lo registra en el Model Store de BentoML.

Ejecutar con:  python train_model.py
Comprobar con: bentoml models list

La interfaz (ui.py) importa train_model() para reentrenar desde el navegador.
"""
from datetime import datetime

import bentoml
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

NOMBRE_MODELO = "flower_model_iris"   # nombre con el que se guarda en el Model Store


def train_model(n_estimators=100):
    # 1. Cargar el dataset y separar train / test
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 2. Entrenar y evaluar el modelo
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Modelo entrenado. Accuracy en test: {acc:.2f}")

    # 3. Guardar el modelo en el Model Store de BentoML.
    #    Cada ejecución crea una versión nueva; la más reciente es la ":latest".
    bento_model = bentoml.sklearn.save_model(
        NOMBRE_MODELO,
        model,
        metadata={
            "accuracy": acc,
            "n_estimators": n_estimators,
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": "iris",
            "clases": list(iris.target_names),
        },
    )
    print(f"Modelo guardado en el Model Store como: {bento_model.tag}")
    return str(bento_model.tag), acc


if __name__ == "__main__":
    train_model()
