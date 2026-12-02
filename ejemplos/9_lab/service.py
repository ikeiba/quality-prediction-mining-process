"""
Laboratorio 7 - Regresión RUL
Servicio de BentoML con el pipeline de inferencia completo:
    datos crudos -> escalar (scaler) -> predecir (Random Forest)

Lanzar con:  bentoml serve service:RULPredictor
(o simplemente "bentoml serve" desde esta carpeta)
Swagger en:  http://localhost:3000

Endpoints:
    POST /predict_rul -> predice el RUL
    POST /version     -> qué versiones de modelo y scaler se están sirviendo
    POST /recargar    -> carga las últimas versiones del Model Store sin parar el servidor
"""
from typing import Annotated

import bentoml
import numpy as np
import pandas as pd
from bentoml.validators import Shape

MODEL_NAME = "rul_regression_model"
SCALER_NAME = "rul_scaler_top5"

# Ejemplo (datos en bruto) que aparecerá relleno en Swagger.
# Orden de las columnas: s_11, s_4, s_12, s_7, s_9
EJEMPLO = [[47.20, 1398.21, 521.72, 553.90, 9050.17]]


@bentoml.service(
    resources={"cpu": "1"},
    traffic={"timeout": 30},
)
class RULPredictor:
    # 1. Referencias a los DOS artefactos del Model Store
    #    (":latest" se resuelve UNA vez, al arrancar el servidor)
    modelo_ref = bentoml.models.BentoModel(f"{MODEL_NAME}:latest")
    scaler_ref = bentoml.models.BentoModel(f"{SCALER_NAME}:latest")

    def __init__(self):
        # 2. Cargar ambos objetos en memoria al arrancar el servidor.
        #    Son objetos normales de scikit-learn: el modelo tiene .predict()
        #    y el scaler tiene .transform(). No hace falta ninguna clase intermedia.
        self._cargar(self.modelo_ref.tag, self.scaler_ref.tag)

    def _cargar(self, tag_modelo, tag_scaler):
        """Carga modelo y scaler JUNTOS: nunca debe quedar uno nuevo con el otro viejo."""
        modelo = bentoml.sklearn.load_model(tag_modelo)
        scaler = bentoml.sklearn.load_model(tag_scaler)
        # Se sustituyen a la vez, cuando los dos ya están cargados
        self.modelo, self.scaler = modelo, scaler
        self.versiones = {"modelo": str(tag_modelo), "scaler": str(tag_scaler)}

        # El scaler recuerda las columnas con las que se ajustó
        self.features = list(self.scaler.feature_names_in_)
        print(f"Cargados {self.versiones}. Features: {self.features}")

    # 3. Endpoint POST /predict_rul con el pipeline completo
    @bentoml.api
    def predict_rul(
        self,
        input_data: Annotated[np.ndarray, Shape((-1, 5))] = EJEMPLO,
    ) -> np.ndarray:
        # PASO 1: escalar. Con nombres de columna, el scaler comprueba
        # que llegan las mismas columnas que en el entrenamiento.
        datos = pd.DataFrame(input_data, columns=self.features)
        datos_escalados = self.scaler.transform(datos)

        # PASO 2: predecir con los datos ya escalados
        return self.modelo.predict(datos_escalados)

    # 4. POST /version: qué versiones están en memoria ahora mismo
    @bentoml.api
    def version(self) -> dict:
        return self.versiones

    # 5. POST /recargar: recarga en caliente. Pregunta al Model Store cuáles son las
    #    ":latest" y, si alguna ha cambiado, carga las dos. Solo tiene sentido con
    #    "bentoml serve" en local, donde el servidor y el entrenamiento comparten
    #    el mismo Model Store.
    @bentoml.api
    def recargar(self) -> dict:
        ultimo_modelo = bentoml.models.get(f"{MODEL_NAME}:latest")
        ultimo_scaler = bentoml.models.get(f"{SCALER_NAME}:latest")
        nuevas = {"modelo": str(ultimo_modelo.tag),
                  "scaler": str(ultimo_scaler.tag)}
        cambiado = nuevas != self.versiones
        if cambiado:
            self._cargar(ultimo_modelo.tag, ultimo_scaler.tag)
        return {
            **self.versiones,
            "cambiado": cambiado,
            "metadata": dict(ultimo_modelo.info.metadata),
        }
