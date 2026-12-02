"""
Laboratorio 7 - Tutorial Iris
Servicio de BentoML que expone el clasificador de Iris como una API REST.

Lanzar con:  bentoml serve service:IrisClassifier
(o simplemente "bentoml serve" desde esta carpeta)
Swagger en:  http://localhost:3000

Endpoints:
    POST /classify  -> predice la clase
    POST /version   -> qué versión del modelo se está sirviendo
    POST /recargar  -> carga la última versión del Model Store sin parar el servidor
"""
from typing import Annotated

import bentoml
import numpy as np
from bentoml.validators import Shape

NOMBRE_MODELO = "flower_model_iris"

# Ejemplo que aparecerá ya relleno en la interfaz de Swagger
EJEMPLO = [[5.1, 3.5, 1.4, 0.2]]


# Un servicio es una clase de Python decorada con @bentoml.service.
# En el decorador se configuran los recursos y el comportamiento del servidor.
@bentoml.service(
    resources={"cpu": "1"},      # recursos que necesita cada réplica del servicio
    traffic={"timeout": 10},     # segundos máximos por petición
)
class IrisClassifier:
    # Referencia al modelo del Model Store. Declararla aquí (a nivel de clase)
    # hace que BentoML sepa qué modelo usa el servicio y lo incluya al empaquetarlo.
    # Ojo: ":latest" se resuelve UNA vez, al arrancar el servidor.
    model_ref = bentoml.models.BentoModel(f"{NOMBRE_MODELO}:latest")

    def __init__(self):
        # Se ejecuta UNA vez al arrancar el servidor: aquí se carga el modelo en memoria
        self.classes = np.array(["setosa", "versicolor", "virginica"])
        self._cargar(self.model_ref.tag)

    def _cargar(self, tag):
        """Carga en memoria una versión concreta del modelo y apunta cuál es."""
        self.model = bentoml.sklearn.load_model(tag)
        self.version_actual = str(tag)
        print(f"Modelo de Iris cargado: {self.version_actual}")

    # Cada método decorado con @bentoml.api es un endpoint: POST /classify
    # Los tipos de los argumentos (type hints) definen qué datos acepta la API.
    # Shape((-1, 4)) obliga a que lleguen filas de exactamente 4 valores.
    @bentoml.api
    def classify(
        self,
        input_series: Annotated[np.ndarray, Shape((-1, 4))] = EJEMPLO,
    ) -> list[str]:
        prediction = self.model.predict(input_series)
        return self.classes[prediction].tolist()

    # POST /version: qué versión del modelo está en memoria ahora mismo
    @bentoml.api
    def version(self) -> dict:
        return {"version": self.version_actual}

    # POST /recargar: recarga en caliente. Vuelve a preguntar al Model Store cuál es
    # la ":latest" y, si es distinta de la que hay en memoria, la carga.
    # Solo tiene sentido con "bentoml serve" en local, donde el servidor y el
    # entrenamiento comparten el mismo Model Store.
    @bentoml.api
    def recargar(self) -> dict:
        ultimo = bentoml.models.get(f"{NOMBRE_MODELO}:latest")
        cambiado = str(ultimo.tag) != self.version_actual
        if cambiado:
            self._cargar(ultimo.tag)
        return {
            "version": self.version_actual,
            "cambiado": cambiado,
            "metadata": dict(ultimo.info.metadata),
        }
