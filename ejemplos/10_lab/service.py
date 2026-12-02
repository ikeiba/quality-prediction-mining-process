"""
Laboratorio 10 - Proyecto de ejemplo: mantenimiento predictivo (Azure PdM)
Servicio de BentoML: ¿qué probabilidad hay de que una máquina falle en las
próximas 24 h, y por qué componente?

Antes de lanzarlo tiene que haber un modelo guardado:
    python entrenar_y_publicar.py
Lanzar con:
    bentoml serve service:MantenimientoPredictivo
Documentación (Swagger) en http://localhost:3000

Endpoint:
    POST /predecir -> recibe una lista de registros (una máquina en un momento
                      dado, con sus características) y devuelve, por registro,
                      la probabilidad de cada clase y el componente más probable.
"""
from typing import Any

import bentoml
import pandas as pd
from bentoml.exceptions import InvalidArgument

# Registro real: máquina 1 el 16/10/2015 a las 09:00, 21 h antes de que fallara
# su componente 2. Aparece relleno en Swagger para probar a mano.
EJEMPLO = [{
    "voltmean_3h": 179.98, "rotatemean_3h": 386.89, "pressuremean_3h": 95.72,
    "vibrationmean_3h": 41.51, "voltsd_3h": 25.16, "rotatesd_3h": 71.12,
    "pressuresd_3h": 6.89, "vibrationsd_3h": 4.67, "voltmean_24h": 175.54,
    "rotatemean_24h": 375.71, "pressuremean_24h": 98.32, "vibrationmean_24h": 38.92,
    "voltsd_24h": 14.17, "rotatesd_24h": 51.7, "pressuresd_24h": 8.85,
    "vibrationsd_24h": 5.04, "error1count": 0.0, "error2count": 1.0,
    "error3count": 2.0, "error4count": 0.0, "error5count": 0.0,
    "comp1": 14.12, "comp2": 29.12, "comp3": 134.12, "comp4": 14.12,
    "model": "model3", "age": 18,
}]


@bentoml.service(resources={"cpu": "2"}, traffic={"timeout": 60})
class MantenimientoPredictivo:
    # Referencia a la última versión guardada (se resuelve al arrancar)
    modelo_ref = bentoml.models.BentoModel("pdm_clasificador:latest")

    def __init__(self):
        # Se carga el pipeline completo (preprocesado + modelo) y la lista de
        # columnas que se guardó en los metadatos
        modelo = bentoml.models.get(self.modelo_ref.tag)
        self.pipeline = bentoml.sklearn.load_model(modelo)
        self.columnas = modelo.info.metadata["columnas"]

    @bentoml.api
    def predecir(self, registros: list[dict[str, Any]] = EJEMPLO) -> list[dict[str, Any]]:
        datos = pd.DataFrame(registros)
        faltan = [c for c in self.columnas if c not in datos.columns]
        if faltan:
            raise InvalidArgument(f"Faltan columnas: {faltan}")

        # Probabilidad de cada clase: none, comp1, comp2, comp3, comp4
        proba = pd.DataFrame(self.pipeline.predict_proba(datos[self.columnas]),
                             columns=self.pipeline.classes_)
        componentes = [c for c in proba.columns if c != "none"]
        return [{
            **{f"prob_{c}": round(float(p[c]), 4) for c in proba.columns},
            "prob_fallo": round(1 - float(p["none"]), 4),   # fallo de cualquier componente
            "componente": str(p[componentes].idxmax()),     # el más probable si falla
        } for _, p in proba.iterrows()]
