"""Servicio local para estimar la sílice del concentrado en la hora actual.

Desde la raíz: uv run bentoml serve service:SensorSilice --working-dir bentoml --host 127.0.0.1 --port 3001
Probamos POST /predecir en la documentación de http://127.0.0.1:3001.
"""

import bentoml
import pandas as pd
from pydantic import FiniteFloat


@bentoml.service
class SensorSilice:
    # Resolvemos la versión guardada por el script de entrenamiento de David.
    modelo_ref = bentoml.models.BentoModel("silice_regresion:latest")

    def __init__(self):
        referencia = self.modelo_ref
        self.modelo = bentoml.sklearn.load_model(referencia)
        self.columnas = referencia.info.metadata["columnas"]
        self.corte_alarma = referencia.info.metadata["corte_alarma"]

    @bentoml.api
    def predecir(
        self,
        silice_analisis_1: FiniteFloat | None,
        silice_analisis_2: FiniteFloat | None,
        silice_analisis_3: FiniteFloat | None,
        horas_desde_analisis: FiniteFloat | None,
    ) -> dict:
        """Estima el porcentaje de sílice y avisa si supera el corte de alarma."""
        # Usamos las columnas del entrenamiento. El pipeline rellena los valores ausentes.
        datos = pd.DataFrame([{
            "silice_analisis_1": silice_analisis_1,
            "silice_analisis_2": silice_analisis_2,
            "silice_analisis_3": silice_analisis_3,
            "horas_desde_analisis": horas_desde_analisis,
        }], columns=self.columnas, dtype=float)
        prediccion = float(self.modelo.predict(datos)[0])
        return {"silice_predicha": prediccion, "alarma": prediccion > self.corte_alarma}
