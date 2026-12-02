"""
Laboratorio 10 - Proyecto de ejemplo: mantenimiento predictivo (Azure PdM)
Entrena el modelo y lo guarda en el Model Store de BentoML.

Hay que ejecutarlo antes de lanzar el servicio (si no, el servicio no tiene
ningún modelo que cargar). Para publicar otro modelo, cambiad la configuración
de abajo, volved a ejecutarlo y reiniciad el servicio.

Uso:  python entrenar_y_publicar.py
"""
import bentoml

import modelado as m
from preparacion import GRUPOS, cargar_caracteristicas, cargar_crudos, etiquetar

# --- Configuración: la del Colab (Random Forest de 100 árboles, todas las variables)
MODELO = m.crear_modelo("Random Forest", n_estimators=100)
COLUMNAS = [c for grupo in GRUPOS.values() for c in grupo]
NOMBRE_EN_BENTOML = "pdm_clasificador"

if __name__ == "__main__":
    print("1/3 Preparando características...")
    feat = cargar_caracteristicas()
    failures = cargar_crudos()[3]
    df = etiquetar(feat, failures, horizonte_h=24)

    print("2/3 Entrenando y evaluando con partición temporal...")
    res = m.entrenar_y_evaluar(df, MODELO, COLUMNAS)
    print(f"    macro-F1 {res['macro_f1']:.3f} · recall de fallos {res['recall_fallos']:.3f}"
          f" · precisión de fallos {res['precision_fallos']:.3f}")

    print("3/3 Guardando en BentoML...")
    guardado = bentoml.sklearn.save_model(
        NOMBRE_EN_BENTOML,
        res["pipeline"],
        signatures={"predict_proba": {"batchable": False}},
        # Los metadatos viajan con el modelo: la API sabe qué columnas esperar
        metadata={"columnas": COLUMNAS, "macro_f1": round(float(res["macro_f1"]), 4)},
    )
    print(f"    Guardado como {guardado.tag}")
    print("Ya podéis lanzar el servicio:  bentoml serve service:MantenimientoPredictivo")
