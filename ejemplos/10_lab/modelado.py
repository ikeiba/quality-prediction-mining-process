"""
Laboratorio 10 - Proyecto de ejemplo: mantenimiento predictivo (Azure PdM)
Modelos y evaluación. Lo usan el panel y entrenar_y_publicar.py, para que
los dos entrenen y evalúen igual.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preparacion import CLASES, COMPONENTES

# Partición temporal: se entrena con el pasado y se evalúa con el futuro, como
# en producción. Entre los dos se deja un día sin usar, porque las etiquetas
# miran 24 h hacia delante y si no el entrenamiento «vería» fallos del test.
FIN_ENTRENAMIENTO = "2015-09-30"
INICIO_TEST = "2015-10-01"


def crear_modelo(nombre, max_depth=None, n_estimators=100, C=1.0, equilibrar=False):
    """Crea el clasificador elegido en el panel."""
    peso = "balanced" if equilibrar else None
    if nombre == "Random Forest":
        return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                      class_weight=peso, n_jobs=-1, random_state=42)
    if nombre == "Árbol de decisión":
        return DecisionTreeClassifier(max_depth=max_depth, class_weight=peso, random_state=42)
    return LogisticRegression(C=C, class_weight=peso, max_iter=2000)


def crear_pipeline(modelo, columnas):
    """
    Codifica 'model' (texto) en columnas 0/1, escala las numéricas y aplica el
    modelo. Se guarda en BentoML el pipeline entero: así la API recibe los datos
    tal cual y no hay que repetir el preprocesado en ningún sitio.
    """
    numericas = [c for c in columnas if c != "model"]
    pasos = [("num", StandardScaler(), numericas)]
    if "model" in columnas:
        pasos.append(("cat", OneHotEncoder(handle_unknown="ignore"), ["model"]))
    return Pipeline([("prep", ColumnTransformer(pasos)), ("clf", modelo)])


def particion_temporal(df):
    train = df[df["datetime"] < FIN_ENTRENAMIENTO]
    test = df[df["datetime"] >= INICIO_TEST]
    return train, test


def entrenar_y_evaluar(df, modelo, columnas):
    """Entrena con el periodo de entrenamiento y devuelve pipeline y métricas en test."""
    train, test = particion_temporal(df)
    pipe = crear_pipeline(modelo, columnas)
    pipe.fit(train[columnas], train["failure"])
    pred = pipe.predict(test[columnas])
    real = test["failure"]
    return {
        "pipeline": pipe,
        "columnas": columnas,
        # macro-F1: media de las 5 clases, cada componente pesa lo mismo que 'none'
        "macro_f1": f1_score(real, pred, labels=CLASES, average="macro", zero_division=0),
        # recall y precisión solo de las clases de fallo, que son las que importan
        "recall_fallos": recall_score(real, pred, labels=COMPONENTES, average="macro",
                                      zero_division=0),
        "precision_fallos": precision_score(real, pred, labels=COMPONENTES, average="macro",
                                            zero_division=0),
        "matriz": confusion_matrix(real, pred, labels=CLASES),
    }


def importancias(pipe):
    """Peso de cada variable en el modelo (None si el modelo no lo ofrece)."""
    clf = pipe.named_steps["clf"]
    nombres = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    if hasattr(clf, "feature_importances_"):
        return pd.Series(clf.feature_importances_, index=nombres).sort_values(ascending=False)
    if hasattr(clf, "coef_"):
        return pd.Series(abs(clf.coef_).mean(axis=0), index=nombres).sort_values(ascending=False)
    return None
