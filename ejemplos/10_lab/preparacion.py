"""
Laboratorio 10 - Proyecto de ejemplo: mantenimiento predictivo (Azure PdM)
Preparación de datos e ingeniería de características.

Es el MISMO flujo del Colab del Lab 10, pasado a funciones para que lo usen
el panel de Streamlit y el script de entrenamiento. Cambios respecto al Colab:

  - pandas 3: '3H' pasa a '3h' y fillna(method=...) ya no existe (ffill/bfill).
  - Fecha del último cambio de componente: el ffill se hace POR MÁQUINA.
    En el Colab se hacía sobre toda la tabla seguida, y una máquina podía
    heredar la fecha de la anterior.
  - Etiquetado: el bfill también se hace por máquina, y el horizonte (24 h en
    el Colab) es un parámetro.

Se puede ejecutar suelto para generar la caché:  python preparacion.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

CARPETA = Path(__file__).resolve().parent
DATOS = CARPETA / "datos"
CACHE = DATOS / "caracteristicas.parquet"

COMPONENTES = ["comp1", "comp2", "comp3", "comp4"]
CLASES = ["none"] + COMPONENTES
SENSORES = ["volt", "rotate", "pressure", "vibration"]
ERRORES = [f"error{i}" for i in range(1, 6)]

# Grupos de características: el panel deja elegir cuáles usar
GRUPOS = {
    "Telemetría 3 h (media)": [f"{s}mean_3h" for s in SENSORES],
    "Telemetría 3 h (desv.)": [f"{s}sd_3h" for s in SENSORES],
    "Telemetría 24 h (media)": [f"{s}mean_24h" for s in SENSORES],
    "Telemetría 24 h (desv.)": [f"{s}sd_24h" for s in SENSORES],
    "Errores últimas 24 h": [f"{e}count" for e in ERRORES],
    "Días desde cambio de componente": COMPONENTES,
    "Máquina (modelo y edad)": ["model", "age"],
}


def cargar_crudos():
    """Lee los cinco CSV de Azure PdM y convierte fechas y categorías."""
    telemetry = pd.read_csv(DATOS / "PdM_telemetry.csv")
    errors = pd.read_csv(DATOS / "PdM_errors.csv")
    maint = pd.read_csv(DATOS / "PdM_maint.csv")
    failures = pd.read_csv(DATOS / "PdM_failures.csv")
    machines = pd.read_csv(DATOS / "PdM_machines.csv")

    for df in (telemetry, errors, maint, failures):
        df["datetime"] = pd.to_datetime(df["datetime"], format="%Y-%m-%d %H:%M:%S")
    errors["errorID"] = errors["errorID"].astype("category")
    maint["comp"] = maint["comp"].astype("category")
    failures["failure"] = failures["failure"].astype("category")
    machines["model"] = machines["model"].astype("category")
    return telemetry, errors, maint, failures, machines


def _ventanas_telemetria(telemetry):
    """Media y desviación en ventanas de 3 h y de 24 h (igual que el Colab)."""
    def pivot(col):
        return pd.pivot_table(telemetry, index="datetime", columns="machineID", values=col)

    partes = {}
    for nombre, f in [("mean_3h", lambda p: p.resample("3h", closed="left", label="right").mean()),
                      ("sd_3h", lambda p: p.resample("3h", closed="left", label="right").std())]:
        df = pd.concat([f(pivot(c)).unstack() for c in SENSORES], axis=1)
        df.columns = [c + nombre for c in SENSORES]
        partes[nombre] = df.reset_index()

    for nombre, f in [("mean_24h", lambda p: p.rolling(window=24).mean().resample("3h").first()),
                      ("sd_24h", lambda p: p.rolling(window=24).std().resample("3h").first())]:
        df = pd.concat([f(pivot(c)).unstack() for c in SENSORES], axis=1)
        df.columns = [c + nombre for c in SENSORES]
        df = df.reset_index()
        partes[nombre] = df.dropna(subset=[SENSORES[0] + nombre])

    # Mismo ensamblado que el Colab: concat por columnas sobre el índice
    return pd.concat([partes["mean_3h"],
                      partes["sd_3h"].iloc[:, 2:6],
                      partes["mean_24h"].iloc[:, 2:6],
                      partes["sd_24h"].iloc[:, 2:6]], axis=1).dropna()


def _conteo_errores(telemetry, errors):
    """Número de errores de cada tipo en las últimas 24 h, cada 3 h."""
    cuenta = pd.get_dummies(errors.set_index("datetime")).reset_index()
    cuenta.columns = ["datetime", "machineID"] + ERRORES
    cuenta = cuenta.groupby(["machineID", "datetime"]).sum().reset_index()
    cuenta = telemetry[["datetime", "machineID"]].merge(
        cuenta, on=["machineID", "datetime"], how="left").fillna(0.0)

    temp = []
    for col in ERRORES:
        temp.append(pd.pivot_table(cuenta, index="datetime", columns="machineID", values=col)
                    .rolling(window=24).sum().resample("3h").first().unstack())
    cuenta = pd.concat(temp, axis=1)
    cuenta.columns = [c + "count" for c in ERRORES]
    return cuenta.reset_index().dropna()


def _dias_desde_cambio(telemetry, maint):
    """Días desde la última sustitución de cada componente."""
    rep = pd.get_dummies(maint.set_index("datetime")).reset_index()
    rep.columns = ["datetime", "machineID"] + COMPONENTES
    rep = rep.groupby(["machineID", "datetime"]).sum().reset_index()
    rep = telemetry[["datetime", "machineID"]].merge(
        rep, on=["datetime", "machineID"], how="outer").fillna(0)
    rep = rep.sort_values(["machineID", "datetime"]).reset_index(drop=True)

    for comp in COMPONENTES:
        # Fecha del cambio en las filas donde hubo cambio, vacío en el resto...
        fecha = rep["datetime"].where(rep[comp] >= 1)
        # ...y se arrastra hacia delante DENTRO de cada máquina
        rep[comp] = fecha.groupby(rep["machineID"]).ffill()

    rep = rep.loc[rep["datetime"] > pd.Timestamp("2015-01-01")].copy()
    for comp in COMPONENTES:
        rep[comp] = (rep["datetime"] - rep[comp]) / np.timedelta64(1, "D")
    return rep


def construir_caracteristicas():
    """Matriz de características completa, sin etiquetar (una fila por máquina cada 3 h)."""
    telemetry, errors, maint, failures, machines = cargar_crudos()
    feat = _ventanas_telemetria(telemetry)
    feat = feat.merge(_conteo_errores(telemetry, errors), on=["datetime", "machineID"], how="left")
    feat = feat.merge(_dias_desde_cambio(telemetry, maint), on=["datetime", "machineID"], how="left")
    feat = feat.merge(machines, on=["machineID"], how="left")
    feat["model"] = feat["model"].astype(str)
    return feat.sort_values(["machineID", "datetime"]).reset_index(drop=True)


def cargar_caracteristicas(regenerar=False):
    """Lee la matriz de características de la caché; si no existe, la genera (~1 min)."""
    if CACHE.exists() and not regenerar:
        return pd.read_parquet(CACHE)
    feat = construir_caracteristicas()
    feat.to_parquet(CACHE, index=False)
    return feat


def etiquetar(feat, failures, horizonte_h=24):
    """
    Añade la columna 'failure': comp1..comp4 si el componente falla en las
    próximas `horizonte_h` horas, 'none' en caso contrario.
    Las filas van cada 3 h, así que el horizonte se traduce en filas.
    """
    filas = horizonte_h // 3
    fallos = failures.copy()
    fallos["failure"] = fallos["failure"].astype(str)
    df = feat.merge(fallos, on=["datetime", "machineID"], how="left")
    # Hacia atrás desde el fallo, sin salirse de la máquina
    df["failure"] = df.groupby("machineID")["failure"].bfill(limit=filas - 1)
    df["failure"] = df["failure"].fillna("none")
    return df


if __name__ == "__main__":
    import time
    t0 = time.time()
    feat = cargar_caracteristicas(regenerar=True)
    print(f"Características: {feat.shape} en {time.time() - t0:.1f} s -> {CACHE}")
    *_, failures, _ = cargar_crudos()
    df = etiquetar(feat, failures)
    print(df["failure"].value_counts())
