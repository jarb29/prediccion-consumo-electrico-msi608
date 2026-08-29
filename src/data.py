"""Carga de datos y construcción de características de calendario."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR


def cargar_crudos(data_dir: Path = DATA_DIR):
    """Carga los CSV de entrenamiento (2018-2021) y prueba (2022)."""
    df_train = pd.read_csv(Path(data_dir) / "train.csv", parse_dates=["fecha"])
    df_test = pd.read_csv(Path(data_dir) / "test.csv", parse_dates=["fecha"])
    return df_train, df_test


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Reindexa a horario completo por subestación, interpola huecos y agrega
    características cíclicas de calendario.

    Las codificaciones seno/coseno evitan la discontinuidad artificial que
    introduciría una codificación entera (p. ej. la hora 23 -> 0).
    """
    partes = []
    for s, g in df.groupby("subestacion"):
        g = g.set_index("fecha").sort_index()
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))
        g["subestacion"] = s
        g["consumo"] = g["consumo"].interpolate("time").ffill().bfill()
        partes.append(g)

    d = pd.concat(partes).rename_axis("fecha").reset_index()
    h, dow, mes = d.fecha.dt.hour, d.fecha.dt.dayofweek, d.fecha.dt.month
    d["hora_sin"], d["hora_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    d["dow_sin"], d["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    d["mes_sin"], d["mes_cos"] = np.sin(2 * np.pi * mes / 12), np.cos(2 * np.pi * mes / 12)
    d["es_finde"] = (dow >= 5).astype("float32")
    return d
