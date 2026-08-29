"""Escalado por subestación y construcción de ventanas deslizantes."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import HORIZON, LOOKBACK, SEQ_FEATS, STRIDE, VAL_FRAC


def ajustar_escaladores(d: pd.DataFrame, subs):
    """Ajusta un StandardScaler por subestación **solo con datos de entrenamiento**.

    El escalado individual es necesario porque las subestaciones difieren en
    escala y signo (BUIN y FLORIDA son exportadoras netas). Devuelve el
    DataFrame con la columna `consumo_s` y el diccionario de escaladores.
    """
    scalers = {}
    for s in subs:
        m = d.subestacion == s
        sc = StandardScaler().fit(d.loc[m, ["consumo"]].values)
        scalers[s] = sc
        d.loc[m, "consumo_s"] = sc.transform(d.loc[m, ["consumo"]].values)
    return d, scalers


def aplicar_escaladores(d: pd.DataFrame, scalers, subs) -> pd.DataFrame:
    """Aplica escaladores ya ajustados (evita fuga de información a prueba)."""
    for s in subs:
        m = d.subestacion == s
        d.loc[m, "consumo_s"] = scalers[s].transform(d.loc[m, ["consumo"]].values)
    return d


def ventanas(d, sub2idx, split=False, lookback=LOOKBACK, horizon=HORIZON,
             stride=STRIDE, val_frac=VAL_FRAC):
    """Genera `(X_seq, X_id, Y)` con ventanas deslizantes.

    Si `split=True`, devuelve `(train, val)` particionando **temporalmente**
    dentro de cada subestación: el último `val_frac` de las ventanas (las más
    recientes) va a validación. Así todas las subestaciones aparecen en ambos
    conjuntos sin romper el orden temporal.
    """
    Xtr_s, Xtr_i, Ytr_, Xva_s, Xva_i, Yva_ = ([] for _ in range(6))
    Xs, Xi, Y = [], [], []

    for s, g in d.groupby("subestacion"):
        g = g.sort_values("fecha").reset_index(drop=True)
        feats = g[SEQ_FEATS].values.astype("float32")
        target = g["consumo_s"].values.astype("float32")
        starts = list(range(0, len(g) - lookback - horizon + 1, stride))
        cut = int(len(starts) * (1 - val_frac))

        for j, st in enumerate(starts):
            xs = feats[st:st + lookback]
            y = target[st + lookback:st + lookback + horizon]
            if split:
                if j < cut:
                    Xtr_s.append(xs); Xtr_i.append(sub2idx[s]); Ytr_.append(y)
                else:
                    Xva_s.append(xs); Xva_i.append(sub2idx[s]); Yva_.append(y)
            else:
                Xs.append(xs); Xi.append(sub2idx[s]); Y.append(y)

    f = lambda a, t: np.asarray(a, t)
    if split:
        return ((f(Xtr_s, "float32"), f(Xtr_i, "int32"), f(Ytr_, "float32")),
                (f(Xva_s, "float32"), f(Xva_i, "int32"), f(Yva_, "float32")))
    return (f(Xs, "float32"), f(Xi, "int32"), f(Y, "float32"))
