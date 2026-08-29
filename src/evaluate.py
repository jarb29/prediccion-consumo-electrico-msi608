"""Métricas de evaluación y línea base seasonal-naïve."""

import numpy as np
from sklearn.metrics import r2_score

from .config import HORIZON


def inv_transform(vals, ids, scalers, subs):
    """Invierte el escalado por subestación (`vals`: [N, H], `ids`: [N])."""
    out = np.empty_like(vals, dtype="float64")
    for i, sid in enumerate(ids):
        out[i] = scalers[subs[sid]].inverse_transform(vals[i].reshape(-1, 1)).ravel()
    return out


def metricas(y_true_real, y_pred_real) -> dict:
    """MAE, RMSE, R² y nRMSE en unidades físicas.

    No se usa MAPE: el consumo es carga neta y puede ser negativo o cero, lo
    que invalida las métricas porcentuales.
    """
    err = y_pred_real - y_true_real
    return dict(
        MAE=np.mean(np.abs(err)),
        RMSE=np.sqrt(np.mean(err ** 2)),
        R2=r2_score(y_true_real.ravel(), y_pred_real.ravel()),
        nRMSE=np.sqrt(np.mean(err ** 2)) / y_true_real.std(),
    )


def baseline_seasonal_naive(X_seq, horizon: int = HORIZON):
    """Línea base: repetir la última semana observada.

    Corresponde a las últimas `horizon` horas del canal 0 (`consumo_s`) de la
    ventana de entrada, en espacio escalado.
    """
    return X_seq[:, -horizon:, 0]


def reconstruir(residuo_pred, X_seq, horizon: int = HORIZON):
    """Reconstruye el pronóstico: `seasonal-naïve + residuo predicho`.

    Las redes se entrenan sobre el residuo, no sobre la serie completa.
    """
    return residuo_pred + baseline_seasonal_naive(X_seq, horizon)
