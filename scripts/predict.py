#!/usr/bin/env python3
"""Genera un pronóstico de 168 h con el modelo final entrenado.

Carga los artefactos de `models/` (modelo, escaladores y metadatos) y produce
el pronóstico de una semana para una subestación, a partir de las 336 h de
historia previas a la fecha indicada.

Ejemplos
--------
    python scripts/predict.py --listar
    python scripts/predict.py --subestacion ELSALTO
    python scripts/predict.py --subestacion BUIN --fecha-inicio 2022-06-01 --grafico
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, MODELS_DIR, REPORTS_DIR, SEQ_FEATS  # noqa: E402
from src.data import preparar  # noqa: E402
from src.evaluate import metricas  # noqa: E402


def cargar_artefactos():
    meta = json.loads((MODELS_DIR / "metadata.json").read_text())
    scalers = joblib.load(MODELS_DIR / "scalers_por_subestacion.pkl")

    import tensorflow as tf
    import src.models  # noqa: F401  (registra PositionalEmbedding para el Transformer)

    modelo = tf.keras.models.load_model(MODELS_DIR / "modelo_final.keras")
    return meta, scalers, modelo


def main():
    ap = argparse.ArgumentParser(description="Pronóstico de consumo eléctrico a 168 h.")
    ap.add_argument("--subestacion", help="Subestación a pronosticar (p. ej. ELSALTO).")
    ap.add_argument("--fecha-inicio", help="Primera hora a pronosticar (YYYY-MM-DD). "
                                           "Por defecto, la primera ventana válida.")
    ap.add_argument("--datos", default=str(DATA_DIR / "test.csv"),
                    help="CSV con columnas subestacion,fecha,consumo.")
    ap.add_argument("--salida", help="Ruta del CSV de salida.")
    ap.add_argument("--grafico", action="store_true", help="Guarda también un PNG.")
    ap.add_argument("--listar", action="store_true", help="Lista las subestaciones y termina.")
    args = ap.parse_args()

    meta, scalers, modelo = cargar_artefactos()
    subs, sub2idx = meta["subs"], meta["sub2idx"]
    LOOKBACK, HORIZON = meta["LOOKBACK"], meta["HORIZON"]

    if args.listar:
        print("Modelo final:", meta["best_model"])
        print("Subestaciones disponibles:", ", ".join(subs))
        return 0

    if not args.subestacion:
        ap.error("indique --subestacion (o use --listar)")
    if args.subestacion not in sub2idx:
        ap.error(f"subestación desconocida: {args.subestacion}. Opciones: {', '.join(subs)}")

    # --- Datos e ingeniería de características (idéntica a la del entrenamiento) ---
    df = pd.read_csv(args.datos, parse_dates=["fecha"])
    d = preparar(df)
    d = d[d.subestacion == args.subestacion].sort_values("fecha").reset_index(drop=True)
    d["consumo_s"] = scalers[args.subestacion].transform(d[["consumo"]].values)

    # --- Localizar la ventana ---
    if args.fecha_inicio:
        objetivo = pd.Timestamp(args.fecha_inicio)
        pos = d.index[d.fecha == objetivo]
        if len(pos) == 0:
            ap.error(f"{objetivo} no está en los datos "
                     f"({d.fecha.min()} a {d.fecha.max()}).")
        st = int(pos[0]) - LOOKBACK
        if st < 0:
            ap.error(f"se requieren {LOOKBACK} h de historia previas a {objetivo}; "
                     f"la fecha más temprana posible es {d.fecha.iloc[LOOKBACK]}.")
    else:
        st = 0

    if st + LOOKBACK + HORIZON > len(d):
        ap.error("no hay suficientes datos para la ventana solicitada.")

    X_seq = d[SEQ_FEATS].values[st:st + LOOKBACK].astype("float32")[None, ...]
    X_id = np.array([sub2idx[args.subestacion]], dtype="int32")

    # --- Pronóstico: la red predice el RESIDUO sobre la línea base seasonal-naïve ---
    residuo = modelo.predict([X_seq, X_id], verbose=0)
    naive_s = X_seq[:, -HORIZON:, 0]
    pred_s = residuo + naive_s

    sc = scalers[args.subestacion]
    inv = lambda a: sc.inverse_transform(a.reshape(-1, 1)).ravel()
    pred, naive = inv(pred_s[0]), inv(naive_s[0])

    fechas = d.fecha.iloc[st + LOOKBACK:st + LOOKBACK + HORIZON].values
    real = d.consumo.values[st + LOOKBACK:st + LOOKBACK + HORIZON]

    out = pd.DataFrame({
        "fecha": fechas,
        "subestacion": args.subestacion,
        "pronostico": pred,
        "seasonal_naive": naive,
        "real": real,
    })

    destino = Path(args.salida) if args.salida else (
        REPORTS_DIR / f"pronostico_{args.subestacion}_{pd.Timestamp(fechas[0]):%Y%m%d}.csv")
    destino.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destino, index=False)

    print(f"Modelo          : {meta['best_model']}")
    print(f"Subestación     : {args.subestacion}")
    print(f"Historia usada  : {d.fecha.iloc[st]} -> {d.fecha.iloc[st + LOOKBACK - 1]}")
    print(f"Horizonte (168h): {out.fecha.iloc[0]} -> {out.fecha.iloc[-1]}")
    m = metricas(real.reshape(1, -1), pred.reshape(1, -1))
    mb = metricas(real.reshape(1, -1), naive.reshape(1, -1))
    print(f"\nMAE  modelo {m['MAE']:8.3f} | seasonal-naïve {mb['MAE']:8.3f}")
    print(f"RMSE modelo {m['RMSE']:8.3f} | seasonal-naïve {mb['RMSE']:8.3f}")
    print(f"\nGuardado en: {destino}")

    if args.grafico:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(13, 4))
        plt.plot(out.fecha, out.real, color="k", lw=1.6, label="real")
        plt.plot(out.fecha, out.pronostico, color="#2c7fb8", label=meta["best_model"])
        plt.plot(out.fecha, out.seasonal_naive, color="#d1495b", ls="--", alpha=.7,
                 label="seasonal-naïve")
        plt.axhline(0, color="gray", lw=0.6, ls=":")
        plt.title(f"{args.subestacion} — pronóstico 168 h")
        plt.legend(fontsize=8); plt.tight_layout()
        png = destino.with_suffix(".png")
        plt.savefig(png, dpi=120)
        print(f"Gráfico en : {png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
