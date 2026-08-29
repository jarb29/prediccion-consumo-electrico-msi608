"""Constantes y rutas del proyecto."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "dataset_consumo_electrico"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# --- Ventana de pronóstico ---
LOOKBACK = 336   # horas de historia usadas como entrada (2 semanas)
HORIZON = 168    # horas a pronosticar (1 semana)
STRIDE = 24      # paso entre ventanas (1 muestra por día)

# --- Entrenamiento ---
RANDOM_STATE = 42
VAL_FRAC = 0.20
EPOCHS = 50
BATCH_SIZE = 256
EMB_DIM = 4      # dimensión del embedding de subestación

# Canal 0 es `consumo_s`: la línea base seasonal-naïve se extrae de él.
SEQ_FEATS = [
    "consumo_s",
    "hora_sin", "hora_cos",
    "dow_sin", "dow_cos",
    "mes_sin", "mes_cos",
    "es_finde",
]
