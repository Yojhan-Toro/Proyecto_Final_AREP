"""
Pipeline de entrenamiento Random Forest para predicción de inundaciones.

Implementa la metodología del paper (sec. 6.1):
- División temporal estricta 70/15/15 (NO shuffle, evita data leakage)
  * Train:      2015-2021 (70%)
  * Validation: 2022      (15%)
  * Test:       2023-2024 (15%)
- 10 features según paper (sec. 6.1)
- class_weight='balanced' para manejar desbalance ~3% positivos
- Serialización con joblib (alineado con sec. 5.2 del paper)

Salida: /home/claude/flood_prediction/models/rf_model.joblib
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

# ============================================================
# Configuración
# ============================================================
BASE_DIR = Path(__file__).parent.parent
DATA_PATH = BASE_DIR / "data" / "synthetic_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "rf_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "rf_metadata.json"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# Las 10 features del paper (sec. 6.1)
FEATURE_COLS = [
    # Meteorológicas (5)
    "precip_1h", "precip_3h", "precip_6h", "precip_12h", "intensity_max_6h",
    # Hidrológicas (3)
    "river_level", "river_level_deriv", "saturation_index",
    # Topográficas estáticas (2)
    "slope", "impermeability",
]
TARGET_COL = "flood_3h"

# Hiperparámetros RF
# class_weight='balanced' es crítico dado el desbalance ~3% positivos
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 15,
    "min_samples_split": 20,
    "min_samples_leaf": 10,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}


# ============================================================
# División temporal estricta
# ============================================================
def temporal_split(df: pd.DataFrame) -> tuple:
    """
    División temporal 70/15/15 según paper:
      Train:      2015-2021
      Validation: 2022
      Test:       2023-2024

    Importante: NO usar train_test_split aleatorio. La división temporal
    estricta es la única forma honesta de validar series temporales.
    """
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    train_mask = df["timestamp"] < "2022-01-01"
    val_mask = (df["timestamp"] >= "2022-01-01") & (df["timestamp"] < "2023-01-01")
    test_mask = df["timestamp"] >= "2023-01-01"

    train_df = df[train_mask].reset_index(drop=True)
    val_df = df[val_mask].reset_index(drop=True)
    test_df = df[test_mask].reset_index(drop=True)

    return train_df, val_df, test_df


def to_xy(df: pd.DataFrame) -> tuple:
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    return X, y


# ============================================================
# Evaluación
# ============================================================
def evaluate(y_true: np.ndarray, y_pred: np.ndarray, split_name: str) -> dict:
    """
    Calcula métricas del paper (sec. 6.3): accuracy, precision, recall, F1, FAR.

    FAR (False Alarm Rate) = FP / (FP + TN)
    Es importante reportarlo porque para alerta temprana, las falsas alarmas
    erosionan la confianza institucional (DAGRD).
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "split": split_name,
        "n_samples": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "n_predicted_positives": int(y_pred.sum()),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "far": round(fp / (fp + tn) if (fp + tn) > 0 else 0.0, 4),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        },
    }
    return metrics


def print_metrics(m: dict):
    print(f"\n--- {m['split'].upper()} ---")
    print(f"  Muestras:         {m['n_samples']:,}")
    print(f"  Positivos reales: {m['n_positives']:,}")
    print(f"  Pred. positivos:  {m['n_predicted_positives']:,}")
    print(f"  Accuracy:         {m['accuracy']:.4f}")
    print(f"  Precision:        {m['precision']:.4f}")
    print(f"  Recall:           {m['recall']:.4f}  {'✓' if m['recall'] > 0.80 else '✗'} (target > 0.80)")
    print(f"  F1:               {m['f1']:.4f}  {'✓' if m['f1'] > 0.75 else '✗'} (target > 0.75)")
    print(f"  FAR:              {m['far']:.4f}")
    cm = m["confusion_matrix"]
    print(f"  Confusion: TN={cm['tn']:,}  FP={cm['fp']:,}  FN={cm['fn']:,}  TP={cm['tp']:,}")


# ============================================================
# Pipeline principal
# ============================================================
def main():
    print("="*60)
    print("ENTRENAMIENTO RANDOM FOREST - PREDICCIÓN INUNDACIONES")
    print("="*60)

    # Cargar
    print(f"\n[1/5] Cargando dataset desde {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    print(f"      Filas: {len(df):,}  | Positivos: {df[TARGET_COL].sum():,} ({100*df[TARGET_COL].mean():.2f}%)")

    # División temporal
    print(f"\n[2/5] División temporal 70/15/15...")
    train_df, val_df, test_df = temporal_split(df)
    for name, d in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        n_pos = d[TARGET_COL].sum()
        pct = 100 * n_pos / len(d) if len(d) > 0 else 0
        print(f"      {name:6}: {len(d):>7,} filas | {n_pos:>5,} positivos ({pct:.2f}%) | {d['timestamp'].min()} → {d['timestamp'].max()}")

    X_train, y_train = to_xy(train_df)
    X_val,   y_val   = to_xy(val_df)
    X_test,  y_test  = to_xy(test_df)

    # Entrenamiento
    print(f"\n[3/5] Entrenando Random Forest...")
    print(f"      Parámetros: {RF_PARAMS}")
    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(X_train, y_train)
    print(f"      ✓ Modelo entrenado ({model.n_estimators} árboles)")

    # Evaluación en los 3 splits
    print(f"\n[4/5] Evaluando en train / validation / test...")
    metrics = {}
    for split_name, X, y in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        y_pred = model.predict(X)
        m = evaluate(y, y_pred, split_name)
        metrics[split_name] = m
        print_metrics(m)

    # Feature importance (ventaja de RF, paper sec. 3.2.1)
    print(f"\n--- FEATURE IMPORTANCE ---")
    importances = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    for _, row in importances.iterrows():
        bar = "█" * int(row["importance"] * 100)
        print(f"  {row['feature']:<22} {row['importance']:.4f}  {bar}")

    # Serializar modelo y metadatos
    print(f"\n[5/5] Guardando modelo en {MODEL_PATH}...")
    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_type": "RandomForestClassifier",
        "params": RF_PARAMS,
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "metrics": metrics,
        "feature_importance": importances.to_dict(orient="records"),
        "trained_on": str(pd.Timestamp.now()),
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"      Metadatos en {METADATA_PATH}")

    # Veredicto
    print("\n" + "="*60)
    print("VEREDICTO vs CRITERIOS DEL PAPER (sec. 6.3)")
    print("="*60)
    test_m = metrics["test"]
    f1_ok = test_m["f1"] > 0.75
    rec_ok = test_m["recall"] > 0.80
    print(f"  F1 > 0.75:      {'✓ APROBADO' if f1_ok else '✗ NO APROBADO'} (F1 test = {test_m['f1']:.4f})")
    print(f"  Recall > 0.80:  {'✓ APROBADO' if rec_ok else '✗ NO APROBADO'} (Recall test = {test_m['recall']:.4f})")
    print("="*60)

    return model, metadata


if __name__ == "__main__":
    main()
