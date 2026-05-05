"""
Generador de dataset sintético para predicción de inundaciones - Valle de Aburrá.

Calibrado con parámetros del paper:
- Régimen bimodal (marzo-mayo, septiembre-noviembre)
- Intensidades extremas > 50 mm/h en convectivas
- 68% de eventos entre 16:00-22:00 (convectivas vespertinas)
- 3 estaciones críticas: Guayabal, La Iguaná, Belén
- Tasa realista de eventos positivos: ~2-3%
- Horizonte de predicción: 3 horas
- Resolución temporal: 1 hora (más manejable que los 5 min de SIATA real)
- Período: 2015-2024 (10 años) → suficiente para división 70/15/15

Salida: CSV en /home/claude/flood_prediction/data/synthetic_dataset.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# Configuración
# ============================================================
SEED = 42
np.random.seed(SEED)

OUTPUT_PATH = Path(__file__).parent.parent / "data" / "synthetic_dataset.csv"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Período: 2015-01-01 a 2024-12-31, resolución horaria
START_DATE = "2015-01-01"
END_DATE = "2024-12-31 23:00"
FREQ = "1h"

# Parámetros calibrados del Valle de Aburrá (paper sec. 2.1)
STATIONS = {
    "guayabal": {
        "slope_deg": 28.0,           # pendiente media (15-45° en el valle)
        "impermeability": 0.78,      # impermeabilización local
        "rain_multiplier": 1.15,     # más lluvia que el promedio (zona crítica)
        "flood_susceptibility": 1.20, # 23 eventos en histórico (más eventos)
    },
    "la_iguana": {
        "slope_deg": 35.0,           # pendiente alta
        "impermeability": 0.72,
        "rain_multiplier": 1.10,
        "flood_susceptibility": 1.10, # 19 eventos
    },
    "belen": {
        "slope_deg": 22.0,           # pendiente moderada
        "impermeability": 0.75,
        "rain_multiplier": 1.05,
        "flood_susceptibility": 1.00, # 17 eventos
    },
}

# Régimen bimodal: meses lluviosos vs secos
# Marzo-Mayo (3,4,5) y Septiembre-Noviembre (9,10,11) → factor lluvia alto
WET_MONTHS = {3, 4, 5, 9, 10, 11}
DRY_MONTHS = {1, 2, 6, 7, 8, 12}

# Horario convectivo: 68% de eventos entre 16:00-22:00 (paper sec. 2.2)
CONVECTIVE_HOURS = set(range(16, 23))


# ============================================================
# Generación de precipitación horaria
# ============================================================
def generate_precipitation(timestamps: pd.DatetimeIndex, station_cfg: dict) -> np.ndarray:
    """
    Genera serie horaria de precipitación (mm/h) calibrada con régimen bimodal
    y picos convectivos vespertinos.

    Modelo: mezcla de baseline estocástico + tormentas convectivas raras
    pero intensas (>50 mm/h) durante meses húmedos y horas vespertinas.
    """
    n = len(timestamps)
    rain = np.zeros(n)

    months = timestamps.month.values
    hours = timestamps.hour.values

    # Baseline: lluvia ligera frecuente, modulada por estación
    # Probabilidad de lluvia por hora
    p_rain_wet = 0.25
    p_rain_dry = 0.08

    is_wet = np.isin(months, list(WET_MONTHS))
    p_rain = np.where(is_wet, p_rain_wet, p_rain_dry)

    # Eventos de lluvia base (lloviznas y lluvias moderadas, exponencial)
    rain_mask = np.random.random(n) < p_rain
    base_rain = np.random.exponential(scale=2.5, size=n)  # media ~2.5 mm/h
    rain[rain_mask] = base_rain[rain_mask]

    # Tormentas convectivas: raras (~1.5% de horas en wet+vespertino) pero intensas
    is_convective_hour = np.isin(hours, list(CONVECTIVE_HOURS))
    convective_window = is_wet & is_convective_hour
    p_convective = 0.018  # ~1.8% de horas en ventana → ajustado para ~2-3% positivos
    convective_mask = convective_window & (np.random.random(n) < p_convective)

    # Intensidad convectiva: lognormal con pico 30-80 mm/h, ocasional > 100
    convective_intensity = np.random.lognormal(mean=3.7, sigma=0.5, size=n)
    convective_intensity = np.clip(convective_intensity, 20, 150)
    rain[convective_mask] = convective_intensity[convective_mask]

    # Persistencia: las tormentas duran 1-3h con decaimiento
    for i in np.where(convective_mask)[0]:
        duration = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
        for offset in range(1, duration):
            if i + offset < n:
                decay = 0.6 ** offset
                rain[i + offset] = max(rain[i + offset], rain[i] * decay)

    # Aplicar multiplicador de estación (variabilidad espacial)
    rain *= station_cfg["rain_multiplier"]

    return np.round(rain, 2)


# ============================================================
# Modelo hidrológico simplificado: nivel del río
# ============================================================
def compute_river_level(rain: np.ndarray, station_cfg: dict) -> np.ndarray:
    """
    Modelo simplificado: nivel del río (m) responde a la lluvia con retardo
    y suma con decaimiento (concentration time 2-6h, paper sec. 2.1).

    nivel_t = baseline + sum(rain_{t-i} * weight_i) para i en [0, 6]
    Los pesos modelan tiempo de concentración corto debido a urbanización.
    """
    n = len(rain)
    level = np.full(n, 1.2)  # nivel base 1.2m (caudal típico)

    # Pesos: respuesta rápida (Tc 2-6h) modulada por pendiente e impermeabilidad
    # Mayor pendiente + impermeabilidad → respuesta más rápida y picos más altos
    response_factor = (
        0.04 *
        (station_cfg["slope_deg"] / 30.0) *
        (station_cfg["impermeability"] / 0.75)
    )
    weights = np.array([0.10, 0.20, 0.25, 0.20, 0.15, 0.10]) * response_factor

    # Convolución causal: nivel responde a lluvia pasada
    for lag, w in enumerate(weights, start=0):
        shifted = np.roll(rain, lag)
        shifted[:lag] = 0
        level += shifted * w

    # Recesión: el nivel decae lentamente cuando deja de llover
    # Aplicar suavizado exponencial inverso (memoria de saturación previa)
    decay = 0.85
    saturated = np.zeros(n)
    saturated[0] = level[0]
    for i in range(1, n):
        saturated[i] = decay * saturated[i-1] + (1 - decay) * level[i]
    level = 0.6 * level + 0.4 * saturated

    # Ruido de medición de sensor
    level += np.random.normal(0, 0.05, n)

    return np.round(np.maximum(level, 0.5), 3)


# ============================================================
# Etiquetado: ¿hay inundación en las próximas 3 horas?
# ============================================================
def label_floods(level: np.ndarray, rain: np.ndarray, station_cfg: dict, horizon: int = 3) -> np.ndarray:
    """
    Etiqueta inundación = 1 si en las próximas `horizon` horas el nivel
    supera un umbral crítico, modulado por susceptibilidad de la zona.

    El umbral se define como el percentil 98 del nivel (eventos extremos).
    """
    n = len(level)
    label = np.zeros(n, dtype=int)

    # Umbral crítico: percentil alto, ajustado por susceptibilidad
    # Zonas más susceptibles inundan a niveles ligeramente más bajos
    threshold = np.percentile(level, 98) / station_cfg["flood_susceptibility"]

    # Para cada t, mirar si en [t+1, t+horizon] el nivel supera umbral
    # Y además que haya habido lluvia significativa en las últimas 6h (consistencia física)
    for t in range(n - horizon):
        future_window = level[t+1 : t+1+horizon]
        recent_rain = rain[max(0, t-5) : t+1].sum()
        if future_window.max() > threshold and recent_rain > 15.0:
            label[t] = 1

    return label


# ============================================================
# Ingeniería de features (las 10 del paper, sec. 6.1)
# ============================================================
def build_features(df: pd.DataFrame, station_cfg: dict) -> pd.DataFrame:
    """
    Construye las 10 features descritas en el paper:
      Meteorológicas (5):
        1. precip_1h           - precipitación última hora
        2. precip_3h           - acumulado 3 horas
        3. precip_6h           - acumulado 6 horas
        4. precip_12h          - acumulado 12 horas
        5. intensity_max_6h    - intensidad máxima en 6h
      Hidrológicas (3):
        6. river_level         - nivel actual del río
        7. river_level_deriv   - derivada del nivel (tendencia)
        8. saturation_index    - índice de saturación (lluvia acum. 24h)
      Topográficas estáticas (2):
        9. slope               - pendiente (grados)
        10. impermeability     - fracción impermeabilizada
    """
    out = df.copy()

    # Meteorológicas
    out["precip_1h"] = out["rain"]
    out["precip_3h"] = out["rain"].rolling(3, min_periods=1).sum()
    out["precip_6h"] = out["rain"].rolling(6, min_periods=1).sum()
    out["precip_12h"] = out["rain"].rolling(12, min_periods=1).sum()
    out["intensity_max_6h"] = out["rain"].rolling(6, min_periods=1).max()

    # Hidrológicas
    out["river_level_deriv"] = out["river_level"].diff().fillna(0)
    out["saturation_index"] = out["rain"].rolling(24, min_periods=1).sum()

    # Topográficas (estáticas por estación)
    out["slope"] = station_cfg["slope_deg"]
    out["impermeability"] = station_cfg["impermeability"]

    return out


# ============================================================
# Pipeline principal
# ============================================================
def main():
    print(f"[1/4] Generando timestamps {START_DATE} → {END_DATE} (freq={FREQ})...")
    timestamps = pd.date_range(START_DATE, END_DATE, freq=FREQ)
    print(f"      Total horas: {len(timestamps):,}")

    all_dfs = []

    for station_name, cfg in STATIONS.items():
        print(f"\n[2/4] Generando datos para estación: {station_name}")

        # Generar lluvia y nivel
        rain = generate_precipitation(timestamps, cfg)
        river_level = compute_river_level(rain, cfg)

        # DataFrame base
        df = pd.DataFrame({
            "timestamp": timestamps,
            "station_id": station_name,
            "rain": rain,
            "river_level": river_level,
        })

        # Etiquetado de inundaciones (horizonte 3h)
        df["flood_3h"] = label_floods(river_level, rain, cfg, horizon=3)

        # Features
        df = build_features(df, cfg)

        # Resumen por estación
        n_floods = df["flood_3h"].sum()
        pct_floods = 100 * n_floods / len(df)
        print(f"      Precipitación media: {rain.mean():.2f} mm/h | máx: {rain.max():.1f}")
        print(f"      Nivel río medio: {river_level.mean():.2f} m | máx: {river_level.max():.2f}")
        print(f"      Eventos inundación (3h): {n_floods:,} ({pct_floods:.2f}%)")

        all_dfs.append(df)

    # Consolidar
    print(f"\n[3/4] Consolidando dataset multi-estación...")
    full = pd.concat(all_dfs, ignore_index=True)
    full = full.sort_values(["timestamp", "station_id"]).reset_index(drop=True)

    # Reordenar columnas: identificadores, target, features
    feature_cols = [
        "precip_1h", "precip_3h", "precip_6h", "precip_12h", "intensity_max_6h",
        "river_level", "river_level_deriv", "saturation_index",
        "slope", "impermeability",
    ]
    cols = ["timestamp", "station_id", "rain", "flood_3h"] + feature_cols
    full = full[cols]

    # Guardar
    print(f"[4/4] Guardando CSV en {OUTPUT_PATH}...")
    full.to_csv(OUTPUT_PATH, index=False)

    # Resumen final
    print("\n" + "="*60)
    print("RESUMEN DEL DATASET")
    print("="*60)
    print(f"Filas totales:           {len(full):,}")
    print(f"Estaciones:              {full['station_id'].nunique()}")
    print(f"Período:                 {full['timestamp'].min()} → {full['timestamp'].max()}")
    print(f"Eventos positivos:       {full['flood_3h'].sum():,} ({100*full['flood_3h'].mean():.2f}%)")
    print(f"Features:                {len(feature_cols)}")
    print(f"Tamaño del archivo:      {OUTPUT_PATH.stat().st_size / 1024:.1f} KB")
    print("="*60)

    # Equivalencia con eventos del paper:
    # 12 eventos/año × 10 años × 3 estaciones = ~360 eventos esperables
    # Con horizonte de 3h, cada evento se etiqueta en ~3 timestamps previos
    # → ~1000-1500 timestamps positivos esperados
    eventos_estimados = full.groupby("station_id")["flood_3h"].apply(
        lambda x: (x.diff() == 1).sum()
    ).sum()
    print(f"Eventos discretos (transiciones 0→1): {eventos_estimados}")
    print(f"  (Paper reporta 12 eventos/año × 10 años × 3 estaciones = ~360 esperados)")

    return full


if __name__ == "__main__":
    df = main()
