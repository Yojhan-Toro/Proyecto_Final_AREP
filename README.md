# Día 1 - Dataset sintético + Random Forest

## Estructura

```
flood_prediction_dia1/
├── src/
│   ├── generate_dataset.py    # Genera dataset sintético calibrado
│   ├── train_model.py         # Entrena RF con división temporal 70/15/15
│   └── evaluate_model.py      # Compara RF vs 3 baselines del paper
├── data/
│   └── synthetic_dataset.csv  # 263k filas, 3 estaciones, 10 años, 10 features
└── models/
    ├── rf_model.joblib            # Modelo serializado (listo para FastAPI)
    ├── rf_metadata.json           # Métricas + feature importance
    └── baseline_comparison.json   # Comparación con baselines
```

## Reproducir

```bash
pip install scikit-learn pandas numpy joblib
python src/generate_dataset.py    # genera data/synthetic_dataset.csv
python src/train_model.py         # entrena y guarda models/rf_model.joblib
python src/evaluate_model.py      # comparación con baselines
```

## Decisiones de diseño tomadas (alineadas con el paper)

| Decisión | Valor | Justificación (sección del paper) |
|---|---|---|
| Horizonte de predicción | 3 horas | T_c del Valle 2-6h (sec. 2.1) |
| Resolución temporal | 1 hora | Manejable vs 5 min de SIATA real |
| Tasa de positivos | 2.81% | Realista, ~3% (sec. 2.2: 12 eventos/año) |
| Estaciones | 3 (Guayabal, La Iguaná, Belén) | Zonas críticas (sec. 2.2) |
| Período | 2015-2024 | Coincide con datos SIATA (sec. 6.1) |
| División | 70/15/15 temporal estricta | Paper sec. 6.1 (anti-leakage) |
| `class_weight` | `'balanced'` | Necesario por desbalance ~3% |
| Features | 10 (5 met, 3 hidro, 2 topo) | Paper sec. 6.1 |

## Resultados obtenidos

### Random Forest en test (2023-2024)

- **Accuracy: 0.9967**
- **Precision: 0.8959**
- **Recall: 0.9937** ✓ (criterio paper > 0.80)
- **F1: 0.9423** ✓ (criterio paper > 0.75)
- **FAR: 0.0032** (importante para confianza institucional del DAGRD)

### Comparación con baselines (Experimento 2 del paper)

| Modelo | F1 | Recall | FAR |
|---|---|---|---|
| Persistencia | 0.4958 | 0.6959 | 3.1% |
| Umbral 80mm | 0.2609 | 0.1503 | 0.01% |
| Regresión logística | 0.8206 | 0.9979 | 1.2% |
| **Random Forest** | **0.9423** | **0.9937** | **0.32%** |

Mejora del RF sobre el mejor baseline: **+0.12 F1 (14.8% relativo)**.

### Feature importance (interpretabilidad - sec. 3.2.1)

1. `precip_6h` — 41% (consistente con T_c 2-6h)
2. `intensity_max_6h` — 21%
3. `precip_12h` — 21%
4. `saturation_index` — 10%
5. `river_level` — 4%

## Limitación importante a documentar en el paper

Las métricas están infladas porque el dataset sintético es generado con
reglas deterministas que el RF puede aprender bien. Esto debe reportarse
en la sección 7.2 (Limitaciones). Con datos SIATA reales, F1 esperado
estaría en el rango 0.75-0.85 (consistente con literatura).

El propósito del dataset sintético, según el paper (sec. 6.1), no es
producir métricas predictivas finales, sino validar el pipeline completo
(features → modelo → serialización) que después se reutilizará con datos
reales.

## Siguiente paso (Día 3-4)

`models/rf_model.joblib` está listo para ser cargado desde FastAPI:

```python
import joblib
model = joblib.load("models/rf_model.joblib")
prediction = model.predict([[precip_1h, precip_3h, ...]])  # 10 features
```

El orden de features está documentado en `models/rf_metadata.json`
(campo `feature_cols`), lo cual evita errores de integración cuando
construyas el endpoint `/predict`.
