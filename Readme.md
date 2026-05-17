# Short-Term ARIMA Forecasting Pipeline

## Overview

This repository implements a short-term time series forecasting pipeline based on ARIMA models using the Python package pmdarima.

The pipeline was designed for weekly epidemiological forecasting tasks, such as dengue incidence prediction, but it can also be adapted to other univariate forecasting problems.

The workflow includes:

- Data preprocessing
- Box-Cox transformation
- Automatic ARIMA hyperparameter selection
- Model serialization
- Incremental model updating
- Multi-horizon forecasting
- Prediction interval estimation
- Forecast exportation

---

# Repository Structure

```text
.
├── model_arima.py
├── saved_models/
├── forecast_tables/
├── data/
└── README.md
```

| Folder/File | Description |
|---|---|
| `model_arima.py` | Main forecasting pipeline |
| `saved_models/` | Serialized ARIMA models and Box-Cox parameters |
| `forecast_tables/` | Generated forecast tables |
| `data/` | Input datasets |
| `README.md` | Project documentation |

---

# Requirements

## Python Version

- Python >= 3.10

## Main Dependencies

Install dependencies using:

```bash
pip install -r requirements.txt
```

Suggested requirements:

```text
numpy
pandas
scipy
joblib
pmdarima
epiweeks
```

---

# Input Data Format

The pipeline expects a pandas DataFrame containing:

| Column | Description |
|---|---|
| `dates` | Weekly dates |
| `y` | Target variable |

Example:

```python
import numpy as np
import pandas as pd

df_c = mosq.get_infodengue(api_key = api_key,
                            disease = 'dengue', 
                          start_date = '2010-01-01',
                          end_date = '2025-11-10',
                          geocode = geocode)

```

---

# Methodology

## 1. Data Preprocessing

The target series receives a small constant:

```python
y = y + 0.1
```

This avoids numerical problems during the Box-Cox transformation.

---

## 2. Box-Cox Transformation

The series is transformed using the Box-Cox transformation:

```math
y^{(\lambda)} = \frac{y^\lambda - 1}{\lambda}
```

The transformation stabilizes the variance and improves ARIMA model fitting.

The estimated Box-Cox parameter (`lambda`) is stored and later used for inverse transformation of the forecasts.

---

## 3. ARIMA Training

The model is trained using automatic hyperparameter selection:

```python
from pmdarima import auto_arima

model = Arima()
```

The algorithm searches for the best ARIMA configuration according to the information criterion.

---

## 4. Forecast Generation

The pipeline generates:

- Point forecasts
- 50% prediction intervals
- 80% prediction intervals
- 90% prediction intervals
- 95% prediction intervals

Forecasts are then transformed back to the original scale using the inverse Box-Cox transformation.

---

# Training a Model

Example:

```python
from model_arima import train_model

train_model(
    df_=df,
    geocode=4106902,
    train_start_date="2015-01-01",
    train_end_date="2024-12-31"
)
```

This step:

1. Applies the Box-Cox transformation
2. Fits the ARIMA model
3. Saves the model in `saved_models/`
4. Saves the Box-Cox parameter

---

# Applying a Trained Model

Example:

```python
from model_arima import apply_model

forecast = apply_model(
    df_=df,
    geocode=4106902,
    horizon=3
)
```

This step:

1. Loads the saved model
2. Loads the Box-Cox parameter
3. Updates the model with new observations
4. Generates forecasts
5. Saves the forecast table

---

# Output Format

Generated forecasts contain:

| Column | Description |
|---|---|
| `date` | Forecast date |
| `pred` | Point forecast |
| `lower_50` | Lower bound of 50% interval |
| `upper_50` | Upper bound of 50% interval |
| `lower_80` | Lower bound of 80% interval |
| `upper_80` | Upper bound of 80% interval |
| `lower_90` | Lower bound of 90% interval |
| `upper_90` | Upper bound of 90% interval |
| `lower_95` | Lower bound of 95% interval |
| `upper_95` | Upper bound of 95% interval |

Example:

| date | pred | lower_95 | upper_95 |
|---|---|---|---|
| 2026-01-04 | 120.5 | 80.2 | 165.3 |
| 2026-01-11 | 134.1 | 90.0 | 180.7 |
| 2026-01-18 | 145.2 | 95.4 | 198.8 |

---

# Forecast Files

Forecast tables are automatically exported as compressed CSV files:

```text
forecast_tables/for_arima_<epiweek>_<geocode>.csv.gz
```

Example:

```text
forecast_tables/for_arima_2026W20_4106902.csv.gz
```

---

# Model Serialization

The pipeline stores:

| File | Description |
|---|---|
| `arima_<geocode>.pkl` | Trained ARIMA model |
| `bc_lambda_<geocode>.pkl` | Box-Cox lambda parameter |

---

# Notes

- The current implementation uses univariate forecasting.
- The model is updated using the `update()` method from `pmdarima`.
- Negative forecasts are truncated to zero after inverse transformation.
- Weekly seasonality can be adjusted depending on the application.

---