"""
Configuración principal del proyecto
"""

import os
from pathlib import Path

# Paths del proyecto
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJECT_ROOT / "models"
TRAINED_MODELS_DIR = MODELS_DIR / "trained"
MODEL_ARTIFACTS_DIR = MODELS_DIR / "artifacts"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"
DOCS_DIR = PROJECT_ROOT / "docs"

# Configuración de modelos
MODEL_CONFIG = {
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 10,
        "random_state": 42
    },
    "xgboost": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42
    },
    "linear_regression": {
        "fit_intercept": True,
        "normalize": False
    }
}

# Configuración de validación
VALIDATION_CONFIG = {
    "test_size": 0.2,
    "cv_folds": 5,
    "time_series_split": True,
    "random_state": 42
}

# Configuración de features
FEATURE_CONFIG = {
    "date_features": ["year", "month", "day", "dayofweek", "quarter"],
    "lag_features": [1, 7, 30],
    "rolling_features": [7, 14, 30],
    "categorical_encoding": "onehot"
}

# Configuración de Streamlit
STREAMLIT_CONFIG = {
    "page_title": "Forecasting de Ventas",
    "page_icon": "📈",
    "layout": "wide",
    "cache_ttl": 3600  # 1 hora
}

# Logging
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": "logs/app.log"
}