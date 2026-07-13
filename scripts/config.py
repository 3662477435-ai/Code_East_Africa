from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELING_TABLE_DIR = PROJECT_ROOT / "data_processed" / "modeling_tables"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "model_outputs"
SENSITIVITY_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "sensitivity_tables"
ANNUAL_EQI_DIR = PROJECT_ROOT / "data_processed" / "annual_eqi_default"
START_YEAR = 2001
END_YEAR = 2020
YEARS = list(range(START_YEAR, END_YEAR + 1))
MAP_PROJECTION = "ESRI:102022"
NEAR_STABLE_THRESHOLD = 0.05

RANDOM_SEED = 42

XGB_PARAMS = {
    "n_estimators": 600,
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}
