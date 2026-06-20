from __future__ import annotations

import pandas as pd

from config import MODELING_TABLE_DIR, MODEL_OUTPUT_DIR
from model_utils import ensure_dir, fit_xgb_with_dummies, make_xy, shap_summary


def main() -> None:
    df = pd.read_csv(MODELING_TABLE_DIR / "table_temporal_anomalies_panel.csv")
    response = "EQI_anom"
    predictor_cols = [
        "Precip_anom", "Temp_anom", "Tmax_anom", "Tmin_anom", "Dewpoint_anom", "WS10_anom",
        "Precip_anom_lag1", "Temp_anom_lag1", "Tmax_anom_lag1", "Tmin_anom_lag1",
        "Dewpoint_anom_lag1", "WS10_anom_lag1", "LC_change_indicator",
        "Soil_pH", "Elevation", "Baseline_EQI", "Baseline_LC_class", "Baseline_Barren_fraction",
    ]
    keep = [response, "unit_id", "block_100km", "block_200km"] + [
        c for c in predictor_cols if c in df.columns
    ]
    df = df[keep]
    drop_columns = ["unit_id", "block_100km", "block_200km"]
    X, y = make_xy(df, response, drop_columns)
    model, X2 = fit_xgb_with_dummies(X, y)

    out_dir = ensure_dir(MODEL_OUTPUT_DIR)
    shap_summary(model, X2).to_csv(
        out_dir / "model3_temporal_anomalies_shap.csv",
        index=False,
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
