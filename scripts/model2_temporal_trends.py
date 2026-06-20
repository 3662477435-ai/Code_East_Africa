from __future__ import annotations

import pandas as pd

from config import MODELING_TABLE_DIR, MODEL_OUTPUT_DIR
from model_utils import ensure_dir, fit_xgb_with_dummies, make_xy, shap_summary


def main() -> None:
    df = pd.read_csv(MODELING_TABLE_DIR / "table_temporal_trends.csv")
    response = "EQI_Sen_slope"
    predictor_cols = [
        "Precip_mm_Sen_slope", "Temp_C_Sen_slope", "Tmax_C_Sen_slope", "Tmin_C_Sen_slope",
        "Dewpoint_C_Sen_slope", "WS10_ms_Sen_slope",
        "Delta_LC_Forest", "Delta_LC_Shrubland", "Delta_LC_Grassland", "Delta_LC_Savanna",
        "Delta_LC_Cropland", "Delta_LC_Wetland", "Delta_LC_Water", "Delta_LC_Barren",
        "Delta_LC_Impervious", "LC_transition_intensity", "Number_of_LC_changes",
        "Baseline_Soil_pH", "Baseline_Soil_CFVO", "Baseline_Soil_SOC", "Baseline_Soil_Clay",
        "Baseline_Soil_Sand", "Baseline_LC_class", "Baseline_Barren_fraction",
    ]
    keep = [response, "unit_id", "block_100km", "block_200km"] + [
        c for c in predictor_cols if c in df.columns
    ]
    df = df[keep]
    drop_columns = ["unit_id", "x_m", "y_m", "block_100km", "block_200km"]
    X, y = make_xy(df, response, drop_columns)
    model, X2 = fit_xgb_with_dummies(X, y)

    out_dir = ensure_dir(MODEL_OUTPUT_DIR)
    shap_summary(model, X2).to_csv(
        out_dir / "model2_temporal_trends_shap.csv",
        index=False,
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
