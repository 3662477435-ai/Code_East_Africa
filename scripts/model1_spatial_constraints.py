from __future__ import annotations

import pandas as pd

from config import MODELING_TABLE_DIR, MODEL_OUTPUT_DIR
from model_utils import ensure_dir, fit_xgb_with_dummies, make_xy, shap_summary


def main() -> None:
    df = pd.read_csv(MODELING_TABLE_DIR / "table_spatial_constraints.csv")
    response = "Mean_EQI_2001_2020"
    drop_columns = [
        "unit_id", "x_m", "y_m", "block_100km", "block_200km",
        "EQI_slope", "Precip_slope", "Temp_slope",
    ]
    X, y = make_xy(df, response, drop_columns)
    model, X2 = fit_xgb_with_dummies(X, y)

    out_dir = ensure_dir(MODEL_OUTPUT_DIR)
    shap_summary(model, X2).to_csv(
        out_dir / "model1_spatial_constraints_shap.csv",
        index=False,
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
