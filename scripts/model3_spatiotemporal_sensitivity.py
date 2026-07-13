from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from config import MODELING_TABLE_DIR, SENSITIVITY_OUTPUT_DIR, START_YEAR, XGB_PARAMS
from model_utils import ensure_dir, make_xy


CLIMATE = ["Precip", "Temp", "Tmax", "Tmin", "Dewpoint", "WS10"]
BASE = [
    "Precip_anom", "Temp_anom", "Tmax_anom", "Tmin_anom", "Dewpoint_anom", "WS10_anom",
    "LC_change_indicator", "Soil_pH", "Elevation", "Baseline_EQI",
    "Baseline_LC_class", "Baseline_Barren_fraction",
]


def strict_spatiotemporal_cv(df: pd.DataFrame, predictors: list[str]) -> dict[str, float | int | str]:
    response = "EQI_anom"
    keep = [response, "year", "unit_id", "block_200km"] + predictors
    data = df[keep].replace([np.inf, -np.inf], np.nan).dropna().copy()
    data["temporal_block"] = ((data["year"].astype(int) - START_YEAR) // 4).astype(int)
    X, y = make_xy(data, response, ["year", "unit_id", "block_200km", "temporal_block"])
    X = pd.get_dummies(X, dummy_na=True)
    data = data.loc[X.index]
    y = y.loc[X.index]
    preds = pd.Series(index=y.index, dtype="float64")

    for _, spatial_test_idx in GroupKFold(n_splits=5).split(X, y, data["block_200km"]):
        held_blocks = set(data.iloc[spatial_test_idx]["block_200km"])
        for temporal_block in sorted(data["temporal_block"].unique()):
            test = data["block_200km"].isin(held_blocks) & (data["temporal_block"] == temporal_block)
            train = ~data["block_200km"].isin(held_blocks) & (data["temporal_block"] != temporal_block)
            model = XGBRegressor(**XGB_PARAMS)
            model.fit(X.loc[train], y.loc[train])
            preds.loc[X.index[test]] = model.predict(X.loc[test])

    ok = preds.notna()
    return {
        "N unit-years": int(ok.sum()),
        "R2": float(r2_score(y.loc[ok], preds.loc[ok])),
        "RMSE": float(np.sqrt(mean_squared_error(y.loc[ok], preds.loc[ok]))),
        "MAE": float(mean_absolute_error(y.loc[ok], preds.loc[ok])),
        "Validation": "200 km spatial plus four-year temporal holdout",
    }


def main() -> None:
    df = pd.read_csv(MODELING_TABLE_DIR / "table_temporal_anomalies_panel.csv")
    for variable in CLIMATE:
        df[f"{variable}_anom_lag2"] = df.groupby("unit_id")[f"{variable}_anom"].shift(2)
    variants = {
        "Contemporaneous climate only": BASE,
        "Current plus one-year lag": BASE + [f"{item}_anom_lag1" for item in CLIMATE],
        "Current plus one- and two-year lags": BASE + [f"{item}_anom_lag1" for item in CLIMATE] + [f"{item}_anom_lag2" for item in CLIMATE],
    }
    rows = []
    for name, predictors in variants.items():
        rows.append({"Model 3 predictor specification": name, "Predictor count": len(predictors), **strict_spatiotemporal_cv(df, predictors)})
    out = ensure_dir(SENSITIVITY_OUTPUT_DIR)
    pd.DataFrame(rows).to_csv(out / "model3_spatiotemporal_lag_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
