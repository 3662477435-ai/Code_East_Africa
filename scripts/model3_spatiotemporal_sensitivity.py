from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from config import END_YEAR, MODELING_TABLE_DIR, SENSITIVITY_OUTPUT_DIR, XGB_PARAMS
from model_utils import ensure_dir, make_xy


CLIMATE = ["Precip", "Temp", "Tmax", "Tmin", "Dewpoint", "WS10"]
BASE = [
    "Precip_anom", "Temp_anom", "Tmax_anom", "Tmin_anom", "Dewpoint_anom", "WS10_anom",
    "LC_change_indicator", "Soil_pH", "Elevation", "Baseline_EQI",
    "Baseline_LC_class", "Baseline_Barren_fraction",
]


COMMON_START_YEAR = 2003


def strict_spatiotemporal_cv(df: pd.DataFrame, predictors: list[str]) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    response = "EQI_anom"
    keep = [response, "year", "unit_id", "block_200km"] + predictors
    # Use the 2003-2020 support shared by the 0-, 1- and 2-year-lag variants.
    data = df.loc[df["year"].between(COMMON_START_YEAR, END_YEAR), keep]
    data = data.replace([np.inf, -np.inf], np.nan).dropna().copy()
    data["temporal_block"] = ((data["year"].astype(int) - COMMON_START_YEAR) // 4).astype(int)
    X, y = make_xy(data, response, ["year", "unit_id", "block_200km", "temporal_block"])
    X = pd.get_dummies(X, dummy_na=True)
    data = data.loc[X.index]
    y = y.loc[X.index]
    preds = pd.Series(index=y.index, dtype="float64")
    fold_rows = []

    for fold, (_, spatial_test_idx) in enumerate(GroupKFold(n_splits=5).split(X, y, data["block_200km"]), start=1):
        held_blocks = set(data.iloc[spatial_test_idx]["block_200km"])
        for temporal_block in sorted(data["temporal_block"].unique()):
            test = data["block_200km"].isin(held_blocks) & (data["temporal_block"] == temporal_block)
            train = ~data["block_200km"].isin(held_blocks) & (data["temporal_block"] != temporal_block)
            if test.sum() == 0 or train.sum() < 100:
                continue
            model = XGBRegressor(**XGB_PARAMS)
            model.fit(X.loc[train], y.loc[train])
            prediction = model.predict(X.loc[test])
            preds.loc[X.index[test]] = prediction
            fold_rows.append({
                "Spatial fold": fold,
                "Temporal block": int(temporal_block),
                "Test unit-years": int(test.sum()),
                "R2": float(r2_score(y.loc[test], prediction)),
                "RMSE": float(np.sqrt(mean_squared_error(y.loc[test], prediction))),
                "MAE": float(mean_absolute_error(y.loc[test], prediction)),
            })

    ok = preds.notna()
    fold_metrics = pd.DataFrame(fold_rows)
    return {
        "Common analysis years": f"{COMMON_START_YEAR}-{END_YEAR}",
        "N common unit-years": int(ok.sum()),
        "Pooled R2": float(r2_score(y.loc[ok], preds.loc[ok])),
        "Pooled RMSE": float(np.sqrt(mean_squared_error(y.loc[ok], preds.loc[ok]))),
        "Pooled MAE": float(mean_absolute_error(y.loc[ok], preds.loc[ok])),
        "Fold R2 mean": float(fold_metrics["R2"].mean()),
        "Fold R2 SD": float(fold_metrics["R2"].std(ddof=1)),
        "Fold RMSE mean": float(fold_metrics["RMSE"].mean()),
        "Fold RMSE SD": float(fold_metrics["RMSE"].std(ddof=1)),
        "Fold MAE mean": float(fold_metrics["MAE"].mean()),
        "Fold MAE SD": float(fold_metrics["MAE"].std(ddof=1)),
        "Validation": "200 km spatial plus leave-time-block-out",
        "Temporal direction": "not forward chaining",
    }, fold_metrics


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
    fold_tables = []
    for name, predictors in variants.items():
        summary, folds = strict_spatiotemporal_cv(df, predictors)
        rows.append({"Model 3 predictor specification": name, "Predictor count": len(predictors), **summary})
        folds.insert(0, "Model 3 predictor specification", name)
        fold_tables.append(folds)
    out = ensure_dir(SENSITIVITY_OUTPUT_DIR)
    pd.DataFrame(rows).to_csv(out / "model3_matched_sample_lag_sensitivity.csv", index=False)
    pd.concat(fold_tables, ignore_index=True).to_csv(out / "model3_matched_sample_lag_sensitivity_fold_metrics.csv", index=False)


if __name__ == "__main__":
    main()
