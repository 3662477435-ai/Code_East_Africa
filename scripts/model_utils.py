from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from xgboost import XGBRegressor

from config import RANDOM_SEED, XGB_PARAMS


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_xy(
    df: pd.DataFrame,
    response: str,
    drop_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    drop_columns = drop_columns or []
    data = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[response]).copy()
    y = data[response]
    X = data.drop(columns=[response] + [c for c in drop_columns if c in data.columns], errors="ignore")
    X = X.drop(
        columns=[c for c in ["Longitude", "Latitude", "Row", "Column", "Year", "year"] if c in X.columns],
        errors="ignore",
    )
    return X, y


def fit_xgb_with_dummies(X: pd.DataFrame, y: pd.Series) -> tuple[XGBRegressor, pd.DataFrame]:
    X2 = pd.get_dummies(X, dummy_na=True)
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X2, y)
    return model, X2


def shap_summary(model: XGBRegressor, X: pd.DataFrame, sample_size: int = 5000) -> pd.DataFrame:
    if len(X) > sample_size:
        Xs = X.sample(sample_size, random_state=RANDOM_SEED)
    else:
        Xs = X
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(Xs))
    mean_abs = np.abs(values).mean(axis=0)
    mean_sign = np.sign(values).mean(axis=0)
    out = pd.DataFrame({
        "Feature": Xs.columns,
        "MeanAbsSHAP": mean_abs,
        "MeanSignSHAP": mean_sign,
    })
    out["ContributionPct"] = out["MeanAbsSHAP"] / out["MeanAbsSHAP"].sum() * 100
    return out.sort_values("MeanAbsSHAP", ascending=False)


def cv_metrics(
    df: pd.DataFrame,
    response: str,
    drop_columns: list[str],
    group_col: str | None = None,
    n_splits: int = 5,
) -> dict[str, float]:
    X, y = make_xy(df, response, drop_columns + ([group_col] if group_col else []))
    X = pd.get_dummies(X, dummy_na=True)
    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    if group_col:
        groups = df.loc[X.index, group_col]
        splitter = GroupKFold(n_splits=min(n_splits, groups.nunique()))
        splits = splitter.split(X, y, groups)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
        splits = splitter.split(X, y)

    preds = pd.Series(index=y.index, dtype="float64")
    for train_idx, test_idx in splits:
        model = XGBRegressor(**XGB_PARAMS)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds.iloc[test_idx] = model.predict(X.iloc[test_idx])

    return {
        "R2": float(r2_score(y, preds)),
        "RMSE": float(np.sqrt(mean_squared_error(y, preds))),
        "MAE": float(mean_absolute_error(y, preds)),
    }
