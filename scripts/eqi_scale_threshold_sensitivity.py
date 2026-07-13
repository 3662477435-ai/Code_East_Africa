from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from scipy import stats

from config import ANNUAL_EQI_DIR, END_YEAR, MAP_PROJECTION, NEAR_STABLE_THRESHOLD, SENSITIVITY_OUTPUT_DIR, START_YEAR, YEARS
from model_utils import ensure_dir


def bh_fdr(p: np.ndarray) -> np.ndarray:
    q = np.full(p.shape, np.nan, dtype="float32")
    valid = np.isfinite(p)
    ranked_index = np.argsort(p[valid])
    ranked = p[valid][ranked_index]
    adjusted = np.minimum.accumulate((ranked * len(ranked) / (np.arange(len(ranked)) + 1))[::-1])[::-1]
    values = np.empty_like(adjusted)
    values[ranked_index] = np.clip(adjusted, 0, 1)
    q[valid] = values
    return q


def sen_mk(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    years = np.asarray(YEARS, dtype="float64")
    n, m = stack.shape
    slope = np.full(m, np.nan, dtype="float32")
    pval = np.full(m, np.nan, dtype="float32")
    valid = np.isfinite(stack).sum(axis=0) >= 14
    values = stack[:, valid]
    terms, s = [], np.zeros(values.shape[1])
    for i in range(n - 1):
        for j in range(i + 1, n):
            diff = values[j] - values[i]
            terms.append(diff / (years[j] - years[i]))
            s += np.sign(diff)
    slope[valid] = np.nanmedian(np.vstack(terms), axis=0)
    var_s = n * (n - 1) * (2 * n + 5) / 18
    z = np.where(s > 0, (s - 1) / np.sqrt(var_s), np.where(s < 0, (s + 1) / np.sqrt(var_s), 0))
    pval[valid] = 2 * (1 - stats.norm.cdf(np.abs(z)))
    return slope, pval


def main() -> None:
    paths = [ANNUAL_EQI_DIR / f"EQI_{year}.tif" for year in YEARS]
    with rasterio.open(paths[0]) as src:
        transform, width, height = calculate_default_transform(src.crs, MAP_PROJECTION, src.width, src.height, *src.bounds, resolution=5000)
    stack = []
    for path in paths:
        target = np.full((height, width), np.nan, dtype="float32")
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), target, src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata, dst_transform=transform, dst_crs=MAP_PROJECTION, dst_nodata=np.nan, resampling=Resampling.average)
        stack.append(target)
    slope, pval = sen_mk(np.stack(stack).reshape(len(YEARS), -1))
    q = bh_fdr(pval)
    valid = np.isfinite(slope) & np.isfinite(q)
    rows = []
    for threshold in [0.0, 0.025, 0.05, 0.075, 0.10]:
        stable = valid & (np.abs(slope) < threshold)
        improve = valid & (slope > 0) & (q < 0.05) & ~stable
        degrade = valid & (slope < 0) & (q < 0.05) & ~stable
        rows.append({"Near-stable threshold (EQI yr-1)": threshold, "Significant improvement (%)": 100 * improve.sum() / valid.sum(), "Significant degradation (%)": 100 * degrade.sum() / valid.sum(), "Near stable (%)": 100 * stable.sum() / valid.sum()})
    out = ensure_dir(SENSITIVITY_OUTPUT_DIR)
    pd.DataFrame(rows).to_csv(out / "eqi_threshold_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
