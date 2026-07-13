from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from scipy import stats

from config import END_YEAR, PROJECT_ROOT, SENSITIVITY_OUTPUT_DIR, START_YEAR
from model_utils import ensure_dir


YEARS = range(START_YEAR, END_YEAR + 1)
OPEN_IGBP = {6, 7, 8, 9, 10}  # shrubland, woody savanna, savanna and grassland
TREND_CLASSES = {
    -2: "Significant degradation",
    -1: "Non-significant degradation",
    0: "Near stable",
    1: "Non-significant improvement",
    2: "Significant improvement",
}
TREND_DIR = PROJECT_ROOT / "data_processed" / "eqi_trends"
COMPONENT_DIR = PROJECT_ROOT / "data_processed" / "component_trends"
LAND_COVER_DIR = PROJECT_ROOT / "data_processed" / "landcover_reclass"


def read_raster(path):
    with rasterio.open(path) as src:
        array = src.read(1, masked=True).astype("float64").filled(np.nan)
    return array


def land_cover_path(year: int):
    for name in [f"LC_raw_{year}.tif", f"LC_reclass_{year}.tif"]:
        candidate = LAND_COVER_DIR / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No land-cover raster found for {year} in {LAND_COVER_DIR}")


def area_weights(reference_path):
    with rasterio.open(reference_path) as src:
        transform = src.transform
        height, width = src.height, src.width
    radius_m = 6_371_008.8
    delta_lon = np.deg2rad(abs(transform.a))
    row = np.arange(height)
    north = transform.f + row * transform.e
    south = transform.f + (row + 1) * transform.e
    row_area = radius_m**2 * delta_lon * np.abs(np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south)))
    return np.broadcast_to(row_area[:, None], (height, width))


def jaccard(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else np.nan


def main():
    class_path = TREND_DIR / "EQI_default_trend_class.tif"
    classes = read_raster(class_path)
    valid = np.isfinite(classes)
    baseline_open = valid & np.isin(read_raster(land_cover_path(START_YEAR)), list(OPEN_IGBP))
    persistent_open = valid.copy()
    for year in YEARS:
        persistent_open &= np.isin(read_raster(land_cover_path(year)), list(OPEN_IGBP))
    domains = {
        "Full valid map": valid,
        "2001 baseline open vegetation": baseline_open,
        "Persistent open vegetation (2001-2020)": persistent_open,
    }
    weights = area_weights(class_path)
    full_area = weights[valid].sum()
    rows = []
    for domain, mask in domains.items():
        area = weights[mask].sum()
        for code, label in TREND_CLASSES.items():
            selected = mask & (classes == code)
            rows.append({
                "Domain": domain,
                "Trend class": label,
                "Domain share of full valid geodesic area (%)": 100 * area / full_area,
                "Geodesic area share within domain (%)": 100 * weights[selected].sum() / area,
                "Valid-pixel share within domain (%)": 100 * selected.sum() / mask.sum(),
            })
    out = ensure_dir(SENSITIVITY_OUTPUT_DIR)
    pd.DataFrame(rows).to_csv(out / "open_vegetation_domain_trend_sensitivity.csv", index=False)

    eqi_slope = read_raster(TREND_DIR / "EQI_default_sen_slope.tif")
    component_rows = []
    for component in ["FVC", "LAI_norm", "GPP_norm"]:
        slope = read_raster(COMPONENT_DIR / f"{component}_sen_slope.tif")
        classes_component = read_raster(COMPONENT_DIR / f"{component}_trend_class.tif")
        usable = baseline_open & np.isfinite(eqi_slope) & np.isfinite(slope)
        component_rows.append({
            "Component": component,
            "Slope-map Spearman rho": stats.spearmanr(eqi_slope[usable], slope[usable]).statistic,
            "Improvement Jaccard": jaccard(baseline_open & (classes_component == 2), baseline_open & (classes == 2)),
            "Degradation Jaccard": jaccard(baseline_open & (classes_component == -2), baseline_open & (classes == -2)),
        })
    pd.DataFrame(component_rows).to_csv(out / "open_vegetation_component_consistency.csv", index=False)


if __name__ == "__main__":
    main()
