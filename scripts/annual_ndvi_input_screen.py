from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio

from config import PROJECT_ROOT, SENSITIVITY_OUTPUT_DIR, YEARS
from model_utils import ensure_dir


def main():
    ndvi_dir = PROJECT_ROOT / "source_data" / "NDVI"
    rows = []
    for year in YEARS:
        path = ndvi_dir / f"NDVI_{year}.tif"
        with rasterio.open(path) as src:
            values = src.read(1, masked=True).astype("float64").compressed()
        rows.append({
            "Year": year,
            "NDVI minimum": float(values.min()),
            "NDVI maximum": float(values.max()),
            "NDVI 1st percentile": float(np.quantile(values, 0.01)),
            "NDVI 99th percentile": float(np.quantile(values, 0.99)),
            "Outside physical screen [-0.2, 1.0] (%)": 100 * np.mean((values < -0.2) | (values > 1.0)),
        })
    ensure_dir(SENSITIVITY_OUTPUT_DIR)
    pd.DataFrame(rows).to_csv(SENSITIVITY_OUTPUT_DIR / "annual_ndvi_input_range_screen.csv", index=False)


if __name__ == "__main__":
    main()
