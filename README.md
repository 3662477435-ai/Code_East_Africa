# East Africa vegetation-based EQI model code

This repository contains the Python code used to fit the three XGBoost-SHAP
models and the global environmental-similarity analysis reported in the
manuscript "Productivity-associated vegetation change in East African open
ecosystems informs interpretation of satellite greening".

The repository is intended to make the statistical modelling step reproducible.
It does not redistribute the original MODIS, CHIRPS, ERA5, SoilGrids, SRTM or
land-cover rasters, which are public third-party datasets cited in the
manuscript.

## Models

- Model 1, spatial constraint model: response `Mean_EQI_2001_2020`.
- Model 2, temporal trend association model: response `EQI_Sen_slope`.
- Model 3, within-location annual anomaly model: response `EQI_anom`.

## Figure 8 global environmental similarity

`scripts/figure8_global_transferability.js` is a Google Earth Engine JavaScript
workflow for Figure 8. It defines East African water-limited shrubland, savanna
and grassland as the reference domain, compares global open vegetation systems
in a six-variable climate-productivity feature space, and exports a continuous
environmental-similarity score plus screening classes. The similarity map is a
bounded guide to where the East African interpretation can be tested. It is not
a map of global EQI trends or a causal attribution map.

The scripts assume that the three modelling tables have already been generated
from the processed raster data:

```text
data_processed/modeling_tables/table_spatial_constraints.csv
data_processed/modeling_tables/table_temporal_trends.csv
data_processed/modeling_tables/table_temporal_anomalies_panel.csv
```

These tables should be placed under the same project directory as this README,
or `PROJECT_ROOT` in `scripts/config.py` should be edited to point to their
location.

## Robustness and validation sensitivities

- `scripts/model3_spatiotemporal_sensitivity.py` evaluates the anomaly model
  under simultaneous 200 km spatial and contiguous temporal holdout. It compares
  0-, 1-, and 2-year climate-memory specifications on their shared 2003-2020
  unit-year sample and exports pooled plus fold-level metrics. This is a
  leave-time-block-out diagnostic, not a forward-chaining forecast test.
- `scripts/eqi_scale_threshold_sensitivity.py` repeats trend detection after
  5 km Africa Albers resampling and tests the near-stable threshold.
- `scripts/open_vegetation_domain_sensitivity.py` reports geodesic-area-weighted
  trend shares for a fixed 2001 shrubland/savanna/grassland domain and for a
  persistent-open-vegetation sensitivity domain.
- `scripts/annual_ndvi_input_screen.py` records the annual NDVI physical-range
  screen. It cannot reconstruct MOD13 observation-level QA filtering because the
  supplied annual rasters do not retain the original QA bit fields.

The corresponding modelling tables and compact source-data tables are included
in this repository. The large annual raster stack is regenerated from the
public source products listed in the manuscript.

## Environment

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

## Run

Run all three models:

```bash
python scripts/run_all_models.py
```

Or run each model separately:

```bash
python scripts/model1_spatial_constraints.py
python scripts/model2_temporal_trends.py
python scripts/model3_temporal_anomalies.py
```

Outputs are written to:

```text
outputs/model_outputs/
```

Each model writes a SHAP summary table containing feature name, mean absolute
SHAP value, signed mean SHAP direction and percentage contribution.

## Notes

Model 2 excludes baseline EQI and baseline EQI-component variables to avoid
circular model interpretation because FVC, LAI_norm and GPP_norm are components
of the response index. Model 3 excludes engineered multiplicative interaction
terms and uses current-year and one-year lagged climate anomalies plus static
modifiers.

## Licence

The model code is released under the MIT License.
