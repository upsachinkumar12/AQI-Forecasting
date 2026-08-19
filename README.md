# AQI Forecasting of Indian Cities

Forecasting PM2.5 concentration at multiple air-quality monitoring stations in Delhi using historical hourly pollutant and meteorological data. The project builds and compares classical ML models (Random Forest, XGBoost) against deep learning architectures (ANN, CNN, LSTM, and a hybrid CNN-LSTM) to predict short-term PM2.5 levels.

This README documents `forecasting2.ipynb`, the notebook containing the data pipeline, feature engineering, and model training/evaluation used in this project.

## 📌 Overview
The notebook ingests hourly station-level air quality data, engineers time-based and lag features, and trains several regression models to forecast PM2.5 (µg/m³). Model performance is compared across stations using R² and RMSE, with visualizations of feature importance, actual-vs-predicted trends, and training/validation loss curves.

## 🗂️ Data
**Source:** Hourly station data (`Raw_data_1Hr_<year>_site_<station>_1Hr.csv`) for the years 2017–2024, organized in per-station folders (`Data/s1` … `Data/s7`).

**Stations covered:**
*   **s1:** Dwarka Sector 8, Delhi (DPCC)
*   **s2:** IGI Airport (T3), Delhi (IMD) *(dropped — empty feature data)*
*   **s3:** ITO, Delhi (CPCB) *(dropped — empty feature data)*
*   **s4:** Jahangirpuri, Delhi (DPCC)
*   **s5:** Jawaharlal Nehru Stadium, Delhi (DPCC)
*   **s6:** Vivek Vihar, Delhi (DPCC)
*   **s7:** Sri Aurobindo Marg, Delhi (DPCC)

**Meteorological features used:**
*   AT (°C) — Ambient Temperature
*   RH (%) — Relative Humidity
*   WS (m/s) — Wind Speed
*   WD (deg) — Wind Direction
*   RF (mm) — Rainfall
*   SR (W/mt²) — Solar Radiation
*   BP (mmHg) — Barometric Pressure

**Pollutant columns dropped (not used as model inputs):** NO, NOx, NH3, SO2, CO, Ozone, Benzene, Toluene, Xylene, O-Xylene, Eth-Benzene, MP-Xylene, TOT-RF, VWS.

**Target variable:** PM2.5 (µg/m³) *(the code also has commented-out support for multi-target forecasting of PM2.5, PM10, and NO2 together)*.

Each station's per-year CSVs are concatenated, resampled to a consistent hourly frequency, and combined across stations into a single merged dataset (`manas_230626_combined_data.csv` / `.xlsx`).

## ⚙️ Pipeline
*   **Data merging** — load each station's yearly CSVs, drop unused pollutant columns, set a datetime index, and resample to hourly means.
*   **Exploratory visualization** — monthly and yearly trends of PM2.5, PM10, and NO2 per station, plus meteorological feature trends, to identify seasonal patterns.
*   **Feature engineering (`add_new_features`):**
    *   Calendar features: `hour`, `day_of_week`, `month`, `year`
    *   Hand-tuned seasonal weights (`month_weight`) and diurnal weights (`hour_weight`) reflecting typical pollution seasonality/time-of-day patterns
    *   Lag features: `1hr_lag`, `2hr_lag`, `8hr_lag`, `1day_lag` of PM2.5, computed on a reindexed continuous hourly time series
*   **Preprocessing** — 80/20 chronological train/test split, feature and target scaling with `StandardScaler`.
*   **Modeling** — trained per-station, with and without lag features:
    *   **Random Forest Regressor** (tuned: `n_estimators=294`, `max_depth=20`, `min_samples_split=2`, `min_samples_leaf=1`), with `RandomizedSearchCV` used for hyperparameter search
    *   **XGBoost Regressor** (tuned: `n_estimators=294`, `max_depth=20`, `learning_rate≈0.0255`, `min_child_weight=2`, `subsample≈0.743`)
    *   **ANN** — Dense(128) → Dropout → Dense(64) → Dropout → Dense(1), Adam optimizer, MSE loss
    *   **CNN (1D)** — Conv1D(128) → Dropout → Flatten → Dense(64) → Dropout → Dense(1)
    *   **LSTM** — single-step and sequence-based (`timesteps=3`) variants
    *   **Hybrid CNN-LSTM** — Conv1D → LSTM → Dense layers, on sequence input
*   **Evaluation** — R² and RMSE on train/test splits for every model and station, visualized via bar charts (`graph_performance`) and actual-vs-predicted / loss-curve plots.

## 📊 Metrics Used
*   **R² score (train & test)** — variance explained
*   **RMSE (root_mean_squared_error, train & test)** — prediction error magnitude

Results are computed and plotted per station, so performance can vary by location — the notebook is set up to compare model types (RF vs. XGBoost vs. deep learning) side by side across all seven Delhi stations, and with vs. without lag features.

## 🛠️ Tech Stack
*   **Data/analysis:** pandas, NumPy, Matplotlib
*   **Classical ML:** scikit-learn (`RandomForestRegressor`, `StandardScaler`, `RandomizedSearchCV`, `r2_score`, `root_mean_squared_error`), XGBoost (`XGBRegressor`)
*   **Deep learning:** Keras (`Sequential`, `Dense`, `Dropout`, `Flatten`, `Conv1D`, `LSTM`)

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy matplotlib scikit-learn xgboost keras tensorflow openpyxl
```

### Data setup
Place the raw station CSVs under a `Data/` directory in the repo root, following the expected structure:
```
Data/
├── s1/Raw_data_1Hr_2017_site_1422_Dwarka-Sector_8_Delhi_DPCC__1Hr.csv
├── s1/Raw_data_1Hr_2018_site_1422_Dwarka-Sector_8_Delhi_DPCC__1Hr.csv
│   ... (2017–2024, one file per year per station)
├── s4/...
├── s5/...
├── s6/...
└── s7/...
```
*(s2 and s3 — IGI Airport T3 and ITO — are read in but dropped later in the notebook due to missing meteorological feature data.)*

### Run
```bash
jupyter notebook forecasting2.ipynb
```
Run cells top-to-bottom: Imports → Feature/model definitions → Helper functions → Data Merging → Data Visualization → ML Models (Random Forest, XGBoost) → Deep Learning (ANN, CNN, LSTM, Hybrid CNN-LSTM).

## 📁 Project Structure
```
AQI-Forecasting-of-Indian-Cities/
├── forecasting2.ipynb   # Data pipeline, feature engineering, ML + DL modeling for PM2.5 forecasting
└── README.md
```

## 🔮 Notes / Future Work
*   The notebook ends with a "Forecasting" section header that isn't yet built out — extending this into an actual future-horizon forecast (using the defined `1year_lag`/`feature_forcast` set) is a natural next step.
*   Multi-pollutant forecasting (PM2.5 + PM10 + NO2 jointly) is scaffolded in the code (commented-out target list) but not yet trained.
*   IGI Airport (T3) and ITO stations are currently excluded due to missing meteorological data — worth revisiting if a more complete data source becomes available.
