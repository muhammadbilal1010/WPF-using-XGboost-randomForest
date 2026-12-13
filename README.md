# WPF Using Random Forest and XGBoost

Wind Power Forecasting (WPF) using Random Forest and XGBoost regression models, as part of a Final Year Project on wind power forecasting with a hybrid AI/ML + WAsP model.

## Overview

This project predicts wind turbine active power output from turbine sensor and weather measurements, and compares two ensemble regression models:

1. **Random Forest Regressor** — 100 trees, maximum depth 12
2. **XGBoost Regressor** — 200 trees, learning rate 0.05, maximum depth 6

It also compares three XGBoost feature sets to study the accuracy trade-off between a full sensor set, a reduced kinetics-only set, and wind speed alone.

## Dataset

- Source: Kaggle wind power forecasting dataset (`theforcecoder/wind-power-forecasting`), file `Turbine_Data.csv`
- Target variable: `ActivePower`
- Initial shape: 118,224 rows x 21 columns, 10-minute turbine records
- After removing duplicates: 95,185 rows
- After removing negative active power values: 78,989 rows
- Modelling data after selecting features and dropping missing values: 51,828 rows
- Chronological split: 41,462 training samples (first 80%) and 10,366 testing samples (last 20%), with no shuffling

## Features

The main models use eight features selected for their strong correlation with active power:

- `WindSpeed`
- `RotorRPM`
- `GeneratorRPM`
- `BearingShaftTemperature`
- `GearboxBearingTemperature`
- `GearboxOilTemperature`
- `GeneratorWinding1Temperature`
- `GeneratorWinding2Temperature`

Wind speed alone has a Pearson correlation of about 0.938 with active power, followed closely by rotor RPM and generator RPM.

## Results Summary

| Model | R2 | MAE | RMSE |
|---|---:|---:|---:|
| Random Forest | 0.996747 | 19.841947 | 27.991127 |
| XGBoost | **0.996892** | **19.550609** | **27.358116** |

XGBoost performed best on the test set, with the highest R2 and the lowest MAE and RMSE.

### XGBoost Feature-Set Comparison

| Feature set | Features | R2 | MAE | RMSE |
|---|---|---:|---:|---:|
| Full (kinetics + thermal) | 8 | 0.996892 | 19.550609 | 27.358116 |
| Reduced (kinetics only) | 3 | 0.996738 | 19.928955 | 28.031536 |
| Single feature (wind speed) | 1 | 0.976443 | 53.702577 | 75.324546 |

Using only wind speed, rotor RPM and generator RPM keeps almost the same accuracy as the full sensor set, while wind speed alone is noticeably weaker. Full details are in [results.md](results.md).

## Output Screenshots

### R2 Comparison

![R2 Comparison](images/r2-comparison.png)

### Error Comparison

![Error Comparison](images/error-comparison.png)

### Feature-Set Comparison

![Feature-Set Comparison](images/feature-set-comparison.png)

The notebook also contains daily and monthly trend plots, a correlation heatmap, and an actual vs predicted plot for the first 100 test samples.

## Project Files

- `WIND_POWER_FORECASTING(PROTOTYPE)_.ipynb` — original Colab notebook with exploration, training and plots
- `main.py` — clean script version of the modelling pipeline
- `results.md` — full results and interpretation
- `requirements.txt` — Python dependencies
- `images/` — output charts

## How to Run

1. Install dependencies: `pip install -r requirements.txt`
2. Download the Kaggle dataset and place `Turbine_Data.csv` in the project folder, or run the notebook in Colab, where the dataset is downloaded with `kagglehub`.
3. Run `python main.py`, or open the notebook and run all cells.

Live notebook: [Open in Google Colab](https://colab.research.google.com/drive/1O6NaNbEc0oI9adyy8Ki8jTEPTxuIbMos?usp=sharing)

## Technologies

Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Jupyter Notebook, Google Colab

## Author

Muhammad Bilal — Final-year Computer Engineering, COMSATS University. Final Year Project: Wind Power Forecasting using a hybrid AI/ML + WAsP model.
