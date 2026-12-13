# Results — WPF Using Random Forest and XGBoost

Results taken from the notebook outputs in this repository (`WIND_POWER_FORECASTING(PROTOTYPE)_.ipynb`).

## Dataset and Split

- Kaggle dataset: `theforcecoder/wind-power-forecasting`, file `Turbine_Data.csv`
- Target: `ActivePower`
- Initial shape: 118,224 rows x 21 columns
- After dropping duplicates: 95,185 rows
- After removing negative active power: 78,989 rows
- Modelling data (8 features + target, missing values dropped): 51,828 rows
- Chronological 80/20 split: 41,462 training samples, 10,366 testing samples

## Main Model Comparison (8 Features)

| Model | Settings | R2 | MAE | RMSE |
|---|---|---:|---:|---:|
| Random Forest | 100 trees, max depth 12, random state 42 | 0.996747 | 19.841947 | 27.991127 |
| XGBoost | 200 trees, learning rate 0.05, max depth 6, random state 42 | 0.996892 | 19.550609 | 27.358116 |

XGBoost is the best model on the test set by all three metrics.

## XGBoost Feature-Set Comparison

| Feature set | Features used | R2 | MAE | RMSE |
|---|---|---:|---:|---:|
| Full (kinetics + thermal) | WindSpeed, RotorRPM, GeneratorRPM, BearingShaftTemperature, GearboxBearingTemperature, GearboxOilTemperature, GeneratorWinding1Temperature, GeneratorWinding2Temperature | 0.996892 | 19.550609 | 27.358116 |
| Reduced (kinetics only) | WindSpeed, RotorRPM, GeneratorRPM | 0.996738 | 19.928955 | 28.031536 |
| Single feature | WindSpeed | 0.976443 | 53.702577 | 75.324546 |

## Correlation With Active Power

Strongest Pearson correlations from the notebook analysis:

| Feature | Correlation |
|---|---:|
| WindSpeed | 0.937870 |
| RotorRPM | 0.935928 |
| GeneratorRPM | 0.934303 |
| GeneratorWinding2Temperature | 0.928769 |
| GeneratorWinding1Temperature | 0.927517 |
| GearboxOilTemperature | 0.801319 |
| GearboxBearingTemperature | 0.786150 |
| ReactivePower | 0.662808 |
| BearingShaftTemperature | 0.631922 |

## Interpretation

- Both ensemble models explain about 99.7% of the variance in active power on the chronological test set.
- The reduced three-feature XGBoost model (wind speed, rotor RPM, generator RPM) loses very little accuracy compared with the full eight-feature model, which is useful if fewer sensors are available.
- Wind speed alone still gives R2 0.976443, but its RMSE is almost three times higher, so the rotational speed measurements add important information.
- Features are contemporaneous turbine measurements from the same timestamp as the target, so this is a power estimation/forecasting model based on current turbine state rather than a multi-step-ahead weather forecast.
