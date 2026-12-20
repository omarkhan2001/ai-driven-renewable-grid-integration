import pandas as pd

from stage1_forecasting.forecast_model import predict_next_day_load
from stage2_optimization.optimize_dispatch import run_optimization
from stage3_substation.substation_check import check_substation

results = []

for day in range(5):
    forecast = predict_next_day_load(day)
    dispatch = run_optimization(forecast)
    loading = check_substation(dispatch)

    results.append({    "day": day + 1,
    "forecast_mw": round(float(max(forecast["load"])), 2),
    "loading_pct": round(float(loading), 2)})

pd.DataFrame(results).to_csv('results/5day_results.csv', index=False)