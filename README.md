# AI-Driven Renewable Grid Integration (Capstone Project)

An end-to-end pipeline that combines **AI forecasting**, **renewable energy
optimization**, and **traditional power systems validation** into a single
realistic workflow — connecting three separate skills built in earlier
projects into one system.

## The Pipeline

```
STAGE 1                STAGE 2                  STAGE 3
Forecast          →    Optimize            →     Validate
(scikit-learn)         (PyPSA)                   (pandapower)

Predict tomorrow's      Find the least-cost       Confirm the substation
hourly Load & Solar     24-hour dispatch across    equipment (transformer,
from 7 days of          Grid + Solar + Battery,    buses) can safely handle
historical data          using the forecast as     the resulting peak-hour
                          the demand input           power flow, and run a
                                                       short-circuit study
```

This mirrors how a real grid/energy team would work: **forecast demand →
plan the cheapest generation mix → confirm the physical equipment can
actually deliver it safely.**

## Why This Matters

Most student projects stop at one of these three steps in isolation. This
capstone chains them together — the forecast's output becomes the
optimizer's input, and the optimizer's output becomes the substation
model's input — demonstrating a complete, realistic grid-planning
workflow rather than three disconnected exercises.

## Project Structure

```
AI_Driven_Renewable_Grid_Integration/
├── capstone_pipeline.py     # Runs all 3 stages end-to-end
├── generate_charts.py        # Generates all visualizations
├── requirements.txt
├── README.md
├── .gitignore
└── results/
    ├── 1_historical_data.csv / .png
    ├── 2_day8_forecast.csv / .png
    ├── 3_optimized_dispatch.csv / .png
    ├── 4_substation_validation.csv / .png
    ├── 5_pipeline_summary.csv
    └── AI_Driven_Renewable_Grid_Integration_Presentation.pptx
```

## How to Run

```bash
pip install -r requirements.txt
python capstone_pipeline.py
python generate_charts.py
```

## Results Summary

| Stage | Metric | Value |
|---|---|---|
| Forecasting | Load Forecast MAE | 2.85 MW |
| Forecasting | Solar Forecast MAE | 4.70 MW |
| Optimization | Total 24h Operating Cost | 3,710.84 cost units |
| Optimization | Peak Demand Hour | 23:00 |
| Validation | Transformer Loading at Peak | 38.3% (safe, < 100%) |
| Validation | 11kV Bus Fault Current | 12.89 kA |

The transformer comfortably handles the optimizer's peak-hour dispatch —
confirming the recommended generation plan is not just cost-optimal, but
also physically feasible for the substation equipment.

### Stage 1 — Historical Data & Forecast
![Historical Data](results/1_historical_data.png)
![Day 8 Forecast](results/2_day8_forecast.png)

### Stage 2 — Optimized Dispatch
![Optimized Dispatch](results/3_optimized_dispatch.png)

### Stage 3 — Substation Validation
![Substation Validation](results/4_substation_validation.png)

## Tech Stack

- **pandapower** — substation modeling, load flow, short-circuit analysis
- **PyPSA** — least-cost generation dispatch optimization
- **scikit-learn** — Linear Regression load & solar forecasting
- **pandas / numpy / matplotlib** — data handling and visualization

## Limitations & Next Steps

- Forecasting uses a simple Linear Regression on synthetic data; a
  production system would use real historical utility data and a model
  that captures daily/weekly seasonality (e.g. cyclical features or
  gradient boosting).
- The substation model checks only the single peak-demand hour; a fuller
  study would run load flow for all 24 hours of the optimized dispatch.
- Grid fault-level and tariff figures are illustrative placeholders —
  a real study would use utility-supplied values.

## Author

Muhammad Shahzaib — B.E. Electrical Engineering (Power Systems), Air University
