"""
AI-DRIVEN RENEWABLE GRID INTEGRATION (CAPSTONE PROJECT)
=========================================================
An end-to-end pipeline that combines three separate skills into one workflow:

  STAGE 1 - AI FORECASTING (scikit-learn)
            Predict tomorrow's hourly Load and Solar generation from
            7 days of historical data.

  STAGE 2 - OPTIMIZATION (PyPSA)
            Using the Stage 1 forecast as input, find the least-cost
            hourly dispatch across Grid Supply, Solar PV, and Battery
            Storage.

  STAGE 3 - SUBSTATION VALIDATION (pandapower)
            Take the peak-demand hour from the optimized dispatch and
            build a real 132kV/11kV substation model to check that the
            transformer loading and bus voltages stay within safe
            limits, and run a short-circuit fault study.

  STAGE 4 - RESULTS
            Save all data tables and print a summary of the full
            pipeline.

This mirrors a realistic workflow: forecast demand -> plan the cheapest
generation mix -> confirm the physical grid equipment can actually
deliver it safely.
"""

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("pypsa").setLevel(logging.ERROR)
logging.getLogger("linopy").setLevel(logging.ERROR)
logging.getLogger("pandapower").setLevel(logging.ERROR)

import numpy as np
import pandas as pd

# ============================================================
# STAGE 1: AI FORECASTING (scikit-learn)
# ============================================================
print("=" * 70)
print("STAGE 1: AI FORECASTING - Predicting Tomorrow's Load & Solar")
print("=" * 70)

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

np.random.seed(42)

days = 7
hours_per_day = 24
total_hours = days * hours_per_day
hours = np.arange(total_hours).reshape(-1, 1)

# 7 days of historical hourly Load (MW)
daily_load_pattern = np.array([10, 9, 8, 8, 9, 12, 15, 18, 20, 19, 18, 17,
                                16, 15, 14, 13, 12, 14, 16, 18, 15, 13, 11, 10])
load_data = np.tile(daily_load_pattern, days) + np.random.normal(0, 1.2, total_hours)
load_data = np.round(load_data, 2)

# 7 days of historical hourly Solar (MW)
daily_solar_pattern = np.array([0, 0, 0, 0, 0, 0.5, 2, 5, 8, 11, 13, 14,
                                 14, 13, 11, 8, 5, 2, 0.5, 0, 0, 0, 0, 0])
solar_data = np.tile(daily_solar_pattern, days) + np.random.normal(0, 0.3, total_hours)
solar_data = np.clip(solar_data, 0, None)
solar_data = np.round(solar_data, 2)

historical_df = pd.DataFrame({
    "Hour_Index": hours.flatten(),
    "Day": (hours.flatten() // 24) + 1,
    "Hour_of_Day": hours.flatten() % 24,
    "Load_MW": load_data,
    "Solar_MW": solar_data
})
historical_df.to_csv("results/1_historical_data.csv", index=False)

# Train-test split (time-ordered, no shuffle)
X_train, X_test, y_train_load, y_test_load = train_test_split(
    hours, load_data, test_size=0.2, random_state=42, shuffle=False)
_, _, y_train_solar, y_test_solar = train_test_split(
    hours, solar_data, test_size=0.2, random_state=42, shuffle=False)

load_model = LinearRegression().fit(X_train, y_train_load)
solar_model = LinearRegression().fit(X_train, y_train_solar)

load_mae = mean_absolute_error(y_test_load, load_model.predict(X_test))
solar_mae = mean_absolute_error(y_test_solar, solar_model.predict(X_test))
print(f"Load Forecast Accuracy  (MAE): {round(load_mae, 2)} MW")
print(f"Solar Forecast Accuracy (MAE): {round(solar_mae, 2)} MW")

# Forecast the next 24 hours (Day 8)
day8_hours = np.arange(total_hours, total_hours + 24).reshape(-1, 1)
forecast_load = np.clip(load_model.predict(day8_hours), 0, None)
forecast_solar = np.clip(solar_model.predict(day8_hours), 0, None)

forecast_df = pd.DataFrame({
    "Hour": np.arange(24),
    "Forecast_Load_MW": np.round(forecast_load, 2),
    "Forecast_Solar_MW": np.round(forecast_solar, 2),
})
forecast_df.to_csv("results/2_day8_forecast.csv", index=False)
print("\nDay 8 Forecast (first 6 hours):")
print(forecast_df.head(6).to_string(index=False))
print("\nSaved: results/1_historical_data.csv, results/2_day8_forecast.csv")


# ============================================================
# STAGE 2: OPTIMIZATION (PyPSA)
# ============================================================
print("\n" + "=" * 70)
print("STAGE 2: OPTIMIZATION - Least-Cost Dispatch Using the Forecast")
print("=" * 70)

import pypsa

network = pypsa.Network()
network.set_snapshots(range(24))

network.add("Bus", "Main_Bus", v_nom=11)

# Time-of-use grid price - cheap at night, expensive during evening peak
grid_price = np.array([12, 12, 12, 12, 13, 14, 16, 18, 20, 22, 24, 25,
                        24, 22, 20, 19, 22, 28, 32, 30, 24, 18, 14, 12])

network.add("Generator", "Grid_Supply", bus="Main_Bus",
            p_nom=30, marginal_cost=grid_price, control="Slack")

network.add("Generator", "Solar_PV", bus="Main_Bus",
            p_nom=25, marginal_cost=0,
            p_max_pu=(forecast_solar / 25).clip(0, 1))

network.add("StorageUnit", "Battery", bus="Main_Bus",
            p_nom=8, max_hours=4, efficiency_store=0.95,
            efficiency_dispatch=0.95, marginal_cost=1)

network.add("Load", "Plant_Load", bus="Main_Bus", p_set=forecast_load)

network.optimize(solver_name="highs", solver_options={"output_flag": False})

dispatch_df = pd.DataFrame({
    "Hour": np.arange(24),
    "Load_MW": np.round(forecast_load, 2),
    "Grid_MW": np.round(network.generators_t.p["Grid_Supply"].values, 2),
    "Solar_MW": np.round(network.generators_t.p["Solar_PV"].values, 2),
    "Battery_MW": np.round(network.storage_units_t.p["Battery"].values, 2),
})
dispatch_df.to_csv("results/3_optimized_dispatch.csv", index=False)

total_cost = network.objective
print(f"Total 24-hour operating cost: {round(total_cost, 2)} cost units")
print("\nOptimized Dispatch (first 6 hours):")
print(dispatch_df.head(6).to_string(index=False))
print("\nSaved: results/3_optimized_dispatch.csv")


# ============================================================
# STAGE 3: SUBSTATION VALIDATION (pandapower)
# ============================================================
print("\n" + "=" * 70)
print("STAGE 3: SUBSTATION VALIDATION - Checking Peak-Hour Feasibility")
print("=" * 70)

import pandapower as pp
import pandapower.shortcircuit as sc

# Find the peak load hour from the optimized dispatch
peak_hour_idx = dispatch_df["Load_MW"].idxmax()
peak_load_mw = dispatch_df.loc[peak_hour_idx, "Load_MW"]
peak_grid_mw = max(dispatch_df.loc[peak_hour_idx, "Grid_MW"], 0.01)
print(f"Peak demand hour: {peak_hour_idx}:00  |  Load = {peak_load_mw} MW  |  Grid draw = {round(peak_grid_mw,2)} MW")

net = pp.create_empty_network(name="Capstone Substation")

bus_hv = pp.create_bus(net, vn_kv=132, name="Bus 1 - Grid Side (132kV)")
bus_lv = pp.create_bus(net, vn_kv=11, name="Bus 2 - Plant Side (11kV)")

pp.create_ext_grid(net, bus=bus_hv, vm_pu=1.0, name="Grid Supply")

pp.create_transformer_from_parameters(
    net, hv_bus=bus_hv, lv_bus=bus_lv, sn_mva=25,
    vn_hv_kv=132, vn_lv_kv=11, vk_percent=8.5, vkr_percent=0.5,
    pfe_kw=0, i0_percent=0, name="Transformer T1"
)

# Load the transformer with the peak-hour grid draw from Stage 2
pp.create_load(net, bus=bus_lv, p_mw=peak_grid_mw,
                q_mvar=peak_grid_mw * 0.33, name="Plant Load (Peak Hour)")

pp.runpp(net)

net.ext_grid["s_sc_max_mva"] = 1000
net.ext_grid["rx_max"] = 0.1
sc.calc_sc(net, fault="3ph", case="max")

substation_results = pd.DataFrame({
    "Bus": net.bus["name"].values,
    "Voltage_pu": np.round(net.res_bus["vm_pu"].values, 4),
    "Fault_Current_kA": np.round(net.res_bus_sc["ikss_ka"].values, 2),
})
substation_results.to_csv("results/4_substation_validation.csv", index=False)

trafo_loading = net.res_trafo["loading_percent"].iloc[0]
print(f"Transformer loading at peak hour: {round(trafo_loading, 1)}%")
print(substation_results.to_string(index=False))

if trafo_loading < 100:
    print("\nResult: Transformer handles the peak-hour dispatch safely (loading < 100%).")
else:
    print("\nResult: WARNING - transformer is overloaded at the peak hour.")

print("\nSaved: results/4_substation_validation.csv")

# Save a one-row pipeline summary
summary_df = pd.DataFrame({
    "Metric": ["Load Forecast MAE (MW)", "Solar Forecast MAE (MW)",
               "Total 24h Operating Cost", "Peak Hour", "Peak Load (MW)",
               "Transformer Loading at Peak (%)"],
    "Value": [round(load_mae, 2), round(solar_mae, 2), round(total_cost, 2),
              f"{peak_hour_idx}:00", peak_load_mw, round(trafo_loading, 1)]
})
summary_df.to_csv("results/5_pipeline_summary.csv", index=False)

print("\n" + "=" * 70)
print("PIPELINE COMPLETE - Forecast -> Optimize -> Validate")
print("=" * 70)
print("Run 'generate_charts.py' next to create the visualizations.")
