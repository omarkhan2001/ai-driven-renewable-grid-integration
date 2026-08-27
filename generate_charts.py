"""
CHART GENERATION - AI-Driven Renewable Grid Integration (Capstone)
Generates all visualizations from the results produced by
capstone_pipeline.py
"""

import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 10

historical_df = pd.read_csv("results/1_historical_data.csv")
forecast_df = pd.read_csv("results/2_day8_forecast.csv")
dispatch_df = pd.read_csv("results/3_optimized_dispatch.csv")
substation_df = pd.read_csv("results/4_substation_validation.csv")


# ============================================================
# CHART 1: 7-DAY HISTORICAL DATA (Stage 1 input)
# ============================================================
plt.figure(figsize=(11, 5))
plt.plot(historical_df["Hour_Index"], historical_df["Load_MW"], label="Load (MW)", color="#1f4e79")
plt.plot(historical_df["Hour_Index"], historical_df["Solar_MW"], label="Solar (MW)", color="#f2a900")
plt.title("Stage 1 Input: 7-Day Historical Load & Solar Data")
plt.xlabel("Hour Index (0-167)")
plt.ylabel("Power (MW)")
plt.legend()
plt.tight_layout()
plt.savefig("results/1_historical_data.png", dpi=150)
plt.close()


# ============================================================
# CHART 2: DAY 8 FORECAST (Stage 1 output)
# ============================================================
plt.figure(figsize=(10, 5))
plt.plot(forecast_df["Hour"], forecast_df["Forecast_Load_MW"], marker="o", label="Forecast Load (MW)", color="#1f4e79")
plt.plot(forecast_df["Hour"], forecast_df["Forecast_Solar_MW"], marker="o", label="Forecast Solar (MW)", color="#f2a900")
plt.title("Stage 1 Output: Day 8 Forecast (Feeds into Stage 2)")
plt.xlabel("Hour of Day")
plt.ylabel("Power (MW)")
plt.legend()
plt.tight_layout()
plt.savefig("results/2_day8_forecast.png", dpi=150)
plt.close()


# ============================================================
# CHART 3: OPTIMIZED DISPATCH (Stage 2 output) - stacked
# ============================================================
plt.figure(figsize=(11, 5.5))
grid = dispatch_df["Grid_MW"].clip(lower=0)
solar = dispatch_df["Solar_MW"]
battery_dis = dispatch_df["Battery_MW"].clip(lower=0)

plt.bar(dispatch_df["Hour"], grid, label="Grid Supply", color="#1f4e79")
plt.bar(dispatch_df["Hour"], solar, bottom=grid, label="Solar PV", color="#f2a900")
plt.bar(dispatch_df["Hour"], battery_dis, bottom=grid + solar, label="Battery Discharge", color="#2e7d32")
plt.plot(dispatch_df["Hour"], dispatch_df["Load_MW"], color="black", marker="o",
         linewidth=1.5, label="Forecasted Load")
plt.title("Stage 2 Output: Optimized 24-Hour Dispatch (Grid + Solar + Battery)")
plt.xlabel("Hour of Day")
plt.ylabel("Power (MW)")
plt.legend()
plt.tight_layout()
plt.savefig("results/3_optimized_dispatch.png", dpi=150)
plt.close()


# ============================================================
# CHART 4: SUBSTATION VALIDATION (Stage 3 output)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

axes[0].bar(substation_df["Bus"], substation_df["Voltage_pu"], color="#1f4e79")
axes[0].axhline(y=1.0, color="gray", linestyle="--", linewidth=1)
axes[0].set_title("Bus Voltage at Peak Hour (p.u.)")
axes[0].set_ylabel("Voltage (p.u.)")
axes[0].tick_params(axis="x", rotation=20)

axes[1].bar(substation_df["Bus"], substation_df["Fault_Current_kA"], color="#c0392b")
axes[1].set_title("Short-Circuit Fault Current (kA)")
axes[1].set_ylabel("Fault Current (kA)")
axes[1].tick_params(axis="x", rotation=20)

plt.suptitle("Stage 3 Output: Substation Validation at Peak Demand Hour")
plt.tight_layout()
plt.savefig("results/4_substation_validation.png", dpi=150)
plt.close()

print("All 4 charts saved to the 'results/' folder!")
