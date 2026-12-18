"""
AI-DRIVEN RENEWABLE GRID INTEGRATION (CAPSTONE PROJECT)
=========================================================

STAGE 1 - AI FORECASTING (scikit-learn)

This script predicts the next 24 hours of electricity demand
and solar generation using 7 days of historical data.

The forecasting process consists of:

1. Generate historical load and solar data.
2. Train two Linear Regression models.
3. Evaluate the models using Mean Absolute Error (MAE).
4. Predict the next 24 hours of load and solar generation.
5. Save the predictions to CSV files for Stage 2 (PyPSA).

The forecasting results will later be used by the
optimization model to determine the least-cost electricity dispatch.
"""

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# ============================================================
# FILE PATHS
# ============================================================

# Find the main project directory.
# This allows the script to save results correctly regardless
# of which directory the terminal is currently using.

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_DIR / "results"

# Create the results folder if it does not already exist.
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FUNCTION 1: GENERATE HISTORICAL DATA
# ============================================================

def generate_historical_data():

    """
    Generate 7 days (168 hours) of simulated electricity
    demand and solar generation data.

    The original capstone uses predefined daily patterns
    with random variations to represent historical measurements.
    """

    # Set the random seed so the generated data remains reproducible.
    np.random.seed(42)

    days = 7
    hours_per_day = 24

    total_hours = days * hours_per_day

    # Create hourly indices from 0 to 167.
    hours = np.arange(total_hours).reshape(-1, 1)

    # --------------------------------------------------------
    # HISTORICAL ELECTRICITY LOAD
    # --------------------------------------------------------

    # Typical electricity demand over one day (MW).
    daily_load_pattern = np.array([
        10, 9, 8, 8, 9, 12, 15, 18,
        20, 19, 18, 17, 16, 15, 14, 13,
        12, 14, 16, 18, 15, 13, 11, 10
    ])

    # Repeat the daily pattern for 7 days.
    # Add random noise to represent variations in demand.
    load_data = (
        np.tile(daily_load_pattern, days)
        + np.random.normal(0, 1.2, total_hours)
    )

    load_data = np.round(load_data, 2)

    # --------------------------------------------------------
    # HISTORICAL SOLAR GENERATION
    # --------------------------------------------------------

    # Typical solar generation over one day (MW).
    # Solar generation is approximately zero during nighttime.
    daily_solar_pattern = np.array([
        0, 0, 0, 0, 0, 0.5, 2, 5,
        8, 11, 13, 14, 14, 13, 11, 8,
        5, 2, 0.5, 0, 0, 0, 0, 0
    ])

    # Repeat the solar pattern for 7 days.
    # Add random noise to simulate changing solar conditions.
    solar_data = (
        np.tile(daily_solar_pattern, days)
        + np.random.normal(0, 0.3, total_hours)
    )

    # Prevent negative solar generation values.
    solar_data = np.clip(solar_data, 0, None)

    solar_data = np.round(solar_data, 2)

    # --------------------------------------------------------
    # CREATE HISTORICAL DATAFRAME
    # --------------------------------------------------------

    historical_df = pd.DataFrame({
        "Hour_Index": hours.flatten(),
        "Day": (hours.flatten() // 24) + 1,
        "Hour_of_Day": hours.flatten() % 24,
        "Load_MW": load_data,
        "Solar_MW": solar_data
    })

    # Save the historical dataset.
    historical_df.to_csv(
        RESULTS_DIR / "1_historical_data.csv",
        index=False
    )

    print("\nHistorical data generated successfully.")
    print("Saved: results/1_historical_data.csv")

    return historical_df


# ============================================================
# FUNCTION 2: TRAIN FORECASTING MODELS
# ============================================================

def train_forecasting_models(historical_df):

    """
    Train two Linear Regression models:

    1. Load forecasting model.
    2. Solar generation forecasting model.

    The models use the historical hour index as input.

    Mean Absolute Error (MAE) measures the average
    absolute difference between actual and predicted values.
    """

    # Prepare the input feature.
    hours = historical_df["Hour_Index"].values.reshape(-1, 1)

    # Prepare the target variables.
    load_data = historical_df["Load_MW"].values
    solar_data = historical_df["Solar_MW"].values

    # --------------------------------------------------------
    # SPLIT DATA INTO TRAINING AND TESTING SETS
    # --------------------------------------------------------

    # Keep the data in chronological order.
    # Do not shuffle because this is time-series data.

    X_train, X_test, y_train_load, y_test_load = train_test_split(
        hours,
        load_data,
        test_size=0.2,
        random_state=42,
        shuffle=False
    )

    _, _, y_train_solar, y_test_solar = train_test_split(
        hours,
        solar_data,
        test_size=0.2,
        random_state=42,
        shuffle=False
    )

    # --------------------------------------------------------
    # TRAIN LINEAR REGRESSION MODELS
    # --------------------------------------------------------

    # Train the load forecasting model.
    load_model = LinearRegression()

    load_model.fit(X_train, y_train_load)

    # Train the solar forecasting model.
    solar_model = LinearRegression()

    solar_model.fit(X_train, y_train_solar)

    # --------------------------------------------------------
    # EVALUATE FORECASTING ACCURACY
    # --------------------------------------------------------

    # Predict the testing data.
    predicted_test_load = load_model.predict(X_test)

    predicted_test_solar = solar_model.predict(X_test)

    # Calculate Mean Absolute Error.
    load_mae = mean_absolute_error(
        y_test_load,
        predicted_test_load
    )

    solar_mae = mean_absolute_error(
        y_test_solar,
        predicted_test_solar
    )

    print("\nFORECASTING MODEL PERFORMANCE")

    print(f"Load Forecast MAE: {load_mae:.2f} MW")

    print(f"Solar Forecast MAE: {solar_mae:.2f} MW")

    return load_model, solar_model, load_mae, solar_mae


# ============================================================
# FUNCTION 3: PREDICT NEXT-DAY LOAD AND SOLAR GENERATION
# ============================================================

def predict_next_day_load(load_model, solar_model, historical_df):

    """
    Predict the next 24 hours of electricity demand
    and solar generation.

    Save the forecast to a CSV file so Stage 2 (PyPSA)
    can use the predictions for optimization.
    """

    # Determine how many historical hours are available.
    total_hours = len(historical_df)

    # Generate the next 24 hourly indices.
    # For 168 historical hours, this produces 168 to 191.
    day8_hours = np.arange(
        total_hours,
        total_hours + 24
    ).reshape(-1, 1)

    # --------------------------------------------------------
    # PREDICT ELECTRICITY DEMAND
    # --------------------------------------------------------

    forecast_load = load_model.predict(day8_hours)

    # Prevent negative electricity demand predictions.
    forecast_load = np.clip(forecast_load, 0, None)

    # --------------------------------------------------------
    # PREDICT SOLAR GENERATION
    # --------------------------------------------------------

    forecast_solar = solar_model.predict(day8_hours)

    # Prevent negative solar generation predictions.
    forecast_solar = np.clip(forecast_solar, 0, None)

    # --------------------------------------------------------
    # CREATE FORECAST DATAFRAME
    # --------------------------------------------------------

    forecast_df = pd.DataFrame({
        "Hour": np.arange(24),
        "Forecast_Load_MW": np.round(forecast_load, 2),
        "Forecast_Solar_MW": np.round(forecast_solar, 2)
    })

    # --------------------------------------------------------
    # SAVE FORECAST FOR STAGE 2
    # --------------------------------------------------------

    # Save the same CSV used by the original capstone.
    forecast_df.to_csv(
        RESULTS_DIR / "2_day8_forecast.csv",
        index=False
    )

    # Save a separate CSV to satisfy the Day 8 exercise.
    forecast_df[["Forecast_Load_MW"]].rename(
        columns={"Forecast_Load_MW": "predicted_load_mw"}
    ).to_csv(
        RESULTS_DIR / "forecast_output.csv",
        index=False
    )

    print("\nDAY 8 FORECAST GENERATED")

    print("\nNext 24-hour forecast:")

    print(forecast_df.to_string(index=False))

    # --------------------------------------------------------
    # IDENTIFY PEAK ELECTRICITY DEMAND
    # --------------------------------------------------------

    peak_hour = forecast_df["Forecast_Load_MW"].idxmax()

    peak_load = forecast_df.loc[
        peak_hour,
        "Forecast_Load_MW"
    ]

    print(f"\nPredicted peak demand: {peak_load:.2f} MW")

    print(f"Peak demand hour: {peak_hour}:00")

    print("\nSaved: results/2_day8_forecast.csv")
    print("Saved: results/forecast_output.csv")

    return forecast_df


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    """
    Execute Stage 1 of the capstone project.

    The forecasting process follows three steps:

    1. Generate historical data.
    2. Train the forecasting models.
    3. Predict and save the next 24 hours.
    """

    print("=" * 70)
    print("STAGE 1: AI FORECASTING")
    print("=" * 70)

    # Step 1: Generate historical load and solar data.
    historical_df = generate_historical_data()

    # Step 2: Train the load and solar forecasting models.
    load_model, solar_model, load_mae, solar_mae = (
        train_forecasting_models(historical_df)
    )

    # Step 3: Generate the next-day forecast.
    forecast_df = predict_next_day_load(
        load_model,
        solar_model,
        historical_df
    )

    print("\n" + "=" * 70)
    print("DAY 8 COMPLETED - FORECAST SAVED")
    print("=" * 70)

    return forecast_df


# ============================================================
# RUN THE SCRIPT
# ============================================================

# Execute the program only when this file is run directly.
# Importing the functions from another script will not
# automatically start the forecasting process.

if __name__ == "__main__":
    main()