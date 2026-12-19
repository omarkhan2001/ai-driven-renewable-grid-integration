"""
STAGE 1: AI FORECASTING
=======================

AI-Driven Renewable Grid Integration Capstone

Purpose:
    Predict the next 24 hours of electricity demand
    and solar generation using Linear Regression.

Input:
    7 days of historical hourly electricity data.

Output:
    24-hour electricity demand forecast.
    24-hour solar generation forecast.

Libraries:
    NumPy
    pandas
    scikit-learn
"""

import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FUNCTION 1: GENERATE HISTORICAL DATA
# ============================================================

def generate_historical_data(day=0):

    """
    Generate seven days of historical electricity data.

    day:
        Identifies the synthetic test scenario.

        day=0 uses the original capstone's random seed.
        day=1, day=2, etc. generate different datasets.

    This allows us to test multiple scenarios later
    without modifying the forecasting algorithm.
    """

    # Original capstone uses seed 42.
    # Different scenarios use different random seeds.
    np.random.seed(42 + day)

    days = 7
    hours_per_day = 24

    total_hours = days * hours_per_day

    hours = np.arange(total_hours).reshape(-1, 1)

    # --------------------------------------------------------
    # HISTORICAL ELECTRICITY DEMAND
    # --------------------------------------------------------

    # Original hourly load pattern (MW).

    daily_load_pattern = np.array([
        10, 9, 8, 8, 9, 12,
        15, 18, 20, 19, 18, 17,
        16, 15, 14, 13, 12, 14,
        16, 18, 15, 13, 11, 10
    ])

    load_data = (
        np.tile(daily_load_pattern, days)
        + np.random.normal(0, 1.2, total_hours)
    )

    load_data = np.round(load_data, 2)

    # --------------------------------------------------------
    # HISTORICAL SOLAR GENERATION
    # --------------------------------------------------------

    # Original hourly solar generation pattern (MW).

    daily_solar_pattern = np.array([
        0, 0, 0, 0, 0, 0.5,
        2, 5, 8, 11, 13, 14,
        14, 13, 11, 8, 5, 2,
        0.5, 0, 0, 0, 0, 0
    ])

    solar_data = (
        np.tile(daily_solar_pattern, days)
        + np.random.normal(0, 0.3, total_hours)
    )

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

    return historical_df


# ============================================================
# FUNCTION 2: TRAIN FORECASTING MODELS
# ============================================================

def train_forecasting_models(historical_df):

    """
    Train two Linear Regression models.

    Model 1:
        Electricity demand forecasting.

    Model 2:
        Solar generation forecasting.

    Uses an 80/20 chronological train-test split.
    """

    # Extract the input feature.
    hours = historical_df[["Hour_Index"]]

    # Extract target variables.
    load_data = historical_df["Load_MW"]

    solar_data = historical_df["Solar_MW"]

    # --------------------------------------------------------
    # TRAIN-TEST SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train_load, y_test_load = (
        train_test_split(
            hours,
            load_data,
            test_size=0.2,
            shuffle=False
        )
    )

    _, _, y_train_solar, y_test_solar = (
        train_test_split(
            hours,
            solar_data,
            test_size=0.2,
            shuffle=False
        )
    )

    # --------------------------------------------------------
    # TRAIN LINEAR REGRESSION MODELS
    # --------------------------------------------------------

    load_model = LinearRegression()

    solar_model = LinearRegression()

    load_model.fit(X_train, y_train_load)

    solar_model.fit(X_train, y_train_solar)

    # --------------------------------------------------------
    # EVALUATE MODEL PERFORMANCE
    # --------------------------------------------------------

    load_mae = mean_absolute_error(
        y_test_load,
        load_model.predict(X_test)
    )

    solar_mae = mean_absolute_error(
        y_test_solar,
        solar_model.predict(X_test)
    )

    print("\nFORECASTING MODEL PERFORMANCE")

    print(f"Load Forecast MAE: {load_mae:.2f} MW")

    print(f"Solar Forecast MAE: {solar_mae:.2f} MW")

    return load_model, solar_model


# ============================================================
# FUNCTION 3: PREDICT NEXT DAY
# ============================================================

def predict_next_day_load(day=0):

    """
    Execute the complete forecasting process.

    Steps:
        1. Generate historical data.
        2. Train forecasting models.
        3. Predict the next 24 hours.
        4. Save forecast results.
        5. Return forecasts for Stage 2.

    day:
        Synthetic scenario number, starting from 0.

    Returns:
        Dictionary containing two arrays:

        forecast["load"]
        forecast["solar"]
    """

    print("\n" + "=" * 70)

    print(f"STAGE 1: AI FORECASTING - SCENARIO {day + 1}")

    print("=" * 70)

    # --------------------------------------------------------
    # STEP 1: GENERATE HISTORICAL DATA
    # --------------------------------------------------------

    historical_df = generate_historical_data(day)

    # Save historical data.
    historical_df.to_csv(
        RESULTS_DIR / "1_historical_data.csv",
        index=False
    )

    # --------------------------------------------------------
    # STEP 2: TRAIN MODELS
    # --------------------------------------------------------

    load_model, solar_model = train_forecasting_models(
        historical_df
    )

    # --------------------------------------------------------
    # STEP 3: FORECAST THE NEXT 24 HOURS
    # --------------------------------------------------------

    total_hours = len(historical_df)

    next_hours = pd.DataFrame({
        "Hour_Index": np.arange(
            total_hours,
            total_hours + 24
        )
    })

    forecast_load = np.clip(
        load_model.predict(next_hours),
        0,
        None
    )

    forecast_solar = np.clip(
        solar_model.predict(next_hours),
        0,
        None
    )

    # --------------------------------------------------------
    # STEP 4: CREATE FORECAST DATAFRAME
    # --------------------------------------------------------

    forecast_df = pd.DataFrame({

        "Hour": np.arange(24),

        "Forecast_Load_MW": np.round(forecast_load, 2),

        "Forecast_Solar_MW": np.round(forecast_solar, 2)

    })

    # Save the complete forecast.
    forecast_df.to_csv(
        RESULTS_DIR / "2_day8_forecast.csv",
        index=False
    )

    # Save Stage 2-compatible load forecast.
    pd.DataFrame({

        "predicted_load_mw": forecast_load

    }).to_csv(
        RESULTS_DIR / "forecast_output.csv",
        index=False
    )

    print("\nNEXT 24-HOUR FORECAST")

    print(forecast_df.to_string(index=False))

    print(
        f"\nPredicted peak demand: "
        f"{forecast_load.max():.2f} MW"
    )

    print(
        f"Peak demand hour: "
        f"{np.argmax(forecast_load)}:00"
    )

    # --------------------------------------------------------
    # STEP 5: RETURN THE FORECAST
    # --------------------------------------------------------

    # Returning both arrays allows Stage 2 to
    # receive the predictions directly.

    return {
        "load": forecast_load,
        "solar": forecast_solar
    }


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    """
    Run the default forecasting scenario.

    This preserves the original capstone behaviour.
    """

    forecast = predict_next_day_load(day=0)

    print("\nSTAGE 1 COMPLETED")

    return forecast


# ============================================================
# RUN THE PROGRAM
# ============================================================

if __name__ == "__main__":

    main()