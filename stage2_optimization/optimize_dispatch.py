"""
STAGE 2: OPTIMIZATION (PyPSA)
=============================

AI-Driven Renewable Grid Integration Capstone

Purpose:
    Determine the least-cost electricity dispatch
    using Grid Supply, Solar PV and Battery Storage.

Input:
    24-hour electricity demand forecast.
    24-hour solar generation forecast.

Output:
    24-hour optimized electricity dispatch.

Libraries:
    NumPy
    pandas
    PyPSA
    HiGHS

This stage receives the forecast from Stage 1
and returns the optimized dispatch for Stage 3.
"""

import numpy as np
import pandas as pd
import pypsa

from pathlib import Path


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FUNCTION 1: CREATE OPTIMIZATION NETWORK
# ============================================================

def create_optimization_network(forecast_load, forecast_solar):

    """
    Create the electrical network using PyPSA.

    The network consists of:

    1. One 11 kV electrical bus.
    2. External grid supply (30 MW).
    3. Solar PV generation (25 MW).
    4. Battery energy storage (8 MW / 32 MWh).
    5. Electricity demand from Stage 1.

    The network is optimized over 24 hours.
    """

    # --------------------------------------------------------
    # CREATE AN EMPTY NETWORK
    # --------------------------------------------------------

    network = pypsa.Network()

    # Define 24 hourly time steps.
    network.set_snapshots(range(24))

    # --------------------------------------------------------
    # CREATE ELECTRICAL BUS
    # --------------------------------------------------------

    # All components are connected to an 11 kV bus.

    network.add(
        "Bus",
        "Main_Bus",
        v_nom=11
    )

    # --------------------------------------------------------
    # DEFINE GRID ELECTRICITY PRICES
    # --------------------------------------------------------

    # Electricity prices vary throughout the day.
    # These are illustrative model cost values.

    # Lower prices encourage battery charging.
    # Higher prices encourage battery discharging.

    grid_price = np.array([
        12, 12, 12, 12, 13, 14,
        16, 18, 20, 22, 24, 25,
        24, 22, 20, 19, 22, 28,
        32, 30, 24, 18, 14, 12
    ])

    # --------------------------------------------------------
    # ADD EXTERNAL GRID SUPPLY
    # --------------------------------------------------------

    # Maximum grid power = 30 MW.
    # Electricity prices are time-dependent.

    network.add(
        "Generator",
        "Grid_Supply",
        bus="Main_Bus",
        p_nom=30,
        marginal_cost=grid_price,
        control="Slack"
    )

    # --------------------------------------------------------
    # ADD SOLAR PV GENERATION
    # --------------------------------------------------------

    # Installed solar capacity = 25 MW.
    # Solar marginal cost = 0.

    # p_max_pu specifies the available fraction
    # of installed solar generation capacity.

    # Solar availability comes from Stage 1.

    network.add(
        "Generator",
        "Solar_PV",
        bus="Main_Bus",
        p_nom=25,
        marginal_cost=0,
        p_max_pu=(
            forecast_solar / 25
        ).clip(0, 1)
    )

    # --------------------------------------------------------
    # ADD BATTERY ENERGY STORAGE
    # --------------------------------------------------------

    # Battery charge/discharge power = 8 MW.
    # Maximum storage duration = 4 hours.

    # Battery energy capacity:
    # 8 MW × 4 hours = 32 MWh.

    # Charging efficiency = 95%.
    # Discharging efficiency = 95%.

    network.add(
        "StorageUnit",
        "Battery",
        bus="Main_Bus",
        p_nom=8,
        max_hours=4,
        efficiency_store=0.95,
        efficiency_dispatch=0.95,
        marginal_cost=1
    )

    # --------------------------------------------------------
    # ADD ELECTRICITY DEMAND
    # --------------------------------------------------------

    # Use the 24-hour load forecast from Stage 1.

    # This is where Stage 1 connects to Stage 2.

    network.add(
        "Load",
        "Plant_Load",
        bus="Main_Bus",
        p_set=forecast_load
    )

    return network


# ============================================================
# FUNCTION 2: OPTIMIZE ELECTRICITY DISPATCH
# ============================================================

def optimize_dispatch(network, forecast_load):

    """
    Run the least-cost electricity dispatch optimization.

    PyPSA determines how much electricity should
    be supplied by:

    1. External grid.
    2. Solar PV.
    3. Battery storage.

    The optimization minimizes operating costs
    while satisfying electricity demand and
    the model's operating constraints.

    Returns:
        Optimized dispatch DataFrame.
    """

    print("\nRUNNING PYPSA OPTIMIZATION")

    # --------------------------------------------------------
    # RUN OPTIMIZATION USING HIGHS
    # --------------------------------------------------------

    status, condition = network.optimize(
        solver_name="highs",
        solver_options={
            "output_flag": False
        }
    )

    # --------------------------------------------------------
    # CHECK OPTIMIZATION STATUS
    # --------------------------------------------------------

    if status != "ok" or condition != "optimal":

        raise RuntimeError(
            f"Optimization failed: {status}, {condition}"
        )

    print("\nOptimization completed successfully.")

    # --------------------------------------------------------
    # EXTRACT OPTIMIZATION RESULTS
    # --------------------------------------------------------

    # Electricity purchased from the grid.

    grid_dispatch = (
        network.generators_t.p["Grid_Supply"].values
    )

    # Electricity generated by solar PV.

    solar_dispatch = (
        network.generators_t.p["Solar_PV"].values
    )

    # Battery charging/discharging power.

    # Positive values = discharging.
    # Negative values = charging.

    battery_dispatch = (
        network.storage_units_t.p["Battery"].values
    )

    # --------------------------------------------------------
    # CREATE DISPATCH DATAFRAME
    # --------------------------------------------------------

    dispatch_df = pd.DataFrame({

        "Hour": np.arange(24),

        "Load_MW": np.round(forecast_load, 2),

        "Grid_MW": np.round(grid_dispatch, 2),

        "Solar_MW": np.round(solar_dispatch, 2),

        "Battery_MW": np.round(battery_dispatch, 2)

    })

    # --------------------------------------------------------
    # EXTRACT TOTAL OPERATING COST
    # --------------------------------------------------------

    total_cost = network.objective

    print(
        f"\nTotal 24-hour operating cost: "
        f"{total_cost:.2f} cost units"
    )

    print("\nOPTIMIZED DISPATCH RESULTS")

    print(dispatch_df.to_string(index=False))

    return dispatch_df


# ============================================================
# FUNCTION 3: SAVE OPTIMIZATION RESULTS
# ============================================================

def save_dispatch(dispatch_df):

    """
    Save the optimized electricity dispatch.

    The CSV contains:

    Hour
    Load_MW
    Grid_MW
    Solar_MW
    Battery_MW

    Stage 3 can read this file when running
    independently.
    """

    output_file = (
        RESULTS_DIR / "3_optimized_dispatch.csv"
    )

    dispatch_df.to_csv(
        output_file,
        index=False
    )

    print(f"\nSaved: {output_file}")


# ============================================================
# FUNCTION 4: RUN COMPLETE OPTIMIZATION
# ============================================================

def run_optimization(forecast):

    """
    Execute the complete Stage 2 optimization.

    Input:
        Forecast dictionary from Stage 1.

        forecast["load"]
        forecast["solar"]

    Steps:
        1. Receive the Stage 1 forecast.
        2. Create the PyPSA network.
        3. Run the optimization.
        4. Save the optimized dispatch.
        5. Return the dispatch for Stage 3.

    Returns:
        pandas DataFrame containing the optimized
        electricity dispatch for 24 hours.
    """

    print("\n" + "=" * 70)

    print("STAGE 2: OPTIMIZATION (PyPSA)")

    print("=" * 70)

    # --------------------------------------------------------
    # STEP 1: RECEIVE THE FORECAST
    # --------------------------------------------------------

    # Extract the forecast arrays from Stage 1.

    forecast_load = np.asarray(
        forecast["load"], dtype=float
    )

    forecast_solar = np.asarray(
        forecast["solar"], dtype=float
    )

    # Verify that both forecasts contain 24 hours.

    if len(forecast_load) != 24 or len(forecast_solar) != 24:

        raise ValueError(
            "Forecast must contain 24 hourly values."
        )

    print("\nStage 1 forecast received successfully.")

    print(
        f"Predicted peak load: "
        f"{forecast_load.max():.2f} MW"
    )

    # --------------------------------------------------------
    # STEP 2: CREATE THE PYPSA NETWORK
    # --------------------------------------------------------

    network = create_optimization_network(
        forecast_load,
        forecast_solar
    )

    # --------------------------------------------------------
    # STEP 3: OPTIMIZE ELECTRICITY DISPATCH
    # --------------------------------------------------------

    dispatch_df = optimize_dispatch(
        network,
        forecast_load
    )

    # --------------------------------------------------------
    # STEP 4: SAVE OPTIMIZATION RESULTS
    # --------------------------------------------------------

    save_dispatch(dispatch_df)

    # --------------------------------------------------------
    # STEP 5: RETURN RESULTS TO STAGE 3
    # --------------------------------------------------------

    return dispatch_df


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    """
    Run Stage 2 independently.

    When Stage 2 is executed on its own,
    read the saved Stage 1 forecast files.

    This preserves the standalone functionality
    from the original capstone.
    """

    # --------------------------------------------------------
    # LOAD SAVED STAGE 1 FORECAST
    # --------------------------------------------------------

    forecast_file = (
        RESULTS_DIR / "2_day8_forecast.csv"
    )

    forecast_df = pd.read_csv(forecast_file)

    # Create the dictionary expected by
    # run_optimization().

    forecast = {

        "load": forecast_df[
            "Forecast_Load_MW"
        ].to_numpy(),

        "solar": forecast_df[
            "Forecast_Solar_MW"
        ].to_numpy()

    }

    # --------------------------------------------------------
    # RUN OPTIMIZATION
    # --------------------------------------------------------

    dispatch_df = run_optimization(forecast)

    print("\nSTAGE 2 COMPLETED")

    return dispatch_df


# ============================================================
# RUN THE PROGRAM
# ============================================================

if __name__ == "__main__":

    main()