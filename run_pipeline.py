import time
import pandas as pd

from stage1_forecasting.forecast_model import predict_next_day_load
from stage2_optimization.optimize_dispatch import run_optimization
from stage3_substation.substation_check import check_substation


# ============================================================
# START MEASURING TOTAL PIPELINE TIME
# ============================================================

pipeline_start = time.time()


# ============================================================
# STAGE 1: AI FORECASTING
# ============================================================

t1 = time.time()

forecast = predict_next_day_load(0)

t2 = time.time()

stage1_time = t2 - t1

print("\nStage 1 complete")


# ============================================================
# STAGE 2: PYPSA OPTIMIZATION
# ============================================================

t3 = time.time()

dispatch = run_optimization(forecast)

t4 = time.time()

stage2_time = t4 - t3

print("\nStage 2 complete")


# ============================================================
# STAGE 3: SUBSTATION VALIDATION
# ============================================================

t5 = time.time()

loading = check_substation(dispatch)

t6 = time.time()

stage3_time = t6 - t5

print("\nStage 3 complete")


# ============================================================
# TOTAL PIPELINE EXECUTION TIME
# ============================================================

pipeline_end = time.time()

total_time = pipeline_end - pipeline_start


# ============================================================
# CREATE TIMING RESULTS TABLE
# ============================================================

timing_results = pd.DataFrame({

    "Stage": [
        "Stage 1 - Forecasting",
        "Stage 2 - Optimization",
        "Stage 3 - Substation",
        "Total Pipeline"
    ],

    "Execution_Time_Seconds": [
        round(stage1_time, 2),
        round(stage2_time, 2),
        round(stage3_time, 2),
        round(total_time, 2)
    ]

})


# ============================================================
# DISPLAY TIMING RESULTS
# ============================================================

print("\n" + "=" * 70)
print("DAY 19 - PIPELINE EXECUTION TIME")
print("=" * 70)

print(timing_results.to_string(index=False))


# ============================================================
# IDENTIFY THE SLOWEST STAGE
# ============================================================

stage_times = {
    "Stage 1 - Forecasting": stage1_time,
    "Stage 2 - Optimization": stage2_time,
    "Stage 3 - Substation": stage3_time
}

slowest_stage = max(stage_times, key=stage_times.get)

print(f"\nSlowest stage: {slowest_stage}")

print(f"Total pipeline time: {total_time:.2f} seconds")

print(f"Transformer loading: {loading:.2f}%")