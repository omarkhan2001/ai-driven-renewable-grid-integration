import streamlit as st
import pandas as pd
from pathlib import Path

# Day 24: Substation status
from stage3_substation.substation_check import create_substation, run_load_flow

results_dir = Path(__file__).resolve().parent.parent / "results"

forecast_value = pd.read_csv(results_dir / "2_day8_forecast.csv")["Forecast_Load_MW"].max()
dispatch_table = pd.read_csv(results_dir / "3_optimized_dispatch.csv")

st.title('AI-Driven Renewable Grid Integration Dashboard')
st.metric('Predicted Load (MW)', forecast_value)
st.write(dispatch_table)




peak_hour = dispatch_table["Load_MW"].idxmax()
grid_mw = dispatch_table.loc[peak_hour, "Grid_MW"]

net = create_substation(grid_mw)
loading_pct = run_load_flow(net)



if loading_pct > 100:
    st.error('WARNING: Transformer overload!')
else:
    st.success('Substation safe — loading within limits.')



results_df = pd.read_csv("results/5day_results.csv")
st.line_chart(results_df.set_index('day')[['forecast_mw', 'loading_pct']])