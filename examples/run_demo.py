"""Milestone-1 demo: synthetic C&I site, three dispatch strategies, size sweep.

Run from the repo root:  python examples/run_demo.py
All inputs are synthetic; the numbers show the mechanics, not a real business case.
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

from bess_agent import (
    STRATEGIES, Battery, CostModel, Tariff, evaluate_case, make_index,
    sweep_sizes, synthetic_load, synthetic_prices, synthetic_pv, plot_profiles
)

pd.options.display.float_format = "{:,.1f}".format
pd.options.display.width = 140

idx = make_index(2025)
load = synthetic_load(idx)
pv = synthetic_pv(idx, kwp=150)
spot = synthetic_prices(idx)
tariff = Tariff()
cm = CostModel()

print(f"Site: mean load {load.mean():.0f} kW, peak {load.max():.0f} kW, "
      f"PV 150 kWp ({pv.sum() * 0.25:,.0f} kWh/yr), mean spot {spot.mean():.0f} EUR/MWh")
print(f"Tariff: adder {tariff.grid_adder_eur_per_kwh} EUR/kWh, demand charge "
      f"{tariff.demand_charge_eur_per_kw_month} EUR/kW/month")
print(f"Costs: {cm.capex_per_kwh:.0f} EUR/kWh + {cm.capex_per_kw:.0f} EUR/kW, discount {cm.discount_rate:.0%}\n")

while True:
    plot_date_input = input(f"Enter a date to plot (YYYY-MM-DD, year {idx[0].year}): ")
    try:
        plot_date = pd.to_datetime(plot_date_input, format="%Y-%m-%d")
    except ValueError:
        print("Please enter a valid date in YYYY-MM-DD format.")
        continue
    if plot_date.year != idx[0].year:
        print(f"Please enter a date in {idx[0].year}.")
        continue
    break

day_mask = idx.normalize() == plot_date.normalize()

print("== 200 kWh / 100 kW, one strategy at a time ==")
rows = []
for s in STRATEGIES:
    o = evaluate_case(load, pv, spot, Battery(200, 100), tariff, s, cm)
    rows.append({k: o[k] for k in (
        "strategy", "annual_savings_eur", "energy_savings_eur", "demand_savings_eur",
        "efc_per_year", "capex_eur", "npv_eur", "payback_years")})
print(pd.DataFrame(rows).to_string(index=False))

for s in STRATEGIES:
    print(f"\n== Size sweep: {s} (2 h batteries) ==")
    df = sweep_sizes(load, pv, spot, tariff, s, [50, 100, 200, 400, 800], cost_model=cm)
    print(df[["capacity_kwh", "power_kw", "capex_eur", "annual_savings_eur", "npv_eur",
              "payback_years", "efc_per_year"]].to_string(index=False))

fig, axes = plot_profiles(load.loc[day_mask], pv.loc[day_mask], spot.loc[day_mask])
axes[0].set_title(f"Load, PV, and spot price - {plot_date:%Y-%m-%d}")
plt.show()
