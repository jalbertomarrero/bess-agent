# bess-agent — milestone 1: deterministic BESS/PV business-case tools

The numerical core for a Claude tool-use agent that answers *"what battery size
makes sense for this site, what does it earn, and how sure are we?"*.

**Design rule:** the LLM plans, asks questions and explains; **every number comes
from a tool**. This repo is the tool layer. It has no LLM calls and needs no API key.

## Quick start

```bash
pip install numpy pandas pytest
python -m pytest -q            # 31 tests, ~2 s
python examples/run_demo.py    # synthetic site, 3 strategies, size sweeps (~4 s)
```

For plotting the load, PV, and spot-price profiles, install `matplotlib` with
`pip install 'bess-agent[plotting]'` and call `plot_profiles(load, pv, spot)`.
The function returns the figure and both axes; close or display the figure as needed.

## What is in here

| Module | Purpose |
|---|---|
| `bess_agent/data.py` | Synthetic load / PV / spot-price generators; `plot_profiles`; `validate_profile` and `load_profile_csv` return human-readable issues (gaps, duplicates, negatives, wrong step, short span, W-vs-kW hints) |
| `bess_agent/simulate.py` | `Battery`, `Tariff`, `simulate()` — rule-based dispatch for `self_consumption`, `peak_shaving`, `arbitrage`; cost breakdown incl. monthly demand charge |
| `bess_agent/financials.py` | `CostModel`, cycle/calendar lifetime, cash flows, NPV / IRR / payback, `evaluate_case()`, `sweep_sizes()` |
| `tests/` | Energy balance, SOC and power limits, strategy behaviour, validation traps, finance maths |

Conventions: kW, kWh, EUR, EUR/MWh, 15-minute steps. The battery starts at its
minimum SOC; energy left in the battery at year end is not valued (slightly conservative).

## Read this before trusting any number

- **All demo data is synthetic.** PV is normalised to 1,050 kWh/kWp; prices have a
  ~100 EUR/MWh average daily spread. Replace with PVGIS and ENTSO-E / Energy-Charts data.
- **Strategies are evaluated one at a time.** Stacking (e.g. peak shaving + arbitrage)
  needs an optimiser; that is the LP stretch goal (`cvxpy`).
- **Peak shaving uses one global threshold with full-year hindsight** (bisection), so it is
  optimistic on foresight and conservative on months with lower peaks. Because it is a
  heuristic, savings are not strictly monotone in battery size (see the 400 vs 800 kWh rows
  in the demo).
- **Arbitrage** uses each day's own prices (day-ahead is known), charges only up to the
  site's monthly peak import (so it never raises the demand charge), and only trades when
  the average cheap/expensive window spread beats round-trip losses plus a 20 EUR/MWh margin.
- **Capacity fade** is applied to savings as a proportional haircut, a first-order approximation.
- **Default costs and tariff are placeholders**, not quotes: 300 EUR/kWh + 100 EUR/kW,
  1.5 %/yr O&M, 6 % discount rate, 0.10 EUR/kWh import adder, 8 EUR/kW/month demand charge.
  With these, every single-stream case in the demo has a negative NPV. Tariff structure and
  capex dominate the answer, which is exactly why the agent should ask about them.
- Not modelled: degradation cost inside dispatch, grid-connection limits, export caps,
  curtailment at negative prices, ancillary services, taxes, inflation / price escalation.

## Roadmap

1. **Milestone 2 — the agent.** Wrap `validate_profile`, `simulate`, `evaluate_case`,
   `sweep_sizes` as Claude API tools; a plain tool-use loop; the final memo may only quote
   tool results and must list its assumptions.
2. **Milestone 3 — evals.** ~30 cases scored automatically:
   numeric fidelity (memo NPV == tool NPV), correct tool use, asks for missing inputs
   (no tariff, no capex), traps (kW/kWh mix-up, hourly vs 15-min data, corrupted or
   3-month file, 100 MWh battery on a 50 kW site), and a model comparison table
   (accuracy vs cost vs latency).
3. **Stretch:** LP dispatch with stacked value streams, PVGIS / ENTSO-E loaders,
   Swiss tariff presets, Streamlit front end.
