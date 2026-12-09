# bess-agent

Deterministic behind-the-meter Battery Energy Storage System (BESS) and PV
business-case engine for the Swiss C&I market, designed as the numerical tool
layer for an AI agent harness.

**Core question:** *What battery size makes commercial sense for a Swiss C&I
site, how do stacked revenue streams change the business case, and how sensitive
is the P&L to Switzerland's evolving flexibility and imbalance-pricing regimes?*

**Design rule:** The LLM plans, asks clarifying questions, and explains
trade-offs; **every number comes from deterministic Python code**. The core
`bess_agent/` package has no LLM SDK calls, no network calls, and requires no
API keys.

---

## Architecture Overview

The project is structured in three decoupled layers:

1. **Layer 1 — Data, Physics & Rule-Based Baseline (Milestone 1 — Complete):**
   15-minute site profile ingestion and validation, ENTSO-E Swiss (`CH`) spot
   price fetching, rule-based single-stream dispatch, and full-year financial
   modeling (NPV, IRR, payback, size sweeps).
2. **Layer 2 — Deterministic LP Optimizer & Policy-Regime Switch (Milestone 2 — Complete):**
   Monthly-coupled sparse linear programming (`scipy` / HiGHS, lazy-imported)
   co-optimizing stacked value streams (self-consumption + monthly peak shaving
   + Day-Ahead arbitrage) under configurable Swiss market and regulatory
   regimes (`da_only`, `single_imbalance_2026`, `flexibility_stack`), with
   EUR-converted Swiss C&I tariff presets and synthetic market-data generators.
3. **Layer 3 — AI Agent & Tool-Use Harness (Milestone 3 & 4 — Next):**
   Typed tool wrappers (MCP / function-calling loop) that allow an LLM agent to
   validate site CSVs, flag missing tariff/CAPEX assumptions, run policy-regime
   comparisons, and produce auditable investment briefs backed by automated
   evals.

---

## Quick Start

```bash
pip install -e ".[dev,plotting,optimize]"
python -m pytest -q            # 60 tests
python examples/run_demo.py    # synthetic site, 3 rule-based strategies, size sweeps (~4 s)
```

### Milestone 2 LP & Policy-Regime Example

```python
from bess_agent import (
    Battery, CostModel, PolicyRegime, evaluate_result, make_index,
    optimize_dispatch, swiss_tariff_preset, synthetic_imbalance_prices,
    synthetic_load, synthetic_prices, synthetic_pv, synthetic_reserve_prices,
)

idx = make_index(2025)
load, pv, spot = synthetic_load(idx), synthetic_pv(idx), synthetic_prices(idx)
bat = Battery(capacity_kwh=400.0, power_kw=200.0)
tariff = swiss_tariff_preset("ch_ci_mv", chf_per_eur=0.93)

# 1) Day-Ahead co-optimization (self-consumption + monthly peak shaving + arbitrage)
res_da = optimize_dispatch(load, pv, spot, bat, tariff, regime="da_only")
econ_da = evaluate_result(res_da, CostModel())

# 2) Switzerland Jan 2026 Single Imbalance Pricing (pure passive balancing when forecast_error_kw=None)
imb = synthetic_imbalance_prices(spot)
res_imb = optimize_dispatch(
    load, pv, spot, bat, tariff, regime="single_imbalance_2026", imbalance_eur_mwh=imb
)

# 3) VPP-aggregated ancillary service stacking (gross EUR/MW/h series + explicit VPP fee share)
res_prices = synthetic_reserve_prices(idx, product="fcr")
regime_flex = PolicyRegime(
    name="flexibility_stack", reserve_kw=60.0, reserve_duration_h=0.5, vpp_fee_share=0.20
)
res_flex = optimize_dispatch(
    load, pv, spot, bat, tariff, regime=regime_flex, reserve_price_eur_per_mw_h=res_prices
)
```

### Fetching Historical Swiss Prices (ENTSO-E)

Both scripts require an ENTSO-E API token (`ENTSOE_API_KEY`) and `pip install -e ".[entsoe]"`:

- `scripts/fetch_entsoe_prices.py`: Historical `CH` Day-Ahead spot prices (`spot_eur_mwh`).
- `scripts/fetch_imbalance_prices.py`: Historical `CH` 15-minute single imbalance prices (`imbalance_eur_mwh`, 2026+), explicitly verifying `Long == Short` before collapsing and rejecting dual-priced pre-2026 data.

### Plotting

Call `plot_profiles(load, pv, spot, imbalance=None, reserve=None)`. When
`imbalance` (`EUR/MWh`) is passed, it is overlaid on the price axis alongside
`spot`. When `reserve` (`EUR/MW/h`) is passed, a shared-x lower subplot is
added so ancillary capacity prices keep their own scale. The function returns
the Matplotlib figure and axes tuple.

---

## Repository Structure

| Path | Purpose |
|---|---|
| `bess_agent/data.py` | Synthetic generators (`synthetic_load`, `synthetic_pv`, `synthetic_prices`, `synthetic_imbalance_prices`, `synthetic_reserve_prices`); `plot_profiles`; `load_profile_csv` / `load_price_csv` (with optional `time_format` and `format="mixed"` parsing) and `validate_profile` returning human- and agent-readable issues |
| `bess_agent/simulate.py` | `Battery`, `Tariff` (with optional `max_import_kw` / `max_export_kw`), `SWISS_TARIFF_PRESETS`, `swiss_tariff_preset()`, `SimResult` (regime-aware `savings()`), and deterministic rule-based `simulate()` (`self_consumption`, `peak_shaving`, `arbitrage`) |
| `bess_agent/optimize.py` | `REGIMES`, `PolicyRegime` (with `vpp_fee_share`), and `optimize_dispatch()` — monthly-coupled sparse LP optimizer (lazy SciPy/HiGHS) returning `SimResult` across `da_only`, `single_imbalance_2026`, and `flexibility_stack` |
| `bess_agent/financials.py` | `CostModel`, cycle/calendar lifetime estimation, capacity-fade cash flows, NPV / IRR / payback, `evaluate_result()`, `evaluate_case()` (supporting rule-based and `"lp:<regime>"` strategies), and `sweep_sizes()` |
| `scripts/fetch_entsoe_prices.py` | ENTSO-E Transparency Platform loader for historical `CH` Day-Ahead spot prices |
| `scripts/fetch_imbalance_prices.py` | ENTSO-E Transparency Platform loader for `CH` 15-minute single imbalance prices (2026+, verifying `Long == Short`) |
| `examples/run_demo.py` | End-to-end synthetic site demo comparing strategies and sweeping battery sizes |
| `tests/` | `pytest` suite (60 tests) verifying physics invariants, LP optimality dominance over heuristics, policy regimes, synthetic market data, plotting, validation traps, and financial identities |

**Conventions:** Power in `kW`, energy in `kWh`, core accounting strictly in
`EUR` (`swiss_tariff_preset(name, chf_per_eur=0.93)` explicitly converts
documented CHF/Rp. DSO rates to EUR), spot and imbalance prices in `EUR/MWh`,
gross ancillary capacity prices in `EUR/MW/h` (net-to-site revenue applies
`1 - PolicyRegime.vpp_fee_share`), and **15-minute resolution** (`96`
steps/day, matching European SDAC / Swiss 15-min MTU). The battery starts at
`soc_min` (or `soc_min + E_res` under `flexibility_stack`); energy remaining at
year end is not valued.

---

## Modeling Caveats

Read these before trusting any output from the engine:

- **Synthetic data is for dev/testing only.** `synthetic_load`, `synthetic_pv`
  (normalized to 1,050 kWh/kWp), `synthetic_prices` (~100 EUR/MWh average daily
  spread), `synthetic_imbalance_prices`, and `synthetic_reserve_prices` are
  synthetic. Use real site meter data alongside ENTSO-E / Swissgrid market data
  for commercial work.
- **Rule-based vs. LP dispatch.** `simulate.py` evaluates `self_consumption`,
  `peak_shaving`, and `arbitrage` one at a time using greedy heuristics.
  Multi-stream revenue stacking requires `optimize_dispatch()` in `optimize.py`.
- **LP perfect foresight upper bound.** `optimize_dispatch()` solves
  monthly-coupled LPs with perfect foresight within each calendar month; treat
  LP savings as a deterministic upper bound on dispatch value rather than a
  forecast-constrained real-time controller.
- **Peak-shaving hindsight & non-monotonicity (rule-based).**
  `auto_peak_threshold()` uses full-year hindsight via bisection to pick one
  global threshold—optimistic on foresight, conservative in low-peak months,
  and not strictly monotone in battery size.
- **Arbitrage heuristic (rule-based).** Uses each day's 25th/75th price
  quantiles, caps grid charging at the site's monthly baseline peak, and only
  trades when the spread beats round-trip losses plus a `20 EUR/MWh` margin.
- **Placeholder commercial defaults.** Default `Tariff` (`0.10 EUR/kWh` import
  adder, `8.0 EUR/kW/month` demand charge, `export_factor=1.0`), indicative
  `SWISS_TARIFF_PRESETS` (`ch_ci_lv`, `ch_ci_mv`, `ch_ci_hv`),
  `vpp_fee_share=0.20`, and `CostModel` (`300 EUR/kWh`, `100 EUR/kW`, `1.5%/yr`
  O&M, `6%` discount rate, `15 yr` / `6,000 EFC` life) are placeholders, not
  quotes.
- **Not yet modeled:** Time-of-use high/low (HT/NT) DSO tariff windows,
  stochastic / imperfect-forecast MPC dispatch, ancillary activation energy
  cycling wear, and taxes/inflation.

---

## Roadmap

### Milestone 1 — Deterministic Core & Rule-Based Baseline *(Complete)*
- 15-minute data validation (`validate_profile`), ENTSO-E `CH` price ingestion,
  rule-based dispatch (`simulate.py`), and financial modeling (`financials.py`)
  backed by unit tests.

### Milestone 2 — LP Dispatch Optimizer & Swiss Policy-Regime Switch *(Complete)*
- **Stacked-value LP optimizer (`bess_agent/optimize.py`):** Monthly-coupled
  sparse LP (`scipy` / HiGHS) co-optimizing self-consumption, monthly peak
  shaving, and Day-Ahead arbitrage with explicit cycling degradation cost and
  grid-connection import/export caps.
- **Policy-regime switch (`PolicyRegime`):**
  - `da_only`: Behind-the-meter bill optimization + Day-Ahead spot arbitrage.
  - `single_imbalance_2026`: Switzerland's Jan 2026 Single Imbalance Pricing
    settlement (pure passive balancing or forecast-error hedging).
  - `flexibility_stack`: Symmetric power/energy headroom reservation for
    VPP-aggregated ancillary services (FCR / aFRR) with explicit
    `vpp_fee_share` and optional time-varying `EUR/MW/h` clearing series.
- **Swiss C&I tariff presets & market data tools:** EUR-converted
  `swiss_tariff_preset()` factory (`ch_ci_lv`, `ch_ci_mv`, `ch_ci_hv`),
  `synthetic_imbalance_prices()`, `synthetic_reserve_prices()`, extended
  `plot_profiles()`, and `scripts/fetch_imbalance_prices.py`.

### Milestone 3 — AI Agent & Tool-Use Harness *(Next)*
- Wrap `validate_profile`, `simulate`, `optimize_dispatch`, `evaluate_case`,
  `evaluate_result`, and `sweep_sizes` as schema-validated tools (MCP server /
  function-calling loop).
- Enforce strict separation: the agent must ask for missing site/tariff/CAPEX
  inputs, surface data-quality warnings, and quote only verified tool outputs
  in its final commercial memo.

### Milestone 4 — Automated Evals & Showcase
- ~30 automated evaluation cases testing numeric fidelity (memo NPV == tool
  NPV), tool selection, missing-input handling, and engineering traps (W vs kW,
  hourly vs 15-minute data, <360-day files, oversized batteries).
- Lightweight CLI or Streamlit interface for interactive scenario comparison
  and chart generation.
