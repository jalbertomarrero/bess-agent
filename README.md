# bess-agent

Deterministic behind-the-meter Battery Energy Storage System (BESS) and PV
business-case engine for the Swiss C&I market, designed as the numerical tool
layer for an AI agent harness.

**Core question:** *What battery size makes commercial sense for a Swiss C&I
site, how do stacked revenue streams change the business case, and how sensitive
is the P&L to Switzerland's evolving flexibility and imbalance-pricing regimes?*

**Design rule:** The LLM plans, asks clarifying questions, and explains
trade-offs; **every number comes from deterministic Python code**. The core
`bess_agent/` package has no LLM SDK calls and requires no LLM API key.

---

## Architecture Overview

The project is structured in three decoupled layers:

1. **Layer 1 — Data, Physics & Rule-Based Baseline (Milestone 1 — Complete):**
   15-minute site profile ingestion and validation, ENTSO-E Swiss (`CH`) spot
   price fetching, rule-based single-stream dispatch, and full-year financial
   modeling (NPV, IRR, payback, size sweeps).
2. **Layer 2 — Deterministic LP Optimizer & Policy-Regime Switch (Milestone 2 — Next):**
   Convex optimization (`cvxpy` / `scipy`) replacing single-stream heuristics to
   co-optimize stacked value streams (self-consumption + peak shaving +
   Day-Ahead arbitrage) under configurable Swiss market and regulatory regimes
   (e.g., DA-only vs. 2026 Single Imbalance Pricing / ancillary flexibility).
3. **Layer 3 — AI Agent & Tool-Use Harness (Milestone 3 & 4 — Planned):**
   Typed tool wrappers (MCP / function-calling loop) that allow an LLM agent to
   validate site CSVs, flag missing tariff/CAPEX assumptions, run policy-regime
   comparisons, and produce auditable investment briefs backed by automated
   evals.

---

## Quick Start

```bash
pip install -e ".[dev,plotting]"
python -m pytest -q            # 31 tests, ~2 s
python examples/run_demo.py    # synthetic site, 3 rule-based strategies, size sweeps (~4 s)
```

To fetch historical Swiss Day-Ahead prices from the ENTSO-E Transparency
Platform, see `scripts/fetch_entsoe_prices.py` (requires an ENTSO-E API token).

For plotting load, PV, and spot-price profiles, call `plot_profiles(load, pv, spot)`.
The function returns the Matplotlib figure and axes so you can display or export
them cleanly.

---

## Repository Structure

| Path | Purpose |
|---|---|
| `bess_agent/data.py` | Synthetic load / PV / spot-price generators; `plot_profiles`; `load_profile_csv` and `validate_profile` returning human- and agent-readable issues (gaps, duplicates, negatives, wrong step size, short spans, W-vs-kW magnitude hints) |
| `bess_agent/simulate.py` | `Battery`, `Tariff`, `simulate()` — deterministic rule-based dispatch for `self_consumption`, `peak_shaving`, and `arbitrage`; full cost breakdown including monthly demand charges |
| `bess_agent/financials.py` | `CostModel`, cycle/calendar lifetime estimation, capacity-fade cash flows, NPV / IRR / payback, `evaluate_case()`, and `sweep_sizes()` |
| `scripts/fetch_entsoe_prices.py` | ENTSO-E Transparency Platform loader for historical `CH` Day-Ahead spot prices |
| `examples/run_demo.py` | End-to-end synthetic site demo comparing strategies and sweeping battery sizes |
| `tests/` | `pytest` suite verifying energy conservation, SoC/power bounds, validation traps, and financial identities |

**Conventions:** Power in `kW`, energy in `kWh`, currency in `EUR` (Swiss `CHF`
tariff presets planned in Milestone 2), spot prices in `EUR/MWh`, and
**15-minute resolution** (`96` steps/day, matching European SDAC / Swiss 15-min
MTU). The battery starts at `soc_min`; energy remaining at year end is not
valued.

---

## Modeling Caveats (Milestone 1 Baseline)

Read these before trusting any output from the current rule-based engine:

- **Synthetic demo data is for dev/testing only.** Demo PV is normalized to
  1,050 kWh/kWp and synthetic prices carry a ~100 EUR/MWh average daily spread.
  Use real site meter data alongside ENTSO-E `CH` prices for commercial work.
- **Rule-based dispatch, not yet an optimizer.** `simulate.py` evaluates
  `self_consumption`, `peak_shaving`, and `arbitrage` one at a time using
  greedy heuristics. Revenue stacking requires the LP optimizer in Milestone 2.
- **Peak-shaving hindsight & non-monotonicity.** `auto_peak_threshold()` uses
  full-year hindsight via bisection to pick one global threshold—optimistic on
  foresight, conservative in low-peak months, and not strictly monotone in
  battery size.
- **Arbitrage heuristic.** Uses each day's 25th/75th price quantiles, caps grid
  charging at the site's monthly baseline peak (avoiding new demand charges),
  and only trades when the spread beats round-trip losses plus a `20 EUR/MWh`
  margin.
- **Placeholder commercial defaults.** Default `Tariff` (`0.10 EUR/kWh` import
  adder, `8.0 EUR/kW/month` demand charge, `export_factor=1.0`) and `CostModel`
  (`300 EUR/kWh`, `100 EUR/kW`, `1.5%/yr` O&M, `6%` discount rate, `15 yr` /
  `6,000 EFC` life) are placeholders, not quotes. Under these defaults,
  single-stream cases often yield negative NPV—which is precisely why tariff
  structure, CAPEX, and multi-stream stacking dominate the investment case.
- **Not yet modeled in Milestone 1:** Cycling degradation cost inside dispatch,
  grid-connection/export caps, negative-price curtailment, ancillary services
  (FCR/aFRR), single imbalance pricing exposure, and taxes/inflation.

---

## Roadmap

### Milestone 1 — Deterministic Core & Rule-Based Baseline *(Complete)*
- 15-minute data validation (`validate_profile`), ENTSO-E `CH` price ingestion,
  rule-based dispatch (`simulate.py`), and financial modeling (`financials.py`)
  backed by unit tests.

### Milestone 2 — LP Dispatch Optimizer & Swiss Policy-Regime Switch *(Next)*
- **Stacked-value LP optimizer (`bess_agent/optimize.py`):** Co-optimize
  self-consumption, monthly peak shaving, and Day-Ahead arbitrage in a single
  deterministic solver (`cvxpy` / `scipy`), with explicit cycling degradation
  cost and grid-connection constraints.
- **Policy-regime switch:** Configurable market scenarios to test C&I BESS
  economics under Switzerland's evolving framework (Swissgrid Balancing Roadmap
  2026–2030):
  - `da_only`: Behind-the-meter bill optimization + Day-Ahead spot arbitrage.
  - `single_imbalance_2026`: Adds exposure/value modeling under Switzerland's
    single imbalance pricing regime.
  - `flexibility_stack`: Reserves power/energy headroom for aggregated ancillary
    services (FCR/aFRR) alongside behind-the-meter value streams.
- **Swiss C&I presets:** Realistic Swiss DSO tariff structures (high/low tariff
  windows, monthly power peaks, grid-usage fees) and `CHF`/`EUR` handling.

### Milestone 3 — AI Agent & Tool-Use Harness
- Wrap `validate_profile`, `simulate`, `optimize`, `evaluate_case`, and
  `sweep_sizes` as schema-validated tools (MCP server / function-calling loop).
- Enforce strict separation: the agent must ask for missing site/tariff/CAPEX
  inputs, surface data-quality warnings, and quote only verified tool outputs
  in its final commercial memo.

### Milestone 4 — Automated Evals & Showcase
- ~30 automated evaluation cases testing numeric fidelity (memo NPV == tool
  NPV), tool selection, missing-input handling, and engineering traps (W vs kW,
  hourly vs 15-minute data, <360-day files, oversized batteries).
- Lightweight CLI or Streamlit interface for interactive scenario comparison
  and chart generation.