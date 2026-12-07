# bess-agent

Deterministic behind-the-meter Battery Energy Storage System (BESS) and PV
business-case engine for the Swiss C&I market (tool layer for an AI agent
harness).

## Core Design Principle

- **Separation of concerns:** The LLM plans, asks clarifying questions, and
  explains results; **every number must come from deterministic code/tools**.
- Keep `bess_agent/` pure, deterministic, and free of LLM SDK calls or API keys.
- When building Milestone 3/4 agent wrappers or evals on top of this package,
  surface `validate_profile` issues and missing site/tariff/capex inputs instead
  of silently defaulting or guessing.

## Repository Layout

- `bess_agent/__init__.py` — Public API surface (`__all__`). Keep new public
  symbols exported here.
- `bess_agent/data.py` — Synthetic site generators (`make_index`,
  `synthetic_load`, `synthetic_pv`, `synthetic_prices`), CSV loader & validator
  (`load_profile_csv`, `validate_profile`, `ProfileReport`), and optional
  plotting (`plot_profiles`).
- `bess_agent/simulate.py` — Milestone 1 rule-based baseline: `Battery`,
  `Tariff`, `STRATEGIES`, `SimResult`, `simulate()`, `cost_breakdown()`,
  `auto_peak_threshold()`.
- `bess_agent/optimize.py` — *(Milestone 2)* Deterministic LP dispatch optimizer
  and Swiss policy-regime switch (`PolicyRegime`, `REGIMES`,
  `optimize_dispatch()`).
- `bess_agent/financials.py` — `CostModel`, `evaluate_case()`, `sweep_sizes()`,
  and financial math (`estimate_lifetime_years`, `capacity_fade_per_year`,
  `cashflows`, `npv`, `irr`, `payback_years`).
- `scripts/fetch_entsoe_prices.py` — ENTSO-E Transparency Platform loader for
  historical Swiss (`CH`) Day-Ahead prices.
- `examples/run_demo.py` — End-to-end synthetic demo script (note: prompts
  interactively via `input()` for a `YYYY-MM-DD` date and opens a `matplotlib`
  window via `plt.show()`).
- `tests/` — `pytest` suite (`conftest.py` provides a session-scoped synthetic
  `site` fixture).

## Domain Conventions & Invariants

Always preserve these units and sign conventions across data, simulation,
optimization, and reporting:

- **Units:** Power in `kW`, energy in `kWh`, currency in `EUR` (until Swiss
  `CHF` presets are explicitly added), spot prices in `EUR/MWh`, time resolution
  `15` minutes (`STEP_MINUTES = 15`, `STEPS_PER_DAY = 96`, `dt_h = 0.25`).
- **Sign conventions:**
  - `load_kw >= 0`, `pv_kw >= 0`.
  - `net_kw = load_kw - pv_kw`.
  - `grid_kw = net_kw + charge_kw - discharge_kw`, where `grid_kw > 0` is grid
    import and `grid_kw < 0` is grid export.
  - `charge_kw >= 0` and `discharge_kw >= 0`, mutually exclusive in every step
    (`ch * dis == 0`, or `< 1e-6` kW tolerance in LP solutions).
- **Battery state & accounting:**
  - Simulation/optimization starts at `soc_min * capacity_kwh`; end-of-year
    stored energy is not valued.
  - One-way efficiency is `sqrt(roundtrip_eff)` applied symmetrically on charge
    (`e += c * eta * dt`) and discharge (`e -= d / eta * dt`).
  - `efc_per_year` is battery-side discharged energy
    (`discharge_kw.sum() * dt_h / one_way_eff`) divided by `usable_kwh`.

---

## Milestone 2 Specifications: LP Optimizer & Policy-Regime Switch

Implement Milestone 2 in `bess_agent/optimize.py` without breaking any Milestone
1 APIs or tests.

### 1. Public Interface & Compatibility

- **`optimize_dispatch(...) -> SimResult`:** Must return the existing
  `SimResult` dataclass from `bess_agent/simulate.py` (with `strategy` set to
  e.g. `f"lp:{regime.name}"`) so `evaluate_case()` and `sweep_sizes()` in
  `bess_agent/financials.py` work seamlessly with both rule-based and LP
  results.
- **Solver backend:** Use `scipy.optimize.linprog` with the `highs` method
  (`scipy.sparse` constraint matrices) behind a lazy import inside
  `optimize_dispatch()` so core imports remain lightweight. Add an optional
  `[optimize]` extra (`scipy>=1.12`) in `pyproject.toml`.
- **Windowing / Performance:** A full year at 15-minute resolution has ~35,040
  steps. Formulate the LP using sparse matrices (`scipy.sparse.csc_matrix` /
  `coo_matrix`). Solving per-month (12 independent monthly LPs, passing end-of-
  month SoC to the next month) is acceptable and keeps monthly demand-charge
  coupling exact while running in < 2 seconds. Document clearly whether the
  solver runs full-year or monthly-coupled.

### 2. LP Mathematical Formulation

For each time step $t$ (duration $\Delta t = \text{dt\_h}$) in month $m$:

- **Decision variables:**
  - $c_t \in [0, P_{\max}]$: battery AC charge power (`kW`).
  - $d_t \in [0, P_{\max}]$: battery AC discharge power (`kW`).
  - $e_t \in [e_{\min}, e_{\max}]$: battery stored energy (`kWh`).
  - $g_t^+ \ge 0$: grid import power (`kW`).
  - $g_t^- \ge 0$: grid export power (`kW`).
  - $P_m \ge 0$: monthly peak import power (`kW`) for month $m$.
- **Constraints:**
  - **Energy balance:** $g_t^+ - g_t^- - c_t + d_t = \text{net}_t$.
  - **SoC transition:** $e_t - e_{t-1} - (\eta \Delta t) c_t + (\Delta t / \eta) d_t = 0$, with $e_{-1} = e_{\min}$.
  - **Monthly peak:** $g_t^+ - P_m \le 0$ for all $t \in m$.
  - **Optional grid limits:** If `max_import_kw` or `max_export_kw` are set on
    `Tariff` or `PolicyRegime`, enforce $g_t^+ \le \text{max\_import\_kw}$ and
    $g_t^- \le \text{max\_export\_kw}$.
- **Objective (minimize total cost in EUR):**
  $$\min \sum_t \Delta t \left[ g_t^+ \left(\frac{s_t}{1000} + \text{adder}\right) - g_t^- \left(\frac{\max(s_t, 0)}{1000} \cdot f_{\text{exp}}\right) + \gamma_{\text{deg}} \cdot \frac{d_t}{\eta} \right] + \sum_m P_m \cdot \text{demand\_charge}$$
  where $\gamma_{\text{deg}} \ge 0$ (`degradation_cost_eur_per_kwh`, default
  `0.01` or `0.0` with a tiny epsilon tie-breaker) prevents zero-margin
  simultaneous charge/discharge.
- **Cost accounting:** Always compute `SimResult.costs` using `cost_breakdown()`
  (plus any regime-specific ancillary/imbalance revenue clearly documented) so
  accounting is 100% consistent with `simulate.py`.

### 3. Policy-Regime Switch (`PolicyRegime`)

Define an immutable `@dataclass(frozen=True)` `PolicyRegime` and
`REGIMES = ("da_only", "single_imbalance_2026", "flexibility_stack")`:

1. **`da_only`:**
   - Co-optimizes behind-the-meter self-consumption, monthly peak shaving, and
     Day-Ahead spot arbitrage using the LP above.
2. **`single_imbalance_2026`:**
   - Models Switzerland's January 2026 shift to Single Imbalance Pricing.
   - Accepts an optional `imbalance_eur_mwh: pd.Series | None` (15-min aligned
     with `spot_eur_mwh`) and a `forecast_error_kw: pd.Series | None` (or
     configurable exposure share).
   - Evaluates the battery's ability to hedge/settle 15-minute imbalances against
     the single imbalance price alongside Day-Ahead optimization. Raise an
     explicit `ValueError` if required series are misaligned or contain NaNs.
3. **`flexibility_stack`:**
   - Models aggregated ancillary service participation (FCR / aFRR) stacked with
     behind-the-meter optimization.
   - Parameters: `reserve_kw >= 0`, `reserve_duration_h >= 0` (e.g., `0.25`–`0.5`
     hours of symmetric energy headroom), and `reserve_price_eur_per_kw_year >= 0`.
   - Enforces stricter LP bounds:
     - Effective dispatchable power: $P_{\max,\text{eff}} = P_{\max} - \text{reserve\_kw}$ (raise `ValueError` if `reserve_kw > battery.power_kw`).
     - Effective SoC corridor: $[e_{\min} + E_{\text{res}}, e_{\max} - E_{\text{res}}]$ where $E_{\text{res}} = \text{reserve\_kw} \cdot \text{reserve\_duration\_h}$ (raise `ValueError` if corridor collapses).
   - Credits deterministic reserve availability revenue cleanly in the cost
     breakdown / savings summary.

---

## Modeling Assumptions & Known Pitfalls

- **Synthetic data is for dev/testing only:** `synthetic_*` profiles must never
  be presented as real site measurements.
- **Rule-based vs. LP dispatch:** `simulate.py` evaluates single strategies one
  at a time (`self_consumption`, `peak_shaving`, `arbitrage`). Never claim
  stacked value streams unless computed via `optimize_dispatch()`.
- **Perfect foresight caveat:** The LP optimizer has perfect foresight within
  its optimization horizon (month or year). Always note in reports/demos that LP
  results represent a deterministic upper bound on dispatch value.
- **Placeholder defaults:** `Tariff` (`0.10 EUR/kWh` adder, `8.0 EUR/kW/month`
  demand charge, `export_factor=1.0`) and `CostModel` (`300 EUR/kWh`,
  `100 EUR/kW`, `1.5%/yr` O&M, `6%` discount rate, `15 yr` calendar / `6000 EFC`
  cycle life, `80%` EOL) are placeholders, not quotes.
- **Full-year requirement:** `evaluate_case()` raises `ValueError` if profile
  span `< 360` days; `validate_profile()` flags spans `< 360` days, wrong time
  steps, gaps, duplicates, NaNs, negatives (when disallowed), and likely unit
  errors (`median > 5000` or `max/median > 25`).

## Coding & Architecture Guidelines

- **Python version & dependencies:** Target Python `>= 3.10`
  (`from __future__ import annotations`). Core runtime dependencies are only
  `numpy>=1.26` and `pandas>=2.0`.
- **Optional dependencies:** Keep `matplotlib` and `scipy` behind lazy imports
  inside functions and `if TYPE_CHECKING:` blocks so core imports stay
  lightweight.
- **Immutable config models:** Keep `Battery`, `Tariff`, `CostModel`, and
  `PolicyRegime` as `@dataclass(frozen=True)`, validating invariants in
  `__post_init__` (raising `ValueError` with clear messages).
- **Performance:** `_dispatch` in `simulate.py` operates on plain Python lists
  over ~35,040 steps/year; keep it dependency-free and fast. Keep LP matrix
  construction in `optimize.py` vectorized with `scipy.sparse` (no Python
  element-by-element matrix loops if avoidable).
- **Validation & error messages:** Raise explicit `ValueError`s on misaligned
  indexes, irregular timestamps, NaNs, unknown strategies/regimes, infeasible
  reserve headroom, or invalid spans rather than silently coercing bad inputs.

## Commands & Testing

- **Install editable with all extras:** `pip install -e ".[dev,plotting,optimize]"`
- **Run test suite:** `python -m pytest -q` (configured via `pyproject.toml`
  with `pythonpath = ["."]` and `testpaths = ["tests"]`).
- **Testing standards:**
  - **Milestone 1 (`test_simulate.py`, `test_data.py`, `test_financials.py`):**
    Preserve all existing physics, validation-trap, and financial-identity tests.
  - **Milestone 2 (`tests/test_optimize.py`):**
    - Use `pytest.importorskip("scipy")` if `scipy` is optional.
    - Verify energy balance (`grid == net + charge - discharge`), power limits,
      SoC bounds/conservation, and no simultaneous charge/discharge (`< 1e-6` kW).
    - **Optimality dominance test:** On the synthetic site,
      `optimize_dispatch(..., regime="da_only", degradation_cost_eur_per_kwh=0.0)`
      must achieve `total_cost_eur <=` every rule-based strategy in `simulate()`.
    - **Edge cases:** Constant/flat prices (zero unnecessary cycling), negative
      spot prices, and `flexibility_stack` headroom enforcement + `ValueError`
      when reserve exceeds battery power or energy capacity.