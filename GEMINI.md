# bess-agent

Deterministic behind-the-meter Battery Energy Storage System (BESS) and PV business-case calculation library (Milestone 1 of a tool-use agent).

## Core Design Principle

- **Separation of concerns:** The LLM plans, asks clarifying questions, and explains results; **every number must come from deterministic code/tools**.
- Keep `bess_agent/` pure, deterministic, and free of LLM SDK calls or API keys.
- When building Milestone 2/3 agent wrappers or evals on top of this package, surface `validate_profile` issues and missing site/tariff/capex inputs instead of silently defaulting or guessing.

## Repository Layout

- `bess_agent/__init__.py` — Public API surface (`__all__`). Keep new public symbols exported here.
- `bess_agent/data.py` — Synthetic site generators (`make_index`, `synthetic_load`, `synthetic_pv`, `synthetic_prices`), CSV loader & validator (`load_profile_csv`, `validate_profile`, `ProfileReport`), and optional plotting (`plot_profiles`).
- `bess_agent/simulate.py` — `Battery`, `Tariff`, `STRATEGIES`, `SimResult`, `simulate()`, `cost_breakdown()`, `auto_peak_threshold()`.
- `bess_agent/financials.py` — `CostModel`, `evaluate_case()`, `sweep_sizes()`, and financial math (`estimate_lifetime_years`, `capacity_fade_per_year`, `cashflows`, `npv`, `irr`, `payback_years`).
- `examples/run_demo.py` — End-to-end synthetic demo script (note: prompts interactively via `input()` for a `YYYY-MM-DD` date and opens a `matplotlib` window via `plt.show()`).
- `tests/` — `pytest` suite (`conftest.py` provides a session-scoped synthetic `site` fixture).

## Domain Conventions & Invariants

Always preserve these units and sign conventions across data, simulation, and reporting:

- **Units:** Power in `kW`, energy in `kWh`, currency in `EUR`, spot prices in `EUR/MWh`, time resolution `15` minutes (`STEP_MINUTES = 15`, `STEPS_PER_DAY = 96`, `dt_h = 0.25`).
- **Sign conventions:**
  - `load_kw >= 0`, `pv_kw >= 0`.
  - `net_kw = load_kw - pv_kw`.
  - `grid_kw = net_kw + charge_kw - discharge_kw`, where `grid_kw > 0` is grid import and `grid_kw < 0` is grid export.
  - `charge_kw >= 0` and `discharge_kw >= 0`, mutually exclusive in every step (`ch * dis == 0`).
- **Battery state & accounting:**
  - Simulation starts at `soc_min * capacity_kwh`; end-of-year stored energy is not valued.
  - One-way efficiency is `sqrt(roundtrip_eff)` applied symmetrically on charge (`e += c * eta * dt`) and discharge (`e -= d / eta * dt`).
  - `efc_per_year` is battery-side discharged energy (`discharge_kw.sum() * dt_h / one_way_eff`) divided by `usable_kwh`.

## Modeling Assumptions & Known Pitfalls

- **Synthetic data is for dev/testing only:** `synthetic_*` profiles must never be presented as real site measurements.
- **Single-strategy dispatch:** `STRATEGIES = ("self_consumption", "peak_shaving", "arbitrage")` are evaluated one at a time. Do not claim stacked value streams without adding an optimizer (e.g., LP stretch goal).
- **`peak_shaving` hindsight & non-monotonicity:** `auto_peak_threshold()` uses full-year hindsight via bisection to find one global threshold; heuristic behavior means savings are not strictly monotone in battery size.
- **`arbitrage` constraints:** Uses daily 25th/75th price quantiles, trades only when `(m_hi + adder) * roundtrip_eff - (m_lo + adder) > min_margin_eur_mwh` (default `20.0`), and caps grid charging at each month's baseline peak import so it does not raise demand charges.
- **Placeholder defaults:** `Tariff` (`0.10 EUR/kWh` adder, `8.0 EUR/kW/month` demand charge, `export_factor=1.0`) and `CostModel` (`300 EUR/kWh`, `100 EUR/kW`, `1.5%/yr` O&M, `6%` discount rate, `15 yr` calendar / `6000 EFC` cycle life, `80%` EOL) are placeholders, not quotes.
- **Full-year requirement:** `evaluate_case()` raises `ValueError` if profile span `< 360` days; `validate_profile()` flags spans `< 360` days, wrong time steps, gaps, duplicates, NaNs, negatives (when disallowed), and likely unit errors (`median > 5000` or `max/median > 25`).

## Coding & Architecture Guidelines

- **Python version & dependencies:** Target Python `>= 3.10` (`from __future__ import annotations`). Core runtime dependencies are only `numpy>=1.26` and `pandas>=2.0`.
- **Optional dependencies:** Keep `matplotlib` (and future optional tools like `cvxpy`) behind lazy imports inside functions and `if TYPE_CHECKING:` blocks so core imports stay lightweight.
- **Immutable config models:** Keep `Battery`, `Tariff`, and `CostModel` as `@dataclass(frozen=True)`, validating invariants in `__post_init__` (raising `ValueError` with clear messages).
- **Performance:** `_dispatch` operates on plain Python lists over ~35,040 steps/year; keep the hot loop dependency-free and fast, and benchmark before altering its data structures.
- **Validation & error messages:** Raise explicit `ValueError`s on misaligned indexes, irregular timestamps, NaNs, unknown strategies, or invalid spans rather than silently coercing bad inputs. Keep `ProfileReport.issues` human- and LLM-readable.

## Commands & Testing

- **Install editable with dev/plotting extras:** `pip install -e ".[dev,plotting]"`
- **Run test suite:** `python -m pytest -q` (configured via `pyproject.toml` with `pythonpath = ["."]` and `testpaths = ["tests"]`).
- **Testing standards:** When modifying physics, dispatch, validation, or finance math, add or update tests verifying:
  - Energy balance (`grid == net + charge - discharge`), zero simultaneous charge/discharge, power limits, and SOC bounds/conservation (`test_simulate.py`).
  - Input validation traps: missing values, gaps, duplicates, wrong step size, short spans, W-vs-kW magnitude hints (`test_data.py`).
  - Financial identities: `NPV(IRR) == 0`, `None` returns for unrecovered IRR/payback, lifetime caps, and `evaluate_case` consistency (`test_financials.py`).
  - Use `matplotlib.use("Agg")` and `pytest.importorskip("matplotlib")` in plotting tests.
