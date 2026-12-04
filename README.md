# BondForge

High-precision, deterministic fixed-income bond pricing, yield-curve discounting, risk analytics, and illustrative demand-elasticity engine built in Python with `Decimal` arithmetic and Pydantic v2 validation.

---

## 1. Project Overview & Problem Statement

BondForge models fixed-income instruments and valuation workflows in a modular `src/` package architecture, separating contractual instrument definitions, calendar/day-count conventions, market-data ingestion, numerical pricing/analytics, and CLI execution.

All financial amounts, rates, year fractions, discount factors, and sensitivities are computed using Python `Decimal` arithmetic (explicitly rejecting `float` and `bool` inputs on validated financial fields) to preserve deterministic precision across repeated runs.

---

## 2. Implemented Capabilities

- **Instrument & Schedule Engine** (`models/bond.py`, `schedule/generator.py`, `conventions/calendars.py`):
  - Validated `Bond` instrument model (`ANNUAL`, `SEMIANNUAL`, `QUARTERLY`, `MONTHLY`; `ACT/365F`, `ACT/360`).
  - End-of-month (EOM) and non-EOM schedule generation.
  - Explicit stub conventions (`NONE`, `SHORT_FIRST`, `LONG_FIRST`, `SHORT_FINAL`, `LONG_FINAL`).
  - Business-day adjustments (`UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`) with configurable `HolidayCalendar` (weekend-only `{5, 6}` fallback when unconfigured; no country holidays hardcoded).
  - Separation of contractual `[accrual_start, accrual_end]` dates from adjusted `payment_date`.
- **Day-Count & Cash-Flow Generation** (`conventions/day_count.py`, `cashflows/generator.py`):
  - `ACT/365F` and `ACT/360` year fractions via `year_fraction()`.
  - Contractual accrual-based coupon calculation and maturity principal generation.
- **Single-YTM Bond Pricing & Conventions** (`pricing/bond_pricer.py`, `pricing/accrued_interest.py`, `pricing/price_conventions.py`):
  - Settlement-date-aware fractional-period dirty pricing (`price_bond()`).
  - Day-count-integrated accrued interest (`calculate_accrued_interest()`).
  - Clean/dirty price conversion (`calculate_clean_price()`, `calculate_dirty_price()`).
- **YTM Solver & Single-Bond Risk Analytics** (`pricing/analytics.py`):
  - Bisection YTM solver (`calculate_ytm()`) within `[-0.999999, 100]`, distinguishing unreachable domain limits, bracket failures, precision exhaustion, and iteration limits.
  - Analytic Macaulay duration, Modified duration, Convexity, and positive-magnitude DV01 (`calculate_risk_metrics()` and individual helpers).
- **Market-Data Engine & Quote Pricing Integration** (`models/market_data.py`, `market_data/processor.py`, `pricing/market_pricing.py`):
  - Typed `MarketQuote`, `PriceQuote`, `YieldQuote`, and `MarketDataSource` models with timezone-aware timestamps.
  - Validation for missing data, future timestamps, staleness (`max_age`), currency mismatches, unknown instruments, and deterministic duplicate resolution (`LATEST_TIMESTAMP`, `HIGHEST_PRIORITY_SOURCE`, `REJECT_ON_DUPLICATE`).
  - Quote normalization (`normalize_quote_prices()`) and price-vs-yield consistency evaluation (`evaluate_quote_for_bond()`).
- **Yield-Curve Discounting, Forward Rates & Curve Risk** (`models/yield_curve.py`, `pricing/discounting.py`):
  - Zero-coupon `YieldCurve` (`CONTINUOUS`, `ANNUAL`, `SEMIANNUAL`) with linear zero-rate interpolation and explicit `REJECT`/`FLAT` extrapolation.
  - Discount-factor lookups (`discount_factor_for_tenor()`), curve-based bond valuation (`price_bond_from_curve()`, `price_bond_from_curve_detailed()`), implied forward rates (`calculate_forward_rate()`), node-level Key Rate Duration (`calculate_key_rate_durations()`), and parallel curve DV01 (`calculate_curve_dv01()`).
- **Price Elasticity of Demand** (`elasticity/demand_model.py`):
  - `DemandObservation`, two-point log-log estimator (`estimate_price_elasticity()`), and `ConstantElasticityDemandModel` (`predict_quantity()`).
- **One-Command Sample CLI** (`api/main.py`):
  - End-to-end JSON input validation and structured JSON output via `python -m bondforge.api.main --input data/sample_bonds.json`.

---

## 3. Architecture & Directory Structure

```text
bondforge_yubi/
├── .dockerignore
├── .gitignore
├── pyproject.toml
├── README.md
├── SUBMISSION.md
├── Dockerfile                          # Container definition for CLI execution
├── benchmarks/
│   └── benchmark_pricing.py            # Sequential single-YTM pricing benchmark
├── data/
│   └── sample_bonds.json               # Synthetic/illustrative sample input
├── src/
│   └── bondforge/
│       ├── api/
│       │   └── main.py                 # CLI entry point (run_pipeline, main)
│       ├── cashflows/
│       │   ├── generator.py            # Day-count coupon & cash-flow generation
│       │   └── models.py               # CashFlow model
│       ├── conventions/
│       │   ├── calendars.py            # BusinessDayConvention, HolidayCalendar
│       │   └── day_count.py            # ACT/365F, ACT/360 year_fraction
│       ├── elasticity/
│       │   └── demand_model.py         # DemandObservation, ConstantElasticityDemandModel
│       ├── market_data/
│       │   └── processor.py            # Quote validation, ingestion, deduplication
│       ├── models/
│       │   ├── bond.py                 # Bond, CouponFrequency, DayCountConvention, StubConvention
│       │   ├── market_data.py          # MarketQuote, MarketDataSource, MarketDataSnapshot
│       │   └── yield_curve.py          # YieldCurve, ForwardRate, KRD & CurveDV01 models
│       ├── pricing/
│       │   ├── accrued_interest.py     # find_coupon_period, calculate_accrued_interest
│       │   ├── analytics.py            # calculate_ytm, duration, convexity, DV01
│       │   ├── bond_pricer.py          # price_bond (single-YTM dirty pricer)
│       │   ├── discounting.py          # Yield-curve interpolation, DF, forward rates, KRD, DV01
│       │   ├── market_pricing.py       # normalize_quote_prices, evaluate_quote_for_bond
│       │   └── price_conventions.py    # calculate_clean_price, calculate_dirty_price
│       └── schedule/
│           └── generator.py            # SchedulePeriod, generate_schedule, generate_coupon_dates
└── tests/
    ├── test_accrued_interest.py
    ├── test_analytics.py
    ├── test_api.py
    ├── test_cashflows.py
    ├── test_day_count.py
    ├── test_demand_model.py
    ├── test_discounting.py
    ├── test_invariants.py
    ├── test_market_data.py
    ├── test_market_pricing.py
    ├── test_price_conventions.py
    ├── test_pricing.py
    └── test_schedule.py
```

---

## 4. Technology Stack, Installation & Docker

- **Python requirement**: Python `>= 3.11` (verified on Python `3.14.5`)
- **Runtime dependency**: `pydantic==2.12.5` (pinned in [pyproject.toml](pyproject.toml))
- **Development/test dependency**: `pytest==9.1.1` (configured under `[project.optional-dependencies].dev` in [pyproject.toml](pyproject.toml))

### Normal Installation

Install the package and pinned runtime dependency from the repository root:

```powershell
python -m pip install -e .
```

*(For non-editable installation, run `python -m pip install .`.)*

### Development & Test Installation

Install the package with the optional `dev` dependency group (`pytest==9.1.1`):

```powershell
python -m pip install -e ".[dev]"
```

### Building & Running with Docker

Build the image from the repository root using [Dockerfile](Dockerfile) and [.dockerignore](.dockerignore):

```powershell
docker build -t bondforge .
```

Run the container to execute the sample CLI pipeline (`python -m bondforge.api.main --input data/sample_bonds.json`) and emit JSON output:

```powershell
docker run --rm bondforge
```

---

## 5. One-Command Sample Execution

Run the end-to-end sample workflow from the repository root:

```powershell
python -m bondforge.api.main --input data/sample_bonds.json
```

In this environment, the command completed with exit code `0` in **0.628 seconds** (`628.36 ms`), well within the three-minute challenge limit. Missing files, malformed JSON, or invalid domain inputs print an error message to `stderr` and return exit code `1`.

---

## 6. Testing Instructions

Run the complete test suite:

```powershell
python -m pytest -v
```

Current verified suite result: **269 passed, 0 failed** (measured in `5.25s` on Python 3.14.5).

---

## 7. Sample Output Explanation

`python -m bondforge.api.main --input data/sample_bonds.json` prints a JSON object containing:
- `metadata`: dataset classification (`SYNTHETIC_ILLUSTRATIVE_DATA_NOT_REAL_MARKET_DATA`).
- `bond_count` & `bonds`: per-bond results for `SAMPLE-BOND-001` and `SAMPLE-BOND-002`, each including:
  - `cashflows`: remaining future `CashFlow` payments using contractual day counts and adjusted payment dates.
  - `single_ytm_pricing`: `accrued_interest`, `dirty_price`, `clean_price`, `ytm_round_trip` (via `calculate_ytm`), and `risk_metrics` (`macaulay_duration`, `modified_duration`, `convexity`, `dv01`).
  - `market_quote_evaluation`: quote normalization and price-implied YTM vs. supplied yield comparison (`is_yield_consistent`, `yield_difference`, `price_difference`).
  - `yield_curve_pricing`: per-cash-flow `tenor_years`, interpolated `zero_rate`, `discount_factor`, `present_value`, and curve `dirty_price`/`clean_price`.
  - `yield_curve_risk`: node-level `key_rate_durations` and parallel `curve_dv01`.
- `market_data_snapshot`: accepted and flagged quote records from `ingest_market_data()`.
- `forward_rates`: implied forward rates from `calculate_forward_rate()`.
- `illustrative_demand_analysis`: constant-elasticity quantity predictions and two-point log-log elasticity estimate clearly labelled as illustrative synthetic parameters.

---

## 8. Financial Assumptions & Supported Conventions

- **Price scale**: All quoted, model, dirty, clean, and accrued prices are absolute currency amounts on the same scale as `Bond.face_value` (no per-100 par scaling).
- **Day-count conventions**: Only `ACT/365F` and `ACT/360` are supported (`ACT/ACT` and `30/360` are not implemented).
- **Single-YTM pricing**: Uses nominal `annual_yield` compounded at `bond.coupon_frequency` (`periodic_yield = annual_yield / payments_per_year`) with `1 + periodic_yield > 0` and fractional exponent `(next_coupon - settlement_date).days / (next_coupon - previous_coupon).days`.
- **Yield domain**: `YieldQuote` and `calculate_ytm()` restrict `annual_yield > -1`; numerical Bisection searches `[Decimal("-0.999999"), Decimal("100")]`.
- **Coupon entitlement & rollback rule**: Cash flows are included when `period.accrual_end > bond.settlement_date` (no ex-dividend or record-date offset). If a backward-adjusted `payment_date` creates `payment_date <= settlement_date < accrual_end`, `ValueError` is raised consistently across cash-flow, accrued-interest, and pricing functions.
- **Yield curves**: Curves represent spot/zero rates (`CONTINUOUS`, `ANNUAL`, or `SEMIANNUAL`) with linear zero-rate interpolation and `REJECT` or `FLAT` extrapolation. `curve.as_of_date` must match `bond.settlement_date`.
- **Risk sensitivity sign convention**: `dv01`, `key_rate_dv01`, and `curve_dv01` represent positive magnitudes for the approximate dirty-price decline per `+1 bp` (`0.0001`) upward rate shift (unless mathematically negative on unusual curves).
- **Demand elasticity vs. bond risk**: `ConstantElasticityDemandModel` models quantity demanded as a function of bond price; it is conceptually separate from bond duration and convexity (which measure price sensitivity to yield).

---

## 9. Known Limitations

- No live market-data feeds, external API integrations, or empirical demand datasets.
- No yield-curve bootstrapping from coupon bonds, swaps, or money-market instruments.
- Only `ACT/365F` and `ACT/360` day counts and `LINEAR` zero-rate interpolation (`REJECT`/`FLAT` extrapolation) are implemented.
- `price_bond()` uses equal schedule-period exponents even on stub periods or shifted payment dates, whereas `price_bond_from_curve()` discounts from actual adjusted payment dates.
- Settlement in backward-adjusted `[payment_date, accrual_end)` intervals is explicitly rejected with `ValueError` pending full record-date/ex-dividend support.
- `Dockerfile` build and container execution have not been locally verified when Docker is not installed in the host environment.
- `benchmarks/benchmark_pricing.py` measures sequential single-process `price_bond()` execution only; parallel execution and curve/YTM batch benchmarks are not implemented.

---

## 10. Reproducibility & Data Classification

- **Synthetic data notice**: All records in [data/sample_bonds.json](data/sample_bonds.json) are synthetic and illustrative only and must not be interpreted as real market quotes, sovereign curves, or empirical demand observations.
- **Determinism**: Repeated executions of `python -m bondforge.api.main --input data/sample_bonds.json` and `ingest_market_data()` produce byte-identical outputs independent of quote input ordering, using `Decimal` arithmetic (`parse_float=str` on JSON input) and Python `hash()`-free canonical tie-breaking.
