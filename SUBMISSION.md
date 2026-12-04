# BondForge — Technical Submission Report

## 1. Architecture and Design
BondForge uses a modular Python `src/` layout separating domain models, financial conventions, schedule/cash-flow engines, pricing/analytics, market-data ingestion, demand elasticity, and CLI execution. Core financial inputs and outputs use Pydantic v2 (`pydantic==2.12.5`) and Python `Decimal` arithmetic (`FinancialDecimal` explicitly rejects `float`, `bool`, `NaN`, and `±Infinity`). Business logic resides in pure functions under `src/bondforge/`, completely decoupled from JSON parsing in [main.py](src/bondforge/api/main.py).

## 2. Financial Methodology
Coupon schedules ([generator.py](src/bondforge/schedule/generator.py)) separate contractual `[accrual_start, accrual_end]` dates from adjusted `payment_date` values across `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, and `PRECEDING` conventions using a configurable `HolidayCalendar` (weekend-only `{5, 6}` fallback). Explicit `StubConvention` (`NONE`, `SHORT_FIRST`, `LONG_FIRST`, `SHORT_FINAL`, `LONG_FINAL`) and `end_of_month` rules prevent silent stub assumptions. Cash flows ([generator.py](src/bondforge/cashflows/generator.py)) and accrued interest ([accrued_interest.py](src/bondforge/pricing/accrued_interest.py)) share `calculate_interest()` via `year_fraction()` (`ACT/365F` and `ACT/360`).

Single-YTM pricing (`price_bond()` in [bond_pricer.py](src/bondforge/pricing/bond_pricer.py)) computes dirty price in absolute currency units matching `Bond.face_value`, using periodic compounding (`annual_yield / payments_per_year`) and fractional exponent `(next_coupon - settlement_date).days / (next_coupon - previous_coupon).days`. Simplified entitlement filters periods by `accrual_end > settlement_date` and raises `ValueError` in backward-adjusted `[payment_date, accrual_end)` windows.

## 3. Market-Data Handling
[market_data.py](src/bondforge/models/market_data.py) separates `MarketQuote`, `PriceQuote` (`CLEAN`/`DIRTY`), `YieldQuote` (`annual_yield > -1`), and `MarketDataSource` from `Bond`. [processor.py](src/bondforge/market_data/processor.py) validates timezone-aware timestamps, future timestamps, configurable `max_age` staleness, currency consistency, and unknown instrument IDs against supplied bond registries without silently substituting missing values. Duplicate quotes resolve deterministically via `LATEST_TIMESTAMP`, `HIGHEST_PRIORITY_SOURCE`, or `REJECT_ON_DUPLICATE` using a `hash()`-free canonical tuple key. [market_pricing.py](src/bondforge/pricing/market_pricing.py) normalizes clean/dirty prices once per evaluation and reports signed `yield_difference` and `price_difference` without overwriting either field.

## 4. Quantitative and Yield-Curve Analytics
[analytics.py](src/bondforge/pricing/analytics.py) implements Bisection YTM solving (`calculate_ytm()`) over `[-0.999999, 100]`, distinguishing sub-annual finite `-1` domain limits from `ANNUAL` unbounded limits, search-bracket failures, `Decimal` precision exhaustion, and iteration limits. `calculate_risk_metrics()` computes dirty price, Macaulay duration, Modified duration (`D_Mac / (1 + y/m)`), analytic Convexity, and positive-magnitude DV01 in one cash-flow pass.

[discounting.py](src/bondforge/pricing/discounting.py) models zero-coupon `YieldCurve` discounting (`CONTINUOUS`, `ANNUAL`, `SEMIANNUAL`) with linear zero-rate interpolation, `REJECT`/`FLAT` extrapolation, direct `DF(0) = 1`, forward rates (`calculate_forward_rate()`), and bump-and-revalue central-difference `calculate_key_rate_durations()` and parallel `calculate_curve_dv01()`. Under linear interpolation, node KRDs reflect triangular perturbations; node sums approximate parallel sensitivity without forced reconciliation.

## 5. Price Elasticity of Demand
[demand_model.py](src/bondforge/elasticity/demand_model.py) is isolated from yield-risk analytics: bond YTM, duration, and convexity measure sensitivity to interest-rate changes, whereas price elasticity measures quantity demanded response to price (`%ΔQ / %ΔP`). `estimate_price_elasticity()` computes two-point log-log elasticity (`ln(Q2 / Q1) / ln(P2 / P1)`), rejecting equal prices and noting two points do not constitute a statistically robust market estimate. `ConstantElasticityDemandModel` evaluates `Q_ref * (P / P_ref) ** elasticity` in `Decimal`, rejecting non-positive predictions from underflow.

## 6. Validation and Testing
All core modules are covered by 13 populated `pytest` modules without mocked financial formulas or relaxed tolerances. Verification includes analytical round-trips, positive dirty-price and inverse price-yield monotonicity invariants, central finite-difference cross-checks, `DF(t1) * DF_fwd(t1, t2) = DF(t2)` identities, rollback/boundary rejection, cross-timezone UTC comparisons, input-order invariance, and subprocess CLI tests. Running `python -m pytest -v` passes **269 passed, 0 failed** in `5.25s`.

## 7. Performance and Reproducibility
Calculations are deterministic using `Decimal` arithmetic (`parse_float=str` on JSON input) and canonical sorting. CLI execution (`python -m bondforge.api.main --input data/sample_bonds.json`) completed in **0.612 seconds** (`612.43 ms`), well below the three-minute limit, using explicitly labelled synthetic inputs ([sample_bonds.json](data/sample_bonds.json), `SYNTHETIC_ILLUSTRATIVE_DATA_NOT_REAL_MARKET_DATA`).

Measured Phase 18 benchmark results ([benchmark_pricing.py](benchmarks/benchmark_pricing.py)):

| Operations | Median time | Throughput |
| --- | --- | --- |
| 10 | 2.141 ms | 4,669.84 ops/s |
| 100 | 21.809 ms | 4,585.22 ops/s |
| 1,000 | 214.057 ms | 4,671.66 ops/s |

These timings reflect sequential single-process `price_bond()` calls cycling through two synthetic sample bonds, with peak traced memory (`6,080` bytes / `5.94 KiB`) measured in a separate `tracemalloc` pass; they do not represent parallel scaling or heterogeneous portfolio performance.

## 8. Limitations
Key limitations include: support for only `ACT/365F` and `ACT/360` day counts (no `30/360` or `ACT/ACT`), linear zero-rate interpolation only (discontinuous forward rates at knots), no yield-curve bootstrapping from market instruments, no live market-data feeds or empirical demand datasets, explicit rejection of settlement in backward-adjusted `[payment_date, accrual_end)` windows pending record-date support, schedule-period exponent approximation in single-YTM pricing for irregular stubs, and unverified Docker build/runtime execution ([Dockerfile](Dockerfile) and [.dockerignore](.dockerignore) are implemented, but Docker is not installed in the verification environment).
