# BondForge

High-precision, deterministic fixed-income bond pricing, yield-curve discounting, risk analytics, market-data evaluation, and illustrative demand-elasticity engine built in Python with `Decimal` arithmetic and Pydantic v2 validation.

---

## 1. Purpose & Key Features

BondForge provides an auditable, deterministic fixed-income valuation and risk CLI/library that rejects binary `float`, `bool`, `NaN`, and `±Infinity` inputs on financial fields:

- **Instrument & Schedule Engine** (`models/bond.py`, `schedule/generator.py`, `conventions/calendars.py`):
  - `Bond` validation (`NonEmptyStr`, `CurrencyCode`, `FinancialDecimal` with explicit `[0, 1]` coupon-rate domain constraint).
  - `ANNUAL`, `SEMIANNUAL`, `QUARTERLY`, and `MONTHLY` frequencies; `ACT/365F` and `ACT/360` day counts.
  - EOM/non-EOM schedules, explicit stub conventions (`NONE`, `SHORT_FIRST`, `LONG_FIRST`, `SHORT_FINAL`, `LONG_FINAL`), and business-day adjustments (`UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`) with configurable `HolidayCalendar`.
- **Single-YTM Valuation & Conventions** (`pricing/bond_pricer.py`, `pricing/accrued_interest.py`, `pricing/price_conventions.py`):
  - Fractional-period dirty pricing (`price_bond()`), day-count accrued interest (`calculate_accrued_interest()`), and clean/dirty conversion (`calculate_clean_price()`, `calculate_dirty_price()`).
- **YTM Solver & Risk Analytics** (`pricing/analytics.py`):
  - Bisection YTM solver (`calculate_ytm()`) over `[-0.999999, 100]` with explicit domain, bracket, ULP-exhaustion, and iteration-limit diagnostics.
  - Analytic Macaulay duration, Modified duration, Convexity, and positive-magnitude DV01 (`calculate_risk_metrics()`).
- **Market-Data Ingestion & Quote Evaluation** (`models/market_data.py`, `market_data/processor.py`, `pricing/market_pricing.py`):
  - Timezone-aware timestamps, staleness/future checks, currency/registry validation, `hash()`-free canonical duplicate tie-breaking (`LATEST_TIMESTAMP`, `HIGHEST_PRIORITY_SOURCE`, `REJECT_ON_DUPLICATE`), and signed price/yield reconciliation (`evaluate_quote_for_bond()`).
- **Yield-Curve Discounting & Curve Risk** (`models/yield_curve.py`, `pricing/discounting.py`):
  - Spot `YieldCurve` (`CONTINUOUS`, `ANNUAL`, `SEMIANNUAL`) with linear zero-rate interpolation, `REJECT`/`FLAT` extrapolation, exact `DF(0) = 1`, forward rates (`calculate_forward_rate()`), Key Rate Durations (`calculate_key_rate_durations()`), and parallel curve DV01 (`calculate_curve_dv01()`).
- **Price Elasticity of Demand** (`elasticity/demand_model.py`):
  - `DemandObservation`, two-point log-log elasticity (`estimate_price_elasticity()`), and `ConstantElasticityDemandModel` (`predict_quantity()` with `Decimal` underflow/overflow guards).

---

## 2. Architecture & Module Overview

```text
bondforge/
├── .dockerignore
├── .github/
│   └── workflows/
│       └── tests.yml                   # GitHub Actions CI workflow
├── .gitignore
├── .python-version                     # Pinned Python 3.14.5
├── Dockerfile                          # Locked uv container build (not locally verified)
├── Makefile                            # Convenience targets (make sync/run/test/benchmark)
├── pyproject.toml                      # Pinned build/runtime/dev dependencies & script
├── uv.lock                             # Complete 12-package SHA256 lockfile
├── README.md
├── SUBMISSION.md
├── benchmarks/
│   ├── benchmark_pricing.py            # Heterogeneous portfolio sequential benchmark
│   └── benchmark_results.json          # Recorded benchmark artifact (100/1,000/10,000)
├── data/
│   └── sample_bonds.json               # Synthetic illustrative portfolio (2 bonds)
├── src/bondforge/
│   ├── api/main.py                     # CLI entry point (bondforge / python -m bondforge.api.main)
│   ├── cashflows/                      # Coupon calculation & CashFlow model
│   ├── conventions/                    # ACT/365F, ACT/360, BusinessDayConvention, HolidayCalendar
│   ├── elasticity/                     # DemandObservation, ConstantElasticityDemandModel
│   ├── market_data/                    # Quote validation & deterministic deduplication
│   ├── models/                         # Bond, MarketQuote, YieldCurve schemas
│   ├── pricing/                        # Pricer, YTM, risk metrics, curve/forward/KRD, quote eval
│   └── schedule/                       # Contractual vs payment schedule generation
└── tests/                              # 14 pytest modules (284 tests incl. adversarial suite)
```

---

## 3. Prerequisites & Locked Installation

- **Python**: Pinned in [.python-version](.python-version) as **`3.14.5`** (`requires-python = ">=3.11,<3.15"` in [pyproject.toml](pyproject.toml)).
- **Dependency manager**: `uv` `0.11.26` using [uv.lock](uv.lock) (`setuptools==84.2.1` build backend, `pydantic==2.12.5` runtime, `pytest==9.1.1` dev).

Install runtime dependencies cleanly from a fresh checkout using the lockfile:

```bash
uv sync --locked --no-dev --no-editable
```

Install runtime plus development/test dependencies (`pytest==9.1.1`):

```bash
uv sync --locked --extra dev
```

*(Standard `pip` fallback without `uv` lockfile hashes: `python -m pip install -e .` or `python -m pip install -e ".[dev]"`.)*

---

## 4. One-Command Sample Execution & Expected Output

Run the complete sample pipeline from a clean checkout with one command (resolves/builds from `uv.lock`, processes [data/sample_bonds.json](data/sample_bonds.json), prints structured JSON to `stdout`, and exits non-zero on validation/I/O errors):

```bash
uv run --locked python -m bondforge.api.main --input data/sample_bonds.json
```

On systems with GNU `make` installed, `make run` executes the same command. After `uv sync --locked`, the installed console script is also available: `bondforge --input data/sample_bonds.json`.

### Expected Sample Output Structure
- Top-level JSON keys: `metadata`, `bond_count`, `bonds`, `market_data_snapshot`, `forward_rates`, `illustrative_demand_analysis`.
- `bond_count`: **`2`** (`SAMPLE-BOND-001` and `SAMPLE-BOND-002`, tagged `SYNTHETIC_ILLUSTRATIVE_DATA_NOT_REAL_MARKET_DATA`).
- Per-bond keys in `bonds[]`: `bond_id`, `issuer`, `currency`, `settlement_date`, `cashflows`, `single_ytm_pricing`, `market_quote_evaluation`, `yield_curve_pricing`, `yield_curve_risk`.

---

## 5. Testing

Run the full locked test suite (`14` test modules including [tests/test_adversarial_suite.py](tests/test_adversarial_suite.py) with `1,020`-bond and `48`-bond generated invariant workloads):

```bash
uv run --locked --extra dev pytest -v
```

Current verified result: **`284 passed, 0 failed, 0 skipped`** (`exit code 0`).

---

## 6. Benchmarks

Reproduce the sequential single-process heterogeneous portfolio benchmark across `100`, `1,000`, and `10,000` generated instruments (`seed = 20260412`, `5` repetitions, `10` warm-up operations):

```bash
uv run --locked python benchmarks/benchmark_pricing.py
```

Latest saved results in [benchmarks/benchmark_results.json](benchmarks/benchmark_results.json) (`CPython 3.14.5`, `Windows-11-10.0.26300-SP0`, `AMD64`, 12 logical CPUs, `execution_mode = "sequential_single_process"`):

| Portfolio Size | Median Time (s) | Throughput (ops/s) | Per-Item Med / P95 (ms) | Peak Traced Python Heap |
| ---: | ---: | ---: | --- | ---: |
| `100` (`small`) | `0.085326` | `1,171.98` | `0.3233` / `2.8267` | `284,072` B (`277.41 KiB`) |
| `1,000` (`medium`) | `1.104738` | `905.19` | `0.3580` / `4.5458` | `466,984` B (`456.04 KiB`) |
| `10,000` (`large`) | `10.477203` | `954.45` | `0.3531` / `4.5128` | `506,776` B (`494.90 KiB`) |

`tracemalloc` measures transient Python heap allocation during a dedicated pass (excluding CPython RSS and preloaded `Bond` objects). These single-process figures do not imply parallel scaling or multi-curve/YTM batch speed.

---

## 7. Docker (Not Locally Verified)

[Dockerfile](Dockerfile) uses `python:3.14.5-slim`, `uv==0.11.26` (`ghcr.io/astral-sh/uv:0.11.26`), `uv.lock` (`uv sync --locked --no-dev --no-editable`), non-root user `appuser`, and [`.dockerignore`](.dockerignore):

```bash
docker build -t bondforge .
docker run --rm bondforge
```

> **Verification status (`NOT VERIFIED`)**: Docker is not installed on this local development host, so `docker build` and `docker run` have not been executed locally.

---

## 8. Continuous Integration (Remote Pending)

[.github/workflows/tests.yml](.github/workflows/tests.yml) triggers on `push` (`main`, `submission-compliance-fixes`), `pull_request` (`main`), and `workflow_dispatch` on `ubuntu-latest`. It verifies `.python-version` (`3.14.5`), installs locked dependencies (`uv sync --locked --extra dev`), runs `uv run --locked --extra dev pytest -v`, and verifies that `python -m bondforge.api.main --input data/sample_bonds.json` emits valid JSON with `bond_count == 2`.

> **Verification status (`PENDING` / `NOT VERIFIED` remotely)**: Workflow YAML syntax and matching local commands passed, but remote GitHub Actions execution is pending until branch changes are pushed.

---

## 9. Supported Conventions, Limitations & Reproducibility

- **Coupon rate domain**: `Bond.coupon_rate` enforces `[0, 1]` (`0%` zero-coupon through `100%` annual nominal coupon) as an explicit supported-domain constraint; hyper-inflationary/exotic `>100%` coupons are excluded.
- **Day counts & yield curves**: Only `ACT/365F` and `ACT/360` day counts and `LINEAR` zero-rate interpolation (`REJECT`/`FLAT` extrapolation) are supported; no `30/360`, `ACT/ACT`, cubic interpolation, or curve bootstrapping.
- **Price scale & entitlement**: All prices match `Bond.face_value` currency units (no per-100 scaling). Cash flows follow `period.accrual_end > bond.settlement_date`; settlement in backward-adjusted `[payment_date, accrual_end)` intervals raises `ValueError` pending record-date/ex-dividend modeling.
- **Synthetic data notice**: [data/sample_bonds.json](data/sample_bonds.json) is explicitly synthetic (`SYNTHETIC_ILLUSTRATIVE_DATA_NOT_REAL_MARKET_DATA`); no live market feeds or empirical demand datasets exist.
- **Determinism**: Uses `Decimal` arithmetic (`parse_float=str` on JSON input), `hash()`-free canonical quote tie-breaking, and SHA-256 / `Decimal`-sum checksums across benchmark passes.
