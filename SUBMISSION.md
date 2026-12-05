# BondForge — Technical Submission Report

- **Problem Number & Title**: 1.High-Precision Bond Pricing Engine
- **Candidate Name**: Keerthivarman S D
- **Institution & Roll Identifier**: Madras Institute of Technology, Anna University, Chennai | Roll Identifier: 2023503014
- **GitHub Repository Link**: https://github.com/Keerthivarman-S-D/bondforge/
- **Target Commit Hash**: 0c6e1cf3587aaa68a3ba573a985f4a53aa9620e8

## 1. Problem Definition
Fixed-income pricing pipelines often fail silently through binary `float` rounding drift, unvalidated market quotes, implicit stub/calendar assumptions, and inconsistent risk reconciliation. BondForge delivers a deterministic Python bond-pricing and risk engine using `Decimal` arithmetic and strict Pydantic v2 validation across cash-flow schedules, single-YTM valuation, spot-curve discounting, market-quote reconciliation, and illustrative demand elasticity.

## 2. Solution Approach with usecase
A fixed-income analyst supplies a batch JSON portfolio containing bond contracts, dealer clean/dirty price and yield quotes, evaluation yields, zero-coupon curves, and illustrative demand parameters. BondForge validates every input, resolves duplicate quotes deterministically, constructs schedules and cash flows, values each bond under single-YTM and spot curves, computes Macaulay/Modified duration, convexity, DV01, and key-rate durations (KRDs), and reconciles dealer quotes against model YTM without overwriting discrepancies.

## 3. User Interface Design wherever applicable
BondForge is a headless Python library and CLI (`bondforge.api.main` / `bondforge`); no graphical UI is implemented because the target workflow is reproducible batch valuation and CI-verified automation. The CLI reads JSON via `--input` using `parse_float=str`, prints deterministic JSON to `stdout`, and exits `1` with diagnostics on `stderr` upon validation or file failures.

## 4. System Architecture & Technical Approach
Under `src/bondforge/`, pure domain schemas (`models/bond.py`, `market_data.py`, `yield_curve.py`) pair with `conventions/` (`ACT/365F`, `ACT/360`, business-day calendars), `schedule/` (EOM and stub periods), `cashflows/`, `pricing/` (`bond_pricer.py`, `accrued_interest.py`, `price_conventions.py`, `analytics.py`, `discounting.py`, `market_pricing.py`), `market_data/processor.py`, `elasticity/demand_model.py`, and `api/main.py`. Dependencies pin Python `3.14.5` (`.python-version`), `setuptools==84.2.1`, `pydantic==2.12.5`, and `pytest==9.1.1` in `pyproject.toml`, locked across 12 packages in `uv.lock`.

## 5. Invariants, Concurrency & Edge Conditions
`FinancialDecimal` rejects `float`, `bool`, `NaN`, and `±Infinity`. Verified invariants cover `dirty = clean + accrued`, positive finite dirty prices, inverse price-yield monotonicity, ordered cash flows, positive discount factors (`DF(0) = 1` bypassing curve extrapolation), `DF(t1) * DF_fwd(t1, t2) = DF(t2)`, bisection YTM recovery within `1e-8`, and finite-difference duration/convexity agreement.

Edge guards enforce `1 + periodic_yield > 0`, `Bond.coupon_rate` in `[0, 1]` as an explicit supported-domain constraint, `ValueError` in backward-adjusted `[payment_date, accrual_end)` windows, `Decimal` underflow checks (`predicted > 0`) in `predict_quantity()`, UTC quote checks, and `hash()`-free tie-breaking. Execution is sequential single-process (no concurrency races). Across 14 `pytest` modules, **`284 passed, 0 failed, 0 skipped`**, including 1,068 generated bonds (`23,204` invariant checks, `seed=20260412`).

## 6. Empirical Benchmarks & Performance Metrics
Sequential single-process `price_bond()` benchmarks (`benchmarks/benchmark_pricing.py`, artifact `benchmarks/benchmark_results.json`, `seed=20260412`, 10 warm-ups, 5 repeats) evaluated heterogeneous portfolios (`ANNUAL`/`SEMIANNUAL`/`QUARTERLY`/`MONTHLY`, `ACT/365F`/`ACT/360`, `1Y–30Y` maturities, 5 yield regimes) on `CPython 3.14.5`, `Windows-11-10.0.26300-SP0` (`AMD64`, 12 logical CPUs), `pydantic==2.12.5`:

| Portfolio | Median (s) | Throughput | Per-Item Med / P95 | Peak Traced Py Heap |
| --- | ---: | ---: | --- | ---: |
| 100 | 0.0853 | 1,171.98 ops/s | 0.3233 / 2.8267 ms | 277.41 KiB |
| 1,000 | 1.1047 | 905.19 ops/s | 0.3580 / 4.5458 ms | 456.04 KiB |
| 10,000 | 10.4772 | 954.45 ops/s | 0.3531 / 4.5128 ms | 494.90 KiB |

Checksums and SHA-256 digests matched across repetitions and two runs (`~0.2%–2.1%` relative difference between two benchmark runs). Sample CLI (`data/sample_bonds.json`, `SYNTHETIC_ILLUSTRATIVE_DATA_NOT_REAL_MARKET_DATA`) passes deterministically (`bond_count=2`). `tracemalloc` tracks transient Python heap only, excluding CPython RSS and preloaded `Bond` objects.

## 7. Trade-Off Analysis & Scalability Limits

Pure Python `Decimal` arithmetic and per-call schedule generation prioritize numerical precision, deterministic behavior, and auditability over the raw execution speed of C/NumPy-based implementations.

The benchmark results demonstrate per-item P95 latency of approximately 4.5 ms across the tested portfolios and sequential single-process throughput of approximately 954 operations/second for 10,000 bonds.

Unsupported features include `30/360`/`ACT/ACT`, coupon rates above 100%, yield-curve bootstrapping, non-linear interpolation, ex-dividend record-date modeling, live market-data feeds, empirical demand datasets, and parallel execution.

The current implementation focuses on deterministic single-process execution and explicitly defined financial conventions. Further scalability improvements could include parallel portfolio processing, curve bootstrapping, and integration with live market-data providers.

## 8. AI Assistance Audit Log (Mandatory)

AI-assisted development tools were used throughout the BondForge development lifecycle for planning, implementation support, debugging, testing, and development automation.

| AI Tool | Purpose & Contributions |
|---|---|
| **ChatGPT** | Used for brainstorming, requirement analysis, architectural planning, implementation strategies, edge-case identification, technical discussions, and prompt development. Assisted in breaking down complex financial engineering requirements into manageable implementation tasks. |
| **Antigravity** | Used primarily for coding assistance, implementing development tasks, debugging, identifying issues, and fixing code-related problems across the project modules. |
| **GitHub Copilot** | Used for coding assistance, CI/CD workflow development, GitHub automation, test-related tasks, and supporting repository-level development and validation workflows. |

**Verification & Responsibility:** AI tools served as development assistants. The candidate retained responsibility for reviewing implementation decisions, understanding the financial logic, validating generated changes, and evaluating project outputs. Final verification was performed through the project's automated test suite, benchmark results, and sample CLI execution.

The final submission reflects the candidate's review and integration of the implementation, with reported results supported by the recorded test and benchmark artifacts.
