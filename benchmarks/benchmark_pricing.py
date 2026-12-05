import argparse
import hashlib
from importlib import metadata
import json
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

from bondforge.models.bond import (
    Bond,
    CouponFrequency,
    DayCountConvention,
    StubConvention,
)
from bondforge.conventions.calendars import BusinessDayConvention
from bondforge.pricing.bond_pricer import price_bond
from bondforge.schedule.generator import shift_months


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = REPO_ROOT / "benchmarks" / "benchmark_results.json"
DEFAULT_SIZES = (100, 1000, 10000)
DEFAULT_REPEATS = 5
DEFAULT_WARMUP = 10
DEFAULT_SEED = 20260412

_FREQUENCIES = (
    CouponFrequency.ANNUAL,
    CouponFrequency.SEMIANNUAL,
    CouponFrequency.QUARTERLY,
    CouponFrequency.MONTHLY,
)
_DAY_COUNTS = (
    DayCountConvention.ACT_365_FIXED,
    DayCountConvention.ACT_360,
)
_PERIOD_MONTHS = {
    CouponFrequency.ANNUAL: 12,
    CouponFrequency.SEMIANNUAL: 6,
    CouponFrequency.QUARTERLY: 3,
    CouponFrequency.MONTHLY: 1,
}
_YIELD_ENVIRONMENTS = (
    ("negative", Decimal("-0.15")),
    ("negative", Decimal("-0.03")),
    ("zero", Decimal("0")),
    ("low_positive", Decimal("0.045")),
    ("moderate_positive", Decimal("0.085")),
    ("high_stress", Decimal("0.22")),
    ("high_stress", Decimal("0.45")),
)
_COUPON_RATES = (
    Decimal("0"),
    Decimal("0.015"),
    Decimal("0.0475"),
    Decimal("0.08"),
    Decimal("0.125"),
    Decimal("0.50"),
    Decimal("1"),
)


def _dependency_versions() -> dict[str, str]:
    packages = (
        "bondforge",
        "pydantic",
        "pydantic-core",
        "annotated-types",
        "typing-extensions",
        "typing-inspection",
        "pytest",
    )
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _generate_heterogeneous_portfolio(
    size: int,
    *,
    seed: int,
) -> list[tuple[Bond, Decimal, str]]:
    """Deterministically generate ``size`` heterogeneous bonds and evaluation yields."""
    rng = random.Random(seed + size)
    portfolio: list[tuple[Bond, Decimal, str]] = []

    for idx in range(size):
        frequency = _FREQUENCIES[idx % len(_FREQUENCIES)]
        day_count = _DAY_COUNTS[(idx // len(_FREQUENCIES)) % len(_DAY_COUNTS)]
        interval_months = _PERIOD_MONTHS[frequency]

        issue_year = rng.randint(2020, 2025)
        issue_month = rng.randint(1, 12)
        end_of_month = (idx % 5) == 0
        if end_of_month:
            issue_date = shift_months(date(issue_year, issue_month, 1), 1) - timedelta(days=1)
        else:
            issue_date = date(issue_year, issue_month, rng.randint(1, 28))

        # Mix short (<=1Y), medium (2Y-7Y), and long (10Y-30Y) maturities across instruments
        maturity_bucket = idx % 3
        if maturity_bucket == 0:
            target_years = 1
        elif maturity_bucket == 1:
            target_years = rng.randint(2, 7)
        else:
            target_years = rng.randint(10, 30)

        num_periods = max(2, (target_years * 12) // interval_months)
        use_stub = (idx % 4) != 0
        if not use_stub:
            maturity_date = shift_months(
                issue_date,
                num_periods * interval_months,
                end_of_month=end_of_month,
            )
            stub_convention = StubConvention.NONE
        else:
            stub_choices = (
                StubConvention.SHORT_FIRST,
                StubConvention.LONG_FIRST,
                StubConvention.SHORT_FINAL,
                StubConvention.LONG_FINAL,
            )
            stub_convention = stub_choices[idx % len(stub_choices)]
            effective_periods = max(3, num_periods)
            maturity_date = shift_months(
                issue_date,
                effective_periods * interval_months,
                end_of_month=end_of_month,
            ) + timedelta(days=rng.randint(5, 22))

        span_days = (maturity_date - issue_date).days
        max_settle_offset = max(0, span_days - 10)
        settle_offset = rng.randint(0, max_settle_offset) if max_settle_offset > 0 else 0
        settlement_date = issue_date + timedelta(days=settle_offset)

        bdc = (
            BusinessDayConvention.FOLLOWING
            if (idx % 2) == 0
            else BusinessDayConvention.UNADJUSTED
        )
        coupon_rate = _COUPON_RATES[rng.randrange(len(_COUPON_RATES))]
        face_value = Decimal(rng.choice(["1000", "10000", "100000", "1000000"]))
        regime_label, annual_yield = _YIELD_ENVIRONMENTS[idx % len(_YIELD_ENVIRONMENTS)]

        bond = Bond(
            bond_id=f"BENCH-{size}-{idx:05d}",
            issuer=f"Benchmark Issuer {idx % 25}",
            face_value=face_value,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            maturity_date=maturity_date,
            settlement_date=settlement_date,
            coupon_frequency=frequency,
            day_count=day_count,
            currency=rng.choice(["INR", "USD", "EUR"]),
            end_of_month=end_of_month,
            stub_convention=stub_convention,
            business_day_convention=bdc,
        )
        portfolio.append((bond, annual_yield, regime_label))

    return portfolio


def _execute_sequential_workload(
    workload: Sequence[tuple[Bond, Decimal, str]],
) -> tuple[Decimal, str]:
    checksum = Decimal("0")
    hasher = hashlib.sha256()
    for bond, annual_yield, _ in workload:
        dirty_price = price_bond(bond, annual_yield)
        if (
            not isinstance(dirty_price, Decimal)
            or not dirty_price.is_finite()
            or dirty_price <= Decimal("0")
        ):
            raise ValueError(
                f"Invalid price_bond result for '{bond.bond_id}': {dirty_price!r}"
            )
        checksum += dirty_price
        hasher.update(str(dirty_price).encode("ascii"))
        hasher.update(b"\n")
    return checksum, hasher.hexdigest()


def _measure_per_instrument_latencies_ms(
    workload: Sequence[tuple[Bond, Decimal, str]],
) -> list[float]:
    latencies_ms: list[float] = []
    for bond, annual_yield, _ in workload:
        start_ns = time.perf_counter_ns()
        dirty_price = price_bond(bond, annual_yield)
        elapsed_ns = time.perf_counter_ns() - start_ns
        if not dirty_price.is_finite() or dirty_price <= Decimal("0"):
            raise ValueError(f"Invalid price_bond result for '{bond.bond_id}'")
        latencies_ms.append(elapsed_ns / 1_000_000.0)
    return latencies_ms


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low_idx = int(rank)
    high_idx = min(low_idx + 1, len(sorted_values) - 1)
    frac = rank - low_idx
    return sorted_values[low_idx] + frac * (sorted_values[high_idx] - sorted_values[low_idx])


def _benchmark_portfolio_size(
    *,
    size: int,
    repeats: int,
    warmup: int,
    seed: int,
) -> dict[str, Any]:
    gen_start = time.perf_counter()
    portfolio = _generate_heterogeneous_portfolio(size, seed=seed)
    generation_seconds = time.perf_counter() - gen_start

    freq_counts = Counter(bond.coupon_frequency.value for bond, _, _ in portfolio)
    dc_counts = Counter(bond.day_count.value for bond, _, _ in portfolio)
    regime_counts = Counter(regime for _, _, regime in portfolio)
    zero_coupon_count = sum(
        1 for bond, _, _ in portfolio if bond.coupon_rate == Decimal("0")
    )

    if warmup > 0:
        warmup_slice = [portfolio[i % len(portfolio)] for i in range(warmup)]
        _execute_sequential_workload(warmup_slice)

    elapsed_runs: list[float] = []
    checksum: Decimal | None = None
    digest: str | None = None
    for _ in range(repeats):
        start = time.perf_counter()
        run_checksum, run_digest = _execute_sequential_workload(portfolio)
        elapsed = time.perf_counter() - start
        elapsed_runs.append(elapsed)
        if checksum is None:
            checksum = run_checksum
            digest = run_digest
        elif run_checksum != checksum or run_digest != digest:
            raise ValueError("Non-deterministic pricing checksum across repetitions")

    # Separate pass for per-instrument latency distribution so throughput runs stay uninstrumented.
    per_item_latencies_ms = sorted(_measure_per_instrument_latencies_ms(portfolio))

    # Dedicated traced memory pass so tracemalloc overhead does not skew timings.
    tracemalloc.start()
    try:
        _execute_sequential_workload(portfolio)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    min_sec = min(elapsed_runs)
    median_sec = statistics.median(elapsed_runs)
    mean_sec = statistics.mean(elapsed_runs)
    max_sec = max(elapsed_runs)
    stdev_sec = statistics.stdev(elapsed_runs) if len(elapsed_runs) > 1 else 0.0
    total_timed_sec = sum(elapsed_runs)

    return {
        "portfolio_size": size,
        "portfolio_tier": (
            "small" if size <= 100 else "medium" if size <= 1000 else "large"
        ),
        "portfolio_generation_seconds": round(generation_seconds, 6),
        "composition": {
            "coupon_frequencies": dict(sorted(freq_counts.items())),
            "day_counts": dict(sorted(dc_counts.items())),
            "yield_environments": dict(sorted(regime_counts.items())),
            "zero_coupon_instruments": zero_coupon_count,
        },
        "repetitions": repeats,
        "warmup_operations": warmup,
        "total_timed_pricing_seconds": round(total_timed_sec, 6),
        "run_durations_seconds": [round(val, 6) for val in elapsed_runs],
        "portfolio_latency_seconds": {
            "min": round(min_sec, 6),
            "median": round(median_sec, 6),
            "mean": round(mean_sec, 6),
            "max": round(max_sec, 6),
            "stdev": round(stdev_sec, 6),
        },
        "per_instrument_latency_ms": {
            "min": round(per_item_latencies_ms[0], 4),
            "median": round(_percentile(per_item_latencies_ms, 50.0), 4),
            "p95": round(_percentile(per_item_latencies_ms, 95.0), 4),
            "max": round(per_item_latencies_ms[-1], 4),
        },
        "throughput_ops_per_sec_median": (
            round(size / median_sec, 2) if median_sec > 0 else None
        ),
        "throughput_ops_per_sec_max": (
            round(size / min_sec, 2) if min_sec > 0 else None
        ),
        "peak_traced_memory_bytes": peak_bytes,
        "peak_traced_memory_kib": round(peak_bytes / 1024.0, 2),
        "all_prices_finite_and_positive": True,
        "price_checksum_sum": str(checksum),
        "output_sha256": digest,
    }


def run_benchmark(
    *,
    sizes: Sequence[int] = DEFAULT_SIZES,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = DEFAULT_WARMUP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run sequential heterogeneous single-YTM benchmarks over requested sizes."""
    if not sizes:
        raise ValueError("At least one portfolio size must be specified")
    for size in sizes:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError(f"Portfolio size must be an integer >= 1 (got {size!r})")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"Repetitions must be an integer >= 1 (got {repeats!r})")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"Warm-up count must be an integer >= 0 (got {warmup!r})")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Seed must be an integer (got {seed!r})")

    workloads = [
        _benchmark_portfolio_size(
            size=size,
            repeats=repeats,
            warmup=warmup,
            seed=seed,
        )
        for size in sizes
    ]

    return {
        "benchmark": "BondForge Heterogeneous Portfolio Sequential Pricing Benchmark",
        "execution_mode": "sequential_single_process",
        "environment": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "cpu_count": os.cpu_count(),
            "dependencies": _dependency_versions(),
        },
        "configuration": {
            "portfolio_sizes": list(sizes),
            "seed": seed,
            "warmup_operations": warmup,
            "repetitions": repeats,
            "pricing_function": "bondforge.pricing.bond_pricer.price_bond",
            "portfolio_generation_timed_separately": True,
            "timer": "time.perf_counter() for uninstrumented portfolio passes; time.perf_counter_ns() in dedicated per-instrument pass",
            "memory_profiler": "tracemalloc.get_traced_memory() peak in a dedicated pass",
        },
        "portfolios": workloads,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark sequential BondForge single-YTM pricing across heterogeneous portfolios"
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=list(DEFAULT_SIZES),
        help="Portfolio sizes in number of distinct generated instruments",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Number of measured repetitions per portfolio size",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help="Number of unmeasured warm-up pricing operations per portfolio",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic random seed for heterogeneous portfolio generation",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for machine-readable JSON results",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print JSON to stdout without writing the results artifact file",
    )
    return parser


def _print_summary(report: dict[str, Any]) -> None:
    env = report["environment"]
    print(
        f"Summary ({env['python_implementation']} {env['python_version']}, "
        f"{env['platform']}, mode={report['execution_mode']}):",
        file=sys.stderr,
    )
    for row in report["portfolios"]:
        lat = row["portfolio_latency_seconds"]
        per_item = row["per_instrument_latency_ms"]
        print(
            f"  size={row['portfolio_size']:>5} ({row['portfolio_tier']:<6}) | "
            f"gen={row['portfolio_generation_seconds']:.3f}s | "
            f"median={lat['median']:.4f}s (min={lat['min']:.4f}s, max={lat['max']:.4f}s, stdev={lat['stdev']:.4f}s) | "
            f"per_item(med/p95)={per_item['median']:.3f}/{per_item['p95']:.3f} ms | "
            f"throughput={row['throughput_ops_per_sec_median']} ops/s | "
            f"peak_mem={row['peak_traced_memory_kib']} KiB",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(
            sizes=args.sizes,
            repeats=args.repeats,
            warmup=args.warmup,
            seed=args.seed,
        )
    except (ValueError, OSError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2)
    if not args.no_save:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

    print(rendered)
    _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
