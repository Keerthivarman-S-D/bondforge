import argparse
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Sequence

from bondforge.models.bond import Bond
from bondforge.pricing.bond_pricer import price_bond


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = REPO_ROOT / "data" / "sample_bonds.json"
DEFAULT_SIZES = (10, 100, 1000)
DEFAULT_REPEATS = 5
DEFAULT_WARMUP = 5


def _load_sample_pairs(input_path: Path) -> list[tuple[Bond, Decimal]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Sample input file not found: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8")
    payload = json.loads(raw_text, parse_float=str)
    if not isinstance(payload, dict):
        raise ValueError("Sample input root must be a JSON object")

    raw_bonds = payload.get("bonds")
    if not isinstance(raw_bonds, list) or not raw_bonds:
        raise ValueError("Sample input must contain a non-empty 'bonds' list")

    raw_yields = payload.get("evaluation_yields")
    if not isinstance(raw_yields, dict):
        raise ValueError("Sample input must contain an 'evaluation_yields' mapping")

    pairs: list[tuple[Bond, Decimal]] = []
    for raw_bond in raw_bonds:
        bond = Bond.model_validate(raw_bond)
        if bond.bond_id not in raw_yields:
            raise ValueError(f"Missing evaluation yield for '{bond.bond_id}'")
        raw_y = raw_yields[bond.bond_id]
        if isinstance(raw_y, bool) or not isinstance(raw_y, (str, int, Decimal)):
            raise ValueError(f"Invalid yield type for '{bond.bond_id}'")
        try:
            annual_yield = Decimal(raw_y) if not isinstance(raw_y, Decimal) else raw_y
        except InvalidOperation as exc:
            raise ValueError(f"Invalid yield value for '{bond.bond_id}': {raw_y!r}") from exc
        if not annual_yield.is_finite():
            raise ValueError(f"Yield for '{bond.bond_id}' must be finite")
        pairs.append((bond, annual_yield))

    return pairs


def _execute_sequential_workload(
    workload: Sequence[tuple[Bond, Decimal]],
) -> Decimal:
    checksum = Decimal("0")
    for bond, annual_yield in workload:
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
    return checksum


def _benchmark_size(
    base_pairs: Sequence[tuple[Bond, Decimal]],
    *,
    size: int,
    repeats: int,
    warmup: int,
) -> dict[str, Any]:
    workload = [base_pairs[idx % len(base_pairs)] for idx in range(size)]
    warmup_workload = [base_pairs[idx % len(base_pairs)] for idx in range(warmup)]

    if warmup_workload:
        _execute_sequential_workload(warmup_workload)

    elapsed_runs: list[float] = []
    checksum: Decimal | None = None
    for _ in range(repeats):
        start = time.perf_counter()
        run_checksum = _execute_sequential_workload(workload)
        elapsed = time.perf_counter() - start
        elapsed_runs.append(elapsed)
        if checksum is None:
            checksum = run_checksum
        elif run_checksum != checksum:
            raise ValueError("Non-deterministic pricing checksum across repetitions")

    # Dedicated traced memory pass so tracemalloc overhead does not skew timings.
    tracemalloc.start()
    try:
        _execute_sequential_workload(workload)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    min_sec = min(elapsed_runs)
    median_sec = statistics.median(elapsed_runs)
    max_sec = max(elapsed_runs)
    throughput_median = size / median_sec if median_sec > 0 else None
    throughput_max = size / min_sec if min_sec > 0 else None

    return {
        "workload_size": size,
        "sample_bond_count": len(base_pairs),
        "repetitions": repeats,
        "warmup_operations": warmup,
        "min_seconds": round(min_sec, 6),
        "median_seconds": round(median_sec, 6),
        "max_seconds": round(max_sec, 6),
        "median_milliseconds": round(median_sec * 1000.0, 3),
        "throughput_ops_per_sec_median": (
            round(throughput_median, 2) if throughput_median is not None else None
        ),
        "throughput_ops_per_sec_max": (
            round(throughput_max, 2) if throughput_max is not None else None
        ),
        "peak_traced_memory_bytes": peak_bytes,
        "peak_traced_memory_kib": round(peak_bytes / 1024.0, 2),
        "all_prices_finite_and_positive": True,
        "price_checksum": str(checksum),
    }


def run_benchmark(
    *,
    input_path: Path = DEFAULT_INPUT_PATH,
    sizes: Sequence[int] = DEFAULT_SIZES,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = DEFAULT_WARMUP,
) -> dict[str, Any]:
    """Run sequential single-YTM pricing benchmarks over specified workload sizes."""
    if not sizes:
        raise ValueError("At least one workload size must be specified")
    for size in sizes:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError(f"Workload size must be an integer >= 1 (got {size!r})")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"Repetitions must be an integer >= 1 (got {repeats!r})")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"Warm-up count must be an integer >= 0 (got {warmup!r})")

    base_pairs = _load_sample_pairs(input_path)
    results = [
        _benchmark_size(
            base_pairs,
            size=size,
            repeats=repeats,
            warmup=warmup,
        )
        for size in sizes
    ]

    return {
        "benchmark": "BondForge Single-YTM Sequential Pricing Benchmark",
        "execution_mode": "sequential_single_process",
        "environment": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "cpu_count": os.cpu_count(),
        },
        "methodology": {
            "input_file": str(input_path),
            "sample_bond_count": len(base_pairs),
            "pricing_function": "bondforge.pricing.bond_pricer.price_bond",
            "warmup_operations": warmup,
            "repetitions": repeats,
            "timer": "time.perf_counter() over uninstrumented sequential loops",
            "memory_profiler": "tracemalloc.get_traced_memory() peak in a separate pass",
        },
        "workloads": results,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark sequential BondForge single-YTM bond pricing"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to sample bonds JSON file",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=list(DEFAULT_SIZES),
        help="Workload sizes in number of sequential pricing operations",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Number of measured repetitions per workload size",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help="Number of unmeasured warm-up pricing operations per workload",
    )
    return parser


def _print_summary(report: dict[str, Any]) -> None:
    env = report["environment"]
    print(
        f"Summary ({env['python_implementation']} {env['python_version']}, "
        f"{env['platform']}):",
        file=sys.stderr,
    )
    for row in report["workloads"]:
        print(
            f"  size={row['workload_size']:>5} | "
            f"median={row['median_milliseconds']:>8.3f} ms | "
            f"min={row['min_seconds']:.6f}s | max={row['max_seconds']:.6f}s | "
            f"throughput={row['throughput_ops_per_sec_median']} ops/s | "
            f"peak_mem={row['peak_traced_memory_kib']} KiB",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(
            input_path=args.input,
            sizes=args.sizes,
            repeats=args.repeats,
            warmup=args.warmup,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
