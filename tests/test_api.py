import json
import subprocess
import sys
from pathlib import Path

from bondforge.api.main import main, run_pipeline


REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_INPUT = REPO_ROOT / "data" / "sample_bonds.json"


def _run_cli(*args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "bondforge.api.main", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_end_to_end_sample_execution_and_json_fields():
    proc = _run_cli("--input", "data/sample_bonds.json")
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""

    output = json.loads(proc.stdout)
    assert output["bond_count"] == 2
    assert len(output["bonds"]) == 2
    assert output["metadata"]["data_classification"] == (
        "SYNTHETIC_ILLUSTRATIVE_DATA_NOT_REAL_MARKET_DATA"
    )

    bond_1 = output["bonds"][0]
    assert bond_1["bond_id"] == "SAMPLE-BOND-001"
    assert len(bond_1["cashflows"]) == 5

    single_ytm = bond_1["single_ytm_pricing"]
    for key in (
        "annual_yield",
        "accrued_interest",
        "dirty_price",
        "clean_price",
        "ytm_round_trip",
        "risk_metrics",
    ):
        assert key in single_ytm
    for metric_key in (
        "dirty_price",
        "annual_yield",
        "macaulay_duration",
        "modified_duration",
        "convexity",
        "dv01",
    ):
        assert metric_key in single_ytm["risk_metrics"]

    quote_eval = bond_1["market_quote_evaluation"]
    assert quote_eval is not None
    assert quote_eval["implied_ytm"] is not None
    assert quote_eval["supplied_yield"] == "0.084"
    assert quote_eval["is_yield_consistent"] is False

    curve_pricing = bond_1["yield_curve_pricing"]
    assert curve_pricing is not None
    assert curve_pricing["curve_id"] == "INR-ILLUSTRATIVE-ZERO"
    assert len(curve_pricing["cashflows"]) == 5

    curve_risk = bond_1["yield_curve_risk"]
    assert curve_risk is not None
    assert len(curve_risk["key_rate_durations"]["nodes"]) == 5
    assert "curve_dv01" in curve_risk["curve_dv01"]

    assert len(output["forward_rates"]) == 2
    assert output["market_data_snapshot"] is not None
    assert output["illustrative_demand_analysis"] is not None
    assert len(output["illustrative_demand_analysis"]["predictions"]) == 3
    assert output["illustrative_demand_analysis"]["two_point_elasticity_estimate"] is not None


def test_cli_works_from_outside_repo_directory_via_editable_install(tmp_path: Path):
    proc = _run_cli("--input", str(SAMPLE_INPUT), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["bond_count"] == 2


def test_cli_deterministic_repeated_execution():
    run_1 = _run_cli("--input", "data/sample_bonds.json")
    run_2 = _run_cli("--input", "data/sample_bonds.json")

    assert run_1.returncode == 0
    assert run_2.returncode == 0
    assert run_1.stdout == run_2.stdout


def test_cli_missing_input_file_returns_nonzero_exit(tmp_path: Path):
    missing_path = tmp_path / "does_not_exist.json"
    proc = _run_cli("--input", str(missing_path))

    assert proc.returncode != 0
    assert "Input file not found" in proc.stderr
    assert proc.stdout == ""


def test_cli_invalid_json_and_invalid_domain_inputs_return_nonzero_exit(tmp_path: Path):
    # 1. Malformed JSON syntax
    bad_json = tmp_path / "malformed.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    proc_malformed = _run_cli("--input", str(bad_json))
    assert proc_malformed.returncode != 0
    assert "Error processing input" in proc_malformed.stderr

    # 2. Invalid bond dates (settlement after maturity)
    invalid_bond = tmp_path / "invalid_bond.json"
    invalid_bond.write_text(
        json.dumps(
            {
                "bonds": [
                    {
                        "bond_id": "BAD-001",
                        "issuer": "Test",
                        "face_value": "10000",
                        "coupon_rate": "0.08",
                        "issue_date": "2025-01-01",
                        "maturity_date": "2026-01-01",
                        "settlement_date": "2026-06-01",
                        "coupon_frequency": "semiannual",
                        "day_count": "ACT/365F",
                    }
                ],
                "evaluation_yields": {"BAD-001": "0.08"},
            }
        ),
        encoding="utf-8",
    )
    proc_invalid_bond = _run_cli("--input", str(invalid_bond))
    assert proc_invalid_bond.returncode != 0
    assert "Error processing input" in proc_invalid_bond.stderr

    # 3. Missing evaluation_yields entry
    missing_yield = tmp_path / "missing_yield.json"
    missing_yield.write_text(
        json.dumps(
            {
                "bonds": [
                    {
                        "bond_id": "B-001",
                        "issuer": "Test",
                        "face_value": "10000",
                        "coupon_rate": "0.08",
                        "issue_date": "2025-01-01",
                        "maturity_date": "2026-01-01",
                        "settlement_date": "2025-01-01",
                        "coupon_frequency": "semiannual",
                        "day_count": "ACT/365F",
                    }
                ],
                "evaluation_yields": {},
            }
        ),
        encoding="utf-8",
    )
    assert main(["--input", str(missing_yield)]) != 0


def test_run_pipeline_without_matching_curve_still_prices_bond():
    payload = {
        "bonds": [
            {
                "bond_id": "STANDALONE-001",
                "issuer": "Test",
                "face_value": "10000",
                "coupon_rate": "0.08",
                "issue_date": "2025-01-01",
                "maturity_date": "2026-01-01",
                "settlement_date": "2025-01-01",
                "coupon_frequency": "annual",
                "day_count": "ACT/365F",
                "currency": "USD",
            }
        ],
        "evaluation_yields": {"STANDALONE-001": "0.08"},
    }
    result = run_pipeline(payload)
    assert result["bond_count"] == 1
    assert result["bonds"][0]["yield_curve_pricing"] is None
    assert result["bonds"][0]["yield_curve_risk"] is None
    assert result["bonds"][0]["single_ytm_pricing"]["dirty_price"] == "10000"
