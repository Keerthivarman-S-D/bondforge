import argparse
import json
import sys
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, ValidationError

from bondforge.cashflows.generator import generate_cashflows
from bondforge.elasticity.demand_model import (
    ConstantElasticityDemandModel,
    DemandObservation,
    estimate_price_elasticity,
    predict_quantity,
)
from bondforge.market_data.processor import ingest_market_data
from bondforge.models.bond import Bond
from bondforge.models.yield_curve import YieldCurve
from bondforge.pricing.accrued_interest import calculate_accrued_interest
from bondforge.pricing.analytics import calculate_risk_metrics, calculate_ytm
from bondforge.pricing.bond_pricer import price_bond
from bondforge.pricing.discounting import (
    calculate_curve_dv01,
    calculate_forward_rate,
    calculate_key_rate_durations,
    price_bond_from_curve_detailed,
)
from bondforge.pricing.market_pricing import evaluate_quote_for_bond
from bondforge.pricing.price_conventions import calculate_clean_price


def _json_default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, Decimal):
        return str(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _parse_decimal(raw_value: Any, label: str) -> Decimal:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (str, int, Decimal)):
        raise ValueError(f"{label} must be a Decimal or numeric string")
    try:
        dec = Decimal(raw_value) if not isinstance(raw_value, Decimal) else raw_value
    except InvalidOperation as exc:
        raise ValueError(f"Invalid Decimal value for {label}: {raw_value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{label} must be a finite Decimal")
    return dec


def _find_matching_curve(
    bond: Bond,
    curves: list[YieldCurve],
) -> YieldCurve | None:
    bond_ccy = bond.currency.strip().upper()
    for curve in curves:
        if curve.currency == bond_ccy and curve.as_of_date == bond.settlement_date:
            return curve
    return None


def _evaluate_bond(
    bond: Bond,
    *,
    evaluation_yield: Decimal,
    curve: YieldCurve | None,
    quote_snapshot: Any,
) -> dict[str, Any]:
    cashflows = generate_cashflows(bond)
    accrued_interest = calculate_accrued_interest(bond)
    dirty_price = price_bond(bond, evaluation_yield)
    clean_price = calculate_clean_price(dirty_price, accrued_interest)
    ytm_from_model_dirty = calculate_ytm(bond, dirty_price)
    risk_metrics = calculate_risk_metrics(bond, evaluation_yield)

    quote_evaluation: dict[str, Any] | None = None
    if quote_snapshot is not None and bond.bond_id in quote_snapshot.accepted:
        quote_eval = evaluate_quote_for_bond(
            bond,
            quote_snapshot.get_quote(bond.bond_id),
        )
        quote_evaluation = quote_eval.model_dump(mode="json")

    curve_valuation: dict[str, Any] | None = None
    curve_krd: dict[str, Any] | None = None
    curve_dv01: dict[str, Any] | None = None
    if curve is not None:
        curve_valuation = price_bond_from_curve_detailed(bond, curve).model_dump(
            mode="json"
        )
        curve_krd = calculate_key_rate_durations(bond, curve).model_dump(mode="json")
        curve_dv01 = calculate_curve_dv01(bond, curve).model_dump(mode="json")

    return {
        "bond_id": bond.bond_id,
        "issuer": bond.issuer,
        "currency": bond.currency,
        "settlement_date": bond.settlement_date.isoformat(),
        "cashflows": [cf.model_dump(mode="json") for cf in cashflows],
        "single_ytm_pricing": {
            "annual_yield": str(evaluation_yield),
            "accrued_interest": str(accrued_interest),
            "dirty_price": str(dirty_price),
            "clean_price": str(clean_price),
            "ytm_round_trip": str(ytm_from_model_dirty),
            "risk_metrics": risk_metrics.model_dump(mode="json"),
        },
        "market_quote_evaluation": quote_evaluation,
        "yield_curve_pricing": curve_valuation,
        "yield_curve_risk": {
            "key_rate_durations": curve_krd,
            "curve_dv01": curve_dv01,
        }
        if curve is not None
        else None,
    }


def run_pipeline(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate structured input and execute the full BondForge sample workflow."""
    if not isinstance(payload, dict):
        raise ValueError("Input JSON root must be an object")

    raw_bonds = payload.get("bonds")
    if not isinstance(raw_bonds, list) or not raw_bonds:
        raise ValueError("Input JSON must contain a non-empty 'bonds' list")

    bonds: list[Bond] = [Bond.model_validate(item) for item in raw_bonds]
    bonds_by_id = {bond.bond_id: bond for bond in bonds}
    if len(bonds_by_id) != len(bonds):
        raise ValueError("Duplicate bond_id found in input 'bonds'")

    raw_eval_yields = payload.get("evaluation_yields")
    if not isinstance(raw_eval_yields, dict):
        raise ValueError("Input JSON must contain an 'evaluation_yields' mapping")

    evaluation_yields: dict[str, Decimal] = {}
    for bond in bonds:
        if bond.bond_id not in raw_eval_yields:
            raise ValueError(
                f"Missing evaluation yield for bond '{bond.bond_id}' in 'evaluation_yields'"
            )
        evaluation_yields[bond.bond_id] = _parse_decimal(
            raw_eval_yields[bond.bond_id],
            f"evaluation_yields['{bond.bond_id}']",
        )

    quote_snapshot = None
    raw_quotes = payload.get("market_quotes")
    if raw_quotes is not None:
        if not isinstance(raw_quotes, list):
            raise ValueError("'market_quotes' must be a list when provided")
        raw_as_of = payload.get("as_of")
        if not isinstance(raw_as_of, str):
            raise ValueError("'as_of' timezone-aware ISO timestamp is required with 'market_quotes'")
        as_of_dt = datetime.fromisoformat(raw_as_of)
        max_age_val = payload.get("max_quote_age_seconds")
        if max_age_val is not None:
            if isinstance(max_age_val, bool) or not isinstance(max_age_val, int):
                raise ValueError("'max_quote_age_seconds' must be an integer")
            max_age = timedelta(seconds=max_age_val)
        else:
            max_age = None
        quote_snapshot = ingest_market_data(
            raw_quotes,
            as_of=as_of_dt,
            max_age=max_age,
            bonds=bonds_by_id,
            strict=True,
        )

    curves: list[YieldCurve] = []
    raw_curves = payload.get("yield_curves", [])
    if not isinstance(raw_curves, list):
        raise ValueError("'yield_curves' must be a list when provided")
    for raw_curve in raw_curves:
        curves.append(YieldCurve.model_validate(raw_curve))
    curves_by_id = {curve.curve_id: curve for curve in curves}
    if len(curves_by_id) != len(curves):
        raise ValueError("Duplicate curve_id found in input 'yield_curves'")

    forward_rates: list[dict[str, Any]] = []
    raw_intervals = payload.get("forward_rate_intervals", [])
    if not isinstance(raw_intervals, list):
        raise ValueError("'forward_rate_intervals' must be a list when provided")
    for idx, interval in enumerate(raw_intervals):
        if not isinstance(interval, dict):
            raise ValueError(f"forward_rate_intervals[{idx}] must be an object")
        curve_id = interval.get("curve_id")
        if curve_id not in curves_by_id:
            raise ValueError(
                f"Unknown curve_id '{curve_id}' in forward_rate_intervals[{idx}]"
            )
        start_tenor = _parse_decimal(
            interval.get("start_tenor"),
            f"forward_rate_intervals[{idx}].start_tenor",
        )
        end_tenor = _parse_decimal(
            interval.get("end_tenor"),
            f"forward_rate_intervals[{idx}].end_tenor",
        )
        fwd = calculate_forward_rate(
            curves_by_id[curve_id],
            start_tenor,
            end_tenor,
        )
        forward_rates.append(fwd.model_dump(mode="json"))

    demand_output: dict[str, Any] | None = None
    raw_demand = payload.get("illustrative_demand")
    if raw_demand is not None:
        if not isinstance(raw_demand, dict):
            raise ValueError("'illustrative_demand' must be an object when provided")
        model = ConstantElasticityDemandModel.model_validate(
            raw_demand.get("constant_elasticity_model")
        )
        scenario_prices = raw_demand.get("scenario_prices", [])
        if not isinstance(scenario_prices, list):
            raise ValueError("'illustrative_demand.scenario_prices' must be a list")
        predictions = []
        for idx, raw_price in enumerate(scenario_prices):
            price_dec = _parse_decimal(
                raw_price,
                f"illustrative_demand.scenario_prices[{idx}]",
            )
            qty = predict_quantity(model, price_dec)
            predictions.append({"price": str(price_dec), "predicted_quantity": str(qty)})

        two_point_estimate: str | None = None
        raw_pair = raw_demand.get("two_point_observations")
        if raw_pair is not None:
            if not isinstance(raw_pair, list) or len(raw_pair) != 2:
                raise ValueError(
                    "'illustrative_demand.two_point_observations' must contain exactly 2 observations"
                )
            obs_1 = DemandObservation.model_validate(raw_pair[0])
            obs_2 = DemandObservation.model_validate(raw_pair[1])
            two_point_estimate = str(estimate_price_elasticity(obs_1, obs_2))

        demand_output = {
            "note": raw_demand.get(
                "note",
                "Illustrative demand parameters only; not empirical market data.",
            ),
            "model": model.model_dump(mode="json"),
            "predictions": predictions,
            "two_point_elasticity_estimate": two_point_estimate,
        }

    bond_results = [
        _evaluate_bond(
            bond,
            evaluation_yield=evaluation_yields[bond.bond_id],
            curve=_find_matching_curve(bond, curves),
            quote_snapshot=quote_snapshot,
        )
        for bond in bonds
    ]

    return {
        "metadata": payload.get("metadata", {}),
        "bond_count": len(bond_results),
        "bonds": bond_results,
        "market_data_snapshot": (
            quote_snapshot.model_dump(mode="json") if quote_snapshot is not None else None
        ),
        "forward_rates": forward_rates,
        "illustrative_demand_analysis": demand_output,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BondForge end-to-end sample bond pricing and analytics CLI"
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to structured JSON bond pricing input file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    input_path: Path = args.input

    if not input_path.is_file():
        print(
            f"Error: Input file not found: {input_path}",
            file=sys.stderr,
        )
        return 1

    try:
        raw_text = input_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text, parse_float=str)
        result = run_pipeline(payload)
    except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
        print(f"Error processing input '{input_path}': {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
