from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from bondforge.elasticity import (
    ConstantElasticityDemandModel,
    DemandObservation,
    estimate_price_elasticity,
    predict_quantity,
)


def test_demand_observation_validation():
    obs = DemandObservation(price=Decimal("10000"), quantity=Decimal("500"))
    assert obs.price == Decimal("10000")
    assert obs.quantity == Decimal("500")

    # Reject zero and negative values
    for bad in (Decimal("0"), Decimal("-1"), Decimal("-100.5")):
        with pytest.raises(ValidationError):
            DemandObservation(price=bad, quantity=Decimal("100"))
        with pytest.raises(ValidationError):
            DemandObservation(price=Decimal("100"), quantity=bad)

    # Reject floats, bools, NaN, and +-Infinity
    for bad_type in (100.0, True, False):
        with pytest.raises(ValidationError):
            DemandObservation(price=bad_type, quantity=Decimal("100"))  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            DemandObservation(price=Decimal("100"), quantity=bad_type)  # type: ignore[arg-type]

    for non_finite in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
        with pytest.raises(ValidationError):
            DemandObservation(price=non_finite, quantity=Decimal("100"))
        with pytest.raises(ValidationError):
            DemandObservation(price=Decimal("100"), quantity=non_finite)


def test_estimate_price_elasticity_negative_zero_positive_and_round_trip():
    # Negative elasticity: price up 100 -> 121, quantity down 400 -> 361 => (1.1^2, 0.95^2)
    obs1 = DemandObservation(price=Decimal("100"), quantity=Decimal("400"))
    obs2 = DemandObservation(price=Decimal("121"), quantity=Decimal("361"))
    e_neg = estimate_price_elasticity(obs1, obs2)
    expected_neg = (Decimal("361") / Decimal("400")).ln() / (
        Decimal("121") / Decimal("100")
    ).ln()
    assert e_neg == expected_neg
    assert e_neg < Decimal("0")

    # Symmetry under swapping observation_1 and observation_2
    e_neg_swapped = estimate_price_elasticity(obs2, obs1)
    assert abs(e_neg - e_neg_swapped) < Decimal("1e-24")

    # Round-trip through ConstantElasticityDemandModel recovers obs2.quantity
    model = ConstantElasticityDemandModel(
        reference_price=obs1.price,
        reference_quantity=obs1.quantity,
        price_elasticity=e_neg,
    )
    predicted_q2 = predict_quantity(model, obs2.price)
    assert abs(predicted_q2 - obs2.quantity) < Decimal("1e-22")

    # Zero elasticity: quantity unchanged when price changes
    obs_same_q1 = DemandObservation(price=Decimal("100"), quantity=Decimal("250"))
    obs_same_q2 = DemandObservation(price=Decimal("110"), quantity=Decimal("250"))
    assert estimate_price_elasticity(obs_same_q1, obs_same_q2) == Decimal("0")

    # Positive elasticity: price doubles (100 -> 200), quantity quadruples (50 -> 200) -> +2
    obs_pos1 = DemandObservation(price=Decimal("100"), quantity=Decimal("50"))
    obs_pos2 = DemandObservation(price=Decimal("200"), quantity=Decimal("200"))
    e_pos = estimate_price_elasticity(obs_pos1, obs_pos2)
    assert abs(e_pos - Decimal("2")) < Decimal("1e-24")


def test_estimate_price_elasticity_rejects_equal_prices_and_invalid_inputs():
    obs1 = DemandObservation(price=Decimal("100"), quantity=Decimal("500"))
    obs_equal_price = DemandObservation(price=Decimal("100"), quantity=Decimal("450"))

    with pytest.raises(ValueError, match="equal"):
        estimate_price_elasticity(obs1, obs_equal_price)

    with pytest.raises(TypeError):
        estimate_price_elasticity({"price": 100, "quantity": 500}, obs1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        estimate_price_elasticity(obs1, "bad")  # type: ignore[arg-type]


def test_constant_elasticity_model_price_increase_decrease_and_reference():
    ref_p = Decimal("10000")
    ref_q = Decimal("1000")

    # Negative (fractional/non-integer) elasticity: normal downward-sloping demand
    neg_model = ConstantElasticityDemandModel(
        reference_price=ref_p,
        reference_quantity=ref_q,
        price_elasticity=Decimal("-1.5"),
    )
    assert predict_quantity(neg_model, ref_p) == ref_q

    q_higher_p = predict_quantity(neg_model, Decimal("11000"))
    q_lower_p = predict_quantity(neg_model, Decimal("9000"))
    assert q_higher_p < ref_q < q_lower_p
    expected_higher = ref_q * ((Decimal("11000") / ref_p) ** Decimal("-1.5"))
    assert q_higher_p == expected_higher

    # Zero elasticity: perfectly inelastic demand
    zero_model = ConstantElasticityDemandModel(
        reference_price=ref_p,
        reference_quantity=ref_q,
        price_elasticity=Decimal("0"),
    )
    assert predict_quantity(zero_model, Decimal("8000")) == ref_q
    assert predict_quantity(zero_model, Decimal("12000")) == ref_q

    # Positive elasticity
    pos_model = ConstantElasticityDemandModel(
        reference_price=ref_p,
        reference_quantity=ref_q,
        price_elasticity=Decimal("0.5"),
    )
    assert predict_quantity(pos_model, Decimal("12100")) > ref_q
    assert predict_quantity(pos_model, Decimal("8100")) < ref_q


def test_constant_elasticity_model_and_predict_validation():
    with pytest.raises(ValidationError):
        ConstantElasticityDemandModel(
            reference_price=Decimal("0"),
            reference_quantity=Decimal("100"),
            price_elasticity=Decimal("-1"),
        )
    with pytest.raises(ValidationError):
        ConstantElasticityDemandModel(
            reference_price=Decimal("100"),
            reference_quantity=Decimal("-10"),
            price_elasticity=Decimal("-1"),
        )
    with pytest.raises(ValidationError):
        ConstantElasticityDemandModel(
            reference_price=Decimal("100"),
            reference_quantity=Decimal("100"),
            price_elasticity=Decimal("NaN"),
        )
    with pytest.raises(ValidationError):
        ConstantElasticityDemandModel(
            reference_price=Decimal("100"),
            reference_quantity=Decimal("100"),
            price_elasticity=-1.5,  # type: ignore[arg-type]
        )

    model = ConstantElasticityDemandModel(
        reference_price=Decimal("10000"),
        reference_quantity=Decimal("1000"),
        price_elasticity=Decimal("-1.25"),
    )

    with pytest.raises(TypeError):
        predict_quantity("not-a-model", Decimal("10000"))  # type: ignore[arg-type]

    for bad_type in (10000.0, True, "10000"):
        with pytest.raises(TypeError):
            predict_quantity(model, bad_type)  # type: ignore[arg-type]

    for bad_val in (
        Decimal("0"),
        Decimal("-500"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ):
        with pytest.raises(ValueError):
            predict_quantity(model, bad_val)


def test_predict_quantity_determinism_and_decimal_precision():
    model = ConstantElasticityDemandModel(
        reference_price=Decimal("10000"),
        reference_quantity=Decimal("2500"),
        price_elasticity=Decimal("-1.35"),
    )

    runs = [predict_quantity(model, Decimal("10250")) for _ in range(5)]
    assert all(q == runs[0] for q in runs)

    # Integer elasticity gives exact rational Decimal arithmetic
    exact_model = ConstantElasticityDemandModel(
        reference_price=Decimal("100"),
        reference_quantity=Decimal("1000"),
        price_elasticity=Decimal("-1"),
    )
    assert predict_quantity(exact_model, Decimal("200")) == Decimal("500")

    # High-precision Decimal context check for non-integer elasticity
    with localcontext() as ctx:
        ctx.prec = 50
        q_hp = predict_quantity(model, Decimal("10250"))
        expected_hp = Decimal("2500") * (
            (Decimal("-1.35") * (Decimal("10250") / Decimal("10000")).ln()).exp()
        )
        assert abs(q_hp - expected_hp) < Decimal("1e-44")


def test_predict_quantity_rejects_decimal_underflow_to_zero():
    # Extreme yet valid finite negative elasticity causes Decimal subnormal underflow to 0
    extreme_model = ConstantElasticityDemandModel(
        reference_price=Decimal("100"),
        reference_quantity=Decimal("100"),
        price_elasticity=Decimal("-1000050"),
    )

    with pytest.raises(ValueError, match="strictly positive"):
        predict_quantity(extreme_model, Decimal("1000"))
