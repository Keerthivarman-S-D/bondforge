from decimal import Decimal

from pydantic import BaseModel, Field

from bondforge.models.market_data import FinancialDecimal


class DemandObservation(BaseModel):
    """Single observed price-quantity pair for demand elasticity estimation."""

    price: FinancialDecimal = Field(gt=Decimal("0"))
    quantity: FinancialDecimal = Field(gt=Decimal("0"))


class ConstantElasticityDemandModel(BaseModel):
    """Constant price-elasticity demand model: ``Q(P) = Q_ref * (P / P_ref) ** e``.

    Note: Represents quantity demanded as a function of instrument price
    (distinct from bond duration and convexity, which measure price sensitivity
    to yield changes). When empirical multi-point data is unavailable, this
    serves as a clearly parameterized illustrative/analytical demand model.
    """

    reference_price: FinancialDecimal = Field(gt=Decimal("0"))
    reference_quantity: FinancialDecimal = Field(gt=Decimal("0"))
    price_elasticity: FinancialDecimal


def estimate_price_elasticity(
    observation_1: DemandObservation,
    observation_2: DemandObservation,
) -> Decimal:
    """Estimate price elasticity of demand from two observations using log-log ratio.

    Formula:
        ``elasticity = ln(Q2 / Q1) / ln(P2 / P1)``

    Assumptions and limitations:
    - Two observations produce a deterministic two-point elasticity estimate,
      not a statistically robust market elasticity estimate (which would
      require multi-observation empirical data and regression/econometric
      controls).
    - Requires ``observation_1.price != observation_2.price``; equal prices
      produce ``ln(P2 / P1) = 0`` and raise ``ValueError``.
    - Mathematically permits negative (normal downward-sloping demand), zero
      (perfectly inelastic demand), and positive elasticity results.
    """
    if not isinstance(observation_1, DemandObservation):
        raise TypeError("observation_1 must be a DemandObservation")
    if not isinstance(observation_2, DemandObservation):
        raise TypeError("observation_2 must be a DemandObservation")

    if observation_1.price == observation_2.price:
        raise ValueError(
            "Cannot estimate price elasticity when observation prices are equal "
            f"(P1 = P2 = {observation_1.price})"
        )

    try:
        price_ratio = observation_2.price / observation_1.price
        quantity_ratio = observation_2.quantity / observation_1.quantity
        denominator = price_ratio.ln()
        if denominator == Decimal("0"):
            raise ValueError(
                "Price ratio logarithm is zero; cannot estimate elasticity"
            )
        elasticity = quantity_ratio.ln() / denominator
    except ArithmeticError as exc:
        raise ValueError(
            f"Decimal arithmetic error estimating price elasticity: {exc}"
        ) from exc

    if not elasticity.is_finite():
        raise ValueError(
            f"Estimated price elasticity is non-finite ({elasticity})"
        )

    return elasticity


def predict_quantity(
    model: ConstantElasticityDemandModel,
    price: Decimal,
) -> Decimal:
    """Predict quantity demanded at ``price`` under ``ConstantElasticityDemandModel``.

    Formula:
        ``Q(P) = Q_ref * (P / P_ref) ** price_elasticity``
    """
    if not isinstance(model, ConstantElasticityDemandModel):
        raise TypeError("model must be a ConstantElasticityDemandModel")

    if isinstance(price, bool) or not isinstance(price, Decimal):
        raise TypeError("price must be a Decimal")

    if not price.is_finite():
        raise ValueError("price must be a finite Decimal")

    if price <= Decimal("0"):
        raise ValueError(f"price must be strictly positive (got {price})")

    if (
        price == model.reference_price
        or model.price_elasticity == Decimal("0")
    ):
        return model.reference_quantity

    try:
        price_ratio = price / model.reference_price
        predicted = model.reference_quantity * (
            price_ratio ** model.price_elasticity
        )
    except ArithmeticError as exc:
        raise ValueError(
            f"Decimal arithmetic error predicting quantity at price={price}: {exc}"
        ) from exc

    if not predicted.is_finite():
        raise ValueError(
            f"Predicted quantity is non-finite ({predicted}) at price={price}"
        )

    if predicted <= Decimal("0"):
        raise ValueError(
            f"Predicted quantity must be strictly positive (got {predicted} at "
            f"price={price}; possible Decimal underflow)"
        )

    return predicted
