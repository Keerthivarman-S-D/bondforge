from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from bondforge.market_data.processor import (
    ingest_market_data,
    parse_market_quote,
    resolve_quote_for_bond,
    validate_quote,
)
from bondforge.models.bond import (
    Bond,
    CouponFrequency,
    DayCountConvention,
)
from bondforge.models.market_data import (
    DuplicateResolutionPolicy,
    MarketDataSource,
    MarketQuote,
    PriceQuote,
    PriceType,
    QuoteValidationStatus,
    YieldQuote,
)


IST = timezone(timedelta(hours=5, minutes=30))
EST = timezone(timedelta(hours=-5))


def _make_source(source_id: str = "SAMPLE_EOD", priority: int = 10) -> MarketDataSource:
    return MarketDataSource(
        source_id=source_id,
        source_name=f"Source {source_id}",
        priority=priority,
        metadata={"feed_mode": "controlled_sample"},
    )


def _make_bond(bond_id: str = "BOND-001", currency: str = "INR") -> Bond:
    return Bond(
        bond_id=bond_id,
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        settlement_date=date(2024, 7, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        currency=currency,
    )


def test_valid_price_quote_clean_and_dirty():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    source = _make_source()

    clean_quote = MarketQuote(
        instrument_id="BOND-001",
        source=source,
        timestamp=datetime(2024, 7, 1, 11, 30, tzinfo=timezone.utc),
        currency="inr",
        price_quote=PriceQuote(price=Decimal("9950.25"), price_type=PriceType.CLEAN),
    )
    dirty_quote = MarketQuote(
        instrument_id="BOND-001",
        source=source,
        timestamp=datetime(2024, 7, 1, 11, 45, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10120.50"), price_type=PriceType.DIRTY),
    )

    assert clean_quote.currency == "INR"
    assert clean_quote.price_quote is not None
    assert clean_quote.price_quote.price == Decimal("9950.25")
    assert dirty_quote.price_quote is not None
    assert dirty_quote.price_quote.price_type == PriceType.DIRTY

    res = validate_quote(clean_quote, as_of=as_of, max_age=timedelta(hours=1), expected_bond=_make_bond())
    assert res.status == QuoteValidationStatus.VALID
    assert res.age_seconds == Decimal("1800")
    assert res.reasons == []


def test_valid_yield_quote_and_combined_quote():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    source = _make_source()
    bond = _make_bond()

    yield_only = MarketQuote(
        instrument_id="BOND-001",
        source=source,
        timestamp=datetime(2024, 7, 1, 11, 55, tzinfo=timezone.utc),
        currency="INR",
        yield_quote=YieldQuote(annual_yield=Decimal("0.0825")),
    )
    res = validate_quote(yield_only, as_of=as_of, expected_bond=bond)
    assert res.status == QuoteValidationStatus.VALID

    # Zero yield is valid
    zero_yield = MarketQuote(
        instrument_id="BOND-001",
        source=source,
        timestamp=datetime(2024, 7, 1, 11, 55, tzinfo=timezone.utc),
        currency="INR",
        yield_quote=YieldQuote(annual_yield=Decimal("0")),
    )
    assert validate_quote(zero_yield, as_of=as_of, expected_bond=bond).status == QuoteValidationStatus.VALID


def test_missing_and_invalid_data_rejected_without_substitution():
    source = _make_source()
    ts = datetime(2024, 7, 1, 10, 0, tzinfo=timezone.utc)

    # Empty / whitespace identifier rejected
    with pytest.raises(ValidationError):
        MarketQuote(
            instrument_id="   ",
            source=source,
            timestamp=ts,
            currency="INR",
            price_quote=PriceQuote(price=Decimal("10000")),
        )

    # Missing both price_quote and yield_quote rejected
    with pytest.raises(ValidationError):
        MarketQuote(
            instrument_id="BOND-001",
            source=source,
            timestamp=ts,
            currency="INR",
        )

    # Invalid currency code
    with pytest.raises(ValidationError):
        MarketQuote(
            instrument_id="BOND-001",
            source=source,
            timestamp=ts,
            currency="IN",
            price_quote=PriceQuote(price=Decimal("10000")),
        )

    # Raw ingestion captures missing fields without substituting defaults
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    raw_records = [
        {"instrument_id": "BOND-001", "timestamp": ts.isoformat(), "currency": "INR"},  # missing source & payload
        {"instrument_id": "BOND-002", "source": source.model_dump(), "timestamp": ts.isoformat(), "currency": "INR", "price_quote": {"price": None}},
    ]
    snapshot = ingest_market_data(raw_records, as_of=as_of, strict=False)
    assert snapshot.accepted == {}
    assert len(snapshot.raw_errors) == 2

    with pytest.raises(KeyError):
        snapshot.get_quote("BOND-001")

    with pytest.raises(ValueError, match="Invalid market quote"):
        ingest_market_data(raw_records, as_of=as_of, strict=True)


@pytest.mark.parametrize("bad_price", [Decimal("0"), Decimal("-1"), Decimal("-100.50")])
def test_zero_and_negative_prices_rejected(bad_price: Decimal):
    with pytest.raises(ValidationError):
        PriceQuote(price=bad_price)


def test_float_inputs_rejected_for_financial_precision():
    with pytest.raises(ValidationError, match="Float inputs are not permitted"):
        PriceQuote(price=100.25)  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="Float inputs are not permitted"):
        YieldQuote(annual_yield=0.08)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "non_finite",
    [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_non_finite_decimal_values_rejected(non_finite: Decimal):
    with pytest.raises(ValidationError):
        PriceQuote(price=non_finite)

    with pytest.raises(ValidationError):
        YieldQuote(annual_yield=non_finite)


def test_stale_fresh_and_future_quotes():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    source = _make_source()
    max_age = timedelta(minutes=30)

    # Exactly at boundary (30m old) -> fresh (VALID)
    fresh_boundary = MarketQuote(
        instrument_id="BOND-001",
        source=source,
        timestamp=datetime(2024, 7, 1, 11, 30, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    res_fresh = validate_quote(fresh_boundary, as_of=as_of, max_age=max_age)
    assert res_fresh.status == QuoteValidationStatus.VALID
    assert res_fresh.age_seconds == Decimal("1800")

    # 30m + 1s old -> STALE
    stale_quote = MarketQuote(
        instrument_id="BOND-001",
        source=source,
        timestamp=datetime(2024, 7, 1, 11, 29, 59, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    res_stale = validate_quote(stale_quote, as_of=as_of, max_age=max_age)
    assert res_stale.status == QuoteValidationStatus.STALE
    assert res_stale.age_seconds == Decimal("1801")

    # Future timestamp relative to as_of -> INVALID
    future_quote = MarketQuote(
        instrument_id="BOND-001",
        source=source,
        timestamp=datetime(2024, 7, 1, 12, 0, 1, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    res_future = validate_quote(future_quote, as_of=as_of, max_age=max_age)
    assert res_future.status == QuoteValidationStatus.INVALID

    with pytest.raises(ValueError, match="max_age cannot be negative"):
        validate_quote(fresh_boundary, as_of=as_of, max_age=timedelta(seconds=-1))


def test_timezone_handling_and_cross_zone_comparison():
    # Naive quote timestamp rejected
    with pytest.raises(ValidationError, match="timezone-aware"):
        MarketQuote(
            instrument_id="BOND-001",
            source=_make_source(),
            timestamp=datetime(2024, 7, 1, 12, 0),
            currency="INR",
            price_quote=PriceQuote(price=Decimal("10000")),
        )

    # Naive as_of rejected
    aware_quote = MarketQuote(
        instrument_id="BOND-001",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 17, 15, tzinfo=IST),  # 11:45 UTC
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_quote(aware_quote, as_of=datetime(2024, 7, 1, 12, 0))

    # Compare IST (+05:30) and EST (-05:00) against UTC as_of:
    # 17:15+05:30 == 11:45 UTC (15 min old); 06:50-05:00 == 11:50 UTC (10 min old)
    as_of_utc = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    quote_est = MarketQuote(
        instrument_id="BOND-001",
        source=_make_source("SRC_EST", priority=20),
        timestamp=datetime(2024, 7, 1, 6, 50, tzinfo=EST),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10010")),
    )

    snapshot = ingest_market_data(
        [aware_quote, quote_est],
        as_of=as_of_utc,
        max_age=timedelta(minutes=20),
    )
    winner = snapshot.get_quote("BOND-001")
    assert winner.quote.source.source_id == "SRC_EST"
    assert winner.age_seconds == Decimal("600")
    # Original tzinfo preserved on quote object
    assert winner.quote.timestamp.utcoffset() == timedelta(hours=-5)


def test_currency_mismatch_and_bond_resolution():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    bond_inr = _make_bond(bond_id="BOND-001", currency="INR")
    usd_quote = MarketQuote(
        instrument_id="BOND-001",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc),
        currency="USD",
        price_quote=PriceQuote(price=Decimal("9900")),
    )

    res = validate_quote(usd_quote, as_of=as_of, expected_bond=bond_inr)
    assert res.status == QuoteValidationStatus.CURRENCY_MISMATCH
    assert any("USD" in r and "INR" in r for r in res.reasons)

    snapshot = ingest_market_data([usd_quote], as_of=as_of, bonds={"BOND-001": bond_inr})
    assert snapshot.accepted == {}
    assert len(snapshot.flagged) == 1
    assert snapshot.flagged[0].status == QuoteValidationStatus.CURRENCY_MISMATCH

    with pytest.raises(ValueError, match="currency_mismatch"):
        resolve_quote_for_bond(bond_inr, [usd_quote], as_of=as_of)


def test_duplicate_observations_policies_and_deterministic_processing():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    q_older_high_prio = MarketQuote(
        instrument_id="BOND-001",
        source=_make_source("PRIMARY", priority=1),
        timestamp=datetime(2024, 7, 1, 11, 40, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("9990")),
    )
    q_newer_low_prio = MarketQuote(
        instrument_id="BOND-001",
        source=_make_source("SECONDARY", priority=5),
        timestamp=datetime(2024, 7, 1, 11, 55, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10005")),
    )
    q_other_bond = MarketQuote(
        instrument_id="BOND-002",
        source=_make_source("PRIMARY", priority=1),
        timestamp=datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc),
        currency="INR",
        yield_quote=YieldQuote(annual_yield=Decimal("0.075")),
    )

    # 1. LATEST_TIMESTAMP selects 11:55 quote regardless of input order
    snap_a = ingest_market_data(
        [q_older_high_prio, q_other_bond, q_newer_low_prio],
        as_of=as_of,
        duplicate_policy=DuplicateResolutionPolicy.LATEST_TIMESTAMP,
    )
    snap_b = ingest_market_data(
        [q_newer_low_prio, q_older_high_prio, q_other_bond],
        as_of=as_of,
        duplicate_policy=DuplicateResolutionPolicy.LATEST_TIMESTAMP,
    )
    assert snap_a.model_dump() == snap_b.model_dump()
    assert list(snap_a.accepted.keys()) == ["BOND-001", "BOND-002"]
    assert snap_a.get_quote("BOND-001").quote.source.source_id == "SECONDARY"
    assert len(snap_a.flagged) == 1
    assert snap_a.flagged[0].status == QuoteValidationStatus.DUPLICATE

    # 2. HIGHEST_PRIORITY_SOURCE selects priority=1 quote regardless of order
    snap_prio = ingest_market_data(
        [q_newer_low_prio, q_older_high_prio],
        as_of=as_of,
        duplicate_policy=DuplicateResolutionPolicy.HIGHEST_PRIORITY_SOURCE,
    )
    assert snap_prio.get_quote("BOND-001").quote.source.source_id == "PRIMARY"

    # 3. REJECT_ON_DUPLICATE raises ValueError
    with pytest.raises(ValueError, match="Duplicate valid quotes"):
        ingest_market_data(
            [q_older_high_prio, q_newer_low_prio],
            as_of=as_of,
            duplicate_policy=DuplicateResolutionPolicy.REJECT_ON_DUPLICATE,
        )

    # 4. Exact timestamp tie broken deterministically by (priority, source_id)
    q_tie_a = MarketQuote(
        instrument_id="BOND-TIE",
        source=_make_source("SRC_B", priority=10),
        timestamp=datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    q_tie_b = MarketQuote(
        instrument_id="BOND-TIE",
        source=_make_source("SRC_A", priority=10),
        timestamp=datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10001")),
    )
    assert (
        ingest_market_data([q_tie_a, q_tie_b], as_of=as_of)
        .get_quote("BOND-TIE")
        .quote.source.source_id
        == "SRC_A"
    )
    assert (
        ingest_market_data([q_tie_b, q_tie_a], as_of=as_of)
        .get_quote("BOND-TIE")
        .quote.source.source_id
        == "SRC_A"
    )


def test_controlled_sample_dict_ingestion_and_bond_resolution():
    bond = _make_bond(bond_id="IN-GSEC-2026", currency="INR")
    as_of = datetime(2024, 7, 1, 15, 30, tzinfo=IST)

    sample_feed = [
        {
            "instrument_id": "IN-GSEC-2026",
            "source": {"source_id": "FBIL_EOD", "source_name": "Sample EOD", "priority": 1},
            "timestamp": "2024-07-01T15:00:00+05:30",
            "currency": "INR",
            "price_quote": {"price": "10125.50", "price_type": "clean"},
            "yield_quote": {"annual_yield": "0.0745"},
        },
        {
            "instrument_id": "IN-GSEC-2026",
            "source": {"source_id": "STALE_FEED", "source_name": "Old Feed", "priority": 2},
            "timestamp": "2024-07-01T10:00:00+05:30",
            "currency": "INR",
            "price_quote": {"price": "10100.00", "price_type": "clean"},
        },
    ]

    parsed = parse_market_quote(sample_feed[0])
    assert isinstance(parsed, MarketQuote)

    resolved = resolve_quote_for_bond(
        bond,
        sample_feed,
        as_of=as_of,
        max_age=timedelta(hours=1),
    )
    assert resolved.status == QuoteValidationStatus.VALID
    assert resolved.quote.source.source_id == "FBIL_EOD"
    assert resolved.quote.price_quote is not None
    assert resolved.quote.price_quote.price == Decimal("10125.50")
    assert resolved.quote.yield_quote is not None
    assert resolved.quote.yield_quote.annual_yield == Decimal("0.0745")


def test_unknown_instrument_with_supplied_bond_registry_flagged_invalid():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    known_bond = _make_bond(bond_id="KNOWN-001", currency="INR")
    known_quote = MarketQuote(
        instrument_id="KNOWN-001",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    unknown_quote = MarketQuote(
        instrument_id="UNKNOWN-999",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("9950")),
    )

    snapshot = ingest_market_data(
        [known_quote, unknown_quote],
        as_of=as_of,
        bonds={"KNOWN-001": known_bond},
    )
    assert list(snapshot.accepted.keys()) == ["KNOWN-001"]
    assert "UNKNOWN-999" not in snapshot.accepted
    assert len(snapshot.flagged) == 1
    assert snapshot.flagged[0].status == QuoteValidationStatus.INVALID
    assert snapshot.flagged[0].quote.instrument_id == "UNKNOWN-999"
    assert any("UNKNOWN-999" in reason for reason in snapshot.flagged[0].reasons)


def test_unknown_instrument_with_bonds_none_retains_existing_behavior():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    quote = MarketQuote(
        instrument_id="ANY-UNREGISTERED",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )

    snapshot = ingest_market_data([quote], as_of=as_of, bonds=None)
    assert list(snapshot.accepted.keys()) == ["ANY-UNREGISTERED"]
    assert snapshot.flagged == []


def test_empty_bond_registry_rejects_all_instruments():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    q1 = MarketQuote(
        instrument_id="BOND-A",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    q2 = MarketQuote(
        instrument_id="BOND-B",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 11, 55, tzinfo=timezone.utc),
        currency="USD",
        yield_quote=YieldQuote(annual_yield=Decimal("0.05")),
    )

    snapshot = ingest_market_data([q1, q2], as_of=as_of, bonds={})
    assert snapshot.accepted == {}
    assert [item.quote.instrument_id for item in snapshot.flagged] == ["BOND-A", "BOND-B"]
    assert all(item.status == QuoteValidationStatus.INVALID for item in snapshot.flagged)


@pytest.mark.parametrize(
    "policy",
    [
        DuplicateResolutionPolicy.LATEST_TIMESTAMP,
        DuplicateResolutionPolicy.HIGHEST_PRIORITY_SOURCE,
    ],
)
def test_duplicate_tie_break_with_different_metadata_is_order_independent(
    policy: DuplicateResolutionPolicy,
):
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    ts = datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc)

    q_meta_a = MarketQuote(
        instrument_id="BOND-META",
        source=MarketDataSource(
            source_id="DEALER_X",
            source_name="Dealer X",
            priority=5,
            metadata={"desk": "alpha", "region": "APAC"},
        ),
        timestamp=ts,
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    q_meta_b = MarketQuote(
        instrument_id="BOND-META",
        source=MarketDataSource(
            source_id="DEALER_X",
            source_name="Dealer X",
            priority=5,
            metadata={"region": "EMEA", "desk": "beta"},
        ),
        timestamp=ts,
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )

    snap_ab = ingest_market_data([q_meta_a, q_meta_b], as_of=as_of, duplicate_policy=policy)
    snap_ba = ingest_market_data([q_meta_b, q_meta_a], as_of=as_of, duplicate_policy=policy)

    assert snap_ab.model_dump() == snap_ba.model_dump()
    assert snap_ab.get_quote("BOND-META").quote.source.metadata == {
        "desk": "alpha",
        "region": "APAC",
    }
    assert len(snap_ab.flagged) == 1
    assert snap_ab.flagged[0].status == QuoteValidationStatus.DUPLICATE


def test_duplicate_tie_break_with_different_currency_is_order_independent():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    ts = datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc)
    source = MarketDataSource(
        source_id="DEALER_X",
        source_name="Dealer X",
        priority=5,
        metadata={"feed": "eod"},
    )

    q_usd = MarketQuote(
        instrument_id="BOND-CCY",
        source=source,
        timestamp=ts,
        currency="USD",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    q_eur = MarketQuote(
        instrument_id="BOND-CCY",
        source=source,
        timestamp=ts,
        currency="EUR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )

    snap_1 = ingest_market_data([q_usd, q_eur], as_of=as_of, bonds=None)
    snap_2 = ingest_market_data([q_eur, q_usd], as_of=as_of, bonds=None)

    assert snap_1.model_dump() == snap_2.model_dump()
    assert snap_1.get_quote("BOND-CCY").quote.currency == "EUR"
    assert len(snap_1.flagged) == 1
    assert snap_1.flagged[0].status == QuoteValidationStatus.DUPLICATE


def test_strict_mode_raises_for_unknown_instrument():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    unknown_quote = MarketQuote(
        instrument_id="UNKNOWN-STRICT",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 11, 50, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )

    with pytest.raises(ValueError, match="Unknown instrument 'UNKNOWN-STRICT'"):
        ingest_market_data(
            [unknown_quote],
            as_of=as_of,
            bonds={"KNOWN-001": _make_bond(bond_id="KNOWN-001")},
            strict=True,
        )


def test_strict_mode_raises_for_stale_and_future_quotes():
    as_of = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
    stale_quote = MarketQuote(
        instrument_id="BOND-001",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 10, 0, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    future_quote = MarketQuote(
        instrument_id="BOND-001",
        source=_make_source(),
        timestamp=datetime(2024, 7, 1, 12, 5, tzinfo=timezone.utc),
        currency="INR",
        price_quote=PriceQuote(price=Decimal("10000")),
    )

    with pytest.raises(ValueError, match="stale"):
        ingest_market_data(
            [stale_quote],
            as_of=as_of,
            max_age=timedelta(minutes=30),
            strict=True,
        )

    with pytest.raises(ValueError, match="future"):
        ingest_market_data(
            [future_quote],
            as_of=as_of,
            strict=True,
        )
