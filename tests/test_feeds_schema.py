"""Schema tests: validate_feed() must accept well-formed sandbox feeds and
reject malformed ones with descriptive, field-level errors — this is the same
gate a future ClientFeed (real data) will have to pass."""
import copy

import pytest

from planck_lab.feeds import (
    FeedValidationError,
    SandboxFeed,
    build_universe,
    validate_feed,
)

SEED = 999


@pytest.fixture(scope="module")
def market_df():
    return SandboxFeed(seed=SEED).market_returns(build_universe(8, seed=SEED), 60)


@pytest.fixture(scope="module")
def treasury():
    return SandboxFeed(seed=SEED).treasury_positions(6, 6)


@pytest.fixture(scope="module")
def rfq():
    return SandboxFeed(seed=SEED).rfq_quotes("EURUSD", "buy", 10_000_000, n_venues=6)


# ─── happy path ──────────────────────────────────────────────────────────────


def test_valid_market_feed_passes(market_df):
    validate_feed("market", market_df)


def test_valid_treasury_feed_passes(treasury):
    validate_feed("treasury", treasury)


def test_valid_rfq_feed_passes(rfq):
    validate_feed("rfq", rfq)


def test_unknown_kind_rejected():
    with pytest.raises(FeedValidationError, match="unknown feed kind"):
        validate_feed("nonsense", {})


# ─── market feed ─────────────────────────────────────────────────────────────


def test_market_missing_column_rejected(market_df):
    broken = market_df.drop(columns=["isin"])
    with pytest.raises(FeedValidationError, match=r"missing column\(s\) \['isin'\]"):
        validate_feed("market", broken)


def test_market_nonpositive_price_rejected(market_df):
    broken = market_df.copy()
    broken.loc[broken.index[0], "close"] = -1.0
    with pytest.raises(FeedValidationError, match="close.*non-positive"):
        validate_feed("market", broken)


def test_market_high_below_low_rejected(market_df):
    broken = market_df.copy()
    broken.loc[broken.index[0], "low"] = broken.loc[broken.index[0], "high"] + 1
    with pytest.raises(FeedValidationError, match="high < low"):
        validate_feed("market", broken)


def test_market_unknown_asset_class_rejected(market_df):
    broken = market_df.copy()
    broken.loc[broken.index[0], "asset_class"] = "llama_futures"
    with pytest.raises(FeedValidationError, match="unknown asset_class"):
        validate_feed("market", broken)


def test_market_malformed_isin_rejected(market_df):
    broken = market_df.copy()
    broken.loc[broken.index[0], "isin"] = "NOT-AN-ISIN"
    with pytest.raises(FeedValidationError, match="malformed ISIN"):
        validate_feed("market", broken)


# ─── treasury feed ───────────────────────────────────────────────────────────


def test_treasury_missing_field_rejected(treasury):
    broken = copy.deepcopy(treasury)
    del broken["accounts"][0]["haircut_bps"]
    with pytest.raises(FeedValidationError, match=r"treasury\.accounts\[0\].*haircut_bps"):
        validate_feed("treasury", broken)


def test_treasury_haircut_out_of_range_rejected(treasury):
    broken = copy.deepcopy(treasury)
    corp = next(a for a in broken["accounts"] if a["type"] == "corp_bond")
    corp["haircut_bps"] = 100.0  # corp_bond must be 1500-2500 (ECB-style)
    with pytest.raises(FeedValidationError, match=rf"{corp['account_id']}.*haircut_bps.*out of range"):
        validate_feed("treasury", broken)


def test_treasury_buffer_above_one_rejected(treasury):
    broken = copy.deepcopy(treasury)
    broken["accounts"][0]["buffer_min"] = 1.5
    with pytest.raises(FeedValidationError, match="buffer_min.*out of range"):
        validate_feed("treasury", broken)


def test_treasury_bad_deadline_rejected(treasury):
    broken = copy.deepcopy(treasury)
    broken["obligations"][0]["deadline_iso"] = "tomorrow-ish"
    with pytest.raises(FeedValidationError, match="deadline_iso.*not ISO-8601"):
        validate_feed("treasury", broken)


def test_treasury_unknown_collateral_type_rejected(treasury):
    broken = copy.deepcopy(treasury)
    broken["obligations"][0]["eligible_collateral_types"] = ["pokemon_cards"]
    with pytest.raises(FeedValidationError, match="unknown eligible_collateral_types"):
        validate_feed("treasury", broken)


def test_treasury_obligation_without_fundable_collateral_rejected():
    # 2 accounts -> only 'cash' and 'HQLA_L1' types exist in the book
    small = SandboxFeed(seed=SEED).treasury_positions(2, 4)
    present = {a["type"] for a in small["accounts"]}
    absent = next(t for t in ("cash", "HQLA_L1", "HQLA_L2", "repo", "mmf", "corp_bond")
                  if t not in present)
    for obl in small["obligations"]:
        obl["eligible_collateral_types"] = [absent]
    with pytest.raises(FeedValidationError, match="could never be funded"):
        validate_feed("treasury", small)


# ─── RFQ feed ────────────────────────────────────────────────────────────────


def test_rfq_empty_rejected():
    with pytest.raises(FeedValidationError, match="non-empty list"):
        validate_feed("rfq", [])


def test_rfq_quote_without_ttl_rejected(rfq):
    broken = copy.deepcopy(rfq)
    del broken[0]["ttl_ms"]
    with pytest.raises(FeedValidationError, match=r"rfq\.quotes\[0\].*TTL"):
        validate_feed("rfq", broken)


def test_rfq_crossed_market_rejected(rfq):
    broken = copy.deepcopy(rfq)
    broken[0]["bid"] = broken[0]["ask"] + 0.01
    with pytest.raises(FeedValidationError, match="crossed market"):
        validate_feed("rfq", broken)


def test_rfq_fee_out_of_range_rejected(rfq):
    broken = copy.deepcopy(rfq)
    broken[0]["fee_bps"] = 5000
    with pytest.raises(FeedValidationError, match="fee_bps.*out of range"):
        validate_feed("rfq", broken)


def test_rfq_bad_side_rejected(rfq):
    broken = copy.deepcopy(rfq)
    broken[0]["side"] = "hold"
    with pytest.raises(FeedValidationError, match="side must be 'buy' or 'sell'"):
        validate_feed("rfq", broken)


def test_rfq_nonpositive_size_rejected(rfq):
    broken = copy.deepcopy(rfq)
    broken[0]["size_available"] = 0
    with pytest.raises(FeedValidationError, match="size_available must be positive"):
        validate_feed("rfq", broken)
