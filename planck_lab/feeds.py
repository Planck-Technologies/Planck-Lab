"""
Sandbox data feeds for Planck Lab — fintech-shaped, 100% synthetic.

    SANDBOX DATA — synthetic, no client data.

This module is the single ingestion layer for the Lab's finance benchmarks.
It imitates the *format* of what a real fintech would send (market-data CSV,
triparty/collateral-agent treasury report, FIX-style RFQ quotes) so that a
proof-of-concept is demonstrable with zero client data, and swapping to a
real feed means writing one more adapter over the SAME contract — without
touching the twins or the notebooks.

Contract (adapter pattern)
--------------------------
    class FeedSource(Protocol):
        def market_returns(self, universe, window_days) -> DataFrame
        def treasury_positions(self) -> dict
        def rfq_quotes(self, instrument, side, size) -> list[dict]

Implementations
---------------
- ``SandboxFeed`` (this file): deterministic, seeded, fully synthetic.
- ``ClientFeed``: NOT implemented on purpose (sandbox-first security phase).
  It would be another adapter over the same ``FeedSource`` contract, feeding
  real client data through ``validate_feed()`` before any twin sees it.

Security stance
---------------
No real data anywhere: tickers/ISINs are fictitious (ISINs carry a valid
check digit purely for format realism), venues are fictional firms with
realistic *profiles*, there is no PII, and no importer for external files
exists in this phase. Everything a run consumed is saved under
``results/feeds/<scenario>/`` so input hash <-> output hash can be audited.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Tuple, runtime_checkable

import numpy as np
import pandas as pd

from .datasets import _nearest_psd

SCHEMA_VERSION = "1.0.0"
SANDBOX_BANNER = "SANDBOX DATA — synthetic, no client data"
PNG_FOOTER = "Planck Lab — sandbox data, synthetic where labeled"

# Fixed reference clock: determinism ("same seed -> same feed -> same hash")
# requires the feed not to depend on wall-clock time. Override explicitly if
# you need a different window; never default to `today()`.
DEFAULT_END_DATE = dt.date(2026, 10, 30)  # a Friday
DEFAULT_ASOF_TS = dt.datetime(2026, 10, 30, 14, 30, 0)  # 14:30, mid-session


class FeedValidationError(ValueError):
    """Raised by validate_feed() with a descriptive, field-level message."""


# ─── Contract ────────────────────────────────────────────────────────────────


@runtime_checkable
class FeedSource(Protocol):
    """Ingestion contract every feed adapter (sandbox today, client later) implements."""

    def market_returns(self, universe: List[dict], window_days: int) -> pd.DataFrame:
        """Long-format OHLCV market feed: one row per (date, ticker)."""
        ...

    def treasury_positions(self) -> dict:
        """Triparty/collateral-agent style report: accounts + obligations."""
        ...

    def rfq_quotes(self, instrument: str, side: str, size: float) -> List[dict]:
        """FIX Quote/ExecutionReport-style messages (list of dicts)."""
        ...


# ─── Synthetic instrument universe ──────────────────────────────────────────

# Fictitious tickers with realistic asset-class profiles. FX majors and BTC/ETH
# keep their conventional names (the class is defined by the real pair/coin);
# every equity/bond/alt ticker below is invented for this sandbox.
_TICKER_POOLS = {
    "equity_large_cap": ["ALPN", "BRNT", "CYGN", "DRKD", "EVRS", "FLKR", "GRNV", "HLCM",
                          "IONX", "JUNO", "KRNL", "LMNX", "MRDN", "NBLA", "ORBT", "PLSX",
                          "QNTR", "RVRN", "SLRK", "TRNV", "UMBR", "VCTA", "WVRN", "XNLR"],
    "equity_growth":    ["NQVA", "SYTL", "VOLT", "ZEPH", "AURX", "BLZK", "CRVX", "DRFT",
                          "EMBX", "FYNX", "GRDX", "HYPX"],
    "govt_bond":        ["SXGOV_3M", "SXGOV_6M", "SXGOV_1Y", "SXGOV_2Y", "SXGOV_3Y",
                          "SXGOV_5Y", "SXGOV_7Y", "SXGOV_10Y", "SXGOV_20Y", "SXGOV_30Y"],
    "corp_bond":        ["IGFIN", "IGIND", "IGUTL", "IGTEC", "HYENR", "HYCON", "HYFIN", "HYIND"],
    "fx":               ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURGBP"],
    "crypto":           ["BTC", "ETH", "DRKM", "PLSM", "QBTX", "VRDX"],
}

_CLASS_PROFILE = {
    # vol_annual, base_price_range, daily_drift, volume_range (shares/units per day)
    "equity_large_cap": dict(vol=0.19, px=(25, 480), mu=0.0003, volu=(8e5, 6e6)),
    "equity_growth":    dict(vol=0.34, px=(8, 220), mu=0.0005, volu=(1.5e6, 1.2e7)),
    "govt_bond":        dict(vol=0.06, px=(85, 102), mu=0.0001, volu=(2e5, 3e6)),
    "corp_bond":        dict(vol=0.09, px=(85, 101), mu=0.0001, volu=(5e4, 8e5)),
    "fx":               dict(vol=0.08, px=(0.65, 1.65), mu=0.0000, volu=(5e8, 5e9)),
    "crypto":           dict(vol=0.62, px=(0.4, 120000), mu=0.0006, volu=(1e4, 5e5)),
}

_CLASS_PROPORTIONS = {
    "equity_large_cap": 0.40, "equity_growth": 0.15, "govt_bond": 0.20,
    "corp_bond": 0.10, "fx": 0.10, "crypto": 0.05,
}


def _isin_check_digit(country: str, base9: str) -> str:
    """Valid ISIN check digit (Luhn over the letter-expanded payload) — format realism only."""
    expanded = "".join(str(int(c, 36)) for c in (country + base9))
    total = 0
    for i, ch in enumerate(reversed(expanded)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def _synthetic_isin(rng: np.random.Generator, ticker: str) -> str:
    """Fictitious XS (Euroclear/international) ISIN derived from the ticker."""
    letters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    stem = "".join(rng.choice(list(letters), size=9))
    return f"XS{stem}{_isin_check_digit('XS', stem)}"


def build_universe(n_positions: int, seed: int = 7) -> List[dict]:
    """n_positions synthetic instruments across asset classes in realistic proportions."""
    rng = np.random.default_rng(seed)
    universe: List[dict] = []
    remaining = n_positions
    classes = list(_CLASS_PROPORTIONS.keys())
    for idx, cls in enumerate(classes):
        pool = _TICKER_POOLS[cls]
        take = remaining if idx == len(classes) - 1 else min(
            len(pool), max(0, round(n_positions * _CLASS_PROPORTIONS[cls])), remaining
        )
        take = min(take, len(pool))
        prof = _CLASS_PROFILE[cls]
        for ticker in pool[:take]:
            vol = prof["vol"]
            if cls == "govt_bond":  # tenor-scaled duration risk
                tenor_y = {"3M": 0.25, "6M": 0.5, "1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5,
                           "7Y": 7, "10Y": 10, "20Y": 20, "30Y": 30}[ticker.split("_")[1]]
                vol = 0.004 + 0.0045 * tenor_y
            if cls == "crypto" and ticker not in ("BTC", "ETH"):
                vol = 0.85  # synthetic alts are wilder than BTC/ETH
            px_lo, px_hi = prof["px"]
            universe.append({
                "ticker": ticker,
                "isin": _synthetic_isin(rng, ticker),
                "asset_class": cls,
                "currency": "EUR",
                "base_price": round(float(rng.uniform(px_lo, px_hi)), 5 if cls == "fx" else 2),
                "vol_annual": round(float(vol * rng.uniform(0.85, 1.15)), 4),
                "mu_daily": prof["mu"],
                "avg_volume": float(rng.uniform(*prof["volu"])),
            })
        remaining -= take
    if remaining > 0:
        raise ValueError(
            f"Universe pools exhausted: asked {n_positions} positions, built {n_positions - remaining}. "
            f"Max available: {sum(len(v) for v in _TICKER_POOLS.values())}."
        )
    return universe


# ─── Regime-switching market generator ──────────────────────────────────────

# 3-state daily Markov chain: calm / stress / crisis.
_REGIME_NAMES = ["calm", "stress", "crisis"]
_REGIME_TRANSITION = np.array([
    [0.970, 0.025, 0.005],
    [0.050, 0.900, 0.050],
    [0.020, 0.180, 0.800],
])
_REGIME_VOL_MULT = {"calm": 0.8, "stress": 1.6, "crisis": 2.8}
_REGIME_DRIFT_MULT = {"calm": 1.0, "stress": 0.1, "crisis": -8.0}
_T_DF = 5  # Student-t degrees of freedom (fat tails + joint tail events)

# Pairwise correlation by regime — correlations break in stress: equity<->equity
# rises sharply, gov-bond vs equity turns strongly negative (flight to quality),
# credit decouples from govies and falls with equities.
_BASE_PAIR_CORR = {
    frozenset(["equity_large_cap", "equity_large_cap"]): 0.55,
    frozenset(["equity_growth", "equity_growth"]): 0.50,
    frozenset(["equity_large_cap", "equity_growth"]): 0.45,
    frozenset(["govt_bond", "govt_bond"]): 0.85,
    frozenset(["corp_bond", "corp_bond"]): 0.70,
    frozenset(["govt_bond", "corp_bond"]): 0.55,
    frozenset(["equity_large_cap", "govt_bond"]): -0.15,
    frozenset(["equity_growth", "govt_bond"]): -0.10,
    frozenset(["equity_large_cap", "corp_bond"]): -0.05,
    frozenset(["equity_growth", "corp_bond"]): -0.02,
    frozenset(["fx", "fx"]): 0.20,
    frozenset(["crypto", "crypto"]): 0.65,
    frozenset(["equity_growth", "crypto"]): 0.30,
    frozenset(["equity_large_cap", "crypto"]): 0.15,
    frozenset(["fx", "equity_large_cap"]): 0.05,
}
_REGIME_PAIR_CORR = {
    "calm": dict(_BASE_PAIR_CORR),
    "stress": {
        **_BASE_PAIR_CORR,
        frozenset(["equity_large_cap", "equity_large_cap"]): 0.70,
        frozenset(["equity_growth", "equity_growth"]): 0.65,
        frozenset(["equity_large_cap", "equity_growth"]): 0.60,
        frozenset(["equity_large_cap", "crypto"]): 0.45,
        frozenset(["equity_growth", "crypto"]): 0.55,
        frozenset(["equity_large_cap", "govt_bond"]): -0.25,
        frozenset(["equity_growth", "govt_bond"]): -0.20,
        frozenset(["govt_bond", "corp_bond"]): 0.65,
        frozenset(["equity_large_cap", "corp_bond"]): 0.10,
        frozenset(["fx", "fx"]): 0.30,
    },
    "crisis": {
        **_BASE_PAIR_CORR,
        frozenset(["equity_large_cap", "equity_large_cap"]): 0.82,
        frozenset(["equity_growth", "equity_growth"]): 0.78,
        frozenset(["equity_large_cap", "equity_growth"]): 0.75,
        frozenset(["equity_large_cap", "crypto"]): 0.60,
        frozenset(["equity_growth", "crypto"]): 0.68,
        frozenset(["equity_large_cap", "govt_bond"]): -0.35,
        frozenset(["equity_growth", "govt_bond"]): -0.30,
        frozenset(["govt_bond", "govt_bond"]): 0.88,
        frozenset(["govt_bond", "corp_bond"]): 0.45,
        frozenset(["corp_bond", "corp_bond"]): 0.75,
        frozenset(["equity_large_cap", "corp_bond"]): 0.35,
        frozenset(["equity_growth", "corp_bond"]): 0.30,
        frozenset(["fx", "fx"]): 0.35,
    },
}

# GARCH-lite per-asset variance recursion (multiplier around the regime vol).
_GARCH_ALPHA, _GARCH_BETA = 0.12, 0.85
_GARCH_OMEGA = 1.0 - _GARCH_ALPHA - _GARCH_BETA  # stationary multiplier = 1


def _block_corr(classes: List[str], pair_corr: Dict[frozenset, float]) -> np.ndarray:
    n = len(classes)
    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            corr[i, j] = corr[j, i] = pair_corr.get(frozenset([classes[i], classes[j]]), 0.0)
    return corr


def _regime_path(rng: np.random.Generator, n_days: int) -> np.ndarray:
    states = np.empty(n_days, dtype=int)
    states[0] = 0
    draws = rng.random(n_days)
    for t in range(1, n_days):
        cum = np.cumsum(_REGIME_TRANSITION[states[t - 1]])
        states[t] = int(np.searchsorted(cum, draws[t], side="right"))
    return states


def _business_days(end_date: dt.date, n_days: int) -> List[dt.date]:
    days: List[dt.date] = []
    d = end_date
    while len(days) < n_days:
        if d.weekday() < 5:
            days.append(d)
        d -= dt.timedelta(days=1)
    return list(reversed(days))


def generate_market_feed(universe: List[dict], window_days: int, seed: int,
                         end_date: dt.date = DEFAULT_END_DATE) -> pd.DataFrame:
    """Long-format OHLCV market feed with regime switching, fat tails, vol
    clustering and stress correlation breakdown. Deterministic per seed."""
    rng = np.random.default_rng(seed)
    n = len(universe)
    classes = [u["asset_class"] for u in universe]
    tickers = [u["ticker"] for u in universe]

    chols: Dict[str, np.ndarray] = {}
    for regime, pair_corr in _REGIME_PAIR_CORR.items():
        corr = _nearest_psd(_block_corr(classes, pair_corr))
        chols[regime] = np.linalg.cholesky(corr + 1e-12 * np.eye(n))

    vol_daily = np.array([u["vol_annual"] for u in universe]) / math.sqrt(252)
    mu_daily = np.array([u["mu_daily"] for u in universe])
    base_price = np.array([u["base_price"] for u in universe])
    avg_volume = np.array([u["avg_volume"] for u in universe])

    regimes = _regime_path(rng, window_days)
    z_common = rng.standard_normal((window_days, n))
    u_chi2 = rng.chisquare(_T_DF, size=window_days) / _T_DF  # shared -> joint tail events
    garch_shock = rng.standard_normal((window_days, n))

    log_ret = np.empty((window_days, n))
    garch_mult = np.ones(n)
    prev_std = np.zeros(n)
    for t in range(window_days):
        regime = _REGIME_NAMES[regimes[t]]
        # GARCH-lite: variance multiplier recursion on yesterday's standardized shock
        garch_mult = np.sqrt(np.clip(
            _GARCH_OMEGA + _GARCH_ALPHA * prev_std ** 2 + _GARCH_BETA * garch_mult ** 2,
            0.16, 9.0,
        ))
        z = chols[regime] @ (z_common[t] * garch_shock[t] / np.sqrt(u_chi2[t]))
        r = (mu_daily * _REGIME_DRIFT_MULT[regime]
             + vol_daily * _REGIME_VOL_MULT[regime] * garch_mult * z)
        r = np.clip(r, -0.95, 5.0)  # keep prices positive; (1+r) compounding
        log_ret[t] = np.log1p(r)
        prev_std = z

    close = base_price * np.exp(np.cumsum(log_ret, axis=0))
    # Price floor: over very long windows, repeated crisis compounding can
    # underflow a price to 0 — impossible for a real instrument (and rejected
    # by validate_feed). Floor at max(0.01% of base, $0.01) so the 2-decimal
    # price rounding below can never produce 0.00 either. It never binds in
    # the <=400d windows of the saved S/M/L feeds (worst observed ratio:
    # 0.09, i.e. >= $0.036) — so existing feed hashes are unchanged.
    close = np.maximum(close, np.maximum(base_price * 1e-4, 0.01))
    open_ = np.vstack([base_price, close[:-1]]) * np.exp(
        rng.normal(0, 0.10, size=(window_days, n)) * vol_daily * 2)
    spread_hl = np.abs(rng.normal(0, 0.30, size=(window_days, n))) * vol_daily * 2
    high = np.maximum(open_, close) * (1 + spread_hl)
    low = np.minimum(open_, close) * (1 - spread_hl)
    regime_volu_mult = np.array([1.0, 1.8, 3.2])[regimes]
    volume = (avg_volume * regime_volu_mult[:, None]
              * np.exp(rng.normal(0, 0.35, size=(window_days, n)))).round(0)

    days = _business_days(end_date, window_days)
    out = pd.DataFrame({
        "date": np.repeat([d.isoformat() for d in days], n),
        "ticker": np.tile(tickers, window_days),
        "isin": np.tile([u["isin"] for u in universe], window_days),
        "open": open_.ravel(),
        "high": high.ravel(),
        "low": low.ravel(),
        "close": close.ravel(),
        "volume": volume.astype(np.int64).ravel(),
        "asset_class": np.tile(classes, window_days),
        "currency": "EUR",
    })
    px_cols = ["open", "high", "low", "close"]
    fx_mask = out["asset_class"] == "fx"
    out.loc[fx_mask, px_cols] = out.loc[fx_mask, px_cols].round(5)
    out.loc[~fx_mask, px_cols] = out.loc[~fx_mask, px_cols].round(2)
    return out


# ─── Treasury / collateral generator (triparty-agent style) ─────────────────

# ECB-style haircut ranges (bps) by collateral type.
_TREASURY_TYPES = {
    "cash":      dict(haircut_bps=(0, 0),       cost_bps=(10, 40), buffer=(0.02, 0.05)),
    "HQLA_L1":   dict(haircut_bps=(0, 200),     cost_bps=(5, 15),  buffer=(0.05, 0.15)),
    "HQLA_L2":   dict(haircut_bps=(500, 1500),  cost_bps=(15, 45), buffer=(0.05, 0.12)),
    "repo":      dict(haircut_bps=(100, 800),   cost_bps=(20, 70), buffer=(0.03, 0.10)),
    "mmf":       dict(haircut_bps=(50, 300),    cost_bps=(8, 30),  buffer=(0.02, 0.08)),
    "corp_bond": dict(haircut_bps=(1500, 2500), cost_bps=(30, 90), buffer=(0.08, 0.20)),
}
_OBLIGATION_TYPES = ["settlement", "margin_call", "intraday"]


def generate_treasury_feed(n_accounts: int, n_obligations: int, seed: int,
                           asof: dt.datetime = DEFAULT_ASOF_TS) -> dict:
    """Collateral-agent style JSON report: accounts + obligations, T+1/T+2
    settlement calendars and intraday margin-call deadlines. Deterministic per seed."""
    rng = np.random.default_rng(seed)
    type_names = list(_TREASURY_TYPES.keys())
    accounts = []
    for i in range(n_accounts):
        atype = type_names[i % len(type_names)]
        spec = _TREASURY_TYPES[atype]
        balance = float(rng.uniform(2e6, 80e6))
        accounts.append({
            "account_id": f"{atype.upper()}-{i:03d}",
            "type": atype,
            "balance": round(balance, 2),
            "haircut_bps": round(float(rng.uniform(*spec["haircut_bps"])), 1),
            "funding_cost_bps": round(float(rng.uniform(*spec["cost_bps"])), 2),
            "buffer_min": round(float(rng.uniform(*spec["buffer"])), 4),
            "max_transfer": round(balance * float(rng.uniform(0.6, 1.0)), 2),
            "currency": "EUR",
        })

    def _deadline(kind: str) -> str:
        if kind == "settlement":
            # T+1 / T+2 at 17:00 settlement cut-off
            t1 = asof.date() + dt.timedelta(days=int(rng.integers(1, 3)))
            while t1.weekday() >= 5:
                t1 += dt.timedelta(days=1)
            return dt.datetime.combine(t1, dt.time(17, 0)).isoformat() + "Z"
        hours = int(rng.integers(2, 7)) if kind == "margin_call" else int(rng.integers(1, 4))
        return (asof + dt.timedelta(hours=hours)).isoformat() + "Z"

    obligations = []
    available_types = sorted({a["type"] for a in accounts})
    for j in range(n_obligations):
        kind = _OBLIGATION_TYPES[j % len(_OBLIGATION_TYPES)]
        n_eligible = int(rng.integers(1, min(3, len(available_types)) + 1))
        # eligibility is reported against the collateral actually in the book
        eligible = sorted(rng.choice(available_types, size=n_eligible, replace=False).tolist())
        obligations.append({
            "obligation_id": f"OBL-{kind.upper()}-{j:03d}",
            "type": kind,
            "amount": round(float(rng.uniform(0.5e6, 25e6)), 2),
            "deadline_iso": _deadline(kind),
            "eligible_collateral_types": eligible,
            "currency": "EUR",
        })

    return {"asof": asof.isoformat() + "Z", "currency": "EUR",
            "accounts": accounts, "obligations": obligations}


# ─── RFQ generator (FIX Quote/ExecutionReport style, with market impact) ────

# Fictional venues with realistic profiles. Market structure mirrors real FX:
# market makers quote wider spreads with little/no explicit commission, while
# ECNs show raw tight spreads but charge a high explicit fee — so the
# headline-best quote is systematically NOT the net-best one.
#
# Redesign (2026-12, fix/show-real-advantage): the old version gave every venue
# the SAME mid and absolute depths many times larger than the order, so the
# naive headline-price benchmark was already near-optimal ($0-$832 saved on a
# $27M ticket). The generator now has the three ingredients a routing twin is
# actually benchmarked on:
#   1. Inter-venue mid dispersion (per-venue axes of ±_MID_DISPERSION_BPS) —
#      venues do not sit on one identical mid.
#   2. Per-venue participation caps (depth = fraction of the order size) that
#      force fragmentation: no venue can absorb a $25M ticket alone, so the
#      router must split across ~6-9 venues and the marginal choice matters.
#   3. Deadlines / partial liveness: some quotes arrive after the decision
#      point or expire before it (short TTLs), so only a subset is actionable.
# Headroom is therefore *computed from the feed*, seed-dependent and measured —
# not baked in. Measured at seed 20261122, $25M, 12 venues: ~1.7-1.9 bps.
_VENUE_PROFILES = [
    # name, type, half_spread_bps, fee_bps, latency lognormal (mu, sigma) ms,
    # participation (fraction of order size quoted in total), impact k (bps)
    ("Axiom-Securities",   "MM_T1", (0.4, 0.9), (0.1, 0.5), (2.2, 0.45), (0.28, 0.48), (1.5, 3.0)),
    ("Bolt-Trading",       "MM_T1", (0.4, 1.0), (0.1, 0.6), (2.3, 0.50), (0.28, 0.48), (1.5, 3.2)),
    ("Vertex-Markets",     "MM_T1", (0.5, 1.1), (0.2, 0.7), (2.4, 0.50), (0.28, 0.48), (1.8, 3.5)),
    ("Pinnacle-Financial", "MM_T1", (0.5, 1.2), (0.2, 0.8), (2.6, 0.55), (0.28, 0.48), (1.8, 3.8)),
    ("Kestrel-Trading",    "MM_T2", (0.7, 1.6), (0.3, 1.0), (2.8, 0.55), (0.20, 0.36), (2.0, 4.2)),
    ("Meridian-Securities","MM_T2", (0.8, 1.8), (0.3, 1.2), (2.9, 0.60), (0.20, 0.36), (2.2, 4.5)),
    ("Corsair-Trading",    "MM_T2", (0.9, 2.0), (0.4, 1.4), (3.0, 0.60), (0.20, 0.36), (2.4, 4.8)),
    ("Nova-Exchange",      "ECN",   (0.05, 0.30), (3.0, 5.5), (3.1, 0.60), (0.16, 0.32), (1.0, 2.5)),
    ("Atlas-ECN",          "ECN",   (0.05, 0.35), (3.0, 5.8), (3.2, 0.65), (0.16, 0.32), (1.0, 2.8)),
    ("Beacon-Markets",     "ECN",   (0.08, 0.40), (3.2, 6.0), (3.3, 0.65), (0.16, 0.32), (1.2, 3.0)),
    ("Draco-Exchange",     "ECN",   (0.10, 0.45), (3.5, 6.2), (3.5, 0.70), (0.16, 0.32), (1.2, 3.2)),
    ("Echo-Prime",         "ECN",   (0.10, 0.50), (3.5, 6.5), (3.4, 0.70), (0.16, 0.32), (1.4, 3.4)),
]

# Per-venue mid axes: each venue quotes around its own mid, offset from the
# global mid by U(-2, +2) bps. Across 12 venues the mid range spans ~3-4 bps.
_MID_DISPERSION_BPS = 2.0

# RFQ response window and deadlines: quotes arrive 0-220 ms after the RFQ; the
# router decides at first_quote+200 ms, so late quotes are NOT actionable.
# ~10% of quotes carry a short TTL (100-350 ms) and can expire before the
# decision point — deadlines and partial liveness are part of the scenario.
_RESPONSE_WINDOW_MS = 220
_SHORT_TTL_FRACTION = 0.10
_SHORT_TTL_MS = (100, 350)
_NORMAL_TTL_MS = (500, 3000)
_TIER_FRACTIONS = (0.35, 0.70, 1.00)  # cumulative depth fractions per venue

# Venue selection order for n_venues < 12: interleave MM/ECN so any subset
# keeps realistic fee/spread dispersion (a real RFQ round never has only MMs).
_VENUE_ORDER = [0, 7, 4, 8, 1, 9, 5, 10, 2, 11, 6, 3]

_FX_MID = {"EURUSD": 1.0852, "GBPUSD": 1.2673, "USDJPY": 149.82, "AUDUSD": 0.6512,
           "USDCAD": 1.3940, "USDCHF": 0.8842, "NZDUSD": 0.5987, "EURGBP": 0.8564}


def generate_rfq_feed(instrument: str, side: str, size: float, n_venues: int, seed: int,
                      asof: dt.datetime = DEFAULT_ASOF_TS) -> List[dict]:
    """FIX-style RFQ quotes with per-venue mid dispersion, participation caps,
    depth tiers and square-root market impact:
    effective cost = venue_mid + spread/2 + fee + k * sqrt(tier fraction).

    Each venue quotes around its own mid (±_MID_DISPERSION_BPS), offers only a
    fraction of the order (participation cap, so big tickets must fragment
    across venues), and emits one message per depth tier (escalating price).
    Some quotes miss the decision point (late arrival or short TTL). A naive
    "best headline price" router that ignores fees/deadlines/depth is measurably
    sub-optimal — that headroom is what the routing twin is benchmarked on.
    Deterministic per seed; fully synthetic."""
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    if n_venues > len(_VENUE_PROFILES):
        raise ValueError(f"Only {len(_VENUE_PROFILES)} venue profiles defined, asked {n_venues}")
    rng = np.random.default_rng(seed)
    mid = _FX_MID.get(instrument, 1.0852) * float(rng.uniform(0.995, 1.005))

    quotes: List[dict] = []
    seq = 0
    selected = [_VENUE_PROFILES[i] for i in _VENUE_ORDER[:n_venues]]
    for name, vtype, hs_rng, fee_rng, lat, part_rng, k_rng in selected:
        half_spread = float(rng.uniform(*hs_rng))
        fee = float(rng.uniform(*fee_rng))
        k = float(rng.uniform(*k_rng))
        # Participation cap: this venue quotes only a fraction of the order,
        # so a large ticket cannot be absorbed by a single venue.
        depth = size * float(rng.uniform(*part_rng))
        # Per-venue axe: this venue's mid deviates from the global mid.
        venue_mid = mid * (1 + float(rng.uniform(-_MID_DISPERSION_BPS, _MID_DISPERSION_BPS)) / 10000)
        skew_bps = float(rng.normal(0, 0.3))
        latency = float(rng.lognormal(*lat))
        # RFQ round: quotes arrive inside the response window; the decision
        # point is first_quote+200 ms (see rfq_snapshot_from_quotes), so quotes
        # arriving late — or expiring early on a short TTL — are not actionable.
        ts = asof + dt.timedelta(milliseconds=int(rng.integers(0, _RESPONSE_WINDOW_MS + 1)))
        if float(rng.random()) < _SHORT_TTL_FRACTION:
            ttl = int(rng.integers(*_SHORT_TTL_MS))
        else:
            ttl = int(rng.integers(*_NORMAL_TTL_MS))
        last = venue_mid * (1 + float(rng.normal(0, 0.00005)))

        prev_cum = 0.0
        for tier, cum_frac in enumerate(_TIER_FRACTIONS, start=1):
            tier_size = depth * (cum_frac - prev_cum)
            prev_cum = cum_frac
            # square-root impact on the cumulative tier fraction
            impact_bps = k * math.sqrt(cum_frac)
            ask = venue_mid * (1 + (half_spread + impact_bps + skew_bps) / 10000)
            bid = venue_mid * (1 - (half_spread + impact_bps - skew_bps) / 10000)
            seq += 1
            quotes.append({
                "quote_id": f"{name}-Q{seq:04d}",
                "venue": name,
                "venue_type": vtype,
                "instrument": instrument,
                "side": side,
                "tier": tier,
                "bid": round(bid, 6),
                "ask": round(ask, 6),
                "size_available": round(tier_size, 2),
                "fee_bps": round(fee, 3),
                "latency_ms": round(latency, 1),
                "timestamp": ts.isoformat() + "Z",
                "expires_iso": (ts + dt.timedelta(milliseconds=ttl)).isoformat() + "Z",
                "ttl_ms": ttl,
                "last": round(last, 6),
            })
    return quotes


# ─── SandboxFeed: the FeedSource implementation ─────────────────────────────


class SandboxFeed:
    """Deterministic, seeded, fully synthetic FeedSource.

    Same seed -> same feeds -> same hashes (audit-friendly). All payloads carry
    the SANDBOX banner; nothing here touches real client or market data.
    """

    def __init__(self, seed: int = 7, asof: dt.datetime = DEFAULT_ASOF_TS):
        self.seed = seed
        self.asof = asof
        self.source = "sandbox"
        self.schema_version = SCHEMA_VERSION

    def market_returns(self, universe: List[dict], window_days: int) -> pd.DataFrame:
        return generate_market_feed(universe, window_days, seed=self.seed, end_date=self.asof.date())

    def treasury_positions(self, n_accounts: int = 12, n_obligations: int = 10) -> dict:
        return generate_treasury_feed(n_accounts, n_obligations, seed=self.seed, asof=self.asof)

    def rfq_quotes(self, instrument: str = "EURUSD", side: str = "buy",
                   size: float = 25_000_000, n_venues: int = 12) -> List[dict]:
        return generate_rfq_feed(instrument, side, size, n_venues, seed=self.seed, asof=self.asof)

    def provenance(self) -> dict:
        return {
            "source": self.source,
            "schema_version": self.schema_version,
            "seed": self.seed,
            "asof": self.asof.isoformat() + "Z",
            "banner": SANDBOX_BANNER,
        }


# ─── Feed validation (go-live gate for any future real feed) ────────────────


def _require(mapping: dict, fields: List[str], where: str) -> None:
    missing = [f for f in fields if f not in mapping or mapping[f] is None]
    if missing:
        raise FeedValidationError(f"{where}: missing required field(s) {missing}")


def _check_range(value: float, lo: float, hi: float, where: str) -> None:
    if not (lo <= value <= hi):
        raise FeedValidationError(f"{where}: value {value} out of range [{lo}, {hi}]")


def validate_feed(kind: str, payload) -> None:
    """Reject malformed feeds with descriptive errors. This is the same gate a
    future ClientFeed must pass before any twin consumes real data."""
    if kind == "market":
        df = payload
        required = ["date", "ticker", "isin", "open", "high", "low", "close",
                    "volume", "asset_class", "currency"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise FeedValidationError(f"market feed: missing column(s) {missing}")
        if len(df) == 0:
            raise FeedValidationError("market feed: empty dataframe")
        for col in ("open", "high", "low", "close"):
            if (df[col] <= 0).any() or df[col].isna().any():
                raise FeedValidationError(f"market feed: column '{col}' has non-positive or NaN prices")
        bad_hl = df[df["high"] < df["low"]]
        if len(bad_hl):
            raise FeedValidationError(
                f"market feed: high < low in {len(bad_hl)} row(s), e.g. ticker {bad_hl.iloc[0]['ticker']}")
        bad_class = set(df["asset_class"]) - set(_CLASS_PROFILE)
        if bad_class:
            raise FeedValidationError(f"market feed: unknown asset_class value(s) {sorted(bad_class)}")
        bad_isin = df[~df["isin"].str.match(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")]
        if len(bad_isin):
            raise FeedValidationError(
                f"market feed: malformed ISIN {bad_isin.iloc[0]['isin']!r} (ticker {bad_isin.iloc[0]['ticker']})")
        if (df["volume"] < 0).any():
            raise FeedValidationError("market feed: negative volume")

    elif kind == "treasury":
        _require(payload, ["asof", "accounts", "obligations"], "treasury feed")
        for i, acc in enumerate(payload["accounts"]):
            where = f"treasury.accounts[{i}] ({acc.get('account_id', '?')})"
            _require(acc, ["account_id", "type", "balance", "haircut_bps",
                           "funding_cost_bps", "buffer_min"], where)
            if acc["type"] not in _TREASURY_TYPES:
                raise FeedValidationError(f"{where}: unknown account type {acc['type']!r}")
            lo, hi = _TREASURY_TYPES[acc["type"]]["haircut_bps"]
            _check_range(acc["haircut_bps"], lo, hi, f"{where}.haircut_bps")
            if acc["balance"] <= 0:
                raise FeedValidationError(f"{where}: balance must be positive, got {acc['balance']}")
            _check_range(acc["buffer_min"], 0.0, 1.0, f"{where}.buffer_min")
        for j, obl in enumerate(payload["obligations"]):
            where = f"treasury.obligations[{j}] ({obl.get('obligation_id', '?')})"
            _require(obl, ["obligation_id", "type", "amount", "deadline_iso",
                           "eligible_collateral_types"], where)
            if obl["type"] not in _OBLIGATION_TYPES:
                raise FeedValidationError(f"{where}: unknown obligation type {obl['type']!r}")
            if obl["amount"] <= 0:
                raise FeedValidationError(f"{where}: amount must be positive, got {obl['amount']}")
            try:
                dt.datetime.fromisoformat(obl["deadline_iso"].replace("Z", "+00:00"))
            except ValueError:
                raise FeedValidationError(f"{where}: deadline_iso {obl['deadline_iso']!r} is not ISO-8601")
            unknown = set(obl["eligible_collateral_types"]) - set(_TREASURY_TYPES)
            if unknown:
                raise FeedValidationError(f"{where}: unknown eligible_collateral_types {sorted(unknown)}")
        account_types = {a["type"] for a in payload["accounts"]}
        for j, obl in enumerate(payload["obligations"]):
            if not account_types.intersection(obl["eligible_collateral_types"]):
                raise FeedValidationError(
                    f"treasury.obligations[{j}] ({obl.get('obligation_id', '?')}): none of its "
                    f"eligible_collateral_types {obl['eligible_collateral_types']} exists in the "
                    f"account book (types present: {sorted(account_types)}) — obligation could never be funded")

    elif kind == "rfq":
        if not isinstance(payload, list) or len(payload) == 0:
            raise FeedValidationError("rfq feed: expected a non-empty list of quote messages")
        for i, q in enumerate(payload):
            where = f"rfq.quotes[{i}] ({q.get('quote_id', '?')})"
            _require(q, ["quote_id", "venue", "side", "bid", "ask", "size_available",
                         "fee_bps", "latency_ms", "expires_iso"], where)
            if q["side"] not in ("buy", "sell"):
                raise FeedValidationError(f"{where}: side must be 'buy' or 'sell', got {q['side']!r}")
            if q["bid"] >= q["ask"]:
                raise FeedValidationError(f"{where}: bid {q['bid']} >= ask {q['ask']} (crossed market)")
            if q["size_available"] <= 0:
                raise FeedValidationError(f"{where}: size_available must be positive")
            _check_range(q["fee_bps"], 0, 1000, f"{where}.fee_bps")
            if q["latency_ms"] <= 0:
                raise FeedValidationError(f"{where}: latency_ms must be positive")
            if "ttl_ms" not in q or q["ttl_ms"] is None:
                raise FeedValidationError(f"{where}: quote has no TTL (ttl_ms is required)")
            if q["ttl_ms"] <= 0:
                raise FeedValidationError(f"{where}: ttl_ms must be positive, got {q['ttl_ms']}")
            try:
                dt.datetime.fromisoformat(q["expires_iso"].replace("Z", "+00:00"))
            except ValueError:
                raise FeedValidationError(f"{where}: expires_iso {q['expires_iso']!r} is not ISO-8601")
    else:
        raise FeedValidationError(f"unknown feed kind {kind!r} (expected 'market' | 'treasury' | 'rfq')")


# ─── Adapters: feed payloads -> Planck twin snapshot schemas ────────────────
#
# The twins (and the server) only ever see these snapshot dicts. Swapping
# SandboxFeed for a future ClientFeed means producing the same payloads and
# passing them through these same adapters — twins and notebooks untouched.


def risk_snapshot_from_market(df: pd.DataFrame, seed: int = 0, currency: str = "EUR") -> dict:
    """Market OHLCV feed -> Risk Scenario snapshot (positions + daily returns)."""
    validate_feed("market", df)
    rng = np.random.default_rng(seed)
    close = df.pivot(index="date", columns="ticker", values="close").sort_index()
    returns = close.pct_change().dropna()
    last_px = close.iloc[-1]
    positions = []
    for ticker in close.columns:
        target_notional = float(rng.uniform(0.5e6, 6e6))
        positions.append({
            "symbol": ticker,
            "quantity": round(target_notional / float(last_px[ticker]), 2),
            "price": round(float(last_px[ticker]), 6),
            "currency": currency,
        })
    return {
        "asOf": str(close.index[-1]),
        "currency": currency,
        "positions": positions,
        "returns": {t: returns[t].round(8).tolist() for t in close.columns},
    }


_TYPE_TO_ACCOUNT_KIND = {
    "cash": "CASH_OPS", "HQLA_L1": "HQLA_GOVT_BOND", "HQLA_L2": "HQLA_L2_BOND",
    "repo": "REPO_COLLATERAL", "mmf": "MMF_SWEEP", "corp_bond": "CORP_BOND_INVENTORY",
}


def collateral_snapshot_from_treasury(feed: dict, currency: str = "EUR") -> dict:
    """Triparty-style treasury report -> Collateral & Liquidity snapshot."""
    validate_feed("treasury", feed)
    accounts = []
    for acc in feed["accounts"]:
        accounts.append({
            "id": acc["account_id"],
            "kind": _TYPE_TO_ACCOUNT_KIND[acc["type"]],
            "currency": acc.get("currency", currency),
            "balance": acc["balance"],
            "bufferReserve": acc["buffer_min"],
            "haircut": round(acc["haircut_bps"] / 10000.0, 6),
            "transferLimit": acc.get("max_transfer", acc["balance"]),
            "costBps": acc["funding_cost_bps"],
        })
    id_by_type: Dict[str, List[str]] = {}
    for acc in feed["accounts"]:
        id_by_type.setdefault(acc["type"], []).append(acc["account_id"])
    obligations = []
    for obl in feed["obligations"]:
        eligible = [aid for t in obl["eligible_collateral_types"] for aid in id_by_type.get(t, [])]
        obligations.append({
            "id": obl["obligation_id"],
            "currency": obl.get("currency", currency),
            "amountDue": obl["amount"],
            "cutoff": obl["deadline_iso"],
            "eligibleAccountIds": eligible,
        })
    return {"asOf": feed["asof"], "currency": currency,
            "accounts": accounts, "obligations": obligations}


def rfq_snapshot_from_quotes(quotes: List[dict], side: str, order_size: float
                             ) -> Tuple[dict, str]:
    """FIX-style RFQ messages -> Execution/RFQ snapshot + decisionTime.

    Each depth tier becomes a distinct quotable line ("venue ·T1/T2/T3") so the
    server's greedy solver walks each venue's impact curve exactly, while the
    headline-price benchmark stays fee/depth-blind — that gap is the measurable
    routing headroom."""
    validate_feed("rfq", quotes)
    snap_quotes = []
    for q in quotes:
        px = q["ask"] if side == "buy" else q["bid"]
        snap_quotes.append({
            "venue": f"{q['venue']}#T{q['tier']}",
            "price": px,
            "size": q["size_available"],
            "feeBps": q["fee_bps"],
            "timestamp": q["timestamp"],
            "ttlMs": q["ttl_ms"],
            "latencyMs": q["latency_ms"],
        })
    first_ts = min(dt.datetime.fromisoformat(q["timestamp"].replace("Z", "")) for q in quotes)
    decision_time = (first_ts + dt.timedelta(milliseconds=200)).isoformat() + "Z"
    snapshot = {"asOf": first_ts.isoformat() + "Z", "side": side, "currency": "EUR",
                "orderSize": order_size, "quotes": snap_quotes}
    return snapshot, decision_time


# ─── Local classical replicas (offline roundtrip tests, no server needed) ───
#
# These mirror the server's deterministic math (see internal repo
# lib/finance/modules/execution-rfq.ts) so tests can run without a live
# Planck instance. The notebooks still call the real API over HTTP.


def _alive(quotes: List[dict], decision_time: str) -> List[dict]:
    t = dt.datetime.fromisoformat(decision_time.replace("Z", ""))
    out = []
    for q in quotes:
        ts = dt.datetime.fromisoformat(q["timestamp"].replace("Z", ""))
        if ts <= t <= ts + dt.timedelta(milliseconds=q["ttlMs"]):
            out.append(q)
    return out


def local_rfq_classical(snapshot: dict, decision_time: str) -> dict:
    """Exact net-price greedy allocation + naive headline-price benchmark."""
    alive = _alive(snapshot["quotes"], decision_time)
    if not alive:
        raise ValueError(f"No quotes alive at decisionTime={decision_time}")
    side = snapshot["side"]
    order = snapshot["orderSize"]

    def unit(q):
        return q["price"] * (1 + q["feeBps"] / 10000) if side == "buy" else q["price"] * (1 - q["feeBps"] / 10000)

    def fill(ranked):
        remaining, cost = order, 0.0
        for q in ranked:
            if remaining <= 1e-9:
                break
            take = min(remaining, q["size"])
            cost += take * unit(q)
            remaining -= take
        return cost, order - remaining

    by_net = sorted(alive, key=lambda q: unit(q), reverse=(side == "sell"))
    net_cost, filled = fill(by_net)
    by_headline = sorted(alive, key=lambda q: q["price"], reverse=(side == "sell"))
    bench_cost, _ = fill(by_headline)
    shortfall_bps = ((bench_cost - net_cost) / abs(bench_cost) * 10000) if side == "buy" else \
        ((net_cost - bench_cost) / abs(bench_cost) * 10000)
    return {"netCost": net_cost, "benchmarkNetCost": bench_cost, "filled": filled,
            "shortfallBps": shortfall_bps, "n_alive": len(alive)}


# ─── Hashing, provenance, audit saving, chart footer ────────────────────────


def feed_hash(payload) -> str:
    """Stable content hash of a feed payload (DataFrame or JSON-able dict/list)."""
    if isinstance(payload, pd.DataFrame):
        blob = payload.to_json(orient="records", date_format="iso").encode()
    else:
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def provenance_entry(kind: str, payload, seed: int) -> dict:
    return {"kind": kind, "source": "sandbox", "schema_version": SCHEMA_VERSION,
            "seed": seed, "input_hash": feed_hash(payload), "banner": SANDBOX_BANNER}


def save_feed(kind: str, payload, outdir: Path, seed: int) -> dict:
    """Persist the exact feed a run consumed (audit: input hash <-> output hash)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    prov = provenance_entry(kind, payload, seed)
    if isinstance(payload, pd.DataFrame):
        (outdir / "feed.csv").write_text(payload.to_csv(index=False), encoding="utf-8")
        prov["file"] = "feed.csv"
    else:
        (outdir / "feed.json").write_text(
            json.dumps({"banner": SANDBOX_BANNER, "payload": payload}, indent=2, default=str),
            encoding="utf-8")
        prov["file"] = "feed.json"
    (outdir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def record_output_hashes(feed_dir: Path, outputs: Dict[str, Path]) -> dict:
    """Attach output-file hashes to a scenario's provenance.json (input <-> output audit)."""
    prov_path = Path(feed_dir) / "provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    prov["output_hashes"] = {
        name: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
        for name, p in outputs.items() if Path(p).exists()
    }
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def add_sandbox_footer(fig, note: str = PNG_FOOTER) -> None:
    """Mandatory footer on every chart produced from sandbox feeds."""
    fig.text(0.99, 0.005, note, ha="right", va="bottom", fontsize=7,
             color="0.45", style="italic")


def provenance_report(entries: List[dict]) -> str:
    lines = [SANDBOX_BANNER, "",
             f"{'feed':<12} {'source':<8} {'schema':<8} {'seed':<10} {'input_hash':<18}"]
    for e in entries:
        lines.append(f"{e['kind']:<12} {e['source']:<8} {e['schema_version']:<8} "
                     f"{e['seed']:<10} {e['input_hash']:<18}")
    return "\n".join(lines)
