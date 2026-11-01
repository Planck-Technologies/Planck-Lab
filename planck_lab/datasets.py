"""
Realistic-but-synthetic datasets for the Planck Lab benchmarks.

None of this is real client data (no real market feed is available in this
environment) — but every parameter (volatilities, spreads, fees, balances,
latencies) is calibrated to realistic, publicly-known ranges for the asset
classes involved, and nothing here is cherry-picked to favor one solver over
another: the same generator functions and seeds are used for every solver
('classic naive', Planck classical, Planck quantum-inspired) being compared.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Dict, List, Tuple

import numpy as np

# ─── Quark / generic circuit-builder datasets ──────────────────────────────


def make_numeric_dataset(n_rows: int, n_features: int = 4, seed: int = 7) -> List[List[float]]:
    """A generic tabular dataset, standing in for 'a client's uploaded data'."""
    rng = np.random.default_rng(seed)
    # Correlated, non-trivial features (not pure noise) so circuits get real angle variety.
    base = rng.normal(0, 1, size=(n_rows, 1))
    noise = rng.normal(0, 0.6, size=(n_rows, n_features))
    data = base + noise
    data = data + rng.uniform(-0.3, 0.3, size=(1, n_features))
    return data.round(6).tolist()


# ─── Risk Scenario Twin ─────────────────────────────────────────────────────

# Realistic annualized volatility ranges by asset class (decimal, e.g. 0.20 = 20%/yr)
_ASSET_CLASSES = {
    "equity_large_cap": dict(vol=0.19, symbols=["AAPL", "MSFT", "JPM", "KO", "XOM", "PG", "V", "UNH"]),
    "equity_growth":    dict(vol=0.34, symbols=["NVDA", "TSLA", "SHOP", "SNOW", "PLTR"]),
    "govt_bond":        dict(vol=0.06, symbols=["GOVT_2Y", "GOVT_10Y", "GOVT_30Y"]),
    "corp_bond":        dict(vol=0.09, symbols=["IG_CORP_ETF", "HY_CORP_ETF"]),
    "fx":               dict(vol=0.08, symbols=["EURUSD", "GBPUSD", "USDJPY"]),
    "crypto":           dict(vol=0.62, symbols=["BTC", "ETH"]),
}


def _correlation_block(symbols_by_class: Dict[str, List[str]]) -> Tuple[List[str], np.ndarray]:
    """Realistic block correlation: high within-class, modest cross-equity, low/negative bonds-vs-equity."""
    all_syms = [s for syms in symbols_by_class.values() for s in syms]
    n = len(all_syms)
    cls_of = {s: c for c, syms in symbols_by_class.items() for s in syms}
    corr = np.eye(n)
    cross_class_corr = {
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
    for i in range(n):
        for j in range(i + 1, n):
            key = frozenset([cls_of[all_syms[i]], cls_of[all_syms[j]]])
            rho = cross_class_corr.get(key, 0.0)
            corr[i, j] = corr[j, i] = rho
    return all_syms, corr


def _nearest_psd(corr: np.ndarray) -> np.ndarray:
    """Clip tiny negative eigenvalues so the block-assembled correlation matrix is PSD."""
    eigval, eigvec = np.linalg.eigh(corr)
    eigval = np.clip(eigval, 1e-6, None)
    fixed = eigvec @ np.diag(eigval) @ eigvec.T
    d = np.sqrt(np.diag(fixed))
    return fixed / np.outer(d, d)


def build_risk_snapshot(n_positions: int, seed: int = 11, n_days: int = 400) -> dict:
    """n_positions drawn across asset classes in realistic proportions."""
    rng = np.random.default_rng(seed)
    proportions = {
        "equity_large_cap": 0.40, "equity_growth": 0.15, "govt_bond": 0.20,
        "corp_bond": 0.10, "fx": 0.10, "crypto": 0.05,
    }
    chosen: Dict[str, List[str]] = {}
    remaining = n_positions
    classes = list(proportions.keys())
    for idx, cls in enumerate(classes):
        pool = _ASSET_CLASSES[cls]["symbols"]
        if idx == len(classes) - 1:
            take = remaining
        else:
            take = min(len(pool), max(0, round(n_positions * proportions[cls])))
        take = min(take, len(pool), remaining)
        if take > 0:
            chosen[cls] = list(rng.choice(pool, size=take, replace=False))
            remaining -= take
    # top up if rounding left us short (reuse largest pool with replacement disabled where possible)
    while remaining > 0:
        cls = "equity_large_cap"
        extra_pool = [s for s in _ASSET_CLASSES[cls]["symbols"] if s not in chosen.get(cls, [])]
        if not extra_pool:
            cls = "equity_growth"
            extra_pool = [s for s in _ASSET_CLASSES[cls]["symbols"] if s not in chosen.get(cls, [])]
        if not extra_pool:
            break
        chosen.setdefault(cls, []).append(extra_pool[0])
        remaining -= 1

    symbols, corr = _correlation_block(chosen)
    corr = _nearest_psd(corr)
    vols_annual = np.array([_ASSET_CLASSES[c]["vol"] for c, syms in chosen.items() for _ in syms])
    vols_daily = vols_annual / math.sqrt(252)
    cov_daily = np.outer(vols_daily, vols_daily) * corr
    L = np.linalg.cholesky(cov_daily + 1e-12 * np.eye(len(symbols)))

    # Small realistic daily drift (near-zero, slightly asset-class dependent)
    mu_daily = np.array([0.0003 if c.startswith("equity") else 0.0001 if "bond" in c else 0.0002
                          for c, syms in chosen.items() for _ in syms])

    z = rng.standard_normal((n_days, len(symbols)))
    daily_returns = mu_daily + z @ L.T

    prices = {s: float(rng.uniform(20, 450)) if "equity" in s.lower() or s in sum(
        [v["symbols"] for k, v in _ASSET_CLASSES.items() if k.startswith("equity")], [])
        else float(rng.uniform(60, 120)) for s in symbols}
    # Overwrite with class-appropriate price ranges
    for cls, syms in chosen.items():
        for s in syms:
            if cls in ("equity_large_cap", "equity_growth"):
                prices[s] = float(rng.uniform(25, 480))
            elif cls in ("govt_bond", "corp_bond"):
                prices[s] = float(rng.uniform(85, 102))
            elif cls == "fx":
                prices[s] = float(rng.uniform(0.9, 1.6))
            elif cls == "crypto":
                prices[s] = float(rng.uniform(20000, 70000) if s == "BTC" else rng.uniform(1200, 4000))

    quantities = {}
    for cls, syms in chosen.items():
        for s in syms:
            target_notional = rng.uniform(0.5e6, 6e6)
            quantities[s] = round(target_notional / prices[s], 2)

    positions = [
        {"symbol": s, "quantity": quantities[s], "price": round(prices[s], 4), "currency": "USD"}
        for s in symbols
    ]
    returns = {s: daily_returns[:, i].round(8).tolist() for i, s in enumerate(symbols)}

    return {
        "asOf": dt.date.today().isoformat(),
        "currency": "USD",
        "positions": positions,
        "returns": returns,
    }


# ─── Collateral & Liquidity Twin ────────────────────────────────────────────

_ACCOUNT_TYPES = [
    ("CASH_OPS", 0.00, 0.00, 3),
    ("HQLA_GOVT_BOND", 0.05, 0.02, 6),
    ("REPO_COLLATERAL", 0.10, 0.08, 10),
    ("MMF_SWEEP", 0.02, 0.01, 4),
    ("CORP_BOND_INVENTORY", 0.15, 0.12, 14),
    ("FX_NOSTRO", 0.00, 0.03, 5),
]


def build_collateral_snapshot(n_accounts: int, n_obligations: int, seed: int = 23) -> dict:
    rng = np.random.default_rng(seed)
    accounts = []
    for i in range(n_accounts):
        kind, buffer_r, haircut, cost_bps = _ACCOUNT_TYPES[i % len(_ACCOUNT_TYPES)]
        balance = float(rng.uniform(2e6, 80e6))
        accounts.append({
            "id": f"ACC-{kind}-{i:03d}",
            "currency": "USD",
            "balance": round(balance, 2),
            "bufferReserve": min(1.0, max(0.0, round(buffer_r + rng.uniform(-0.01, 0.01), 4))),
            "haircut": max(0.0, round(haircut + rng.uniform(-0.02, 0.02), 4)),
            "transferLimit": round(balance * rng.uniform(0.6, 1.0), 2),
            "costBps": max(0.5, round(cost_bps + rng.uniform(-1.5, 2.5), 2)),
        })
    account_ids = [a["id"] for a in accounts]

    obligation_kinds = ["SETTLEMENT", "MARGIN_CALL", "INTRADAY_LIQUIDITY", "CORRESPONDENT_FUNDING"]
    obligations = []
    base_time = dt.datetime.utcnow()
    for j in range(n_obligations):
        kind = obligation_kinds[j % len(obligation_kinds)]
        amount = float(rng.uniform(0.5e6, 25e6))
        cutoff = (base_time + dt.timedelta(hours=int(rng.integers(1, 10)))).isoformat() + "Z"
        n_eligible = int(rng.integers(2, min(5, n_accounts) + 1))
        eligible = list(rng.choice(account_ids, size=min(n_eligible, n_accounts), replace=False))
        obligations.append({
            "id": f"OBL-{kind}-{j:03d}",
            "currency": "USD",
            "amountDue": round(amount, 2),
            "cutoff": cutoff,
            "eligibleAccountIds": eligible,
        })

    return {
        "asOf": dt.date.today().isoformat(),
        "currency": "USD",
        "accounts": accounts,
        "obligations": obligations,
    }


# ─── Execution / RFQ Twin ───────────────────────────────────────────────────

_LP_VENUES = ["Citadel-Securities", "Jump-Trading", "XTX-Markets", "Virtu-Financial",
              "LMAX-Exchange", "Jane-Street", "Flow-Traders", "Tower-Research",
              "DRW", "Optiver", "HRT", "G-Research"]


def build_rfq_snapshot(n_quotes: int, side: str = "buy", mid_price: float = 1.0852,
                        order_size: float = 25_000_000, seed: int = 31) -> dict:
    """EURUSD-style FX RFQ order split across liquidity-provider venues."""
    rng = np.random.default_rng(seed)
    base_time = dt.datetime.utcnow()
    quotes = []
    venues = list(rng.choice(_LP_VENUES, size=min(n_quotes, len(_LP_VENUES)), replace=False))
    while len(venues) < n_quotes:
        venues.append(f"LP-{len(venues):02d}")
    for i, venue in enumerate(venues[:n_quotes]):
        spread_bps = rng.uniform(0.2, 3.5)
        skew = spread_bps / 10000.0 * (1 if side == "buy" else -1)
        price = mid_price * (1 + skew + rng.normal(0, 0.00004))
        size = float(rng.uniform(1_000_000, 12_000_000))
        fee_bps = float(rng.uniform(0.1, 2.5))
        ts = base_time + dt.timedelta(milliseconds=int(rng.integers(0, 400)))
        quotes.append({
            "venue": venue,
            "price": round(float(price), 6),
            "size": round(size, 2),
            "feeBps": round(fee_bps, 3),
            "timestamp": ts.isoformat() + "Z",
            "ttlMs": int(rng.integers(500, 3000)),
            "latencyMs": round(float(rng.uniform(4, 140)), 1),
        })
    decision_time = (base_time + dt.timedelta(milliseconds=200)).isoformat() + "Z"
    return {
        "asOf": base_time.isoformat() + "Z",
        "side": side,
        "orderSize": order_size,
        "quotes": quotes,
    }, decision_time
