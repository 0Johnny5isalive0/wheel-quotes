#!/usr/bin/env python3
"""
Cash-Secured Put / Covered Call Screener
========================================

Screens stocks for premium-selling strategies by combining a fundamental quality
gate with an options-tradability gate. Two modes, sharing one pipeline:

  --mode put    Cash-secured puts: sell an OTM put, delta -0.30..-0.15, hold cash.
  --mode call   Covered calls:     sell an OTM call, delta  0.15.. 0.30, hold shares.
  --mode both   Screen both legs off a single option-chain fetch per expiration.

Pipeline
--------
  1. Universe      -- explicit tickers, a file, or the S&P 500 constituent list.
  2. Fundamentals  -- TTM Free Cash Flow Yield = (FCF / Market Cap) * 100,
                      keeping only names at or above the FCF-yield floor (6% default).
                      Pass --min-fcf-yield 0 to screen names you already own.
  3. Expiration    -- the standard monthly (third-Friday) cycle inside the 30-45
                      day window, where open interest concentrates; falls back to
                      the expiry nearest the window's midpoint when no monthly
                      lands in it (--expiry nearest to always use that rule).
  4. Earnings      -- skip names that report before expiration (an earnings gap
                      can jump straight through the break-even; the delta band
                      assumes no scheduled jump). --include-earnings keeps them,
                      flagged. Names with no date from Yahoo are kept, flagged
                      "unknown" -- check those before trading. Names reporting within
                      7 days AFTER expiry are kept but flagged (column "Earnings
                      Soon After"): a roll or a new sale would land on the report.
  5. Liquidity     -- bid > 0, open interest / volume floors, bid-ask spread cap.
  6. Delta         -- Black-Scholes delta inside the band for the strategy.
                      yfinance does not publish greeks, so delta is computed from
                      the chain's implied vol (or an IV solved from the mid price
                      when Yahoo's IV is missing or nonsensical).
  7. Value trap    -- a high FCF yield can just mean the price collapsed. Names with
                      results are flagged (column "Value Trap") when the price is
                      5%+ under its 200-day average, 30%+ off its 52-week high, annual
                      FCF was negative in the last 3 fiscal years, or the latest
                      year's FCF fell 30%+. --skip-value-traps drops them instead.
  8. Output        -- a tidy pandas DataFrame, optionally written to CSV / Excel.

Reading the output
------------------
Columns are unified across both strategies, so a "both" run is one sortable table:

  Break-Even      put : strike - premium  (your net cost basis if assigned)
                  call: spot   - premium  (buy-write cost basis; if you already
                                           own the shares, compare to your own basis)
  Assigned Price  put : strike - premium  (net price paid if put to you)
                  call: strike + premium  (net proceeds if called away)
  Cushion %       how far the stock can fall before the position loses money
  OTM %           distance from spot to strike
  Static Ann %    annualized return if the option expires worthless
  Max Ann %       annualized best case (for a put, identical to static -- keeping
                  the premium IS the best case; for a call, premium + capital gain)
  Capital $       put : strike * 100 (cash collateral)   call: spot * 100 (shares)

Usage
-----
    python csp_screener.py --tickers AAPL MSFT CVX T VZ
    python csp_screener.py --mode call --tickers T VZ PFE --min-fcf-yield 0
    python csp_screener.py --mode both --sp500 --excel candidates.xlsx
    python csp_screener.py --mode call --call-delta 0.20 0.35 --dte 25 50
    python csp_screener.py --self-test          # offline checks, no network

Requires: yfinance, pandas, numpy, scipy (+ lxml for --sp500, openpyxl for --excel)

Data is delayed/best-effort from Yahoo Finance. Verify quotes with your broker
before trading; nothing here is investment advice.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

try:
    from scipy.optimize import brentq
    from scipy.stats import norm
    _NORM_CDF = norm.cdf
    _HAVE_SCIPY = True
except ImportError:  # scipy is optional -- fall back to math.erf
    _HAVE_SCIPY = False
    brentq = None  # type: ignore[assignment]

    def _NORM_CDF(x: float) -> float:  # type: ignore[misc]
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

PUT, CALL = "put", "call"
STRATEGY_LABEL = {PUT: "CSP", CALL: "CC"}

# Cash-flow statement line items, newest yfinance labels first.
_OCF_LABELS = (
    "operating cash flow",
    "total cash from operating activities",
    "cash flow from continuing operating activities",
    "net cash provided by operating activities",
)
_CAPEX_LABELS = (
    "capital expenditure",
    "capital expenditures",
    "purchase of ppe",
    "net ppe purchase and sale",
)
_FCF_LABELS = ("free cash flow",)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class ScreenConfig:
    """Every knob the screener exposes, in one place."""

    mode: str = PUT                          # "put" | "call" | "both"
    min_fcf_yield: float = 6.0               # percent
    dte_min: int = 30
    dte_max: int = 45
    put_delta_band: tuple[float, float] = (-0.30, -0.15)
    call_delta_band: tuple[float, float] = (0.15, 0.30)
    risk_free_rate: float = 0.042            # annualized, continuous compounding
    min_open_interest: int = 100
    min_volume: int = 0
    max_spread_pct: float = 15.0             # (ask-bid)/mid * 100
    min_bid: float = 0.05
    min_price: float = 5.0                   # underlying share price floor
    max_price: float = float("inf")
    premium_basis: str = "mid"               # "mid" | "bid"
    max_rows_per_ticker: int = 3             # applied per strategy
    workers: int = 4
    request_pause: float = 0.0               # seconds between ticker fetches per worker
    expiry_pref: str = "monthly"             # "monthly" | "nearest"
    include_earnings: bool = False           # keep contracts whose life spans an earnings report
    skip_value_traps: bool = False           # drop flagged value traps instead of flagging them

    def legs(self) -> tuple[str, ...]:
        return (PUT, CALL) if self.mode == "both" else (self.mode,)

    def delta_band(self, kind: str) -> tuple[float, float]:
        return self.put_delta_band if kind == PUT else self.call_delta_band

    def validate(self) -> None:
        if self.mode not in (PUT, CALL, "both"):
            raise ValueError("--mode must be 'put', 'call', or 'both'")
        if self.dte_min > self.dte_max:
            raise ValueError("--dte lower bound must not exceed the upper bound")
        if self.expiry_pref not in ("monthly", "nearest"):
            raise ValueError("--expiry must be 'monthly' or 'nearest'")
        if self.premium_basis not in ("mid", "bid"):
            raise ValueError("--premium-basis must be 'mid' or 'bid'")
        for kind, (lo, hi) in ((PUT, self.put_delta_band), (CALL, self.call_delta_band)):
            if lo > hi:
                raise ValueError(f"--{kind}-delta lower bound must not exceed the upper bound")
            if kind == PUT and not (lo < 0 and hi < 0):
                raise ValueError("put deltas are negative; pass e.g. --put-delta -0.30 -0.15")
            if kind == CALL and not (lo > 0 and hi > 0):
                raise ValueError("call deltas are positive; pass e.g. --call-delta 0.15 0.30")


@dataclass
class Snapshot:
    """Per-underlying fundamentals needed by the screen."""

    ticker: str
    spot: float
    market_cap: float
    free_cash_flow: float
    dividend_yield: float = 0.0              # decimal, e.g. 0.031
    fcf_source: str = ""                     # "TTM (quarterly)" | "FY (annual)" | ...
    ex_dividend: date | None = None          # Yahoo's exDividendDate: next if announced, else the last one
    dividend_amount: float = 0.0             # dollars per payment
    dividends_per_year: int = 0              # 0 = not a payer
    ma200: float = float("nan")              # 200-day average price (get_info)
    high_52w: float = float("nan")           # 52-week high (get_info)

    @property
    def fcf_yield(self) -> float:
        if not self.market_cap:
            return float("nan")
        return self.free_cash_flow / self.market_cap * 100.0


# --------------------------------------------------------------------------- #
# Option math (Black-Scholes-Merton, continuous dividend yield)
# --------------------------------------------------------------------------- #
def _d1_d2(spot: float, strike: float, t: float, r: float, q: float, sigma: float) -> tuple[float, float]:
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
    return d1, d1 - sigma * math.sqrt(t)


def bs_delta(kind: str, spot: float, strike: float, t: float, r: float, q: float, sigma: float) -> float:
    """Delta of a European option. Calls are in [0, 1]; puts in [-1, 0]."""
    if min(spot, strike, t, sigma) <= 0:
        return float("nan")
    d1, _ = _d1_d2(spot, strike, t, r, q, sigma)
    discount = math.exp(-q * t)
    return discount * float(_NORM_CDF(d1)) if kind == CALL else -discount * float(_NORM_CDF(-d1))


def bs_price(kind: str, spot: float, strike: float, t: float, r: float, q: float, sigma: float) -> float:
    """Black-Scholes-Merton price of a European option."""
    if min(spot, strike, t) <= 0:
        return float("nan")
    fwd, disc = spot * math.exp(-q * t), strike * math.exp(-r * t)
    if sigma <= 0:
        return max(fwd - disc, 0.0) if kind == CALL else max(disc - fwd, 0.0)
    d1, d2 = _d1_d2(spot, strike, t, r, q, sigma)
    if kind == CALL:
        return fwd * float(_NORM_CDF(d1)) - disc * float(_NORM_CDF(d2))
    return disc * float(_NORM_CDF(-d2)) - fwd * float(_NORM_CDF(-d1))


def implied_vol(kind: str, price: float, spot: float, strike: float, t: float, r: float, q: float) -> float:
    """Back out implied vol from an option price. Returns NaN if no solution exists."""
    if not (price > 0) or min(spot, strike, t) <= 0:
        return float("nan")
    fwd, disc = spot * math.exp(-q * t), strike * math.exp(-r * t)
    intrinsic = max(fwd - disc, 0.0) if kind == CALL else max(disc - fwd, 0.0)
    if price <= intrinsic:  # below the no-arbitrage floor -> unsolvable
        return float("nan")

    def objective(sigma: float) -> float:
        return bs_price(kind, spot, strike, t, r, q, sigma) - price

    lo, hi = 1e-4, 5.0
    if objective(lo) * objective(hi) > 0:
        return float("nan")
    if _HAVE_SCIPY:
        try:
            return float(brentq(objective, lo, hi, maxiter=100, xtol=1e-6))
        except (ValueError, RuntimeError):
            return float("nan")
    for _ in range(100):  # bisection fallback
        mid = 0.5 * (lo + hi)
        if objective(lo) * objective(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #
# Fundamentals extraction
# --------------------------------------------------------------------------- #
def _row(frame: pd.DataFrame | None, labels: Sequence[str]) -> pd.Series | None:
    """Find a cash-flow row by label, tolerant of yfinance's label churn."""
    if frame is None or frame.empty:
        return None
    normalized = {str(idx).strip().lower(): idx for idx in frame.index}
    for label in labels:
        if label in normalized:
            series = frame.loc[normalized[label]]
            if isinstance(series, pd.DataFrame):  # duplicated index labels
                series = series.iloc[0]
            return pd.to_numeric(series, errors="coerce").dropna()
    return None


def extract_fcf(annual: pd.DataFrame | None, quarterly: pd.DataFrame | None) -> tuple[float, str]:
    """
    Trailing-twelve-month free cash flow.

    Prefers the sum of the last four reported quarters (genuinely trailing), and
    falls back to the most recent fiscal year. yfinance reports capital
    expenditure as a negative number, so FCF = OCF - |capex|.
    """
    for frame, tag, need in ((quarterly, "TTM (quarterly)", 4), (annual, "FY (annual)", 1)):
        if frame is None or frame.empty:
            continue
        # Columns are period-end dates, newest first.
        cols = list(frame.columns)

        direct = _row(frame, _FCF_LABELS)
        ocf = _row(frame, _OCF_LABELS)
        capex = _row(frame, _CAPEX_LABELS)

        if ocf is not None and capex is not None:
            usable = [c for c in cols if c in ocf.index and c in capex.index][:need]
            if len(usable) == need:
                value = float(sum(ocf[c] - abs(capex[c]) for c in usable))
                return value, tag
        if direct is not None:
            usable = [c for c in cols if c in direct.index][:need]
            if len(usable) == need:
                return float(direct[usable].sum()), f"{tag}, reported FCF"
    return float("nan"), ""


def annual_fcf_series(annual: pd.DataFrame | None) -> list[float]:
    """FCF per fiscal year, newest first, from Ticker.cashflow (columns = year ends).

    Years where either OCF or capex is missing are dropped, not read as zero: Yahoo
    pads older columns with NaN.
    """
    if annual is None or annual.empty:
        return []
    ocf, capex = _row(annual, _OCF_LABELS), _row(annual, _CAPEX_LABELS)
    if ocf is not None and capex is not None:
        cols = [c for c in annual.columns if c in ocf.index and c in capex.index]
        return [float(ocf[c] - abs(capex[c])) for c in cols]
    direct = _row(annual, _FCF_LABELS)
    return [float(direct[c]) for c in annual.columns if direct is not None and c in direct.index]


TRAP_BELOW_MA = 5.0      # percent under the 200-day average (a 2-3% dip is noise)
TRAP_DRAWDOWN = 30.0     # percent below the 52-week high
TRAP_FCF_DROP = 30.0     # percent fall in the latest fiscal year's FCF
TRAP_FCF_YEARS = 3       # fiscal years that must all show positive FCF


def value_trap_signals(snap: Snapshot, fcf_years: Sequence[float] | None) -> list[str]:
    """Reasons a high FCF yield may come from a falling price or falling cash flow."""
    out: list[str] = []
    spot = snap.spot
    if math.isfinite(snap.ma200) and snap.ma200 > 0:
        below = (1 - spot / snap.ma200) * 100
        if below >= TRAP_BELOW_MA:
            out.append(f"{below:.0f}% below 200-day avg")
    if math.isfinite(snap.high_52w) and snap.high_52w > 0:
        drawdown = (1 - spot / snap.high_52w) * 100
        if drawdown >= TRAP_DRAWDOWN:
            out.append(f"{drawdown:.0f}% off 52-week high")
    years = list(fcf_years or [])
    if any(v <= 0 for v in years[:TRAP_FCF_YEARS]):
        out.append("negative FCF in a recent year")
    if len(years) >= 2 and years[1] > 0 and years[0] > 0:
        drop = (1 - years[0] / years[1]) * 100
        if drop >= TRAP_FCF_DROP:
            out.append(f"FCF down {drop:.0f}% last year")
    return out


def _finite_positive(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def spot_from_info(info: dict[str, Any]) -> float | None:
    """
    Share price from get_info: the first finite, positive quote field.

    Not `a or b or c`: NaN is truthy, so a NaN currentPrice would win and hide a
    good regularMarketPrice behind it.
    """
    for key in ("currentPrice", "regularMarketPrice", "previousClose"):
        value = _finite_positive(info.get(key))
        if value is not None:
            return value
    return None


def dividend_yield_from_info(info: dict[str, Any], spot: float) -> float:
    """
    Annual dividend yield as a decimal (0.031 = 3.1%).

    yfinance's `dividendYield` field is a percentage in current releases (MSFT
    reports 0.74 for 0.74%) but was a decimal in older ones, so no threshold can
    tell 0.74% from 74%. Use fields whose units are unambiguous instead: forward
    dividend rate in dollars over price, then the trailing yield (always decimal).
    """
    rate = _finite_positive(info.get("dividendRate"))
    if rate is not None and math.isfinite(spot) and spot > 0:
        return rate / spot
    trailing = _finite_positive(info.get("trailingAnnualDividendYield"))
    if trailing is not None and trailing < 1.0:
        return trailing
    return 0.0


def dividend_schedule_from_info(info: dict[str, Any]) -> tuple[date | None, float, int]:
    """
    (exDividendDate, dollars per payment, payments per year) from get_info.

    `exDividendDate` is epoch seconds in yfinance 1.7.0. It is the *next* ex-date
    once the board has declared it (KR on 2026-10-09: 2026-11-16) and otherwise
    the *last* one (STZ: 2026-07-30); `project_ex_dividend` handles the second case.
    A stock with no forward `dividendRate` is treated as a non-payer.
    """
    rate = _finite_positive(info.get("dividendRate"))
    if rate is None:
        return None, 0.0, 0
    last = _finite_positive(info.get("lastDividendValue"))
    per_year = 4
    if last is not None:
        ratio = rate / last
        per_year = min((1, 2, 4, 12), key=lambda n: abs(n - ratio))
    amount = last if last is not None else rate / per_year

    raw = info.get("exDividendDate")
    ex_date: date | None = None
    try:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            if math.isfinite(raw) and raw > 0:
                ex_date = (datetime(1970, 1, 1) + timedelta(seconds=float(raw))).date()
        elif raw is not None:
            ex_date = pd.Timestamp(raw).date()
    except (TypeError, ValueError, OverflowError, OSError):
        ex_date = None
    return ex_date, amount, per_year


def project_ex_dividend(ex_date: date | None, per_year: int, today: date) -> tuple[date | None, bool]:
    """
    Next ex-dividend date strictly after today, and whether it is an estimate.

    Shares must be held *before* the ex-date to get the dividend, so an ex-date of
    today is already past for a trade opened today. A past date is rolled forward
    by the payment interval (365 / payments per year) and marked estimated.
    """
    if ex_date is None or per_year <= 0:
        return None, False
    if ex_date > today:
        return ex_date, False
    step = timedelta(days=round(365 / per_year))
    projected = ex_date
    while projected <= today:
        projected += step
    return projected, True


def early_assignment_risk(dividend: float, strike: float, years_after_ex: float, r: float, sigma: float) -> str:
    """
    How likely a short call is to be exercised early to capture a dividend.

    A call holder exercises the day before the ex-date when the dividend is worth
    more than the time value they give up. That time value is largest at the money
    and shrinks as the call goes deeper in the money, so:
      HIGH   -- dividend >= time value even at the money: any move above the strike
                before the ex-date makes early assignment likely.
      medium -- dividend >= time value 5% in the money.
      low    -- the stock would have to run well past the strike.
    Time value is the Black-Scholes call price minus intrinsic with the time left
    after the ex-date and q = 0 (the dividend is the discrete payment itself).
    """
    t = max(years_after_ex, 0.5 / 365.0)
    if not (dividend > 0 and strike > 0 and sigma > 0):
        return "low"
    atm = bs_price(CALL, strike, strike, t, r, 0.0, sigma)
    itm_spot = strike * 1.05
    itm = bs_price(CALL, itm_spot, strike, t, r, 0.0, sigma) - (itm_spot - strike)
    if dividend >= atm:
        return "HIGH"
    if dividend >= itm:
        return "medium"
    return "low"


def ex_dividend_columns(snap: Snapshot, kind: str, row: dict[str, Any], expiry: str, today: date, r: float) -> dict[str, Any]:
    """Ex-Div / Div $ / Ex-Div Risk for one result row. Only covered calls carry the risk."""
    blank = {"Ex-Div": "", "Div $": None, "Ex-Div Risk": ""}
    if kind != CALL:
        return blank
    nxt, estimated = project_ex_dividend(snap.ex_dividend, snap.dividends_per_year, today)
    if nxt is None or snap.dividend_amount <= 0:
        return {**blank, "Ex-Div": "none"}
    exp_day = date.fromisoformat(expiry)
    if nxt > exp_day:
        return {**blank, "Ex-Div": "after expiry"}
    sigma = row["IV %"] / 100.0
    risk = early_assignment_risk(snap.dividend_amount, row["Strike"], (exp_day - nxt).days / 365.0, r, sigma)
    return {
        "Ex-Div": ("~" if estimated else "") + nxt.isoformat(),
        "Div $": round(snap.dividend_amount, 3),
        "Ex-Div Risk": risk,
    }


def next_earnings_date(candidates: Iterable[Any], today: date) -> date | None:
    """Earliest date on/after today among date / datetime / pandas Timestamp values."""
    upcoming: list[date] = []
    for value in candidates if candidates is not None else []:
        try:
            day = pd.Timestamp(value).date()
        except (TypeError, ValueError):
            continue
        if day >= today:
            upcoming.append(day)
    return min(upcoming) if upcoming else None


EARNINGS_NEAR_MISS_DAYS = 7


def earnings_soon_after(earnings: date | None, expiry: date, window: int = EARNINGS_NEAR_MISS_DAYS) -> str:
    """'N days after expiry' when the report lands just after the option ends, else ''.

    The trade itself never sees the report, but rolling it or selling the next one
    would; and IV often runs up into the date, so the stock can already be moving.
    """
    if earnings is None or earnings <= expiry:
        return ""
    gap = (earnings - expiry).days
    return f"{gap} day{'s' if gap != 1 else ''} after expiry" if gap <= window else ""


def calendar_earnings_dates(calendar: Any) -> list[Any]:
    """'Earnings Date' values from Ticker.calendar (a dict now; a DataFrame in old yfinance)."""
    if isinstance(calendar, dict):
        dates = calendar.get("Earnings Date") or []
        return list(dates) if isinstance(dates, (list, tuple)) else [dates]
    if isinstance(calendar, pd.DataFrame) and "Earnings Date" in calendar.index:
        return list(calendar.loc["Earnings Date"].values)
    return []


# --------------------------------------------------------------------------- #
# Data sources
# --------------------------------------------------------------------------- #
RATE_LIMITED = "RATE-LIMITED by Yahoo -- not screened, rerun later"


class RateLimited(RuntimeError):
    """Yahoo kept throttling past every cooldown; the ticker was NOT screened."""


def _is_rate_limit(exc: BaseException) -> bool:
    text = str(exc).lower()
    return type(exc).__name__ == "YFRateLimitError" or "too many requests" in text or "rate limit" in text


def _is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, pd.DataFrame) and value.empty) or (
        isinstance(value, (dict, list, tuple)) and len(value) == 0
    )


class YFinanceSource:
    """
    Retrying, throttle-aware wrapper over yfinance.

    Yahoo rate-limits hard at index scale (on a live S&P 500 run the throttle hit
    around ticker 385). yfinance signals it inconsistently -- quote and options calls
    raise YFRateLimitError, but cash-flow calls just return an empty DataFrame -- so
    this class (1) never swallows a rate-limit error, (2) treats empty payloads as
    retryable, (3) pauses *all* worker threads together on a throttle, with an
    escalating cooldown, instead of letting them keep hammering, and (4) raises
    RateLimited when retries run out, so the caller reports "not screened" rather
    than mislabelling the stock as having no price or no cash flow.
    """

    def __init__(
        self,
        retries: int = 4,
        backoff: float = 2.0,
        cooldown: float = 30.0,
        max_cooldown: float = 240.0,
        yf_module: Any = None,
        sleep=time.sleep,
        clock=time.monotonic,
    ) -> None:
        if yf_module is None:
            import yfinance as yf_module  # imported lazily so --self-test works without it

        self._yf = yf_module
        self._retries = retries
        self._backoff = backoff
        self._base_cooldown = cooldown
        self._max_cooldown = max_cooldown
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._resume_at = 0.0
        self._penalty = cooldown
        self._suspect_until = float("-inf")      # empty payloads before this count as throttling
        self.throttle_window = 120.0             # measured from the END of each cooldown
        self.throttle_events = 0
        self._tickers: dict[str, Any] = {}
        self._chains: dict[tuple[str, str], Any] = {}

    def _ticker(self, symbol: str):
        if symbol not in self._tickers:
            self._tickers[symbol] = self._yf.Ticker(symbol)
        return self._tickers[symbol]

    # -- throttling ---------------------------------------------------------
    def _wait_for_cooldown(self) -> None:
        while True:
            with self._lock:
                remaining = self._resume_at - self._clock()
            if remaining <= 0:
                return
            self._sleep(remaining)

    def _on_throttle(self) -> None:
        with self._lock:
            now = self._clock()
            if now >= self._resume_at:  # first thread to notice sets the pause; the rest join it
                self._resume_at = now + self._penalty
                self._penalty = min(self._penalty * 2, self._max_cooldown)
                self.throttle_events += 1
                print(f"  Yahoo rate limit hit -- pausing all workers {self._resume_at - now:.0f}s", file=sys.stderr)
            # Measured from when requests resume, not from when the throttle hit:
            # cooldowns grow past the window, so the latter would expire mid-pause.
            self._suspect_until = max(self._suspect_until, self._resume_at + self.throttle_window)

    def _recently_throttled(self) -> bool:
        with self._lock:
            return self._clock() < self._suspect_until

    def wait_until_quiet(self) -> float:
        """Block until no throttle has been seen for a full window. Returns seconds waited."""
        with self._lock:
            remaining = self._suspect_until - self._clock()
        if remaining > 0:
            self._sleep(remaining)
            return remaining
        return 0.0

    def _on_success(self) -> None:
        with self._lock:
            self._penalty = self._base_cooldown

    def _call(self, fn, what: str, allow_empty: bool = False):
        """
        Run fn with retries. An empty payload is retried too; inside a throttle
        window it is treated as throttling, because that is how yfinance's
        cash-flow and quote calls fail under a rate limit (no exception, just
        nothing). With allow_empty, a payload that is still empty on the last
        attempt *and* nowhere near a throttle is returned as genuinely empty.
        """
        last: BaseException | None = None
        throttled = False
        final = self._retries - 1
        for attempt in range(self._retries):
            self._wait_for_cooldown()
            try:
                result = fn()
            except Exception as exc:  # noqa: BLE001
                last = exc
                throttled = _is_rate_limit(exc)
                if throttled:
                    self._on_throttle()
                elif attempt < final:
                    self._sleep(self._backoff * (2**attempt))
                continue
            if not _is_empty(result):
                self._on_success()
                return result
            last, throttled = None, self._recently_throttled()
            if throttled:
                self._on_throttle()
            elif attempt < final:
                self._sleep(self._backoff * (2**attempt))
            elif allow_empty:
                return result
        if throttled:
            raise RateLimited(f"{what}: {RATE_LIMITED}") from last
        if last is None:
            raise RuntimeError(f"{what}: Yahoo returned no data after {self._retries} attempts")
        raise RuntimeError(f"{what} failed after {self._retries} attempts: {last}") from last

    # -- data ---------------------------------------------------------------
    def snapshot(self, symbol: str) -> Snapshot:
        tk = self._ticker(symbol)

        # get_info carries price, market cap and dividend fields in ONE request
        # (fast_info would add more requests for the same numbers).
        info = self._call(lambda: tk.get_info(), f"{symbol} quote")
        spot = spot_from_info(info)
        market_cap = _finite_positive(info.get("marketCap"))
        ex_date, div_amount, per_year = dividend_schedule_from_info(info)

        # Quarterly first (true TTM); the annual statement is only fetched as a fallback.
        quarterly = self._call(lambda: tk.quarterly_cashflow, f"{symbol} quarterly cash flow", allow_empty=True)
        fcf, source = extract_fcf(None, quarterly)
        if not math.isfinite(fcf):
            annual = self._call(lambda: tk.cashflow, f"{symbol} annual cash flow", allow_empty=True)
            fcf, source = extract_fcf(annual, None)

        return Snapshot(
            ticker=symbol,
            spot=spot if spot is not None else float("nan"),
            market_cap=market_cap if market_cap is not None else float("nan"),
            free_cash_flow=fcf,
            dividend_yield=dividend_yield_from_info(info, spot or float("nan")),
            fcf_source=source,
            ex_dividend=ex_date,
            dividend_amount=div_amount,
            dividends_per_year=per_year,
            ma200=_finite_positive(info.get("twoHundredDayAverage")) or float("nan"),
            high_52w=_finite_positive(info.get("fiftyTwoWeekHigh")) or float("nan"),
        )

    def fcf_history(self, symbol: str) -> list[float]:
        """Annual FCF, newest first. One extra request, made only for names with results."""
        annual = self._call(lambda: self._ticker(symbol).cashflow, f"{symbol} annual cash flow", allow_empty=True)
        return annual_fcf_series(annual)

    def next_earnings(self, symbol: str, today: date) -> date | None:
        """
        Next scheduled earnings date, or None if Yahoo has none.

        Ticker.calendar is one cheap request and right for most names, but goes
        stale just after a report: on 2026-10-08 it still showed DLTR's Aug 27
        report while the next one (Dec 2) sat only in get_earnings_dates. So the
        second, heavier request is made only when the calendar has nothing ahead.
        """
        tk = self._ticker(symbol)
        calendar = self._call(lambda: tk.calendar, f"{symbol} earnings calendar", allow_empty=True)
        found = next_earnings_date(calendar_earnings_dates(calendar), today)
        if found is None:
            history = self._call(lambda: tk.get_earnings_dates(limit=8), f"{symbol} earnings dates", allow_empty=True)
            found = next_earnings_date(getattr(history, "index", []), today)
        return found

    def last_price(self, symbol: str) -> float | None:
        """
        Last traded price from Yahoo's chart endpoint, the fallback when get_info fails.

        The chart endpoint needs no crumb, so it keeps working while Yahoo throttles
        the crumb (429 / "Invalid Crumb"), which since late Oct 2026 often blanks
        get_info right after a full scan. Intraday 5-minute bars first; before the
        open (no bars yet today) the last daily close.
        """
        tk = self._ticker(symbol)
        for period, interval in (("1d", "5m"), ("5d", "1d")):
            bars = self._call(lambda: tk.history(period=period, interval=interval),
                              f"{symbol} chart {period}/{interval}", allow_empty=True)
            if not isinstance(bars, pd.DataFrame) or "Close" not in bars:
                continue
            for value in reversed(bars["Close"].tolist()):
                price = _finite_positive(value)
                if price is not None:
                    return price
        return None

    def expirations(self, symbol: str) -> list[str]:
        return list(self._call(lambda: self._ticker(symbol).options, f"{symbol} expirations", allow_empty=True))

    def chain(self, symbol: str, expiry: str, kind: str) -> pd.DataFrame:
        """One network round-trip per expiration serves both legs in --mode both."""
        key = (symbol, expiry)
        if key not in self._chains:
            self._chains[key] = self._call(
                lambda: self._ticker(symbol).option_chain(expiry), f"{symbol} {expiry} chain"
            )
        side = self._chains[key].calls if kind == CALL else self._chains[key].puts
        return side.copy()


# --------------------------------------------------------------------------- #
# Screening
# --------------------------------------------------------------------------- #
def is_monthly_expiry(day: date, listed: set[date] | None = None) -> bool:
    """
    Standard monthly cycle: the third Friday of the month. When that Friday is
    an exchange holiday (e.g. Good Friday) the cycle expires the Thursday before,
    so a listed Thursday counts if the Friday after it is a third Friday that
    is not itself listed.
    """
    def third_friday(d: date) -> bool:
        return d.weekday() == 4 and 15 <= d.day <= 21

    if third_friday(day):
        return True
    friday = day + timedelta(days=1)
    return (
        day.weekday() == 3
        and third_friday(friday)
        and (listed is None or friday not in listed)
    )


def pick_expiration(expirations: Iterable[str], cfg: ScreenConfig, today: date) -> tuple[str, int] | None:
    """
    Choose the expiration to screen inside the DTE window.

    With expiry_pref="monthly" (default), the standard monthly cycle wins
    whenever one falls in the window: open interest concentrates there, while
    weeklies a few days closer are routinely 10x thinner with spreads that fail
    any sane liquidity filter. Otherwise -- or with "nearest" -- take the expiry
    closest to the middle of the window.
    """
    parsed: list[tuple[date, str]] = []
    for raw in expirations:
        try:
            parsed.append((datetime.strptime(str(raw), "%Y-%m-%d").date(), str(raw)))
        except ValueError:
            continue
    listed = {d for d, _ in parsed}
    in_window = [(d, raw, (d - today).days) for d, raw in parsed if cfg.dte_min <= (d - today).days <= cfg.dte_max]
    if not in_window:
        return None

    if cfg.expiry_pref == "monthly":
        monthly = [c for c in in_window if is_monthly_expiry(c[0], listed)]
        if monthly:
            in_window = monthly

    target = (cfg.dte_min + cfg.dte_max) / 2.0
    _, raw, dte = min(in_window, key=lambda c: (abs(c[2] - target), c[2]))
    return raw, dte


def _premium(bid: float, ask: float, last: float, basis: str) -> float:
    if basis == "bid":
        return bid if bid > 0 else float("nan")
    if bid > 0 and ask > 0:
        return (bid + ask) / 2.0
    return last if last > 0 else float("nan")


def _num(row: pd.Series, column: str, default: float = 0.0) -> float:
    """Chain field as a finite float. Yahoo sends NaN (truthy!) for untraded strikes."""
    try:
        value = float(row.get(column))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def screen_chain(
    snap: Snapshot,
    options: pd.DataFrame,
    kind: str,
    expiry: str,
    dte: int,
    cfg: ScreenConfig,
    rejects: Counter | None = None,
) -> list[dict[str, Any]]:
    """
    Apply liquidity + delta filters to one expiration's puts or calls.

    If `rejects` is given, it is filled with a count of OTM strikes per failed
    filter, so an empty result can say *why* instead of just "nothing passed".
    """
    rejects = rejects if rejects is not None else Counter()
    t = max(dte, 0.5) / 365.0
    delta_lo, delta_hi = cfg.delta_band(kind)
    rows: list[dict[str, Any]] = []

    for _, opt in options.iterrows():
        strike = _num(opt, "strike", float("nan"))
        bid = _num(opt, "bid")
        ask = _num(opt, "ask")
        last = _num(opt, "lastPrice")
        oi = int(_num(opt, "openInterest"))
        vol = int(_num(opt, "volume"))

        if not math.isfinite(strike) or strike <= 0:
            continue
        # Both strategies sell out-of-the-money: puts below spot, calls above.
        if (kind == PUT and strike >= snap.spot) or (kind == CALL and strike <= snap.spot):
            continue
        rejects["OTM strikes"] += 1
        if bid < cfg.min_bid:
            rejects[f"bid < {cfg.min_bid:g}"] += 1
            continue
        if oi < cfg.min_open_interest:
            rejects[f"OI < {cfg.min_open_interest}"] += 1
            continue
        if vol < cfg.min_volume:
            rejects[f"volume < {cfg.min_volume}"] += 1
            continue

        premium = _premium(bid, ask, last, cfg.premium_basis)
        if not math.isfinite(premium) or premium <= 0:
            rejects["no premium"] += 1
            continue

        mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else premium
        spread_pct = (ask - bid) / mid * 100.0 if mid > 0 and ask > 0 else float("inf")
        if spread_pct > cfg.max_spread_pct:
            rejects[f"spread > {cfg.max_spread_pct:g}%"] += 1
            continue

        iv = _num(opt, "impliedVolatility")
        iv_source = "chain"
        if not (0.01 < iv < 5.0):  # Yahoo leaves IV at 0.00001 or blank on thin strikes
            iv = implied_vol(kind, mid, snap.spot, strike, t, cfg.risk_free_rate, snap.dividend_yield)
            iv_source = "solved"
        if not math.isfinite(iv):
            rejects["no usable IV"] += 1
            continue

        delta = bs_delta(kind, snap.spot, strike, t, cfg.risk_free_rate, snap.dividend_yield, iv)
        if not math.isfinite(delta) or not (delta_lo <= delta <= delta_hi):
            rejects["delta outside band"] += 1
            continue

        annualize = 365.0 / max(dte, 1)
        if kind == PUT:
            breakeven = strike - premium          # net cost basis if assigned
            assigned = strike - premium           # net price paid
            capital = strike * 100.0              # cash held as collateral
            static = premium / strike * annualize * 100.0
            best = static                         # keeping the premium is the best case
        else:
            breakeven = snap.spot - premium       # buy-write cost basis
            assigned = strike + premium           # net proceeds if called away
            capital = snap.spot * 100.0           # cost of the 100 shares
            static = premium / snap.spot * annualize * 100.0
            best = (strike - snap.spot + premium) / snap.spot * annualize * 100.0

        rows.append(
            {
                "Ticker": snap.ticker,
                "Strategy": STRATEGY_LABEL[kind],
                "FCF Yield %": round(snap.fcf_yield, 2),
                "Spot": round(snap.spot, 2),
                "Expiration": expiry,
                "DTE": dte,
                "Strike": round(strike, 2),
                "Bid": round(bid, 2),
                "Ask": round(ask, 2),
                "Premium": round(premium, 3),
                "Break-Even": round(breakeven, 2),
                "Assigned Price": round(assigned, 2),
                "Cushion %": round((snap.spot - breakeven) / snap.spot * 100.0, 2),
                "OTM %": round(abs(strike - snap.spot) / snap.spot * 100.0, 2),
                "Delta": round(delta, 3),
                "IV %": round(iv * 100.0, 1),
                "Static Ann %": round(static, 2),
                "Max Ann %": round(best, 2),
                "Open Int": oi,
                "Volume": vol,
                "Spread %": round(spread_pct, 1),
                "Capital $": round(capital, 2),
                "IV Source": iv_source,
                "FCF Basis": snap.fcf_source,
            }
        )

    rows.sort(key=lambda r: r["Max Ann %"], reverse=True)
    return rows[: cfg.max_rows_per_ticker] if cfg.max_rows_per_ticker > 0 else rows


def describe_rejects(rejects: Counter) -> str:
    """'0 of 13 OTM strikes passed: 5 bid < 0.05, 3 spread > 15%, ...'"""
    total = rejects.get("OTM strikes", 0)
    if not total:
        return "no OTM strikes listed"
    reasons = ", ".join(f"{n} {why}" for why, n in rejects.most_common() if why != "OTM strikes")
    return f"0 of {total} OTM strikes passed: {reasons}"


@dataclass
class TickerResult:
    ticker: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    skips: list[str] = field(default_factory=list)


def screen_ticker(source: Any, ticker: str, cfg: ScreenConfig, today: date) -> TickerResult:
    """Run the full gauntlet for one symbol. Never raises -- reasons come back in `skips`."""
    def fail(reason: str) -> TickerResult:
        return TickerResult(ticker, skips=[reason])

    try:
        snap = source.snapshot(ticker)
    except RateLimited:
        return fail(RATE_LIMITED)
    except Exception as exc:  # noqa: BLE001
        return fail(f"data error: {exc}")

    if not math.isfinite(snap.spot) or snap.spot <= 0:
        return fail("no price")
    if not (cfg.min_price <= snap.spot <= cfg.max_price):
        return fail(f"price {snap.spot:.2f} outside range")
    if not math.isfinite(snap.market_cap) or snap.market_cap <= 0:
        return fail("no market cap")
    if not math.isfinite(snap.free_cash_flow):
        return fail("no cash-flow data")

    fcf_yield = snap.fcf_yield
    if fcf_yield < cfg.min_fcf_yield:
        return fail(f"FCF yield {fcf_yield:.2f}% < {cfg.min_fcf_yield:.2f}%")

    try:
        expirations = source.expirations(ticker)
    except RateLimited:
        return fail(RATE_LIMITED)
    except Exception as exc:  # noqa: BLE001
        return fail(f"no option chain: {exc}")
    if not expirations:
        return fail("no listed options")

    chosen = pick_expiration(expirations, cfg, today)
    if chosen is None:
        return fail(f"no expiry in {cfg.dte_min}-{cfg.dte_max} DTE window")
    expiry, dte = chosen

    # Checked before the chain fetch so an excluded name costs no chain request.
    try:
        earnings = source.next_earnings(ticker, today)
    except RateLimited:
        return fail(RATE_LIMITED)
    except Exception:  # noqa: BLE001 -- a missing calendar is "unknown", not a reason to skip
        earnings = None
    spans = earnings is not None and earnings <= date.fromisoformat(expiry)
    if spans and not cfg.include_earnings:
        return fail(f"earnings {earnings.isoformat()} before {expiry} expiry (--include-earnings to keep)")
    earnings_cols = {
        "Next Earnings": earnings.isoformat() if earnings else "unknown",
        "Spans Earnings": "unknown" if earnings is None else ("YES" if spans else "no"),
        "Earnings Soon After": earnings_soon_after(earnings, date.fromisoformat(expiry)),
    }

    legs = cfg.legs()
    result = TickerResult(ticker)
    for kind in legs:
        tag = f"{kind}s: " if len(legs) > 1 else ""
        try:
            options = source.chain(ticker, expiry, kind)
        except RateLimited:
            result.skips.append(f"{tag}{RATE_LIMITED}")
            continue
        except Exception as exc:  # noqa: BLE001
            result.skips.append(f"{tag}chain fetch failed: {exc}")
            continue
        if options is None or options.empty:
            result.skips.append(f"{tag}empty {kind} chain for {expiry}")
            continue
        rejects: Counter = Counter()
        try:
            rows = screen_chain(snap, options, kind, expiry, dte, cfg, rejects)
        except Exception as exc:  # noqa: BLE001 -- one malformed chain must not abort the run
            result.skips.append(f"{tag}chain parse error: {exc}")
            continue
        if rows:
            for row in rows:
                row.update(earnings_cols)
                row.update(ex_dividend_columns(snap, kind, row, expiry, today, cfg.risk_free_rate))
            result.rows.extend(rows)
        else:
            result.skips.append(f"{tag}{describe_rejects(rejects)} ({expiry})")
    if result.rows:
        fetch = getattr(source, "fcf_history", None)
        try:
            years = fetch(ticker) if fetch else None
        except Exception:  # noqa: BLE001 -- RateLimited too: the price signals still apply
            years = None
        signals = value_trap_signals(snap, years)
        if signals and cfg.skip_value_traps:
            return TickerResult(ticker, skips=["value trap: " + "; ".join(signals) + " (drop --skip-value-traps to keep)"])
        label = "; ".join(signals) if signals else ("no" if years else "no (no annual FCF)")
        for row in result.rows:
            row["Value Trap"] = label
    return result


COLUMNS = [
    "Ticker", "Strategy", "FCF Yield %", "Spot", "Expiration", "DTE",
    "Next Earnings", "Spans Earnings", "Earnings Soon After", "Ex-Div", "Div $", "Ex-Div Risk", "Strike",
    "Bid", "Ask", "Premium", "Break-Even", "Assigned Price", "Cushion %", "OTM %",
    "Delta", "IV %", "Static Ann %", "Max Ann %", "Open Int", "Volume",
    "Spread %", "Capital $", "IV Source", "FCF Basis", "Value Trap",
]


def run_screen(
    source: Any,
    tickers: Sequence[str],
    cfg: ScreenConfig,
    today: date | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Screen every ticker; returns (results DataFrame, [(ticker, skip reason), ...])."""
    today = today or date.today()
    results: dict[str, TickerResult] = {}
    done = 0

    def task(symbol: str) -> TickerResult:
        if cfg.request_pause:
            time.sleep(cfg.request_pause)
        return screen_ticker(source, symbol, cfg, today)

    def throttled(result: TickerResult) -> bool:
        return any(RATE_LIMITED in reason for reason in result.skips)

    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
        futures = {pool.submit(task, symbol): symbol for symbol in tickers}
        for future in as_completed(futures):
            result = future.result()
            results[result.ticker] = result
            done += 1
            if verbose:
                mark = f"{len(result.rows)} hit(s)" if result.rows else "; ".join(result.skips)
                print(f"[{done}/{len(tickers)}] {result.ticker:<6} {mark}", file=sys.stderr)

    # One sequential pass over anything the rate limit knocked out -- after Yahoo
    # has been quiet for a full throttle window, so an empty payload during the
    # retry means genuinely missing data rather than more throttling.
    retry = sorted(t for t, r in results.items() if throttled(r))
    if retry:
        if verbose:
            print(f"Retrying {len(retry)} rate-limited ticker(s) one at a time, once Yahoo goes quiet...", file=sys.stderr)
        if hasattr(source, "wait_until_quiet"):
            source.wait_until_quiet()
        for n, symbol in enumerate(retry, start=1):
            results[symbol] = screen_ticker(source, symbol, cfg, today)
            if verbose:
                r = results[symbol]
                mark = f"{len(r.rows)} hit(s)" if r.rows else "; ".join(r.skips)
                print(f"[retry {n}/{len(retry)}] {symbol:<6} {mark}", file=sys.stderr)

    rows = [row for symbol in tickers if symbol in results for row in results[symbol].rows]
    skipped = [(r.ticker, reason) for r in results.values() for reason in r.skips]

    frame = pd.DataFrame(rows, columns=COLUMNS)
    if not frame.empty:
        frame = frame.sort_values(
            ["Strategy", "FCF Yield %", "Max Ann %"], ascending=[True, False, False]
        ).reset_index(drop=True)
    return frame, sorted(skipped)


# --------------------------------------------------------------------------- #
# Universe + output
# --------------------------------------------------------------------------- #
def sp500_tickers() -> list[str]:
    """S&P 500 constituents from Wikipedia, in yfinance's symbol convention."""
    # Wikipedia's bot policy rejects Python's default urllib user agent with a 403,
    # so fetch the page ourselves with a descriptive one and hand pandas the HTML.
    from io import StringIO
    from urllib.request import Request, urlopen

    request = Request(SP500_WIKI_URL, headers={"User-Agent": "csp-screener/1.0 (personal options research script)"})
    with urlopen(request, timeout=30) as response:
        html = response.read().decode("utf-8")
    tables = pd.read_html(StringIO(html))
    for table in tables:
        if "Symbol" in table.columns:
            symbols = table["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
            return sorted({s for s in symbols if s and s.lower() != "nan"})
    raise RuntimeError("could not locate the constituent table on Wikipedia")


def read_ticker_file(path: str) -> list[str]:
    out: list[str] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            for token in line.replace(",", " ").split():
                token = token.strip().upper()
                if token and not token.startswith("#"):
                    out.append(token)
    return list(dict.fromkeys(out))


def write_excel(frame: pd.DataFrame, path: str, skipped: Sequence[tuple[str, str]], cfg: ScreenConfig) -> None:
    """Write a formatted workbook: results (split by strategy), skip log, parameters."""
    params = pd.DataFrame(
        sorted((k, str(v)) for k, v in vars(cfg).items()), columns=["Parameter", "Value"]
    )
    skips = pd.DataFrame(list(skipped), columns=["Ticker", "Reason"])

    sheets: list[tuple[str, pd.DataFrame]] = [("Candidates", frame)]
    if cfg.mode == "both" and not frame.empty:
        for kind in (PUT, CALL):
            label = STRATEGY_LABEL[kind]
            leg = frame[frame["Strategy"] == label].reset_index(drop=True)
            sheets.append((f"{label} only", leg))
    sheets += [("Skipped", skips), ("Parameters", params)]

    money = {"Spot", "Strike", "Bid", "Ask", "Premium", "Break-Even", "Assigned Price", "Capital $", "Div $"}
    twodp = {"FCF Yield %", "Cushion %", "OTM %", "Static Ann %", "Max Ann %", "IV %", "Spread %", "Delta"}

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, sheet_frame in sheets:
            sheet_frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            for idx, column in enumerate(sheet_frame.columns, start=1):
                widths = [len(str(v)) for v in sheet_frame[column].head(200)]
                width = max([len(str(column))] + widths) if widths else len(str(column))
                sheet.column_dimensions[sheet.cell(row=1, column=idx).column_letter].width = min(max(width + 3, 10), 42)
                fmt = "$#,##0.00" if column in money else ("0.00" if column in twodp else None)
                if fmt:
                    for row in range(2, len(sheet_frame) + 2):
                        sheet.cell(row=row, column=idx).number_format = fmt
            if len(sheet_frame):
                sheet.auto_filter.ref = sheet.dimensions


# --------------------------------------------------------------------------- #
# Offline self-test
# --------------------------------------------------------------------------- #
class _FakeSource:
    """Deterministic in-memory source used by --self-test (no network)."""

    def __init__(self, today: date) -> None:
        self.today = today
        self._exp = (today + pd.Timedelta(days=37)).strftime("%Y-%m-%d")
        self._near = (today + pd.Timedelta(days=5)).strftime("%Y-%m-%d")

    def snapshot(self, symbol: str) -> Snapshot:
        table = {
            # symbol: (spot, market cap, FCF, div yield)
            "RICH": (100.0, 1.0e10, 9.0e8, 0.02),   # 9% FCF yield -> passes
            "POOR": (100.0, 1.0e10, 2.0e8, 0.01),   # 2% FCF yield -> filtered out
            "ILLQ": (100.0, 1.0e10, 9.0e8, 0.0),    # rich, but the chain is untradable
            "BOOM": (100.0, 1.0e10, 9.0e8, 0.0),    # rich, but no expiry in the window
            "CCOK": (100.0, 1.0e10, 9.0e8, 0.0),    # rich, no dividend -> clean call math
            "EARN": (100.0, 1.0e10, 9.0e8, 0.0),    # rich, but reports before expiry
            "NANV": (100.0, 1.0e10, 9.0e8, 0.0),    # rich, chain full of NaN fields
            "DIVC": (100.0, 1.0e10, 9.0e8, 0.06),   # rich, $1.50 dividend goes ex inside the trade
            "DIVL": (100.0, 1.0e10, 9.0e8, 0.04),   # rich, dividend goes ex after expiry
            "TRAP": (100.0, 1.0e10, 9.0e8, 0.0),    # rich only because the price halved
            "SOON": (100.0, 1.0e10, 9.0e8, 0.0),    # rich, reports 3 days after expiry
        }
        if symbol not in table:
            raise RuntimeError("unknown symbol")
        spot, cap, fcf, dy = table[symbol]
        snap = Snapshot(symbol, spot, cap, fcf, dy, "TTM (quarterly)", ma200=95.0, high_52w=110.0)
        if symbol == "TRAP":
            snap.ma200, snap.high_52w = 140.0, 200.0
        if symbol == "DIVC":   # declared ex-date 2 days before the 37-day expiry
            snap.ex_dividend, snap.dividend_amount, snap.dividends_per_year = self.today + timedelta(days=35), 1.5, 4
        if symbol == "DIVL":   # last ex-date 30 days ago -> projected ~61 days out, past expiry
            snap.ex_dividend, snap.dividend_amount, snap.dividends_per_year = self.today - timedelta(days=30), 1.0, 4
        return snap

    def expirations(self, symbol: str) -> list[str]:
        return [self._near] if symbol == "BOOM" else [self._near, self._exp]

    def fcf_history(self, symbol: str) -> list[float]:
        if symbol == "TRAP":
            return [4.0e8, 9.0e8, 8.0e8]     # FCF more than halved last year
        if symbol == "CCOK":
            raise RateLimited("throttled")   # flag must still come from price alone
        return [9.0e8, 8.5e8, 8.0e8]

    def next_earnings(self, symbol: str, today: date) -> date | None:
        if symbol == "CCOK":
            return None                                  # Yahoo has no date
        if symbol == "EARN":
            return self.today + timedelta(days=20)       # inside the 37-day trade
        if symbol == "SOON":
            return self.today + timedelta(days=40)       # 3 days after the 37-day expiry
        return self.today + timedelta(days=60)           # after expiry

    def chain(self, symbol: str, expiry: str, kind: str) -> pd.DataFrame:
        if kind == PUT:
            frame = pd.DataFrame(
                {
                    "strike": [80.0, 85.0, 90.0, 95.0, 105.0],
                    "bid": [0.55, 0.95, 1.70, 3.10, 7.20],
                    "ask": [0.65, 1.05, 1.80, 3.30, 7.60],
                    "lastPrice": [0.60, 1.00, 1.75, 3.20, 7.40],
                    "volume": [40, 120, 300, 260, 55],
                    "openInterest": [900, 1500, 2400, 1800, 700],
                    "impliedVolatility": [0.42, 0.38, 0.34, 0.31, 0.29],
                }
            )
        else:
            # Uniform IV keeps the expected deltas hand-checkable in the test below.
            frame = pd.DataFrame(
                {
                    "strike": [95.0, 105.0, 110.0, 112.5, 115.0],
                    "bid": [6.50, 2.95, 1.45, 0.95, 0.62],
                    "ask": [6.80, 3.10, 1.55, 1.05, 0.70],
                    "lastPrice": [6.60, 3.00, 1.50, 1.00, 0.65],
                    "volume": [80, 350, 500, 220, 140],
                    "openInterest": [700, 2100, 3000, 1200, 950],
                    "impliedVolatility": [0.34] * 5,
                }
            )
        if symbol == "NANV":
            frame["volume"] = float("nan")     # untraded today -- real Yahoo payload shape
            frame.loc[0, "openInterest"] = float("nan")
            frame.loc[1, "impliedVolatility"] = float("nan")
        if symbol == "ILLQ":
            frame["openInterest"] = 5          # below the OI floor
            frame["bid"] = 0.0                 # and no live bid
        return frame


def self_test() -> int:
    """Verify the math and the pipeline end to end without touching the network."""
    failures: list[str] = []

    def check(name: str, got: Any, want: Any, tol: float | None = None) -> None:
        ok = abs(float(got) - float(want)) <= tol if tol is not None else got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")
        if not ok:
            failures.append(name)

    print("Black-Scholes:")
    # S=K=100, T=1, r=q=0, sigma=0.20  ->  d1=0.10; put delta = -N(-0.1), call = N(0.1)
    check("ATM put delta", bs_delta(PUT, 100, 100, 1.0, 0.0, 0.0, 0.20), -0.460172, 1e-5)
    check("ATM call delta", bs_delta(CALL, 100, 100, 1.0, 0.0, 0.0, 0.20), 0.539828, 1e-5)
    check(
        "delta parity (call - put = e^-qT)",
        bs_delta(CALL, 103, 97, 0.4, 0.04, 0.03, 0.25) - bs_delta(PUT, 103, 97, 0.4, 0.04, 0.03, 0.25),
        math.exp(-0.03 * 0.4),
        1e-9,
    )
    check("far-OTM put delta ~ 0", bs_delta(PUT, 100, 50, 0.1, 0.0, 0.0, 0.20), 0.0, 1e-3)
    check("far-OTM call delta ~ 0", bs_delta(CALL, 100, 200, 0.1, 0.0, 0.0, 0.20), 0.0, 1e-3)
    check("far-ITM put delta ~ -1", bs_delta(PUT, 100, 200, 0.1, 0.0, 0.0, 0.20), -1.0, 1e-3)
    check("far-ITM call delta ~ 1", bs_delta(CALL, 100, 50, 0.1, 0.0, 0.0, 0.20), 1.0, 1e-3)
    # Put-call parity on price: C - P = S*e^-qT - K*e^-rT
    c = bs_price(CALL, 103, 97, 0.4, 0.04, 0.03, 0.25)
    p = bs_price(PUT, 103, 97, 0.4, 0.04, 0.03, 0.25)
    check("price parity", c - p, 103 * math.exp(-0.03 * 0.4) - 97 * math.exp(-0.04 * 0.4), 1e-9)
    for kind, strike in ((PUT, 95), (CALL, 110)):
        price = bs_price(kind, 100, strike, 40 / 365, 0.042, 0.01, 0.33)
        check(f"{kind} IV round-trip", implied_vol(kind, price, 100, strike, 40 / 365, 0.042, 0.01), 0.33, 1e-4)
    check("unsolvable IV -> NaN", math.isnan(implied_vol(PUT, 0.0, 100, 95, 0.1, 0.04, 0.0)), True)

    print("FCF extraction:")
    cols_q = pd.to_datetime(["2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30", "2025-06-30"])
    quarterly = pd.DataFrame(
        [[300, 280, 260, 240, 220], [-100, -90, -80, -70, -60]],
        index=["Operating Cash Flow", "Capital Expenditure"],
        columns=cols_q,
    )
    annual = pd.DataFrame(
        [[1000, 900], [-350, -300]],
        index=["Total Cash From Operating Activities", "Capital Expenditures"],
        columns=pd.to_datetime(["2025-12-31", "2024-12-31"]),
    )
    value, tag = extract_fcf(annual, quarterly)
    check("TTM FCF (last 4 quarters)", value, (300 + 280 + 260 + 240) - (100 + 90 + 80 + 70))
    check("TTM preferred over FY", tag, "TTM (quarterly)")
    value, tag = extract_fcf(annual, None)
    check("annual fallback", value, 1000 - 350)
    check("legacy labels matched", tag, "FY (annual)")
    check("no data -> NaN", math.isnan(extract_fcf(None, None)[0]), True)
    # Real yfinance 1.7.0 payloads: dividendYield is a percent and must be ignored.
    msft = {"dividendYield": 0.74, "dividendRate": 3.92, "trailingAnnualDividendYield": 0.00687}
    check("sub-1% payer not read as 74%", dividend_yield_from_info(msft, 522.80), 3.92 / 522.80, 1e-9)
    vz = {"dividendYield": 6.18, "dividendRate": 2.83, "trailingAnnualDividendYield": 0.0611}
    check("6% payer from rate / price", dividend_yield_from_info(vz, 46.41), 2.83 / 46.41, 1e-9)
    check("trailing fallback when no rate", dividend_yield_from_info({"trailingAnnualDividendYield": 0.0611}, 46.41), 0.0611, 1e-9)
    check("non-payer -> 0", dividend_yield_from_info({"dividendYield": 0.0, "dividendRate": None}, 230.0), 0.0)

    print("Ex-dividend dates (real yfinance 1.7.0 get_info shapes, 2026-10-09):")
    # KR: declared next ex-date, epoch seconds; quarterly ($1.56 / $0.39).
    kr = {"exDividendDate": 1794787200, "dividendRate": 1.56, "lastDividendValue": 0.39}
    check("epoch exDividendDate -> date", dividend_schedule_from_info(kr), (date(2026, 11, 16), 0.39, 4))
    check("declared future date kept as-is", project_ex_dividend(date(2026, 11, 16), 4, date(2026, 10, 9)),
          (date(2026, 11, 16), False))
    # STZ: Yahoo still shows the last ex-date (Jul 30) -> roll forward one quarter.
    check("past date projected one quarter on", project_ex_dividend(date(2026, 7, 30), 4, date(2026, 10, 9)),
          (date(2026, 10, 29), True))
    check("ex-date today counts as past", project_ex_dividend(date(2026, 10, 9), 4, date(2026, 10, 9)),
          (date(2027, 1, 8), True))
    check("monthly payer from rate / last", dividend_schedule_from_info(
        {"exDividendDate": 1790000000, "dividendRate": 3.0, "lastDividendValue": 0.25})[2], 12)
    check("non-payer has no schedule", dividend_schedule_from_info({"exDividendDate": 1790000000, "dividendRate": None}),
          (None, 0.0, 0))
    check("NaN exDividendDate ignored", dividend_schedule_from_info(
        {"exDividendDate": float("nan"), "dividendRate": 1.0, "lastDividendValue": 0.25})[0], None)
    check("no lastDividendValue -> rate / 4", dividend_schedule_from_info({"dividendRate": 2.0})[1:], (0.5, 4))
    # Early assignment: K=100, 3 days left after ex-date, IV 30%, r 4.2%.
    # ATM time value ~ 0.4 * 100 * 0.30 * sqrt(3/365) ~ $1.09; 5% ITM time value ~ $0.02.
    check("dividend above ATM time value -> HIGH", early_assignment_risk(1.20, 100.0, 3 / 365, 0.042, 0.30), "HIGH")
    check("between ITM and ATM time value -> medium", early_assignment_risk(0.50, 100.0, 3 / 365, 0.042, 0.30), "medium")
    check("long time left after ex-date -> low", early_assignment_risk(0.50, 100.0, 30 / 365, 0.042, 0.30), "low")
    # NaN is truthy: `currentPrice or regularMarketPrice` kept the NaN and the ticker became "no price".
    check("NaN currentPrice falls back", spot_from_info({"currentPrice": float("nan"), "regularMarketPrice": 46.41}), 46.41)
    check("zero price falls back", spot_from_info({"currentPrice": 0, "previousClose": 46.0}), 46.0)
    check("no usable price -> None", spot_from_info({"currentPrice": None}), None)

    print("Expiration choice:")
    today = date(2026, 9, 14)
    exps = ["2026-09-18", "2026-10-16", "2026-10-30", "2026-12-18"]
    base = ScreenConfig(workers=1, max_rows_per_ticker=0)
    base.validate()
    check("picks middle of 30-45 DTE", pick_expiration(exps, base, today), ("2026-10-16", 32))
    check("nothing in window -> None", pick_expiration(["2026-09-18"], base, today), None)
    # Live case that motivated this (2026-10-08): the Nov 13 weekly sits closer to the
    # window midpoint, but the Nov 20 monthly is where VZ/CVX open interest actually is.
    live = ["2026-10-16", "2026-11-06", "2026-11-13", "2026-11-20", "2026-11-27", "2026-12-18"]
    check("monthly preferred over closer weekly", pick_expiration(live, base, date(2026, 10, 8)), ("2026-11-20", 43))
    nearest = ScreenConfig(expiry_pref="nearest")
    check("--expiry nearest keeps the weekly", pick_expiration(live, nearest, date(2026, 10, 8)), ("2026-11-13", 36))
    check("no monthly in window -> nearest fallback",
          pick_expiration(["2026-11-06", "2026-11-13"], base, date(2026, 10, 8)), ("2026-11-13", 36))
    check("3rd Friday is monthly", is_monthly_expiry(date(2026, 11, 20)), True)
    check("4th Friday is not", is_monthly_expiry(date(2026, 11, 27)), False)
    # 2025-04-18 was both the third Friday and Good Friday; April monthlies expired Thu 04-17.
    check("holiday Thursday counts when Friday unlisted",
          is_monthly_expiry(date(2025, 4, 17), {date(2025, 4, 17)}), True)
    check("plain Thursday is not monthly",
          is_monthly_expiry(date(2025, 4, 17), {date(2025, 4, 17), date(2025, 4, 18)}), False)

    print("Config validation:")
    for label, kwargs in (
        ("positive put band rejected", {"put_delta_band": (0.15, 0.30)}),
        ("negative call band rejected", {"call_delta_band": (-0.30, -0.15)}),
        ("inverted call band rejected", {"call_delta_band": (0.30, 0.15)}),
        ("bad mode rejected", {"mode": "straddle"}),
    ):
        try:
            ScreenConfig(**kwargs).validate()  # type: ignore[arg-type]
            check(label, "accepted", "ValueError")
        except ValueError:
            check(label, True, True)

    print("Rerun command:")
    check("every config field has a CLI flag",
          sorted(set(vars(ScreenConfig())) - set(_CONFIG_FLAGS)), [])
    check("defaults add no flags", config_flags(ScreenConfig()), [])
    # The INCOMPLETE rerun once carried only --mode, so a --min-fcf-yield 0 run reran at 6%.
    custom = ScreenConfig(mode="both", min_fcf_yield=0.0, dte_min=25, dte_max=50, put_delta_band=(-0.35, -0.20),
                          call_delta_band=(0.20, 0.35), risk_free_rate=0.039, min_open_interest=50, min_volume=5,
                          max_spread_pct=20.0, min_bid=0.10, min_price=10.0, max_price=400.0, premium_basis="bid",
                          max_rows_per_ticker=0, workers=2, request_pause=0.5, expiry_pref="nearest",
                          include_earnings=True)
    rerun = config_flags(custom) + ["--tickers", "AAA"]
    check("rerun reproduces every setting", config_from_args(build_parser().parse_args(rerun)), custom)
    check("rerun keeps --min-fcf-yield 0", "--min-fcf-yield" in rerun, True)

    print("Rate limiting (fake yfinance that throttles on cue):")

    class YFRateLimitError(Exception):  # same class name yfinance raises
        pass

    class FakeClock:
        def __init__(self) -> None:
            self.now, self.slept = 0.0, []

        def sleep(self, seconds: float) -> None:
            self.slept.append(seconds)
            self.now += seconds

    def fake_yf(throttle_calls: int, empty_cashflow_calls: int = 0):
        state = {"calls": 0, "empty": empty_cashflow_calls, "annual_fetched": 0}
        q_cols = pd.to_datetime(["2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30"])
        quarterly = pd.DataFrame([[300.0] * 4, [-100.0] * 4], index=["Operating Cash Flow", "Capital Expenditure"], columns=q_cols)

        class Ticker:
            def __init__(self, symbol: str) -> None:
                self.symbol = symbol

            def _gate(self) -> None:
                state["calls"] += 1
                if state["calls"] <= throttle_calls:
                    raise YFRateLimitError("Too Many Requests. Rate limited. Try after a while.")

            def get_info(self):
                self._gate()
                return {"currentPrice": 50.0, "marketCap": 10_000.0, "dividendRate": 1.0}

            @property
            def quarterly_cashflow(self):
                if state["empty"] > 0:  # yfinance's silent-throttle shape: empty, no exception
                    state["empty"] -= 1
                    return pd.DataFrame()
                return quarterly

            @property
            def cashflow(self):
                state["annual_fetched"] += 1
                return pd.DataFrame()

            @property
            def options(self):
                return ()

        return type("FakeYF", (), {"Ticker": Ticker}), state

    module, state = fake_yf(throttle_calls=2)
    clock = FakeClock()
    src = YFinanceSource(yf_module=module, sleep=clock.sleep, clock=lambda: clock.now)
    snap = src.snapshot("THRT")
    check("recovers after transient throttle", snap.spot, 50.0)
    check("throttle triggered shared cooldown", src.throttle_events, 2)
    check("cooldown escalates 30s -> 60s", [s for s in clock.slept if s >= 30], [30.0, 60.0])
    check("quarterly TTM used, annual never fetched", (snap.fcf_source, state["annual_fetched"]), ("TTM (quarterly)", 0))

    module, state = fake_yf(throttle_calls=0, empty_cashflow_calls=2)
    clock = FakeClock()
    snap = YFinanceSource(yf_module=module, sleep=clock.sleep, clock=lambda: clock.now).snapshot("EMPT")
    check("silent empty cash flow is retried", snap.free_cash_flow, 4 * 200.0)

    module, _ = fake_yf(throttle_calls=10**6)
    clock = FakeClock()
    src = YFinanceSource(yf_module=module, sleep=clock.sleep, clock=lambda: clock.now)
    result = screen_ticker(src, "DEAD", ScreenConfig(), date(2026, 10, 8))
    check("persistent throttle reported as RATE-LIMITED", result.skips, [RATE_LIMITED])
    check("...not mislabelled as 'no price'", any("no price" in s for s in result.skips), False)
    screen_ticker(src, "DEAD2", ScreenConfig(), date(2026, 10, 8))  # next ticker inherits the pending pause
    check("next ticker waits out pending pause", 240.0 in clock.slept, True)
    check("cooldown capped at max", max(clock.slept), 240.0)

    # Live failure on 2026-10-08: right after a throttle, TMO/TMUS cash flow came back
    # EMPTY with no exception and was reported as "no cash-flow data".
    module, _ = fake_yf(throttle_calls=1, empty_cashflow_calls=10**6)
    clock = FakeClock()
    src = YFinanceSource(yf_module=module, sleep=clock.sleep, clock=lambda: clock.now)
    result = screen_ticker(src, "TMO", ScreenConfig(), date(2026, 10, 8))
    check("empty payload after throttle -> RATE-LIMITED", result.skips, [RATE_LIMITED])

    module, _ = fake_yf(throttle_calls=0, empty_cashflow_calls=10**6)
    clock = FakeClock()
    src = YFinanceSource(yf_module=module, sleep=clock.sleep, clock=lambda: clock.now)
    result = screen_ticker(src, "NODATA", ScreenConfig(), date(2026, 10, 8))
    check("empty with no throttle nearby -> genuine no data", result.skips, ["no cash-flow data"])
    check("...without stalling on cooldowns", max(clock.slept) < 30, True)

    # Retry pass: throttled through all 4 attempts of the main pass, recovers on retry.
    module, _ = fake_yf(throttle_calls=4)
    clock = FakeClock()
    src = YFinanceSource(yf_module=module, sleep=clock.sleep, clock=lambda: clock.now)
    _, skipped = run_screen(src, ["LATE"], ScreenConfig(workers=1), date(2026, 10, 8), verbose=False)
    check("retry pass recovers throttled ticker", skipped, [("LATE", "no listed options")])

    # Live failure 2026-11-18: crumb throttled, get_info blank for 9 of 14 tickers, while
    # history() (chart endpoint, no crumb) still answered. Before the open the 5-minute
    # call is empty, so the last daily close is used; trailing NaN bars are skipped.
    class ChartTicker:
        def __init__(self, intraday, daily):
            self.intraday, self.daily = intraday, daily

        def history(self, period, interval):
            return pd.DataFrame({"Close": self.intraday if interval == "5m" else self.daily})

    charts = {"LIVE": ChartTicker([12.0, 12.4, float("nan")], [11.0]),
              "PRE": ChartTicker([], [10.5, 10.9]), "NONE": ChartTicker([], [])}
    chart_module = type("ChartYF", (), {"Ticker": staticmethod(lambda s: charts[s])})
    clock = FakeClock()
    src = YFinanceSource(yf_module=chart_module, sleep=clock.sleep, clock=lambda: clock.now)
    check("chart price: last finite intraday bar", src.last_price("LIVE"), 12.4)
    check("chart price: daily close before the open", src.last_price("PRE"), 10.9)
    check("chart price: None when Yahoo has no bars", src.last_price("NONE"), None)

    print("Pipeline -- cash-secured puts:")
    put_cfg = ScreenConfig(mode=PUT, workers=1, max_rows_per_ticker=0)
    put_cfg.validate()
    frame, skipped = run_screen(_FakeSource(today), ["RICH", "POOR", "ILLQ", "BOOM", "NOPE"], put_cfg, today, verbose=False)
    reasons = {t: r for t, r in skipped}
    check("only RICH survives", sorted(frame["Ticker"].unique().tolist()), ["RICH"])
    check("strategy tagged CSP", sorted(frame["Strategy"].unique().tolist()), ["CSP"])
    check("POOR fails FCF gate", "FCF yield" in reasons.get("POOR", ""), True)
    check("ILLQ skip names the failing filter", "bid < 0.05" in reasons.get("ILLQ", ""), True)
    check("BOOM fails DTE window", "DTE window" in reasons.get("BOOM", ""), True)
    check("NOPE reports data error", "data error" in reasons.get("NOPE", ""), True)
    check("all put deltas in band", bool(((frame["Delta"] >= -0.30) & (frame["Delta"] <= -0.15)).all()), True)
    check("all puts OTM", bool((frame["Strike"] < frame["Spot"]).all()), True)
    check("FCF yield computed", frame["FCF Yield %"].iloc[0], 9.0, 1e-9)
    row = frame.iloc[0]
    check("put break-even = strike - premium", row["Break-Even"], round(row["Strike"] - row["Premium"], 2), 0.011)
    check("put capital = strike x 100", row["Capital $"], row["Strike"] * 100)
    check("put max = static", row["Max Ann %"], row["Static Ann %"], 1e-9)

    print("Pipeline -- covered calls:")
    call_cfg = ScreenConfig(mode=CALL, workers=1, max_rows_per_ticker=0)
    call_cfg.validate()
    frame, skipped = run_screen(_FakeSource(today), ["CCOK", "POOR", "ILLQ"], call_cfg, today, verbose=False)
    check("only CCOK survives", sorted(frame["Ticker"].unique().tolist()), ["CCOK"])
    check("strategy tagged CC", sorted(frame["Strategy"].unique().tolist()), ["CC"])
    # Spot 100, 37 DTE, IV 0.34, r 4.2%, q 0 -> deltas 0.360 / 0.216 / 0.160 / 0.116
    check("delta band selects 110 & 112.5", sorted(frame["Strike"].tolist()), [110.0, 112.5])
    check("all call deltas in band", bool(((frame["Delta"] >= 0.15) & (frame["Delta"] <= 0.30)).all()), True)
    check("all calls OTM", bool((frame["Strike"] > frame["Spot"]).all()), True)
    row = frame[frame["Strike"] == 110.0].iloc[0]
    check("110 delta hand-check", row["Delta"], 0.2157, 5e-4)
    check("call premium = mid", row["Premium"], 1.50, 1e-9)
    check("call assigned = strike + premium", row["Assigned Price"], 111.50, 1e-9)
    check("call break-even = spot - premium", row["Break-Even"], 98.50, 1e-9)
    check("call capital = spot x 100", row["Capital $"], 10000.0, 1e-9)
    check("call static ann %", row["Static Ann %"], 1.50 / 100 * (365 / 37) * 100, 0.011)
    check("call max ann %", row["Max Ann %"], 11.50 / 100 * (365 / 37) * 100, 0.011)
    check("call max > static", bool(row["Max Ann %"] > row["Static Ann %"]), True)

    print("Pipeline -- ex-dividend inside a covered call:")
    frame, skipped = run_screen(_FakeSource(today), ["DIVC", "DIVL", "CCOK"], ScreenConfig(mode="both", workers=1), today, verbose=False)
    divc_calls = frame[(frame["Ticker"] == "DIVC") & (frame["Strategy"] == "CC")]
    check("DIVC calls still listed (flag, not exclude)", len(divc_calls) > 0, True)
    check("DIVC ex-date shown", set(divc_calls["Ex-Div"]), {(today + timedelta(days=35)).isoformat()})
    check("DIVC dividend shown", set(divc_calls["Div $"]), {1.5})
    # 2 days left after the ex-date at IV 34%: ATM time value ~ 0.4 * K * 0.34 * sqrt(2/365)
    # = $1.11 (K=110) / $1.13 (K=112.5), below the $1.50 dividend -> HIGH.
    check("DIVC early-assignment risk HIGH", set(divc_calls["Ex-Div Risk"]), {"HIGH"})
    divc_puts = frame[(frame["Ticker"] == "DIVC") & (frame["Strategy"] == "CSP")]
    check("puts carry no ex-div risk", set(divc_puts["Ex-Div Risk"]), {""})
    divl_calls = frame[(frame["Ticker"] == "DIVL") & (frame["Strategy"] == "CC")]
    check("projected ex-date after expiry", set(divl_calls["Ex-Div"]), {"after expiry"})
    check("non-payer CC says none", set(frame.loc[(frame["Ticker"] == "CCOK") & (frame["Strategy"] == "CC"), "Ex-Div"]), {"none"})

    print("Pipeline -- NaN-laden chain (Yahoo untraded strikes):")
    frame, skipped = run_screen(_FakeSource(today), ["NANV"], ScreenConfig(mode="both", workers=1), today, verbose=False)
    check("NaN volume/OI/IV does not crash", not frame.empty, True)
    check("NaN volume treated as 0", bool((frame["Volume"] == 0).all()), True)

    print("Earnings:")
    check("past-only calendar -> None", next_earnings_date([date(2026, 8, 27)], date(2026, 10, 8)), None)
    check("mixed date types, earliest upcoming", next_earnings_date(
        [pd.Timestamp("2026-12-02", tz="America/New_York"), datetime(2026, 11, 4, 16, 0), date(2026, 8, 27)],
        date(2026, 10, 8)), date(2026, 11, 4))
    check("report today counts", next_earnings_date([date(2026, 10, 8)], date(2026, 10, 8)), date(2026, 10, 8))
    check("calendar dict parsed", calendar_earnings_dates({"Earnings Date": [date(2026, 10, 14)]}), [date(2026, 10, 14)])
    check("calendar without key", calendar_earnings_dates({"Dividend Date": date(2026, 11, 1)}), [])
    check("calendar of wrong type", calendar_earnings_dates(None), [])

    def earnings_yf(calendar: dict, history_dates: list):
        calls = {"history": 0}

        class Ticker:
            def __init__(self, symbol: str) -> None:
                pass

            @property
            def calendar(self):
                return calendar

            def get_earnings_dates(self, limit: int = 8):
                calls["history"] += 1
                return pd.DataFrame({"EPS Estimate": [0.0] * len(history_dates)},
                                    index=pd.DatetimeIndex(history_dates, tz="America/New_York"))

        return type("FakeYF", (), {"Ticker": Ticker}), calls

    # Live DLTR on 2026-10-08: calendar still showed the Aug 27 report; Dec 2 was in get_earnings_dates.
    module, calls = earnings_yf({"Earnings Date": [date(2026, 8, 27)]}, ["2026-12-02", "2026-08-27"])
    clock = FakeClock()
    found = YFinanceSource(yf_module=module, sleep=clock.sleep, clock=lambda: clock.now).next_earnings("DLTR", date(2026, 10, 8))
    check("stale calendar falls back to earnings dates", found, date(2026, 12, 2))
    module, calls = earnings_yf({"Earnings Date": [date(2026, 10, 14)]}, ["2026-10-14"])
    found = YFinanceSource(yf_module=module, sleep=clock.sleep, clock=lambda: clock.now).next_earnings("BAC", date(2026, 10, 8))
    check("fresh calendar used directly", found, date(2026, 10, 14))
    check("...without the extra request", calls["history"], 0)

    earn_tickers = ["RICH", "EARN", "CCOK"]
    frame, skipped = run_screen(_FakeSource(today), earn_tickers, ScreenConfig(mode="both", workers=1), today, verbose=False)
    reasons = {t: r for t, r in skipped}
    check("reporting name excluded by default", "EARN" in set(frame["Ticker"]), False)
    check("exclusion reason names the date", "earnings 2026-10-04 before" in reasons.get("EARN", ""), True)
    rich = frame[frame["Ticker"] == "RICH"].iloc[0]
    check("post-expiry earnings kept", (rich["Next Earnings"], rich["Spans Earnings"]), ("2026-11-13", "no"))
    ccok = frame[frame["Ticker"] == "CCOK"].iloc[0]
    check("no date -> kept but flagged unknown", (ccok["Next Earnings"], ccok["Spans Earnings"]), ("unknown", "unknown"))
    frame, _ = run_screen(_FakeSource(today), earn_tickers, ScreenConfig(mode="both", workers=1, include_earnings=True), today, verbose=False)
    earn = frame[frame["Ticker"] == "EARN"]
    check("--include-earnings keeps it", earn.empty, False)
    check("...flagged Spans Earnings = YES", set(earn["Spans Earnings"]), {"YES"})
    check("near miss: 3 days after", earnings_soon_after(date(2026, 11, 23), date(2026, 11, 20)), "3 days after expiry")
    check("near miss: 1 day, singular", earnings_soon_after(date(2026, 11, 21), date(2026, 11, 20)), "1 day after expiry")
    check("near miss: day 7 counts", earnings_soon_after(date(2026, 11, 27), date(2026, 11, 20)), "7 days after expiry")
    check("near miss: day 8 doesn't", earnings_soon_after(date(2026, 11, 28), date(2026, 11, 20)), "")
    check("near miss: before expiry is Spans, not this", earnings_soon_after(date(2026, 11, 20), date(2026, 11, 20)), "")
    check("near miss: no date", earnings_soon_after(None, date(2026, 11, 20)), "")
    frame, _ = run_screen(_FakeSource(today), ["SOON", "RICH"], ScreenConfig(mode="put", workers=1), today, verbose=False)
    soon = dict(zip(frame["Ticker"], frame["Earnings Soon After"]))
    check("near-miss name kept and flagged", (soon.get("SOON"), soon.get("RICH")), ("3 days after expiry", ""))

    print("Pipeline -- both legs:")
    both_cfg = ScreenConfig(mode="both", workers=1, max_rows_per_ticker=0)
    both_cfg.validate()
    frame, _ = run_screen(_FakeSource(today), ["CCOK"], both_cfg, today, verbose=False)
    check("both strategies present", sorted(frame["Strategy"].unique().tolist()), ["CC", "CSP"])
    check("one expiration used for both", frame["Expiration"].nunique(), 1)
    check("puts below spot, calls above", bool(
        (frame.loc[frame["Strategy"] == "CSP", "Strike"] < 100).all()
        and (frame.loc[frame["Strategy"] == "CC", "Strike"] > 100).all()
    ), True)
    check("per-ticker cap applies per leg", len(
        run_screen(_FakeSource(today), ["CCOK"], ScreenConfig(mode="both", workers=1, max_rows_per_ticker=1), today, verbose=False)[0]
    ), 2)

    print("Value-trap guard:")
    base = Snapshot("X", 100.0, 1.0e10, 9.0e8, ma200=95.0, high_52w=110.0)
    check("healthy name: no signals", value_trap_signals(base, [9e8, 8e8, 7e8]), [])
    check("below 200-day avg", value_trap_signals(replace(base, ma200=125.0), [9e8, 8e8]), ["20% below 200-day avg"])
    check("small dip under 200-day avg ignored", value_trap_signals(replace(base, ma200=103.0), [9e8, 8e8]), [])
    check("30%+ off 52-week high", value_trap_signals(replace(base, high_52w=150.0), None), ["33% off 52-week high"])
    check("negative FCF year", value_trap_signals(base, [9e8, -1e8, 7e8]), ["negative FCF in a recent year"])
    check("negative FCF older than 3 years ignored", value_trap_signals(base, [9e8, 8e8, 7e8, -1e8]), [])
    check("FCF fell 30%+", value_trap_signals(base, [5e8, 9e8, 8e8]), ["FCF down 44% last year"])
    check("NaN averages are not signals", value_trap_signals(replace(base, ma200=float("nan"), high_52w=float("nan")), []), [])
    # Real Ticker.cashflow shape: newest column first, the oldest year padded with NaN.
    cols = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"])
    annual = pd.DataFrame(
        [[5.0e9, 4.0e9, 3.0e9, float("nan")], [-1.0e9, -1.5e9, -1.0e9, float("nan")]],
        index=["Operating Cash Flow", "Capital Expenditure"], columns=cols,
    )
    check("annual FCF series drops NaN years", annual_fcf_series(annual), [4.0e9, 2.5e9, 2.0e9])
    check("annual FCF series empty frame", annual_fcf_series(pd.DataFrame()), [])
    frame, _ = run_screen(_FakeSource(today), ["TRAP", "RICH", "CCOK"], ScreenConfig(mode="put", workers=1), today, verbose=False)
    flags = dict(zip(frame["Ticker"], frame["Value Trap"]))
    check("trap flagged with reasons", flags.get("TRAP"),
          "29% below 200-day avg; 50% off 52-week high; FCF down 56% last year")
    check("healthy name not flagged", flags.get("RICH"), "no")
    check("FCF fetch throttled: still labelled", flags.get("CCOK"), "no (no annual FCF)")
    frame, skipped = run_screen(_FakeSource(today), ["TRAP", "RICH"], ScreenConfig(mode="put", workers=1, skip_value_traps=True), today, verbose=False)
    check("--skip-value-traps drops the trap", sorted(frame["Ticker"].unique().tolist()), ["RICH"])
    check("dropped trap is in the skip log", any(t == "TRAP" and r.startswith("value trap:") for t, r in skipped), True)
    check("skip flag round-trips to CLI", config_flags(ScreenConfig(skip_value_traps=True)), ["--skip-value-traps"])

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {', '.join(failures)}")
        return 1
    print("All self-tests passed.")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Screen stocks for cash-secured puts and/or covered calls (FCF yield + delta-banded options).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    universe = p.add_mutually_exclusive_group()
    universe.add_argument("--tickers", nargs="+", metavar="SYM", help="explicit symbols to screen")
    universe.add_argument("--file", metavar="PATH", help="file of symbols (whitespace/comma separated)")
    universe.add_argument("--sp500", action="store_true", help="screen the S&P 500 constituents")

    p.add_argument("--mode", choices=(PUT, CALL, "both"), default=PUT,
                   help="put = cash-secured puts, call = covered calls, both = one pass for each")
    p.add_argument("--min-fcf-yield", type=float, default=6.0, metavar="PCT", help="FCF yield floor, percent")
    p.add_argument("--dte", nargs=2, type=int, default=(30, 45), metavar=("MIN", "MAX"), help="days-to-expiry window")
    p.add_argument("--put-delta", "--delta", nargs=2, type=float, default=(-0.30, -0.15),
                   dest="put_delta", metavar=("LOW", "HIGH"), help="put delta band (negative)")
    p.add_argument("--call-delta", nargs=2, type=float, default=(0.15, 0.30),
                   dest="call_delta", metavar=("LOW", "HIGH"), help="call delta band (positive)")
    p.add_argument("--rate", type=float, default=0.042, metavar="R", help="risk-free rate for delta (decimal)")
    p.add_argument("--min-oi", type=int, default=100, metavar="N", help="minimum open interest")
    p.add_argument("--min-volume", type=int, default=0, metavar="N", help="minimum contract volume")
    p.add_argument("--max-spread", type=float, default=15.0, metavar="PCT", help="max bid-ask spread as %% of mid")
    p.add_argument("--min-bid", type=float, default=0.05, metavar="X", help="minimum bid")
    p.add_argument("--min-price", type=float, default=5.0, metavar="X", help="minimum share price")
    p.add_argument("--max-price", type=float, default=float("inf"), metavar="X", help="maximum share price")
    p.add_argument("--expiry", choices=("monthly", "nearest"), default="monthly", dest="expiry_pref",
                   help="monthly = prefer the third-Friday cycle in the DTE window (deepest liquidity); "
                        "nearest = expiry closest to the window's midpoint, weeklies included")
    p.add_argument("--include-earnings", action="store_true",
                   help="keep names reporting earnings before expiration (flagged Spans Earnings = YES)")
    p.add_argument("--skip-value-traps", action="store_true",
                   help="drop names flagged as possible value traps instead of flagging them")
    p.add_argument("--premium-basis", choices=("mid", "bid"), default="mid", help="premium used for break-even")
    p.add_argument("--per-ticker", type=int, default=3, metavar="N", help="max strikes per ticker per leg (0 = all)")
    p.add_argument("--workers", type=int, default=4, metavar="N", help="parallel fetches (keep low; Yahoo rate-limits)")
    p.add_argument("--pause", type=float, default=0.0, metavar="SEC", help="pause before each ticker fetch")

    p.add_argument("--excel", metavar="PATH", help="write a formatted .xlsx workbook")
    p.add_argument("--csv", metavar="PATH", help="write results to CSV")
    p.add_argument("--quiet", action="store_true", help="suppress per-ticker progress on stderr")
    p.add_argument("--self-test", action="store_true", help="run offline logic checks and exit")
    return p


# ScreenConfig field -> CLI flag, so a rerun command can reproduce a run's settings.
# The self-test fails if a ScreenConfig field is missing here.
_CONFIG_FLAGS = {
    "mode": "--mode",
    "min_fcf_yield": "--min-fcf-yield",
    "dte_min": "--dte",
    "dte_max": "--dte",
    "put_delta_band": "--put-delta",
    "call_delta_band": "--call-delta",
    "risk_free_rate": "--rate",
    "min_open_interest": "--min-oi",
    "min_volume": "--min-volume",
    "max_spread_pct": "--max-spread",
    "min_bid": "--min-bid",
    "min_price": "--min-price",
    "max_price": "--max-price",
    "premium_basis": "--premium-basis",
    "max_rows_per_ticker": "--per-ticker",
    "workers": "--workers",
    "request_pause": "--pause",
    "expiry_pref": "--expiry",
    "include_earnings": "--include-earnings",
    "skip_value_traps": "--skip-value-traps",
}


def config_flags(cfg: ScreenConfig) -> list[str]:
    """CLI arguments that reproduce every setting of cfg that differs from the default."""
    default = ScreenConfig()
    out: list[str] = []
    if (cfg.dte_min, cfg.dte_max) != (default.dte_min, default.dte_max):
        out += ["--dte", str(cfg.dte_min), str(cfg.dte_max)]
    for name, flag in _CONFIG_FLAGS.items():
        value = getattr(cfg, name)
        if flag == "--dte" or value == getattr(default, name):
            continue
        if isinstance(value, bool):
            out.append(flag)
        elif isinstance(value, tuple):
            out += [flag, *(str(v) for v in value)]
        else:
            out += [flag, str(value)]
    return out


def config_from_args(args: argparse.Namespace) -> ScreenConfig:
    return ScreenConfig(
        mode=args.mode,
        min_fcf_yield=args.min_fcf_yield,
        dte_min=args.dte[0],
        dte_max=args.dte[1],
        put_delta_band=(min(args.put_delta), max(args.put_delta)),
        call_delta_band=(min(args.call_delta), max(args.call_delta)),
        risk_free_rate=args.rate,
        min_open_interest=args.min_oi,
        min_volume=args.min_volume,
        max_spread_pct=args.max_spread,
        min_bid=args.min_bid,
        min_price=args.min_price,
        max_price=args.max_price,
        premium_basis=args.premium_basis,
        max_rows_per_ticker=args.per_ticker,
        workers=args.workers,
        request_pause=args.pause,
        expiry_pref=args.expiry_pref,
        include_earnings=args.include_earnings,
        skip_value_traps=args.skip_value_traps,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.self_test:
        return self_test()

    if args.sp500:
        try:
            tickers = sp500_tickers()
        except Exception as exc:  # noqa: BLE001
            print(f"Could not fetch the S&P 500 list ({exc}). Pass --tickers or --file instead.", file=sys.stderr)
            return 2
    elif args.file:
        tickers = read_ticker_file(args.file)
    elif args.tickers:
        tickers = list(dict.fromkeys(t.strip().upper() for t in args.tickers))
    else:
        print("Nothing to screen: pass --tickers, --file, or --sp500 (see --help).", file=sys.stderr)
        return 2

    cfg = config_from_args(args)
    try:
        cfg.validate()
    except ValueError as exc:
        print(f"Bad arguments: {exc}", file=sys.stderr)
        return 2

    try:
        source = YFinanceSource()
    except ImportError:
        print("yfinance is not installed. Run: pip install yfinance pandas numpy scipy", file=sys.stderr)
        return 2

    bands = ", ".join(
        f"{kind} delta in [{cfg.delta_band(kind)[0]:+.2f}, {cfg.delta_band(kind)[1]:+.2f}]" for kind in cfg.legs()
    )
    print(f"Screening {len(tickers)} ticker(s) [mode={cfg.mode}]: FCF yield >= {cfg.min_fcf_yield}%, "
          f"{cfg.dte_min}-{cfg.dte_max} DTE, {bands}, "
          f"{'INCLUDING' if cfg.include_earnings else 'excluding'} earnings before expiry", file=sys.stderr)

    frame, skipped = run_screen(source, tickers, cfg, verbose=not args.quiet)

    print()
    if frame.empty:
        print("No candidates passed the screen.")
    else:
        display = frame[[
            "Ticker", "Strategy", "FCF Yield %", "Spot", "Expiration", "DTE", "Next Earnings", "Strike",
            "Bid", "Ask", "Premium", "Break-Even", "Assigned Price", "Cushion %",
            "Delta", "Static Ann %", "Max Ann %", "Open Int", "Ex-Div", "Ex-Div Risk",
        ]]
        with pd.option_context("display.max_rows", None, "display.width", 220):
            print(display.to_string(index=False))
        print(f"\n{len(frame)} candidate contract(s) across {frame['Ticker'].nunique()} ticker(s).")

    if skipped and not args.quiet:
        print(f"\nSkipped {len(skipped)}:")
        for ticker, reason in skipped:
            print(f"  {ticker:<6} {reason}")

    if not frame.empty:
        unknown = sorted(frame.loc[frame["Spans Earnings"] == "unknown", "Ticker"].unique())
        if unknown:
            print(f"\nNOTE: Yahoo had no upcoming earnings date for {', '.join(unknown)} -- "
                  f"check their calendars before trading (flagged 'unknown').", file=sys.stderr)
        risky = sorted(frame.loc[frame["Ex-Div Risk"] == "HIGH", "Ticker"].unique())
        if risky:
            print(f"NOTE: early-assignment risk is HIGH for covered calls on {', '.join(risky)} -- "
                  f"the dividend outweighs the call's time value after the ex-date (Ex-Div Risk).", file=sys.stderr)
        soon = sorted(frame.loc[frame["Earnings Soon After"] != "", "Ticker"].unique())
        if soon:
            print(f"NOTE: {', '.join(soon)} report{'s' if len(soon) == 1 else ''} earnings within {EARNINGS_NEAR_MISS_DAYS} days after expiry "
                  f"(Earnings Soon After) -- rolling would land on the report.", file=sys.stderr)
        if cfg.include_earnings:
            spanning = frame.loc[frame["Spans Earnings"] == "YES", "Ticker"].nunique()
            print(f"NOTE: {spanning} ticker(s) report earnings before expiry (Spans Earnings = YES).", file=sys.stderr)

    throttled = sorted({t for t, reason in skipped if RATE_LIMITED in reason})
    if throttled:
        print(f"\nWARNING: results are INCOMPLETE -- {len(throttled)} ticker(s) were not screened because "
              f"Yahoo kept rate-limiting. Wait a few minutes, then rerun just those with:\n"
              f"  python {sys.argv[0]} {' '.join(config_flags(cfg) + ['--tickers', *throttled])}", file=sys.stderr)

    if args.csv:
        frame.to_csv(args.csv, index=False)
        print(f"\nCSV written to {args.csv}")
    if args.excel:
        try:
            write_excel(frame, args.excel, skipped, cfg)
            print(f"Excel written to {args.excel}")
        except ImportError:
            print("openpyxl is required for --excel (pip install openpyxl)", file=sys.stderr)
            return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
