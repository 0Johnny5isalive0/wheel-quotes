"""Live quotes for the positions tracker: stock prices and option marks for open trades.

    python web/marks.py trades.json marks.json [watchlist.json]

trades.json is the tracker's `trades` collection as JSON: a list of documents,
each either the trade fields themselves or {"id": ..., "data": {...}} (ArtifactData
list output). marks.json is written in the shape the page reads from `marks/latest`:

    {"asOf": ISO time, "stocks": {"KO": 68.1}, "options": {"<trade id>": {"bid", "ask", "mid", "delta", "iv"}},
     "cc": {"KO": {"exDiv", "div", "expiries": [{"expiry", "dte", "calls": [{"strike", "bid", "ask", "mid", "delta", "iv", "oi"}]}]}}}

`cc` is covered call candidates on every ticker in the trades (held shares or an open
put that could be assigned), whether or not it is in the S&P 500 screen: the nearest
expiry at least CC_MIN_DTE days out plus the monthly in the 30-45 day window. The page
compares strikes with the owner's net cost per share, which only it knows.

`watch` is cash-secured put candidates on the optional watchlist (a JSON list of tickers,
or {"tickers": [...]}, from the tracker's `settings/watchlist`): {"SOFI": {"expiries":
[{"expiry", "dte", "puts": [{"strike", "bid", "ask", "mid", "delta", "iv", "oi"}]}]}}, same
expiries as the covered calls, strikes WATCH_STRIKE_RANGE of spot. Watchlist tickers also
get `stocks` and `earnings` entries.

`names` is each quoted ticker's company name from Yahoo, with suffixes like "Inc." and
"Corporation" trimmed, shown in small type next to the ticker on the page. `sectors` is Yahoo's sector name
("Financial Services", "Consumer Cyclical", ...); the page maps it to its own sector list.

`earnings` is the next earnings date per ticker ("YYYY-MM-DD", or null when Yahoo has
none), from YFinanceSource.next_earnings like the screener's earnings filter.

`rolls` is roll candidates for each open option that is in the money or has
ROLL_DTE days or fewer left: {"<trade id>": [{"expiry", "dte", "options": [{"strike",
"bid", "ask", "mid", "delta"}]}]}. Same right, later expiries, strikes from the current
one outward (puts down, calls up). The page nets each against the cost to buy back.

All network access goes through YFinanceSource (CLAUDE.md, Rule 2). A ticker or
contract Yahoo can't quote is left out and listed on stderr; the page shows it as
"no quote" rather than a wrong number.

Yahoo throttling (crumb 429 / "Invalid Crumb", often right after the morning scan):
  1. A ticker whose quote (get_info) fails is priced from the chart endpoint
     (YFinanceSource.last_price, no crumb) and listed in `quality.chart`.
  2. Tickers and contracts still missing get one more try after Yahoo goes quiet.
  3. With --prev <current marks/latest as JSON>, whatever is still missing is kept
     from the previous doc instead of blanked, and cc / watch / rolls / earnings /
     names / sectors fall back the same way. `prev` may be just {asOf, stocks,
     options, fetched}. `fetched` gives every price its real fetch time
     ({"stocks": {"AAL": iso}, "options": {"<trade id>": iso}}), so the page can flag
     a carried-over number as old; `quality` counts fresh, chart-priced and kept.
  4. If not one stock price came back, nothing is written and the exit code is 3:
     a blank doc would wipe the prices on the owner's phone.

    python web/marks.py trades.json marks.json [watchlist.json] [--prev prev.json]
    python web/marks.py --self-test
"""
from __future__ import annotations

import json
import math
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csp_screener import (  # noqa: E402
    CALL, PUT, ScreenConfig, YFinanceSource, _num, bs_delta, dividend_schedule_from_info,
    dividend_yield_from_info, is_monthly_expiry, pick_expiration, project_ex_dividend, spot_from_info,
)

RISK_FREE = 0.042
CC_MIN_DTE = 10            # skip calls expiring before a put assignment this week settles
CC_STRIKE_RANGE = (0.85, 1.6)  # strikes considered, as a multiple of spot (wide: assigned shares often sit well below cost)
CC_FAR_DTE = (55, 100)    # third covered call expiry window, in days
CC_MAX_STRIKES = 16        # per expiry, nearest to spot first
WATCH_STRIKE_RANGE = (0.7, 1.02)  # put strikes considered, as a multiple of spot
WATCH_MAX_STRIKES = 10
ROLL_DTE = 14              # suggest rolls this close to expiry, or any time in the money
ROLL_WINDOW = (5, 50)      # new expiry: days after the current one
ROLL_STRIKE_RANGE = 0.15   # puts roll down / calls roll up by at most this fraction
ROLL_MAX_STRIKES = 6


def load_trades(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("documents") or raw.get("docs") or raw.get("items") or list(raw.values())
    out = []
    for item in raw:
        body = item.get("data") if isinstance(item.get("data"), dict) else item
        tid = item.get("id") or item.get("doc_id") or str(item.get("path", "")).split("/")[-1]
        out.append({**body, "_id": tid})
    return out


def finite(x: float) -> float | None:
    return round(x, 4) if isinstance(x, (int, float)) and math.isfinite(x) else None


def cc_expiries(listed: list[str], today: date) -> list[tuple[str, int]]:
    """Nearest expiry >= CC_MIN_DTE days out, the 30-45 DTE monthly the screener uses, and one 55-100 DTE."""
    picks: dict[str, int] = {}
    later = sorted((raw, (date.fromisoformat(raw) - today).days) for raw in listed
                   if (date.fromisoformat(raw) - today).days >= CC_MIN_DTE)
    if later:
        picks[later[0][0]] = later[0][1]
    monthly = pick_expiration(listed, ScreenConfig(), today)
    if monthly:
        picks[monthly[0]] = monthly[1]
    # One further out: more premium on far strikes, for shares sitting below cost.
    far = [x for x in later if CC_FAR_DTE[0] <= x[1] <= CC_FAR_DTE[1]]
    if far:
        picks[far[0][0]] = far[0][1]
    return sorted(picks.items())


def cc_candidates(src: YFinanceSource, sym: str, spot: float, q: float, today: date,
                  kind: str = CALL, strike_range=CC_STRIKE_RANGE, max_strikes: int = CC_MAX_STRIKES) -> list[dict]:
    """Calls (covered call ideas) or, with kind=PUT, puts (watchlist ideas) near spot."""
    out = []
    for expiry, dte in cc_expiries(src.expirations(sym), today):
        chain = src.chain(sym, expiry, kind)
        lo, hi = spot * strike_range[0], spot * strike_range[1]
        rows = []
        for _, r in chain.iterrows():
            k = _num(r, "strike")
            bid, ask = _num(r, "bid"), _num(r, "ask")
            if not (lo <= k <= hi) or bid < 0.05 or ask <= 0:
                continue
            iv = _num(r, "impliedVolatility", float("nan"))
            delta = bs_delta(kind, spot, k, dte / 365, RISK_FREE, q, iv) if 0.01 < iv < 5 else float("nan")
            rows.append({"strike": k, "bid": finite(bid), "ask": finite(ask), "mid": finite((bid + ask) / 2),
                         "delta": finite(delta), "iv": finite(iv), "oi": int(_num(r, "openInterest"))})
        rows.sort(key=lambda x: abs(x["strike"] - spot))
        key = "calls" if kind == CALL else "puts"
        out.append({"expiry": expiry, "dte": dte, key: sorted(rows[:max_strikes], key=lambda x: x["strike"])})
    return out


def roll_expiries(listed: list[str], current: date) -> list[tuple[str, date]]:
    """The first expiry in the roll window plus monthlies in it, at most three."""
    days = sorted(date.fromisoformat(raw) for raw in listed)
    window = [d for d in days if ROLL_WINDOW[0] <= (d - current).days <= ROLL_WINDOW[1]]
    listed_set = set(days)
    picks = window[:1] + [d for d in window[1:] if is_monthly_expiry(d, listed_set)]
    return [(d.isoformat(), d) for d in picks[:3]]


def roll_candidates(src: YFinanceSource, t: dict, spot: float, q: float, today: date) -> list[dict]:
    kind = PUT if t.get("right") == "put" else CALL
    k0 = float(t["strike"])
    lo, hi = (k0 * (1 - ROLL_STRIKE_RANGE), k0) if kind == PUT else (k0, k0 * (1 + ROLL_STRIKE_RANGE))
    out = []
    for expiry, day in roll_expiries(src.expirations(t["ticker"]), date.fromisoformat(t["expiry"])):
        dte = (day - today).days
        rows = []
        for _, r in src.chain(t["ticker"], expiry, kind).iterrows():
            k, bid, ask = _num(r, "strike"), _num(r, "bid"), _num(r, "ask")
            if not (lo - 1e-9 <= k <= hi + 1e-9) or bid < 0.05 or ask <= 0:
                continue
            iv = _num(r, "impliedVolatility", float("nan"))
            delta = bs_delta(kind, spot, k, dte / 365, RISK_FREE, q, iv) if 0.01 < iv < 5 else float("nan")
            rows.append({"strike": k, "bid": finite(bid), "ask": finite(ask), "mid": finite((bid + ask) / 2), "delta": finite(delta)})
        rows.sort(key=lambda x: abs(x["strike"] - k0))
        if rows:
            out.append({"expiry": expiry, "dte": dte, "options": sorted(rows[:ROLL_MAX_STRIKES], key=lambda x: x["strike"])})
    return out


NAME_SUFFIX = re.compile(r"[,\s]+(Inc|Incorporated|Corp|Corporation|Co|Company|Ltd|Limited|plc|PLC|Group|N\.?V|S\.?A|AG|SE|LP|L\.P)\.?$")


def short_name(info: dict) -> str | None:
    """Company name without trailing legal suffixes: "Archer Aviation Inc." -> "Archer Aviation"."""
    name = str(info.get("shortName") or info.get("longName") or "").strip().removesuffix(" (The)")
    for _ in range(3):
        trimmed = NAME_SUFFIX.sub("", name).strip(" ,")
        if trimmed == name:
            break
        name = trimmed
    return name or None


def load_watchlist(path: Path) -> list[str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("data", raw).get("tickers", [])
    out = []
    for t in raw if isinstance(raw, list) else []:
        sym = "".join(c for c in str(t).upper() if c.isalnum() or c in ".-")[:10]
        if sym and sym not in out:
            out.append(sym)
    return out[:25]


EMPTY_EXIT = 3   # nothing quoted: refuse to write (see module docstring)


def merge_previous(marks: dict, prev: dict | None, want_stocks: list[str], want_options: list[str]) -> dict:
    """
    Fill what this run could not fetch from the previous marks doc, never blanking it.

    marks["fetched"] maps every stock and option to the time its number was really
    fetched: this run's asOf when fresh; for one missing now but present in `prev`, the
    value is copied over with prev's own fetched time (else prev's asOf). Every current
    key is written each run, so a routine that merges the doc into the db (rather than
    replacing it) still ends up with correct times. Per-ticker extras (cc, watch, rolls,
    earnings, names, sectors) are copied when this run has none for that key, or only an
    error/empty shell. Only wanted keys are carried, so a closed trade's mark drops out.
    """
    fetched = marks["fetched"] = {section: {key: marks["asOf"] for key in marks.get(section) or {}}
                                  for section in ("stocks", "options")}
    fetched["asOf"] = marks["asOf"]  # lets the page ignore a fetched map left by an older run
    if not prev:
        return marks
    prev_fetched = prev.get("fetched") or {}
    for section, wanted in (("stocks", want_stocks), ("options", want_options)):
        have, old = marks.setdefault(section, {}), prev.get(section) or {}
        for key in wanted:
            if key not in have and key in old:
                have[key] = old[key]
                fetched[section][key] = (prev_fetched.get(section) or {}).get(key) or prev.get("asOf")
    for section in ("cc", "watch", "rolls", "earnings", "names", "sectors"):
        have, old = marks.setdefault(section, {}), prev.get(section) or {}
        wanted = set(want_options) if section == "rolls" else set(want_stocks)
        for key, value in old.items():
            cur = have.get(key)
            thin = not cur if section == "rolls" else (
                cur is None or (isinstance(cur, dict) and (bool(cur.get("error")) or cur.get("expiries") == [])))
            if key in wanted and thin:
                have[key] = value
    return marks


def quote_stocks(src, symbols, cc_tickers, today, stocks, divs, cc, names, sectors, chart, missing):
    """Quote each symbol (get_info, then the chart endpoint); returns the ones with no price at all."""
    failed = []
    for sym in symbols:
        try:
            info = src._call(lambda: src._ticker(sym).get_info(), f"{sym} quote")
            spot = spot_from_info(info)
            if spot is None:
                raise RuntimeError("no price")
        except Exception as exc:  # noqa: BLE001 -- one bad ticker must not drop the rest
            try:
                spot = src.last_price(sym)
            except Exception as exc2:  # noqa: BLE001
                spot, exc = None, f"{exc}; chart: {exc2}"
            if spot is None:
                failed.append(sym)
                missing.append(f"{sym}: {exc}")
                continue
            stocks[sym] = round(spot, 2)
            chart.append(sym)
            divs.setdefault(sym, 0.0)
            if sym in cc_tickers:
                cc.setdefault(sym, {"exDiv": None, "div": None, "expiries": []})
            continue
        stocks[sym] = round(spot, 2)
        if name := short_name(info):
            names[sym] = name
        if info.get("sector"):
            sectors[sym] = str(info["sector"])
        divs[sym] = dividend_yield_from_info(info, spot)
        if sym not in cc_tickers:
            continue
        ex, amount, per_year = dividend_schedule_from_info(info)
        ex, estimated = project_ex_dividend(ex, per_year, today)
        cc[sym] = {"exDiv": (("~" if estimated else "") + ex.isoformat()) if ex else None,
                   "div": finite(amount) if ex else None, "expiries": []}
    return failed


def quote_option(src, t, stocks, divs, today) -> dict:
    sym, kind = t["ticker"], (PUT if t.get("right") == "put" else CALL)
    chain = src.chain(sym, t["expiry"], kind)
    row = chain.loc[(chain["strike"] - float(t["strike"])).abs() < 1e-6]
    if row.empty:
        raise RuntimeError(f"strike {t['strike']} not listed")
    r = row.iloc[0]
    bid, ask, last = _num(r, "bid"), _num(r, "ask"), _num(r, "lastPrice")
    mid = (bid + ask) / 2 if bid > 0 and ask > 0 else (ask or last)
    iv = _num(r, "impliedVolatility", float("nan"))
    dte = (date.fromisoformat(t["expiry"]) - today).days
    delta = float("nan")
    if sym in stocks and 0.01 < iv < 5 and dte >= 0:
        delta = bs_delta(kind, stocks[sym], float(t["strike"]), max(dte, 0.5) / 365, RISK_FREE, divs.get(sym, 0.0), iv)
    return {"bid": finite(bid), "ask": finite(ask), "mid": finite(mid), "delta": finite(delta), "iv": finite(iv)}


def load_prev(path: Path | None) -> dict | None:
    if not path or not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8") or "null")
    if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
        raw = raw["data"]
    return raw if isinstance(raw, dict) else None


def main(argv: list[str]) -> int:
    if argv == ["--self-test"]:
        return self_test()
    prev_path = None
    if "--prev" in argv:
        k = argv.index("--prev")
        prev_path = Path(argv[k + 1]) if k + 1 < len(argv) else None
        argv = argv[:k] + argv[k + 2:]
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    trades = load_trades(Path(argv[0]))
    watchlist = load_watchlist(Path(argv[2])) if len(argv) == 3 and Path(argv[2]).exists() else []
    prev = load_prev(prev_path)
    src = YFinanceSource()
    today = date.today()

    open_opts = [t for t in trades if t.get("type") == "option" and t.get("status") == "open"]
    held: dict[str, float] = {}
    for t in trades:
        if t.get("type") == "stock":
            held[t["ticker"]] = held.get(t["ticker"], 0) + float(t.get("shares") or 0)
    tickers = sorted({t["ticker"] for t in open_opts} | {k for k, v in held.items() if v > 0})
    symbols = sorted(set(tickers) | set(watchlist))

    stocks, divs, missing, cc, names, sectors, chart = {}, {}, [], {}, {}, {}, []
    failed = quote_stocks(src, symbols, set(tickers), today, stocks, divs, cc, names, sectors, chart, missing)

    options, failed_opts = {}, []
    for t in open_opts:
        try:
            options[t["_id"]] = quote_option(src, t, stocks, divs, today)
        except Exception as exc:  # noqa: BLE001
            failed_opts.append(t)
            missing.append(f"{t['ticker']} {t.get('right')} {t.get('strike')} {t.get('expiry')}: {exc}")

    # One more try for whatever failed, once Yahoo has gone quiet (throttling clears in minutes).
    if failed or failed_opts:
        waited = src.wait_until_quiet()
        print(f"retrying {len(failed)} stocks and {len(failed_opts)} options" + (f" after {waited:.0f}s" if waited else ""), file=sys.stderr)
        retry_missing: list[str] = []
        quote_stocks(src, failed, set(tickers), today, stocks, divs, cc, names, sectors, chart, retry_missing)
        for t in failed_opts:
            try:
                options[t["_id"]] = quote_option(src, t, stocks, divs, today)
            except Exception as exc:  # noqa: BLE001
                retry_missing.append(f"{t['ticker']} {t.get('right')} {t.get('strike')} {t.get('expiry')}: {exc}")
        print(f"{len(missing)} errors on the first try", file=sys.stderr)
        missing = retry_missing

    if not stocks:
        print(f"NOT WRITTEN: Yahoo returned no stock prices at all ({len(missing)} errors); keeping the previous marks.", file=sys.stderr)
        for m in missing:
            print("  missing", m, file=sys.stderr)
        return EMPTY_EXIT

    earnings = {}
    for sym in stocks:
        try:
            nxt = src.next_earnings(sym, today)
            earnings[sym] = nxt.isoformat() if nxt else None
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{sym} earnings date: {exc}")

    for sym in cc:
        try:
            # Reach up to what the owner paid (put strikes, share prices) even when the stock has fallen far below it.
            paid = max([float(t.get("strike") or 0) for t in trades if t.get("ticker") == sym and t.get("type") == "option" and t.get("right") == "put"]
                       + [float(t.get("price") or 0) for t in trades if t.get("ticker") == sym and t.get("type") == "stock"] + [0])
            hi = max(CC_STRIKE_RANGE[1], 1.15 * paid / stocks[sym])
            cc[sym]["expiries"] = cc_candidates(src, sym, stocks[sym], divs.get(sym, 0.0), today, strike_range=(CC_STRIKE_RANGE[0], hi))
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{sym} covered calls: {exc}")

    watch = {}
    for sym in watchlist:
        if sym not in stocks:
            watch[sym] = {"expiries": [], "error": "no quote"}
            continue
        try:
            watch[sym] = {"expiries": cc_candidates(src, sym, stocks[sym], divs.get(sym, 0.0), today,
                                                    PUT, WATCH_STRIKE_RANGE, WATCH_MAX_STRIKES)}
        except Exception as exc:  # noqa: BLE001
            watch[sym] = {"expiries": [], "error": "no option quotes"}
            missing.append(f"{sym} watchlist puts: {exc}")

    rolls = {}
    for t in open_opts:
        sym = t["ticker"]
        if sym not in stocks or t["_id"] not in options:
            continue
        spot, dte = stocks[sym], (date.fromisoformat(t["expiry"]) - today).days
        itm = spot < float(t["strike"]) if t.get("right") == "put" else spot > float(t["strike"])
        if not (itm or dte <= ROLL_DTE):
            continue
        try:
            rolls[t["_id"]] = roll_candidates(src, t, spot, divs.get(sym, 0.0), today)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{sym} {t.get('right')} {t.get('strike')} rolls: {exc}")

    fresh_stocks, fresh_options = len(stocks), len(options)
    marks: dict = {"asOf": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stocks": stocks, "options": options, "cc": cc, "rolls": rolls, "earnings": earnings, "watch": watch, "names": names, "sectors": sectors}
    marks = merge_previous(marks, prev, symbols, [t["_id"] for t in open_opts])
    marks["quality"] = {"stocks": len(symbols), "fresh": fresh_stocks, "chart": sorted(chart),
                        "options": len(open_opts), "freshOptions": fresh_options,
                        "keptStocks": len(marks["stocks"]) - fresh_stocks, "keptOptions": len(marks["options"]) - fresh_options,
                        "errors": len(missing)}
    Path(argv[1]).write_text(json.dumps(marks, indent=1), encoding="utf-8")
    print(f"{argv[1]}: {fresh_stocks}/{len(symbols)} stocks ({len(chart)} via chart fallback), {fresh_options}/{len(open_opts)} options quoted, "
          f"kept from previous: {len(marks['stocks']) - fresh_stocks} stocks, {len(marks['options']) - fresh_options} options; "
          f"{sum(len(e['calls']) for v in cc.values() for e in v['expiries'])} covered call candidates, {len(rolls)} positions with roll quotes, {len(watch)} watchlist tickers, {len(missing)} missing")
    for m in missing:
        print("  missing", m, file=sys.stderr)
    return 0


def self_test() -> int:
    """Offline checks for the never-blank rules (no network)."""
    failures = []

    def check(label, got, want):
        ok = got == want
        print(("  PASS  " if ok else "  FAIL  ") + f"{label}: got {got!r}, want {want!r}")
        if not ok:
            failures.append(label)

    prev = {"asOf": "2026-12-08T17:28:57+00:00",
            "stocks": {"AAL": 11.5, "INTC": 54.4, "OLD": 1.0},
            "options": {"t1": {"mid": 0.3}, "t2": {"mid": 1.1}, "gone": {"mid": 9}},
            "fetched": {"stocks": {"INTC": "2026-12-07T20:37:00+00:00"}},
            "cc": {"INTC": {"expiries": [{"expiry": "2027-01-15"}]}, "AAL": {"expiries": [{"expiry": "x"}]}},
            "watch": {"AAL": {"expiries": [{"expiry": "x"}]}},
            "earnings": {"INTC": "2027-01-28"}, "names": {"INTC": "Intel"}, "rolls": {"t2": [{"expiry": "y"}]}}

    # Live 2026-11-18: 5 of 14 stocks came back; the other 9 would have shown "no quote".
    fresh = {"asOf": "2026-12-10T15:00:00+00:00", "stocks": {"AAL": 11.9}, "options": {"t1": {"mid": 0.2}},
             "cc": {}, "watch": {"AAL": {"expiries": [], "error": "no option quotes"}}, "rolls": {}, "earnings": {},
             "names": {}, "sectors": {}}
    out = merge_previous(fresh, prev, ["AAL", "INTC"], ["t1", "t2"])
    check("fresh price wins", out["stocks"]["AAL"], 11.9)
    check("missing price kept from previous", out["stocks"]["INTC"], 54.4)
    check("fetch times: fresh = now, kept = its original fetch time", out["fetched"]["stocks"],
          {"AAL": "2026-12-10T15:00:00+00:00", "INTC": "2026-12-07T20:37:00+00:00"})
    check("missing option kept with previous asOf", out["fetched"]["options"],
          {"t1": "2026-12-10T15:00:00+00:00", "t2": "2026-12-08T17:28:57+00:00"})
    check("fresh option not marked kept", out["options"]["t1"], {"mid": 0.2})
    check("unwanted tickers/closed trades not carried", ("OLD" in out["stocks"], "gone" in out["options"]), (False, False))
    check("errored watch entry replaced by previous", out["watch"]["AAL"], {"expiries": [{"expiry": "x"}]})
    check("cc for kept ticker carried", out["cc"]["INTC"], {"expiries": [{"expiry": "2027-01-15"}]})
    check("earnings and name carried", (out["earnings"].get("INTC"), out["names"].get("INTC")), ("2027-01-28", "Intel"))
    check("rolls for open trade carried", out["rolls"].get("t2"), [{"expiry": "y"}])
    check("no previous doc: nothing kept", merge_previous({"asOf": "t", "stocks": {"A": 1}, "options": {}}, None, ["A", "B"], [])["fetched"],
          {"stocks": {"A": "t"}, "options": {}, "asOf": "t"})

    # Throttled get_info -> chart endpoint price.
    class Src:
        def __init__(self):
            self.calls = []

        def _ticker(self, s):
            return self

        def _call(self, fn, what):
            raise RuntimeError("401 Invalid Crumb")

        def last_price(self, s):
            return {"AAL": 11.73}.get(s)

    stocks, divs, cc, names, sectors, chart, missing = {}, {}, {}, {}, {}, [], []
    failed = quote_stocks(Src(), ["AAL", "ZZZ"], {"AAL"}, date(2026, 12, 10), stocks, divs, cc, names, sectors, chart, missing)
    check("crumb error falls back to chart price", (stocks, chart), ({"AAL": 11.73}, ["AAL"]))
    check("no price anywhere -> listed as failed", failed, ["ZZZ"])
    check("chart-priced holding still gets a cc slot", cc, {"AAL": {"exDiv": None, "div": None, "expiries": []}})

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {', '.join(failures)}")
        return 1
    print("All marks self-tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
