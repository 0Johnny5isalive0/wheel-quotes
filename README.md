# wheel-quotes

Quote refresh code for a personal options tracker page: `web/marks.py` (stock and option
marks from delayed Yahoo Finance data via yfinance) and the screener library it uses
(`csp_screener.py`). Procedure: `web/REFRESH.md`. Offline tests:

    python3 csp_screener.py --self-test
    python3 web/marks.py --self-test

Mirror of a private repository; not investment advice.
