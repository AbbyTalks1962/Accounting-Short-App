# Equity Screening Lab

A Streamlit educational stock-screening app with a choice between **Long Strategy** and **Short Strategy**. It builds on the original staged-screening project and now uses Yahoo Finance data as its primary data source.

## Strategies

### Long Strategy
1. Retrieves a user-selected number of US-listed companies from the Yahoo Finance screener (up to 1,000).
2. Removes the highest-STA companies using the selected elimination percentage (default 50%). Companies without an available STA are not included in this step because they cannot be ranked reliably.
3. Ranks the remaining companies using: lower trailing P/E, higher Enterprise Yield (EBIT / enterprise value), lower price-to-book, higher GPA, and higher CFOA.
4. Combines the metric ranks using adjustable weights and selects the top percentage (default 15%).
5. Shows data coverage and allows CSV exports.
6. Includes an optional historical price-performance check against SPY.

### Short Strategy
The original staged risk-focused workflow is retained: Stage 1 (STA, SNOA and estimated Altman Z-score), Stage 2 (revenue growth, two-year revenue CAGR and gross margin proxies), Stage 3 (GPA, BTM and CFOA), elimination audit, recommended portfolio, and BUY/SELL recommendation explanations. Existing filters, industry demeaning, ratio weights, charts and downloads remain.

## Data source and limitations

- The company universe is retrieved from Yahoo Finance's screener through the unofficial `yfinance` Python interface. Yahoo's screener allows up to 250 results per request; the app requests additional pages when a larger universe is selected.
- The app fetches company quote information and annual income statement, balance sheet and cash-flow data separately. Yahoo may rate-limit requests, and fields or statement labels are not consistently available for every company.
- Results are cached for up to six hours. Use **Refresh Yahoo data** to clear the app's Yahoo data cache.
- Missing values remain missing; they are not replaced with zero. Each company displays a data-completeness percentage, and the app reports coverage by metric.
- P/E and P/B use Yahoo's trailing valuation fields. Enterprise Yield is calculated as operating income (EBIT) divided by enterprise value. It is a yield, not an EV/EBIT multiple: a higher positive yield indicates more EBIT relative to enterprise value.
- The Z-score is an estimate calculated from available Yahoo statement fields and market capitalization; it is not guaranteed to match the standard Altman Z-score for every company.
- Yahoo Finance access through `yfinance` is unofficial and may change, be delayed, or fail temporarily.

## Historical performance warning

The historical performance check applies today's selected companies and today's available accounting ratios to historical price data. It is **not a point-in-time backtest** and may contain look-ahead and survivorship bias. It is provided as a historical price-performance illustration only. It uses adjusted monthly prices, an equal-weight average of available monthly returns, and SPY as a benchmark. It does not include transaction costs, taxes, or rebalancing costs.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

An internet connection is required. Yahoo Finance may throttle requests, especially when retrieving a large company universe. Start with 50 or 100 companies to check data availability before increasing the universe size.

## Deploy

Upload `app.py`, `requirements.txt`, and `README.md` to the root of the GitHub repository, then deploy `app.py` through Streamlit Community Cloud.

## Educational-use note

Screening results are based on historical accounting and market data. They are not forecasts, guarantees of future performance, or personalized investment advice.
