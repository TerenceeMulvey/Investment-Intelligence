import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import logging
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# INPUT VALIDATION
# Every ticker that reaches Yahoo, the watchlist file or the page goes
# through normalize_ticker(), so there is one place that decides what a
# ticker may contain. Yahoo symbols look like AAPL, BRK-B, RY.TO,
# ^GSPC, ES=F, EURUSD=X or BTC-USD.

TICKER_PATTERN = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,19}$")
TICKER_MAX_LENGTH = 20
MAX_PEER_TICKERS = 15          # each peer is a separate Yahoo request
MAX_STARRED = 50               # bounds the watchlist file and sidebar


def normalize_ticker(value):
    """An upper-cased Yahoo symbol, or None if it isn't one."""
    if not isinstance(value, str):
        return None
    ticker = value.strip().upper()
    return ticker if TICKER_PATTERN.fullmatch(ticker) else None


def parse_tickers(text, limit, exclude=None):
    """
    Comma-separated tickers, de-duplicated and capped at `limit`.
    Returns (valid tickers, rejected entries).
    """
    valid, rejected = [], []
    for part in str(text).split(","):
        if not part.strip():
            continue
        ticker = normalize_ticker(part)
        if ticker is None:
            rejected.append(part.strip()[:TICKER_MAX_LENGTH])
        elif ticker != exclude and ticker not in valid:
            valid.append(ticker)
    return valid[:limit], rejected


MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~:$])")


def md_escape(text):
    """
    Third-party text (Yahoo names, descriptions, categories) shown
    literally: Streamlit renders Markdown, so an unescaped name could
    otherwise become a link, a remote image or formatting.
    """
    if text is None:
        return ""
    return MARKDOWN_SPECIAL.sub(r"\\\1", str(text))

# APP CONFIGURATION

st.set_page_config(
    page_title="Investment Intelligence",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Investment Intelligence")
st.caption("Company research, valuation, growth, and portfolio intelligence")

# DATA FUNCTIONS

@st.cache_data(ttl=3600)
def get_stock_data(ticker_symbol):
    stock = yf.Ticker(ticker_symbol)

    info = stock.info
    history = stock.history(period="5y")
    financials = stock.financials
    balance_sheet = stock.balance_sheet
    cashflow = stock.cashflow

    # Forward-looking analyst consensus (may be unavailable for some tickers)
    estimates = {}
    for name in ["revenue_estimate", "growth_estimates"]:
        try:
            estimates[name] = getattr(stock, name)
        except Exception:
            estimates[name] = None

    # Only return plain data (dict / DataFrames). The yf.Ticker object itself
    # can't be pickled, and st.cache_data must pickle everything it returns.
    return info, history, financials, balance_sheet, cashflow, estimates


FUND_QUOTE_TYPES = ("ETF", "MUTUALFUND")

def is_fund(info):
    return safe_value(info, "quoteType") in FUND_QUOTE_TYPES

@st.cache_data(ttl=3600, show_spinner=False)
def get_fund_data(ticker_symbol):
    """
    ETF / mutual fund composition from Yahoo. Every piece is optional:
    equity funds have no bond ratings, bond funds no sector weights.
    """
    try:
        funds = yf.Ticker(ticker_symbol).funds_data
    except Exception:
        return {}

    data = {}
    for name in [
        "top_holdings", "sector_weightings", "asset_classes",
        "fund_operations", "equity_holdings", "bond_holdings",
        "bond_ratings",
    ]:
        try:
            data[name] = getattr(funds, name)
        except Exception:
            data[name] = None
    return data

# Live price: polled separately from the hourly snapshot above so the
# price can tick while the statements and estimates stay cached.
LIVE_REFRESH_OPTIONS = {
    "5 seconds": 5,
    "15 seconds": 15,
    "30 seconds": 30,
    "1 minute": 60,
}
STALE_QUOTE_MINUTES = 5           # older than this = market closed

# Short TTL so the header, sidebar and valuation fragments refreshing
# in the same tick share one request per ticker instead of each hitting
# Yahoo. Every price and day change in the app comes from here so they
# always agree.
@st.cache_data(ttl=5, show_spinner=False)
def get_live_quote(ticker_symbol):
    """
    Yahoo's regular-market price (the official close once the session
    ends, so it includes the closing auction, unlike 1-minute bars),
    the prior session's close, and the time of the last trade.
    Returns (price, previous_close, trade_time) or None.
    """
    try:
        stock = yf.Ticker(ticker_symbol)
        bars = stock.history(period="5d", interval="1d", auto_adjust=False)
        meta = stock.history_metadata or {}
    except Exception:
        return None
    if bars is None or bars.empty:
        return None
    closes = bars["Close"].dropna()
    if closes.empty:
        return None

    price = meta.get("regularMarketPrice")
    price = float(price) if price else float(closes.iloc[-1])

    # Prior close = the daily bar before the latest session's bar
    previous_close = float(closes.iloc[-2]) if len(closes) >= 2 else None

    trade_time = meta.get("regularMarketTime")
    if trade_time is None:
        trade_time = closes.index[-1]
    return price, previous_close, pd.Timestamp(trade_time)

def live_price(ticker_symbol, fallback):
    quote = get_live_quote(ticker_symbol)
    return quote[0] if quote else fallback

def live_fragment(func):
    """Re-run func on the sidebar's refresh interval (or never, if off)."""
    return st.fragment(run_every=refresh_seconds)(func)

def safe_value(data, key, default=None):
    value = data.get(key, default)

    if value is None:
        return default

    if isinstance(value, (int, float, np.integer, np.floating)):
        if pd.isna(value):
            return default

    return value

def format_number(value):
    if value is None or pd.isna(value):
        return "N/A"

    value = float(value)
    sign = "-" if value < 0 else ""
    value = abs(value)

    if value >= 1_000_000_000:
        return f"{sign}${value / 1_000_000_000:,.2f}B"

    if value >= 1_000_000:
        return f"{sign}${value / 1_000_000:,.2f}M"

    return f"{sign}${value:,.2f}"

def format_count(value):
    """Format a plain count (e.g. shares) with B / M, no $ sign."""
    value = float(value)

    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:,.2f}B"

    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"

    return f"{value:,.0f}"

def format_statement_value(row_name, value):
    """Pick the right format for a financial statement row."""
    if value is None or pd.isna(value):
        return "—"

    name = row_name.lower()

    # Share counts, e.g. "Diluted Average Shares", "Share Issued"
    if name.endswith("shares") or name.endswith("shares number") or name == "share issued":
        return f"{format_count(value)} shares"

    # Rates stored as decimals, e.g. "Tax Rate For Calcs" (0.17)
    if name.startswith("tax rate"):
        return f"{float(value):.1%}"

    # Per-share dollar amounts, e.g. "Diluted EPS"
    if name.endswith("eps"):
        value = float(value)
        return f"-${abs(value):,.2f}" if value < 0 else f"${value:,.2f}"

    # Everything else on the statements is a dollar amount
    return format_number(value)

def format_statement(df):
    """Return a display copy of a financial statement with formatted values."""
    formatted = pd.DataFrame(
        {
            column: [
                format_statement_value(row, df.at[row, column])
                for row in df.index
            ]
            for column in df.columns
        },
        index=df.index
    )

    # Show dates as 2025-09-30 instead of 2025-09-30 00:00:00
    formatted.columns = [
        column.strftime("%Y-%m-%d") if hasattr(column, "strftime") else str(column)
        for column in df.columns
    ]

    return formatted

def get_latest_value(df, row_name):
    if df is None or df.empty or row_name not in df.index:
        return None

    values = df.loc[row_name].dropna()

    if values.empty:
        return None

    return float(values.iloc[0])

def get_row_history(df, row_name):
    """Return a row's values oldest -> newest, with blanks removed."""
    if df is None or df.empty or row_name not in df.index:
        return []

    # Yahoo lists the newest year first, so reverse it
    return [float(v) for v in df.loc[row_name].dropna()][::-1]

def calculate_cagr(values):
    """Compound annual growth rate between the first and last value."""
    if len(values) < 2 or values[0] <= 0 or values[-1] <= 0:
        return None

    years = len(values) - 1
    return (values[-1] / values[0]) ** (1 / years) - 1

def clamp(value, low, high):
    return max(low, min(high, value))

# AUTO-CALCULATED DCF ASSUMPTIONS

EQUITY_RISK_PREMIUM = 0.055       # long-run US market premium over Treasuries
DEFAULT_RISK_FREE_RATE = 0.0425   # used if the live Treasury yield is unavailable
DEFAULT_TAX_RATE = 0.21           # US federal corporate rate
DEFAULT_CREDIT_SPREAD = 0.015     # typical investment-grade spread over Treasuries
LONG_RUN_GROWTH = 0.025           # roughly long-run inflation / nominal GDP
PROJECTION_YEARS = 10             # explicit forecast period
HIGH_GROWTH_YEARS = 5             # years at the near-term rate before fading

@st.cache_data(ttl=3600)
def get_risk_free_rate():
    """Live 10-year US Treasury yield (Yahoo symbol ^TNX, quoted in %)."""
    try:
        tnx = yf.Ticker("^TNX").history(period="5d")
        if not tnx.empty:
            return float(tnx["Close"].iloc[-1]) / 100
    except Exception:
        pass

    return DEFAULT_RISK_FREE_RATE

def get_row(df, row_name):
    """A statement row as a Series (newest first), or None."""
    if df is None or df.empty or row_name not in df.index:
        return None
    return df.loc[row_name]

def get_estimate(df, period, column):
    """One cell from a yfinance analyst-estimate table, or None."""
    try:
        value = df.loc[period, column]
    except Exception:
        return None
    if value is None or pd.isna(value):
        return None
    return float(value)

def get_effective_tax_rate(financials):
    """Latest year's reported effective tax rate (raw, unadjusted)."""
    rates = get_row(financials, "Tax Rate For Calcs")
    if rates is None:
        return DEFAULT_TAX_RATE
    rates = rates.dropna()
    if rates.empty:
        return DEFAULT_TAX_RATE
    return float(rates.iloc[0])

def estimate_cost_of_debt(financials, balance_sheet, risk_free_rate):
    """
    Pre-tax cost of debt = latest interest expense / average total debt
    over that year (raw, unadjusted). Falls back to Treasury + a typical
    credit spread only when the data is missing.
    """
    fallback = risk_free_rate + DEFAULT_CREDIT_SPREAD

    interest = get_row(financials, "Interest Expense")
    debt = get_row(balance_sheet, "Total Debt")
    if interest is None or debt is None or pd.isna(interest.iloc[0]):
        return fallback, "Treasury + credit spread (no recent interest data)"

    year_end_debt = debt.dropna().iloc[:2]
    if year_end_debt.empty or year_end_debt.mean() <= 0:
        return fallback, "Treasury + credit spread (no debt data)"

    rate = abs(float(interest.iloc[0])) / float(year_end_debt.mean())
    return rate, "Interest expense / average total debt"

def get_capex_history(cashflow):
    """
    Capital spending by year (positive numbers, newest first), plus a note
    when it was adjusted.

    Companies with a leasing or lending arm (GM Financial, for example)
    buy vehicles to lease out. Yahoo adds those purchases on top of the
    company's own capex line ("Capital Expenditure Reported"), which makes
    free cash flow look deeply negative. For those companies, use the
    company's own capex plus the lease fleet's NET growth: purchases
    minus proceeds from vehicles coming off lease.
    """
    total = get_row(cashflow, "Capital Expenditure")
    own = get_row(cashflow, "Capital Expenditure Reported")
    disposals = get_row(cashflow, "Sale Of PPE")

    if total is None:
        return None, None

    capex = total.abs().copy()
    adjusted = False

    if own is not None:
        for date in capex.index:
            if pd.isna(capex[date]) or date not in own.index or pd.isna(own[date]):
                continue
            own_capex = abs(float(own[date]))
            other = float(capex[date]) - own_capex
            # Ignore rounding-sized differences
            if other <= 0.05 * own_capex:
                continue
            proceeds = 0.0
            if disposals is not None and date in disposals.index and not pd.isna(disposals[date]):
                proceeds = abs(float(disposals[date]))
            capex[date] = own_capex + max(other - proceeds, 0.0)
            adjusted = True

    note = (
        "Capex was adjusted: this company's reported capital spending "
        "includes assets bought for a leasing or lending business. Its "
        "own capex is used, plus only the net growth of that lease fleet "
        "(purchases minus proceeds from assets coming off lease)."
        if adjusted else None
    )
    return capex, note

def calculate_fcff_history(cashflow, financials, balance_sheet, tax_rate, cost_of_debt):
    """
    Unlevered free cash flow (FCFF) by year, newest first:
        operating cash flow - capex + interest x (1 - tax rate)
    Operating cash flow already has interest paid taken out, so the
    after-tax interest is added back to get cash available to *all*
    capital providers - the cash flow that matches a WACC discount rate.
    Missing interest is estimated as cost of debt x total debt.
    """
    ocf = get_row(cashflow, "Operating Cash Flow")
    capex, _ = get_capex_history(cashflow)

    if ocf is None:
        return None

    reported_fcf = get_row(cashflow, "Free Cash Flow")
    interest = get_row(financials, "Interest Expense")
    debt = get_row(balance_sheet, "Total Debt")

    def has(series, date):
        return series is not None and date in series.index and not pd.isna(series[date])

    fcff = {}
    for date in ocf.index:
        if pd.isna(ocf[date]):
            continue

        if has(capex, date):
            levered = float(ocf[date]) - abs(float(capex[date]))
        elif has(reported_fcf, date):
            levered = float(reported_fcf[date])
        else:
            continue

        if has(interest, date):
            year_interest = abs(float(interest[date]))
        elif has(debt, date):
            year_interest = cost_of_debt * float(debt[date])
        else:
            year_interest = 0.0

        fcff[date] = levered + year_interest * (1 - tax_rate)

    if not fcff:
        return None

    return pd.Series(fcff).sort_index(ascending=False)

def latest_fcff(fcff_history):
    """Starting cash flow for the DCF: the latest year's FCFF (raw)."""
    return float(fcff_history.iloc[0]), "Latest year FCFF"

def estimate_fcf_growth(fcff_history, financials, info, estimates):
    """
    Near-term (years 1-5) growth: median of historical growth and
    forward-looking analyst consensus. The median keeps one odd signal
    from dominating.
    """
    signals = {}

    revenue_cagr = calculate_cagr(get_row_history(financials, "Total Revenue"))
    if revenue_cagr is not None:
        signals["Historical revenue growth (CAGR)"] = revenue_cagr

    if fcff_history is not None:
        fcf_cagr = calculate_cagr([float(v) for v in fcff_history.dropna()][::-1])
        if fcf_cagr is not None:
            signals["Historical FCFF growth (CAGR)"] = fcf_cagr

    revenue_estimate = estimates.get("revenue_estimate")
    growth_estimates = estimates.get("growth_estimates")

    for period, label in [
        ("0y", "Analyst revenue growth, this fiscal year"),
        ("+1y", "Analyst revenue growth, next fiscal year"),
    ]:
        value = get_estimate(revenue_estimate, period, "growth")
        if value is not None:
            signals[label] = value

    long_term = get_estimate(growth_estimates, "LTG", "stockTrend")
    if long_term is not None:
        signals["Analyst long-term EPS growth"] = long_term

    # Only fall back to the noisy latest-quarter figure if nothing else exists
    if not any(label.startswith("Analyst") for label in signals):
        recent = safe_value(info, "revenueGrowth")
        if recent is not None:
            signals["Latest quarter revenue growth (YoY)"] = float(recent)

    if not signals:
        return 0.05, signals

    return float(np.median(list(signals.values()))), signals

def estimate_discount_rate(info, financials, balance_sheet, risk_free_rate):
    """Weighted average cost of capital (WACC) using CAPM for equity."""
    raw_beta = safe_value(info, "beta")
    # Raw beta as reported; 1.0 (the market) only if it's missing
    beta = float(raw_beta) if raw_beta is not None else 1.0

    cost_of_equity = risk_free_rate + beta * EQUITY_RISK_PREMIUM

    market_cap = safe_value(info, "marketCap", 0) or 0
    total_debt = safe_value(info, "totalDebt", 0) or 0

    tax_rate = get_effective_tax_rate(financials)
    cost_of_debt, cost_of_debt_method = estimate_cost_of_debt(
        financials, balance_sheet, risk_free_rate
    )
    after_tax_cost_of_debt = cost_of_debt * (1 - tax_rate)

    total_capital = market_cap + total_debt
    if total_capital > 0:
        equity_weight = market_cap / total_capital
        debt_weight = total_debt / total_capital
        wacc = (
            equity_weight * cost_of_equity
            + debt_weight * after_tax_cost_of_debt
        )
    else:
        equity_weight, debt_weight = 1.0, 0.0
        wacc = cost_of_equity

    details = {
        "Risk-free rate (10Y Treasury)": risk_free_rate,
        "Beta (5Y monthly)": float(raw_beta) if raw_beta is not None else None,
        "Cost of equity": cost_of_equity,
        "Pre-tax cost of debt": cost_of_debt,
        "Effective tax rate (latest year)": tax_rate,
        "After-tax cost of debt": after_tax_cost_of_debt,
        "Equity weight": equity_weight,
        "Debt weight": debt_weight,
    }

    return wacc, details, cost_of_debt_method

def estimate_terminal_growth(
    info, financials, balance_sheet, cashflow, tax_rate,
    risk_free_rate, is_financial, return_on_equity
):
    """
    Company-specific terminal growth from fundamentals: a business can
    only grow forever as fast as it reinvests at its return on capital.

        Operating companies:  g = reinvestment rate x ROIC
            NOPAT             = EBIT x (1 - tax rate)
            Reinvestment      = capex - D&A + increase in working capital
            Reinvestment rate = reinvestment / NOPAT
            ROIC              = NOPAT / average invested capital

        Banks and insurers:   g = ROE x retention ratio (1 - payout ratio)

    Ceiling: the risk-free rate. Growth forever above the economy's
    nominal growth (which the long-term Treasury yield tracks) would
    mean the company eventually becomes the whole economy.

    Returns (growth, details, method).
    """
    fallback = min(LONG_RUN_GROWTH, risk_free_rate)
    details = {}

    if is_financial:
        payout = safe_value(info, "payoutRatio")
        if return_on_equity is None or payout is None:
            return fallback, details, (
                "Long-run inflation (no ROE or payout data)"
            )
        retention = 1 - float(payout)
        fundamental = float(return_on_equity) * retention
        details = {
            "Return on equity": float(return_on_equity),
            "Payout ratio": float(payout),
            "Retention ratio (1 - payout)": retention,
            "Fundamental growth (ROE x retention)": fundamental,
        }
    else:
        ebit = get_latest_value(financials, "EBIT")
        if ebit is None:
            ebit = get_latest_value(financials, "Operating Income")
        invested = get_row(balance_sheet, "Invested Capital")
        dep = get_latest_value(cashflow, "Depreciation And Amortization")
        capex, _ = get_capex_history(cashflow)
        capex = capex.dropna() if capex is not None else None

        if (
            ebit is None or invested is None or dep is None
            or capex is None or capex.empty
        ):
            return fallback, details, (
                "Long-run inflation (missing EBIT, invested capital, "
                "capex, or D&A data)"
            )

        nopat = ebit * (1 - tax_rate)
        if nopat <= 0:
            return fallback, details, (
                "Long-run inflation (operating loss, so reinvestment "
                "rate x ROIC is undefined)"
            )

        recent_capital = invested.dropna().iloc[:2]
        if recent_capital.empty or recent_capital.mean() <= 0:
            return fallback, details, (
                "Long-run inflation (no invested capital data)"
            )

        # Cash-flow statement shows a working-capital build as negative
        wc_change = get_latest_value(cashflow, "Change In Working Capital") or 0.0
        reinvestment = float(capex.iloc[0]) - dep - wc_change

        roic = nopat / float(recent_capital.mean())
        reinvestment_rate = reinvestment / nopat
        fundamental = reinvestment_rate * roic
        details = {
            "NOPAT (EBIT x (1 - tax))": nopat,
            "Reinvestment (capex - D&A + working capital)": reinvestment,
            "Reinvestment rate": reinvestment_rate,
            "ROIC": roic,
            "Fundamental growth (reinvestment rate x ROIC)": fundamental,
        }

    details["Ceiling: risk-free rate"] = risk_free_rate
    if fundamental > risk_free_rate:
        return risk_free_rate, details, (
            "Fundamental growth exceeds the economy's long-run growth, "
            "so it is capped at the risk-free rate"
        )
    return fundamental, details, "Fundamental growth"

def get_total_shares(info, financials):
    """
    Shares across all share classes. Yahoo's sharesOutstanding counts only
    the quoted class for dual-class companies (e.g. GOOGL), so prefer
    impliedSharesOutstanding.
    """
    for key in ["impliedSharesOutstanding", "sharesOutstanding"]:
        value = safe_value(info, key)
        if value:
            return float(value)

    return get_latest_value(financials, "Diluted Average Shares")

def get_non_equity_claims(info, balance_sheet):
    """
    Everything that sits ahead of common shareholders:
    debt - cash + minority interest + preferred stock.
    """
    total_debt = safe_value(info, "totalDebt", 0) or 0
    cash = safe_value(info, "totalCash", 0) or 0
    minority = get_latest_value(balance_sheet, "Minority Interest") or 0
    preferred = get_latest_value(balance_sheet, "Preferred Stock") or 0

    return {
        "Total debt": float(total_debt),
        "Less: cash & investments": -float(cash),
        "Minority interest": float(minority),
        "Preferred stock": float(preferred),
    }

# DCF MODEL

def projection_growth_rates(growth_rate, terminal_growth):
    """
    Years 1-5 at the near-term rate, then a straight-line fade to the
    terminal rate by year 10. Jumping straight from high growth to
    perpetuity growth misstates the terminal value.
    """
    fade_years = PROJECTION_YEARS - HIGH_GROWTH_YEARS
    rates = []
    for year in range(1, PROJECTION_YEARS + 1):
        if year <= HIGH_GROWTH_YEARS:
            rates.append(growth_rate)
        else:
            step = (year - HIGH_GROWTH_YEARS) / fade_years
            rates.append(growth_rate + (terminal_growth - growth_rate) * step)
    return rates

def calculate_dcf(
    free_cash_flow,
    shares_outstanding,
    net_claims,
    growth_rate,
    discount_rate,
    terminal_growth
):
    if free_cash_flow is None or free_cash_flow <= 0:
        return None

    if shares_outstanding is None or shares_outstanding <= 0:
        return None

    if discount_rate <= terminal_growth:
        return None

    growth_rates = projection_growth_rates(growth_rate, terminal_growth)

    projected_cash_flows = []
    current_fcf = free_cash_flow
    for rate in growth_rates:
        current_fcf *= (1 + rate)
        projected_cash_flows.append(current_fcf)

    # Discount projected cash flows
    present_value_cash_flows = sum(
        cash_flow / (1 + discount_rate) ** year
        for year, cash_flow in enumerate(projected_cash_flows, start=1)
    )

    # Terminal value (Gordon growth)
    terminal_value = (
        projected_cash_flows[-1] * (1 + terminal_growth)
        / (discount_rate - terminal_growth)
    )
    present_terminal_value = terminal_value / (
        (1 + discount_rate) ** PROJECTION_YEARS
    )

    # Mid-year convention: cash arrives through the year, not all on
    # the last day, so pull everything forward half a year
    mid_year_factor = (1 + discount_rate) ** 0.5

    enterprise_value = (
        present_value_cash_flows + present_terminal_value
    ) * mid_year_factor

    equity_value = enterprise_value - net_claims

    intrinsic_value_per_share = equity_value / shares_outstanding

    return {
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "intrinsic_value_per_share": intrinsic_value_per_share,
        "projected_cash_flows": projected_cash_flows,
        "growth_rates": growth_rates,
        "terminal_value_share": (
            present_terminal_value * mid_year_factor / enterprise_value
        ),
    }

# FINANCIAL COMPANIES

FINANCIAL_INDUSTRY_KEYWORDS = ["bank", "insurance", "capital markets", "mortgage"]

def is_financial_company(info):
    industry = str(safe_value(info, "industry", "")).lower()
    return any(keyword in industry for keyword in FINANCIAL_INDUSTRY_KEYWORDS)

def residual_income_value(book_value_per_share, roe, cost_of_equity, growth):
    """
    Single-stage residual income model. Shareholders are worth book value
    plus the present value of returns earned above the cost of equity:
        value = BVPS x (ROE - g) / (cost of equity - g)
    """
    return book_value_per_share * (roe - growth) / (cost_of_equity - growth)

# NEGATIVE FCF: EV / GROSS PROFIT RELATIVE VALUATION

MAX_PEERS = 8                     # industry peers pulled for comparison
SHORT_RUNWAY_MONTHS = 18          # below this, expect dilution or new debt
MIN_PEERS = 3                     # usable peer multiples needed for a median
PEER_GAP_LIMIT = 2.0              # warn if peer median is >2x off the company's

@st.cache_data(ttl=86400)
def get_industry_peers(industry_key, exclude_ticker):
    """Largest companies in the same Yahoo industry, as ticker symbols."""
    if not industry_key:
        return []
    try:
        top = yf.Industry(industry_key).top_companies
    except Exception:
        return []
    if top is None or top.empty:
        return []
    return [
        str(symbol).upper() for symbol in top.index
        if str(symbol).upper() != exclude_ticker
    ][:MAX_PEERS]

def get_trailing_gross_profit(info, financials=None):
    """
    Trailing-twelve-month gross profit. Uses Yahoo's TTM figures first so
    the company and its peers are measured the same way, then falls back
    to the latest annual statement.
    """
    gross_profit = safe_value(info, "grossProfits")
    if gross_profit is not None:
        return float(gross_profit)

    margin = safe_value(info, "grossMargins")
    revenue = safe_value(info, "totalRevenue")
    if margin is not None and revenue:
        return float(margin) * float(revenue)

    return get_latest_value(financials, "Gross Profit")

@st.cache_data(ttl=3600)
def get_peer_multiples(peer_tickers):
    """EV/Gross Profit for each peer that has the data."""
    rows = []
    for symbol in peer_tickers:
        try:
            peer_info = yf.Ticker(symbol).info
        except Exception:
            continue

        enterprise_value = safe_value(peer_info, "enterpriseValue")
        gross_profit = get_trailing_gross_profit(peer_info)

        if not enterprise_value or enterprise_value <= 0:
            continue

        rows.append({
            "Ticker": symbol,
            "Company": safe_value(peer_info, "shortName", symbol),
            "Enterprise Value": float(enterprise_value),
            "Gross Margin": safe_value(peer_info, "grossMargins"),
            "Revenue Growth": safe_value(peer_info, "revenueGrowth"),
            # A multiple on a zero or negative base is meaningless
            "EV/Gross Profit": (
                enterprise_value / gross_profit
                if gross_profit and gross_profit > 0 else None
            ),
        })

    return pd.DataFrame(rows)

def get_annual_cash_burn(cashflow):
    """Latest (levered) free cash flow, if it is negative."""
    operating = get_latest_value(cashflow, "Operating Cash Flow")
    capex, _ = get_capex_history(cashflow)
    capex = capex.dropna() if capex is not None else None
    if operating is not None and capex is not None and not capex.empty:
        fcf = operating - float(capex.iloc[0])
    else:
        fcf = get_latest_value(cashflow, "Free Cash Flow")
    if fcf is None or fcf >= 0:
        return None
    return -fcf

def show_ev_multiple_valuation(
    ticker, info, financials, cashflow, market_cap,
    net_claims, shares, current_price
):
    st.warning(
        "This company's free cash flow is negative, so a DCF that "
        "projects today's cash flow forward doesn't work. It is valued "
        "against its industry peers instead, at the peer median "
        "**EV / Gross Profit** multiple. The growth and discount-rate "
        "assumptions above don't apply to this method."
    )

    gross_profit = get_trailing_gross_profit(info, financials)

    if gross_profit is None or gross_profit <= 0:
        st.error(
            "EV / Gross Profit needs positive gross profit, and this "
            "company's is zero, negative, or unreported, so it can't be "
            "valued with this method."
        )
        return

    # ---- Peers ----
    auto_peers = get_industry_peers(
        safe_value(info, "industryKey"), ticker
    )
    peer_input = st.text_input(
        "Peer tickers (comma-separated). Defaults to the largest "
        "companies in the same industry; edit to use closer competitors.",
        value=", ".join(auto_peers),
        key=f"peers_{ticker}",
    )
    peer_list, rejected_peers = parse_tickers(
        peer_input, MAX_PEER_TICKERS, exclude=ticker
    )
    peer_tickers = tuple(peer_list)
    if rejected_peers:
        st.warning(
            "Ignored invalid ticker(s): "
            + ", ".join(md_escape(p) for p in rejected_peers)
        )
    if len(peer_tickers) == MAX_PEER_TICKERS:
        st.caption(f"Using the first {MAX_PEER_TICKERS} peers.")

    if not peer_tickers:
        st.error("Enter at least one peer ticker to compare against.")
        return

    with st.spinner("Loading peer multiples..."):
        peers = get_peer_multiples(peer_tickers)

    valid = (
        peers["EV/Gross Profit"].dropna()
        if not peers.empty else pd.Series(dtype=float)
    )
    if len(valid) < MIN_PEERS:
        usable = (
            ", ".join(peers.loc[valid.index, "Ticker"]) if len(valid) else "none"
        )
        st.error(
            f"Only {len(valid)} of the peers have a usable EV / Gross "
            f"Profit multiple (usable: {usable}). At least {MIN_PEERS} "
            "are needed for a reliable median. Add more comparable "
            "companies to the peer list above."
        )
        return

    # Median, so one richly valued industry leader doesn't skew it
    peer_median = float(valid.median())
    current_ev = (market_cap or 0) + net_claims
    current_multiple = current_ev / gross_profit if market_cap else None

    # If the company trades far from its peers, the peers are probably
    # a different kind of business (e.g. a mature carmaker vs. Tesla)
    if current_multiple:
        gap = peer_median / current_multiple
        if gap > PEER_GAP_LIMIT or gap < 1 / PEER_GAP_LIMIT:
            direction = "above" if gap > 1 else "below"
            st.warning(
                f"**Check the peer list.** The peer median "
                f"({peer_median:.1f}x) is "
                f"{max(gap, 1 / gap):.1f} times {direction} this "
                f"company's own multiple ({current_multiple:.1f}x). A gap "
                "that large usually means the peers aren't comparable "
                "(different growth, margins, or business model), so the "
                "estimate below is unreliable. Replace them with closer "
                "competitors."
            )

    col1, col2, col3 = st.columns(3)
    col1.metric("Company EV/Gross Profit",
                f"{current_multiple:.1f}x" if current_multiple else "N/A")
    col2.metric("Peer Median EV/Gross Profit", f"{peer_median:.1f}x")
    col3.metric("Trailing Gross Profit", format_number(gross_profit))

    implied_ev = peer_median * gross_profit
    implied_equity = implied_ev - net_claims
    intrinsic_value = implied_equity / shares

    st.write(
        f"- Implied enterprise value: {format_number(implied_ev)} "
        f"({peer_median:.1f}x × {format_number(gross_profit)} gross profit)\n"
        f"- Less net debt and other claims: {format_number(net_claims)}\n"
        f"- Implied equity value: {format_number(implied_equity)}"
    )

    if intrinsic_value <= 0:
        st.error(
            "Debt and other claims exceed the implied enterprise value, "
            "so the implied equity value is zero or negative."
        )
    else:
        show_intrinsic_value(intrinsic_value, ticker, current_price)

    # ---- Cash runway: how long until it must raise money ----
    burn = get_annual_cash_burn(cashflow)
    cash = safe_value(info, "totalCash")
    if burn and cash:
        runway_months = float(cash) / burn * 12
        message = (
            f"Cash runway: about **{runway_months:.0f} months** "
            f"({format_number(cash)} cash ÷ {format_number(burn)} "
            "annual cash burn)."
        )
        if runway_months < SHORT_RUNWAY_MONTHS:
            st.error(
                message + " That's short. Expect new shares or debt "
                "soon, which would lower value per share below this "
                "estimate."
            )
        else:
            st.info(message)

    # ---- Peer table ----
    with st.expander("Peer comparison"):
        company_row = pd.DataFrame([{
            "Ticker": f"{ticker} (this company)",
            "Company": safe_value(info, "shortName", ticker),
            "Enterprise Value": current_ev,
            "Gross Margin": safe_value(info, "grossMargins"),
            "Revenue Growth": safe_value(info, "revenueGrowth"),
            "EV/Gross Profit": current_multiple,
        }])
        table = pd.concat([company_row, peers], ignore_index=True)
        display = pd.DataFrame({
            "Ticker": table["Ticker"],
            "Company": table["Company"],
            "Enterprise Value": table["Enterprise Value"].map(format_number),
            "Gross Margin": table["Gross Margin"].map(
                lambda v: f"{v:.1%}" if pd.notna(v) else "N/A"),
            "Revenue Growth": table["Revenue Growth"].map(
                lambda v: f"{v:.1%}" if pd.notna(v) else "N/A"),
            "EV/Gross Profit": table["EV/Gross Profit"].map(
                lambda v: f"{v:.1f}x" if pd.notna(v) else "N/A"),
        })
        st.dataframe(display, hide_index=True, use_container_width=True)
        st.caption(
            "Multiples use trailing-twelve-month figures from Yahoo "
            "Finance. Peers with zero or negative gross profit are left "
            "out of the median."
        )

def show_intrinsic_value(intrinsic_value, ticker, fallback_price):
    """Upside and margin of safety, recomputed against the live price."""
    live_fragment(_render_intrinsic_value)(
        intrinsic_value, ticker, fallback_price
    )

def _render_intrinsic_value(intrinsic_value, ticker, fallback_price):
    current_price = live_price(ticker, fallback_price)
    upside = (intrinsic_value / current_price - 1) * 100

    # Margin of safety = discount of price to value, as a share of value
    margin_of_safety = (
        (intrinsic_value - current_price) / intrinsic_value * 100
        if intrinsic_value > 0 else None
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Estimated Intrinsic Value",
        f"${intrinsic_value:,.2f}"
    )

    col2.metric(
        "Upside / Downside",
        f"{upside:+.2f}%"
    )

    col3.metric(
        "Margin of Safety",
        f"{margin_of_safety:.2f}%"
        if margin_of_safety is not None
        else "N/A"
    )

    if upside > 0:
        st.success(
            "The stock is below this model's "
            "estimated intrinsic value."
        )
    else:
        st.warning(
            "The stock is above this model's "
            "estimated intrinsic value."
        )

# TECHNICAL SIGNALS
# Indicators are computed on the full price history so long windows
# (the 200-day average) are warmed up before the displayed range starts.

# Dark-mode chart colors (validated categorical + reserved status steps)
COLOR_PRICE = "#3987e5"
COLOR_SMA_FAST = "#d95926"
COLOR_SMA_SLOW = "#9085e9"
COLOR_BAND = "#c3c2b7"
COLOR_BENCHMARK = "#c98500"
COLOR_BUY = "#0ca30c"
COLOR_SELL = "#d03b3b"
COLOR_NEUTRAL = "#fab219"
COLOR_MUTED = "#6b6a64"
CHART_SURFACE = "#0e1117"

TRADING_DAYS = 252
BENCHMARK_TICKER = "SPY"

LOOKBACK_OPTIONS = {
    "6M": pd.DateOffset(months=6),
    "1Y": pd.DateOffset(years=1),
    "2Y": pd.DateOffset(years=2),
    "3Y": pd.DateOffset(years=3),
    "5Y": None,
}

SIGNAL_STRATEGIES = {
    "Composite score": (
        "Buys when the combined score of all five indicators rises to "
        "+2 or more, sells when it falls to -2 or less."
    ),
    "Trend (50/200-day cross)": (
        "Golden cross (50-day average crosses above the 200-day) = buy; "
        "death cross = sell. Slow, catches long trends."
    ),
    "Momentum (MACD cross)": (
        "MACD line crossing above its signal line = buy, below = sell. "
        "Faster, more signals, more whipsaws."
    ),
    "Mean reversion (RSI 30/70)": (
        "RSI climbing back above 30 (leaving oversold) = buy; dropping "
        "back below 70 (leaving overbought) = sell."
    ),
    "Bollinger Bands": (
        "Close crossing back above the lower band = buy; back below the "
        "upper band = sell."
    ),
}

COMPOSITE_BUY = 2
COMPOSITE_SELL = -2


@st.cache_data(ttl=3600, show_spinner=False)
def get_benchmark_history(symbol=BENCHMARK_TICKER, period="5y"):
    try:
        return yf.Ticker(symbol).history(period=period)
    except Exception:
        return pd.DataFrame()


def compute_indicators(history):
    df = history[["Open", "High", "Low", "Close", "Volume"]].copy()
    close = df["Close"]

    df["SMA50"] = close.rolling(50).mean()
    df["SMA200"] = close.rolling(200).mean()

    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    df["BB_mid"] = mid
    df["BB_up"] = mid + 2 * std
    df["BB_low"] = mid - 2 * std
    df["BB_pctB"] = (close - df["BB_low"]) / (df["BB_up"] - df["BB_low"])

    # Wilder's RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - 100 / (1 + rs)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    # Per-indicator states: +1 bullish, -1 bearish, 0 neutral
    df["state_trend"] = np.sign(df["SMA50"] - df["SMA200"])
    df["state_price"] = np.sign(close - df["SMA50"])
    df["state_macd"] = np.sign(df["MACD_hist"])
    df["state_rsi"] = np.select(
        [df["RSI"] < 30, df["RSI"] > 70], [1, -1], 0
    )
    df["state_bb"] = np.select(
        [df["BB_pctB"] < 0, df["BB_pctB"] > 1], [1, -1], 0
    )
    df["score"] = df[[
        "state_trend", "state_price", "state_macd", "state_rsi", "state_bb"
    ]].fillna(0).sum(axis=1)
    # No score until the slowest indicator has data
    df.loc[df["SMA200"].isna(), "score"] = np.nan

    return df


def _crosses(series, level=0.0):
    """+1 where series crosses above level, -1 where it crosses below."""
    above = series > level
    prev = above.shift(1)
    valid = series.notna() & series.shift(1).notna()
    up = above & (prev == False) & valid  # noqa: E712
    down = (~above) & (prev == True) & valid  # noqa: E712
    return up.astype(int) - down.astype(int)


def alternate_signals(raw):
    """Keep only buys while flat and sells while long, so markers alternate."""
    out = pd.Series(0, index=raw.index)
    long = False
    for date, sig in raw[raw != 0].items():
        if sig == 1 and not long:
            out[date], long = 1, True
        elif sig == -1 and long:
            out[date], long = -1, False
    return out


def strategy_signals(ind, strategy):
    """Event series: +1 buy, -1 sell, 0 nothing (alternating)."""
    return alternate_signals(_raw_strategy_signals(ind, strategy))


def _raw_strategy_signals(ind, strategy):
    if strategy == "Trend (50/200-day cross)":
        return _crosses(ind["SMA50"] - ind["SMA200"])
    if strategy == "Momentum (MACD cross)":
        return _crosses(ind["MACD_hist"])
    if strategy == "Mean reversion (RSI 30/70)":
        buys = _crosses(ind["RSI"], 30) == 1
        sells = _crosses(ind["RSI"], 70) == -1
        return buys.astype(int) - sells.astype(int)
    if strategy == "Bollinger Bands":
        buys = _crosses(ind["Close"] - ind["BB_low"]) == 1
        sells = _crosses(ind["Close"] - ind["BB_up"]) == -1
        return buys.astype(int) - sells.astype(int)
    # Composite
    buys = _crosses(ind["score"], COMPOSITE_BUY - 0.5) == 1
    sells = _crosses(ind["score"], COMPOSITE_SELL + 0.5) == -1
    return buys.astype(int) - sells.astype(int)


def backtest_signals(close, signals, start):
    """
    Long after a buy, flat after a sell, trading at the next day's
    close (no look-ahead). Position carries in from before `start` so
    the window starts in whatever state the signals had set.
    """
    position = signals.replace(0, np.nan).ffill().clip(lower=0).fillna(0)
    held = position.shift(1).fillna(0)
    returns = close.pct_change().fillna(0)

    window = close.index >= start
    strat_returns = (held * returns)[window]
    hold_returns = returns[window]

    strat_equity = (1 + strat_returns).cumprod()
    hold_equity = (1 + hold_returns).cumprod()

    # Round trips completed inside the window
    trades = []
    entry = None
    for date, sig in signals[window].items():
        if sig == 1 and entry is None:
            entry = close[date]
        elif sig == -1 and entry is not None:
            trades.append(close[date] / entry - 1)
            entry = None

    return {
        "strategy_equity": strat_equity,
        "hold_equity": hold_equity,
        "strategy_return": float(strat_equity.iloc[-1] - 1),
        "hold_return": float(hold_equity.iloc[-1] - 1),
        "time_in_market": float(held[window].mean()),
        "trades": trades,
        "open_position": bool(position.iloc[-1] > 0),
    }


def current_readings(ind):
    """The latest value and reading of each indicator."""
    last = ind.iloc[-1]

    def label(state):
        return {1: "Bullish", -1: "Bearish"}.get(int(state), "Neutral")

    rows = [
        (
            "Trend (50 vs 200-day avg)",
            f"{last['SMA50']:,.2f} vs {last['SMA200']:,.2f}"
            if pd.notna(last["SMA200"]) else "N/A",
            last["state_trend"],
        ),
        (
            "Price vs 50-day avg",
            f"{(last['Close'] / last['SMA50'] - 1):+.1%}"
            if pd.notna(last["SMA50"]) else "N/A",
            last["state_price"],
        ),
        (
            "MACD histogram",
            f"{last['MACD_hist']:+.2f}",
            last["state_macd"],
        ),
        (
            "RSI (14)",
            f"{last['RSI']:.1f}",
            last["state_rsi"],
        ),
        (
            "Bollinger %B",
            f"{last['BB_pctB']:.2f}",
            last["state_bb"],
        ),
    ]
    return pd.DataFrame(
        [
            {
                "Indicator": name,
                "Value": value,
                "Reading": label(state if pd.notna(state) else 0),
                "Score": int(state) if pd.notna(state) else 0,
            }
            for name, value, state in rows
        ]
    )


def signal_verdict(score):
    if score is None or pd.isna(score):
        return "N/A", COLOR_MUTED, "⚪"
    if score >= COMPOSITE_BUY:
        return "BUY", COLOR_BUY, "🟢"
    if score <= COMPOSITE_SELL:
        return "SELL", COLOR_SELL, "🔴"
    return "HOLD", COLOR_NEUTRAL, "🟡"


# QUANTITATIVE ANALYSIS

def to_daily_returns(history):
    close = history["Close"].dropna()
    # Strip time zones so a stock and the benchmark align by date
    close.index = pd.to_datetime(close.index.date)
    return close.pct_change().dropna()


def max_drawdown(returns):
    wealth = (1 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return drawdown


def quant_metrics(returns, bench_returns, risk_free_rate):
    rf_daily = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1
    excess = returns - rf_daily
    years = len(returns) / TRADING_DAYS

    total = float((1 + returns).prod() - 1)
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
    vol = float(returns.std() * np.sqrt(TRADING_DAYS))

    sharpe = (
        float(excess.mean() / returns.std() * np.sqrt(TRADING_DAYS))
        if returns.std() > 0 else np.nan
    )
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    sortino = (
        float(excess.mean() / downside * np.sqrt(TRADING_DAYS))
        if downside > 0 else np.nan
    )

    drawdown = max_drawdown(returns)
    mdd = float(drawdown.min())
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan

    var_95 = float(np.percentile(returns, 5))
    cvar_95 = float(returns[returns <= var_95].mean())

    metrics = {
        "Total return": total,
        "CAGR": cagr,
        "Annualized volatility": vol,
        "Sharpe ratio": sharpe,
        "Sortino ratio": sortino,
        "Max drawdown": mdd,
        "Calmar ratio": calmar,
        "1-day VaR (95%)": var_95,
        "1-day CVaR (95%)": cvar_95,
        "Skewness": float(returns.skew()),
        "Excess kurtosis": float(returns.kurt()),
        "Positive days": float((returns > 0).mean()),
        "Best day": float(returns.max()),
        "Worst day": float(returns.min()),
    }

    # Benchmark-relative statistics on overlapping dates
    joined = pd.concat(
        [returns.rename("stock"), bench_returns.rename("bench")],
        axis=1, join="inner"
    ).dropna()
    if len(joined) > 20:
        s, m = joined["stock"], joined["bench"]
        beta = float(s.cov(m) / m.var())
        alpha = float(
            ((s.mean() - rf_daily) - beta * (m.mean() - rf_daily))
            * TRADING_DAYS
        )
        corr = float(s.corr(m))
        active = s - m
        tracking_error = float(active.std() * np.sqrt(TRADING_DAYS))
        info_ratio = (
            float(active.mean() * TRADING_DAYS / tracking_error)
            if tracking_error > 0 else np.nan
        )
        metrics.update({
            "Beta (vs SPY)": beta,
            "Alpha (annualized)": alpha,
            "Correlation (vs SPY)": corr,
            "R-squared": corr ** 2,
            "Tracking error": tracking_error,
            "Information ratio": info_ratio,
        })

    return metrics, drawdown, joined


def monthly_return_table(returns):
    grouped = (1 + returns).groupby(
        [returns.index.year, returns.index.month]
    ).prod() - 1
    table = grouped.unstack()
    table = table.reindex(columns=range(1, 13))
    table.columns = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    yearly = (1 + returns).groupby(returns.index.year).prod() - 1
    table["Year"] = yearly
    return table


def monte_carlo_paths(start_price, returns, days=TRADING_DAYS,
                      n_paths=2000, seed=42):
    """Geometric Brownian motion from the window's log-return drift/vol."""
    log_returns = np.log1p(returns)
    mu = log_returns.mean()
    sigma = log_returns.std()
    rng = np.random.default_rng(seed)
    shocks = rng.normal(mu, sigma, size=(days, n_paths))
    paths = start_price * np.exp(np.cumsum(shocks, axis=0))
    return np.vstack([np.full(n_paths, start_price), paths])


def dark_layout(fig, height, **kwargs):
    layout = dict(
        template="plotly_dark",
        height=height,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
    )
    layout.update(kwargs)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="#262624")
    fig.update_yaxes(gridcolor="#262624")
    return fig

# SIDEBAR

# STARRED TICKERS
# Persisted to a JSON file beside the app so stars survive restarts.

WATCHLIST_PATH = Path(__file__).with_name("watchlist.json")


def clean_watchlist(entries):
    """Valid, unique tickers only, at most MAX_STARRED."""
    if not isinstance(entries, list):
        return []
    cleaned = []
    for entry in entries:
        ticker = normalize_ticker(entry)
        if ticker and ticker not in cleaned:
            cleaned.append(ticker)
    return cleaned[:MAX_STARRED]


def load_starred():
    # The file is data from disk, so it is validated like user input:
    # a hand-edited or corrupted file can't put arbitrary text on the
    # page or into Yahoo requests
    try:
        data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return clean_watchlist(data)


def save_starred(tickers):
    """
    Write to a temp file and swap it in, so a crash or two sessions
    saving at once can't leave a half-written watchlist.
    """
    payload = json.dumps(clean_watchlist(tickers), indent=2)
    fd, tmp_path = tempfile.mkstemp(
        dir=WATCHLIST_PATH.parent, prefix=".watchlist-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, WATCHLIST_PATH)
    except OSError:
        logger.exception("Could not save the watchlist")
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def toggle_star(ticker):
    ticker = normalize_ticker(ticker)
    if ticker is None:
        return
    starred = st.session_state.starred
    if ticker in starred:
        starred.remove(ticker)
    elif len(starred) < MAX_STARRED:
        starred.append(ticker)
    else:
        st.toast(f"The watchlist holds at most {MAX_STARRED} tickers.")
        return
    save_starred(starred)


def open_ticker(ticker):
    # Runs as a button callback, i.e. before the ticker widget is drawn.
    # The button lives in a fragment, so flag a full-app rerun too.
    ticker = normalize_ticker(ticker)
    if ticker is None:
        return
    st.session_state.ticker = ticker
    st.session_state.open_pending = True


def render_starred(active_ticker=None, active_quote=None):
    """
    Starred list with price and day change. The profile's live header
    passes in its own quote so the open ticker shows exactly the numbers
    the header shows, updated in the same refresh.
    """
    starred_state["drawn"] = True
    st.subheader("⭐ Starred")
    starred = st.session_state.starred
    if not starred:
        st.caption("Click ☆ next to a company name to star it.")
        return

    for starred_ticker in starred:
        if starred_ticker == active_ticker and active_quote:
            quote = active_quote
        else:
            quote = get_live_quote(starred_ticker)
        price = quote[0] if quote else None
        change = (
            (price / quote[1] - 1) * 100
            if quote and quote[1] else None
        )
        label = f"**{starred_ticker}**"
        if price is not None:
            label += f" · ${price:,.2f}"
        if change is not None:
            color = "green" if change >= 0 else "red"
            label += f" · :{color}[{change:+.2f}%]"
        st.button(
            label,
            key=f"open_{starred_ticker}",
            on_click=open_ticker,
            args=(starred_ticker,),
            type=(
                "primary" if starred_ticker == normalize_ticker(
                    st.session_state.ticker
                ) else "secondary"
            ),
            use_container_width=True,
        )


if "starred" not in st.session_state:
    st.session_state.starred = load_starred()
if "ticker" not in st.session_state:
    st.session_state.ticker = "AAPL"
# A full run handles any pending open; only fragment runs need the flag
st.session_state.pop("open_pending", None)
starred_state = {"drawn": False}

st.sidebar.header("Company Analyzer")

raw_ticker = st.sidebar.text_input(
    "Enter stock or ETF ticker",
    key="ticker",
    max_chars=TICKER_MAX_LENGTH,
)
ticker_input = normalize_ticker(raw_ticker) or ""
if raw_ticker.strip() and not ticker_input:
    st.sidebar.error(
        "Tickers can only contain letters, numbers and . - = ^ "
        "(e.g. AAPL, BRK-B, RY.TO, ^GSPC)."
    )

analyze_button = st.sidebar.button(
    "Analyze Company",
    type="primary",
    use_container_width=True
)

st.sidebar.divider()

# Filled by the profile's live header (so both refresh together), or
# statically at the end of the script when no profile is shown
starred_box = st.sidebar.container()

st.sidebar.divider()

live_enabled = st.sidebar.toggle(
    "Live price",
    value=True,
    help="Keep the stock price, market cap, P/E, upside and margin of "
         "safety updating during market hours. Financial statements "
         "and estimates still refresh hourly."
)
refresh_label = st.sidebar.selectbox(
    "Refresh every",
    list(LIVE_REFRESH_OPTIONS),
    index=1,
    disabled=not live_enabled,
)
refresh_seconds = (
    LIVE_REFRESH_OPTIONS[refresh_label] if live_enabled else None
)

st.sidebar.divider()
st.sidebar.caption("Investment Intelligence | Version 0.1")

# MAIN ANALYSIS

if ticker_input:

    try:
        with st.spinner(f"Analyzing {ticker_input}..."):

            (
                info,
                history,
                financials,
                balance_sheet,
                cashflow,
                estimates
            ) = get_stock_data(ticker_input)

        if history.empty:
            st.error("No historical stock data found for this ticker.")
            with starred_box:
                render_starred()
            st.stop()

        company_name = safe_value(
            info, "longName", ticker_input
        )

        # Price from the hourly snapshot; market cap and P/E in `info`
        # were struck at this price, so live values scale from it.
        snapshot_price = safe_value(
            info, "currentPrice"
        )

        if snapshot_price is None and not history.empty:
            snapshot_price = float(history["Close"].iloc[-1])

        current_price = live_price(ticker_input, snapshot_price)
        previous_close = safe_value(
            info, "regularMarketPreviousClose",
            safe_value(info, "previousClose")
        )

        is_etf = is_fund(info)
        fund_data = get_fund_data(ticker_input) if is_etf else {}

        market_cap = safe_value(info, "marketCap")
        trailing_pe = safe_value(info, "trailingPE")
        forward_pe = safe_value(info, "forwardPE")
        price_to_book = safe_value(info, "priceToBook")
        beta = safe_value(info, "beta")
        if beta is None and is_etf:
            # Funds report a 3-year beta instead of the 5-year monthly one
            beta = safe_value(info, "beta3Year")

        # Fund facts (None for companies)
        fund_assets = safe_value(info, "totalAssets")
        fund_yield = safe_value(info, "yield")
        fund_nav = safe_value(info, "navPrice")
        fund_expense = None
        fund_expense_category = None
        operations = fund_data.get("fund_operations")
        if operations is not None and not operations.empty:
            expense_row = "Annual Report Expense Ratio"
            if expense_row in operations.index:
                fund_expense = pd.to_numeric(
                    operations.loc[expense_row].iloc[0], errors="coerce"
                )
                fund_expense_category = pd.to_numeric(
                    operations.loc[expense_row].iloc[-1], errors="coerce"
                )
        if (fund_expense is None or pd.isna(fund_expense)) and is_etf:
            # Yahoo quotes this one in percent (0.09 = 0.09%)
            net_expense = safe_value(info, "netExpenseRatio")
            fund_expense = (
                float(net_expense) / 100 if net_expense is not None else None
            )
        revenue = safe_value(info, "totalRevenue")
        profit_margin = safe_value(info, "profitMargins")
        dividend_rate = safe_value(info, "dividendRate")
        if dividend_rate is not None and current_price:
            dividend_yield = float(dividend_rate) / current_price
        else:
            dividend_yield = safe_value(info, "trailingAnnualDividendYield")

        # Return on equity = net income / AVERAGE shareholders' equity
        # (beginning + end of year), not year-end equity alone
        return_on_equity = None
        net_income = get_row(financials, "Net Income Common Stockholders")
        equity = get_row(balance_sheet, "Stockholders Equity")
        if net_income is not None and equity is not None:
            latest_income = net_income.dropna()
            recent_equity = equity.dropna().iloc[:2]
            if not latest_income.empty and len(recent_equity) == 2 and recent_equity.mean() > 0:
                return_on_equity = float(latest_income.iloc[0]) / float(recent_equity.mean())
        if return_on_equity is None:
            return_on_equity = safe_value(info, "returnOnEquity")

        # Yahoo quotes debt-to-equity in percent (84 = 0.84x)
        debt_to_equity = safe_value(info, "debtToEquity")
        if debt_to_equity is not None:
            debt_to_equity = float(debt_to_equity) / 100

        # Price performance. Yahoo's Close is adjusted for splits and
        # dividends, so these are total returns.
        closes = history["Close"].dropna()
        latest_price = float(closes.iloc[-1])

        total_price_return = (
            (latest_price / float(closes.iloc[0])) - 1
        ) * 100

        # Look up the price on the calendar date one year ago, rather
        # than counting back a fixed number of trading days
        year_return = None
        one_year_ago = closes.index[-1] - pd.DateOffset(years=1)

        if closes.index[0] <= one_year_ago:
            year_ago_price = float(closes.asof(one_year_ago))

            year_return = (
                (latest_price / year_ago_price) - 1
            ) * 100

        # ====================================================
        # COMPANY HEADER
        # ====================================================

        is_starred = ticker_input in st.session_state.starred
        header_col, star_col = st.columns([12, 1])
        with header_col:
            st.header(md_escape(company_name))
        with star_col:
            st.button(
                "★" if is_starred else "☆",
                key="star_toggle",
                on_click=toggle_star,
                args=(ticker_input,),
                help=(
                    "Remove from starred" if is_starred
                    else "Star this ticker"
                ),
            )

        if is_etf:
            st.caption(
                f"{ticker_input} | "
                f"{'ETF' if safe_value(info, 'quoteType') == 'ETF' else 'Mutual fund'} | "
                f"{md_escape(safe_value(info, 'category', 'N/A'))} | "
                f"{md_escape(safe_value(info, 'fundFamily', 'N/A'))}"
            )
        else:
            st.caption(
                f"{ticker_input} | "
                f"{md_escape(safe_value(info, 'sector', 'N/A'))} | "
                f"{md_escape(safe_value(info, 'industry', 'N/A'))}"
            )

        # ====================================================
        # TOP METRICS
        # ====================================================

        def render_top_metrics():
            # A starred ticker was clicked in the sidebar during a
            # fragment-only run: load its profile with a full rerun
            if st.session_state.pop("open_pending", False):
                st.rerun()

            quote = get_live_quote(ticker_input)
            price = quote[0] if quote else snapshot_price
            # Same prior close as the sidebar; `info` only as a fallback
            prior_close = (
                quote[1] if quote and quote[1] else previous_close
            )

            # Sidebar starred list redraws in this same pass, using the
            # exact numbers shown here for the open ticker
            with starred_box:
                render_starred(
                    ticker_input,
                    (price, float(prior_close) if prior_close else None),
                )

            # Shares and earnings don't move intraday, so market cap and
            # P/E move one-for-one with the price
            ratio = (
                price / snapshot_price
                if price and snapshot_price else 1.0
            )

            col1, col2, col3, col4 = st.columns(4)

            change = (
                price - float(prior_close)
                if price and prior_close else None
            )
            col1.metric(
                "Price" if is_etf else "Stock Price",
                f"${price:,.2f}" if price else "N/A",
                delta=(
                    f"{change:+,.2f} "
                    f"({change / float(prior_close):+.2%})"
                    if change is not None else None
                ),
            )

            if is_etf:
                col2.metric(
                    "Net Assets (AUM)",
                    format_number(fund_assets),
                )
                col3.metric(
                    "Expense Ratio",
                    f"{fund_expense:.2%}"
                    if fund_expense is not None and pd.notna(fund_expense)
                    else "N/A",
                    help="Share of your investment the fund charges per year.",
                )
                col4.metric(
                    "Yield",
                    f"{fund_yield:.2%}" if fund_yield is not None else "N/A",
                    help="Trailing 12-month distribution yield.",
                )
            else:
                col2.metric(
                    "Market Capitalization",
                    format_number(market_cap * ratio if market_cap else None)
                )

                col3.metric(
                    "Trailing P/E",
                    f"{trailing_pe * ratio:.2f}" if trailing_pe else "N/A"
                )

                col4.metric(
                    "Forward P/E",
                    f"{forward_pe * ratio:.2f}" if forward_pe else "N/A"
                )

            if quote is None:
                st.caption(
                    "No intraday quote available. Showing the last "
                    "snapshot price."
                )
                return

            bar_time = quote[2]
            age = pd.Timestamp.now(tz=bar_time.tz) - bar_time
            when = bar_time.strftime("%b %d, %I:%M %p %Z")
            if age > pd.Timedelta(minutes=STALE_QUOTE_MINUTES):
                st.caption(f"Market closed · last trade {when}")
            elif refresh_seconds:
                st.caption(
                    f"🟢 Live · refreshing every {refresh_label} · "
                    f"last trade {when}"
                )
            else:
                st.caption(
                    f"Live updates off · last trade {when}"
                )

        live_fragment(render_top_metrics)()

        # ====================================================
        # TABS
        # ====================================================

        # Funds have no income statement or free cash flow to value, so
        # they get a Holdings tab in place of Financials and Valuation
        if is_etf:
            tab1, tab_signals, tab_quant, tab_holdings, tab4 = st.tabs([
                "Overview",
                "Buy/Sell Signals",
                "Quant Analysis",
                "Holdings",
                "Growth"
            ])
        else:
            tab1, tab_signals, tab_quant, tab2, tab3, tab4 = st.tabs([
                "Overview",
                "Buy/Sell Signals",
                "Quant Analysis",
                "Financials",
                "Valuation",
                "Growth"
            ])

        # ====================================================
        # OVERVIEW TAB
        # ====================================================

        with tab1:

            st.subheader("Historical Price Performance")

            chart = go.Figure()

            chart.add_trace(
                go.Scatter(
                    x=history.index,
                    y=history["Close"],
                    name="Stock Price",
                    mode="lines"
                )
            )

            chart.update_layout(
                height=450,
                xaxis_title="Date",
                yaxis_title="Price ($)",
                template="plotly_dark",
                hovermode="x unified"
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "5-Year Total Return",
                f"{total_price_return:.2f}%"
            )

            col2.metric(
                "1-Year Total Return",
                f"{year_return:.2f}%"
                if year_return is not None
                else "N/A"
            )

            col3.metric(
                "Beta",
                f"{beta:.2f}"
                if beta is not None
                else "N/A"
            )

            label = "Fund" if is_etf else "Company"
            st.subheader(f"{label} Description")

            description = safe_value(
                info,
                "longBusinessSummary",
                f"{label} description unavailable."
            )

            st.write(md_escape(description))

            st.subheader(f"{label} Metrics")

            if is_etf:
                metrics = {
                    "Category": safe_value(info, "category", "N/A"),
                    "Fund Family": safe_value(info, "fundFamily", "N/A"),
                    "Net Assets": format_number(fund_assets),
                    "Expense Ratio": (
                        f"{fund_expense:.2%}"
                        if fund_expense is not None and pd.notna(fund_expense)
                        else "N/A"
                    ),
                    "Yield": (
                        f"{fund_yield:.2%}"
                        if fund_yield is not None else "N/A"
                    ),
                    "Trailing P/E (holdings)": (
                        f"{trailing_pe:.2f}" if trailing_pe else "N/A"
                    ),
                }
            else:
                metrics = {
                    "Revenue": format_number(revenue),
                    "Profit Margin": (
                        f"{profit_margin * 100:.2f}%"
                        if profit_margin is not None
                        else "N/A"
                    ),
                    "Return on Equity": (
                        f"{return_on_equity * 100:.2f}%"
                        if return_on_equity is not None
                        else "N/A"
                    ),
                    "Debt to Equity": (
                        f"{debt_to_equity:.2f}x"
                        if debt_to_equity is not None
                        else "N/A"
                    ),
                    "Price to Book": (
                        f"{price_to_book:.2f}"
                        if price_to_book is not None
                        else "N/A"
                    ),
                    "Dividend Yield": (
                        f"{dividend_yield * 100:.2f}%"
                        if dividend_yield is not None
                        else "N/A"
                    )
                }

            st.table(
                pd.DataFrame(
                    metrics.items(),
                    columns=["Metric", "Value"]
                )
            )

        if not is_etf:

            # ====================================================
            # FINANCIALS TAB
            # ====================================================

            with tab2:

                st.subheader("Income Statement")

                if financials is not None and not financials.empty:
                    st.dataframe(
                        format_statement(financials),
                        use_container_width=True
                    )
                else:
                    st.warning("Income statement unavailable.")

                st.subheader("Balance Sheet")

                if balance_sheet is not None and not balance_sheet.empty:
                    st.dataframe(
                        format_statement(balance_sheet),
                        use_container_width=True
                    )
                else:
                    st.warning("Balance sheet unavailable.")

                st.subheader("Cash Flow Statement")

                if cashflow is not None and not cashflow.empty:
                    st.dataframe(
                        format_statement(cashflow),
                        use_container_width=True
                    )
                else:
                    st.warning("Cash flow data unavailable.")

            # ====================================================
            # VALUATION TAB
            # ====================================================

            with tab3:

                st.subheader("Preliminary DCF Valuation")

                st.info(
                    "Growth, discount rate, and terminal growth are "
                    "calculated automatically from this company's "
                    "financials, analyst estimates, and the live 10-year "
                    "Treasury yield. You can fine-tune them below."
                )

                # ---- Auto-calculated assumptions ----

                risk_free_rate = get_risk_free_rate()

                auto_discount, wacc_details, cost_of_debt_method = (
                    estimate_discount_rate(
                        info, financials, balance_sheet, risk_free_rate
                    )
                )

                # Banks and insurers: debt is raw material, not financing, so
                # free cash flow and WACC don't apply. Value the equity
                # directly, discounting at the cost of equity.
                is_financial = is_financial_company(info)
                if is_financial:
                    auto_discount = wacc_details["Cost of equity"]

                auto_terminal, terminal_details, terminal_method = (
                    estimate_terminal_growth(
                        info, financials, balance_sheet, cashflow,
                        wacc_details["Effective tax rate (latest year)"],
                        risk_free_rate, is_financial, return_on_equity,
                    )
                )

                # Unlevered free cash flow, so it matches the WACC
                fcff_history = calculate_fcff_history(
                    cashflow,
                    financials,
                    balance_sheet,
                    wacc_details["Effective tax rate (latest year)"],
                    wacc_details["Pre-tax cost of debt"],
                )

                if fcff_history is not None:
                    base_fcf, base_fcf_method = latest_fcff(fcff_history)
                else:
                    base_fcf, base_fcf_method = None, "Unavailable"

                auto_growth, growth_signals = estimate_fcf_growth(
                    fcff_history, financials, info, estimates
                )

                shares = get_total_shares(info, financials)

                claims = get_non_equity_claims(info, balance_sheet)
                net_claims = sum(claims.values())

                st.write(
                    "Starting free cash flow to the firm (normalized):",
                    format_number(base_fcf)
                )

                st.write(
                    "Shares outstanding (all classes):",
                    format_count(shares) if shares else "N/A"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    f"FCF Growth (yrs 1-{HIGH_GROWTH_YEARS})",
                    f"{auto_growth:.2%}"
                )

                col2.metric(
                    "Discount Rate (Cost of Equity)"
                    if is_financial else "Discount Rate (WACC)",
                    f"{auto_discount:.2%}"
                )

                col3.metric(
                    "Terminal Growth",
                    f"{auto_terminal:.2%}"
                )

                with st.expander("How these were calculated"):

                    st.markdown(
                        "**Free cash flow**: unlevered free cash flow "
                        "(FCFF) = operating cash flow − capex + interest × "
                        "(1 − tax rate). This is the cash available to both "
                        "lenders and shareholders, which is what a WACC "
                        f"discounts. Starting value: {base_fcf_method}."
                    )
                    _, capex_note = get_capex_history(cashflow)
                    if capex_note:
                        st.markdown(f"*{capex_note}*")
                    if fcff_history is not None:
                        for date, value in fcff_history.items():
                            label = date.strftime("%Y") if hasattr(date, "strftime") else str(date)
                            st.write(f"- FY{label}: {format_number(value)}")

                    st.markdown(
                        "**Growth**: median of the signals below. "
                        f"Used for years 1-{HIGH_GROWTH_YEARS}, "
                        "then fades in a straight line to terminal growth "
                        f"by year {PROJECTION_YEARS}."
                    )
                    for label, value in growth_signals.items():
                        st.write(f"- {label}: {value:.2%}")

                    st.markdown(
                        "**Discount rate**: WACC. Cost of equity = "
                        "risk-free rate + beta × "
                        f"{EQUITY_RISK_PREMIUM:.1%} market premium. Cost of "
                        f"debt: {cost_of_debt_method.lower()}, after tax. "
                        "WACC = (E/V × Re) + (D/V × Rd × (1 − T)), where "
                        "E = market cap, D = total debt, and V = E + D."
                    )
                    for label, value in wacc_details.items():
                        if value is None:
                            st.write(f"- {label}: N/A")
                        elif label.startswith("Beta"):
                            st.write(f"- {label}: {value:.2f}")
                        else:
                            st.write(f"- {label}: {value:.2%}")

                    st.markdown(
                        "**Terminal growth**: how fast the company can grow "
                        "forever, from its own fundamentals. "
                        + (
                            "Banks and insurers: ROE × retention ratio "
                            "(the share of profit kept, not paid out)."
                            if is_financial else
                            "Reinvestment rate × ROIC: the share of "
                            "after-tax operating profit (NOPAT) put back into "
                            "the business, times the return it earns on capital."
                        )
                        + " Capped at the risk-free rate, since nothing can "
                        "outgrow the economy forever. "
                        f"Result: {terminal_method.lower()}."
                    )
                    for label, value in terminal_details.items():
                        if label.startswith(("NOPAT", "Reinvestment (")):
                            st.write(f"- {label}: {format_number(value)}")
                        else:
                            st.write(f"- {label}: {value:.2%}")

                    st.markdown(
                        "**Equity value** = enterprise value − debt + cash "
                        "− minority interest − preferred stock. Cash flows "
                        "are discounted with the mid-year convention."
                    )
                    for label, value in claims.items():
                        st.write(f"- {label}: {format_number(value)}")

                # Optional manual override. Keys include the ticker so the
                # sliders reset to the calculated values for each company.
                with st.expander("Adjust assumptions (optional)"):

                    adj1, adj2, adj3 = st.columns(3)

                    with adj1:
                        growth_rate = st.slider(
                            f"FCF growth (years 1-{HIGH_GROWTH_YEARS})",
                            # Widen the range if raw growth falls outside it
                            min_value=float(min(-10.0, np.floor(auto_growth * 100))),
                            max_value=float(max(40.0, np.ceil(auto_growth * 100))),
                            value=round(auto_growth * 200) / 2,
                            step=0.5,
                            key=f"growth_{ticker_input}"
                        ) / 100

                    with adj2:
                        discount_rate = st.slider(
                            "Discount rate",
                            # Widen the range if the raw WACC falls outside it
                            min_value=float(min(5.0, np.floor(auto_discount * 100))),
                            max_value=float(max(20.0, np.ceil(auto_discount * 100))),
                            value=round(auto_discount * 200) / 2,
                            step=0.5,
                            key=f"discount_{ticker_input}"
                        ) / 100

                    with adj3:
                        terminal_growth = st.slider(
                            "Terminal growth rate",
                            # Widen the range if the calculated rate falls outside it
                            min_value=float(min(0.0, np.floor(auto_terminal * 100))),
                            max_value=float(max(5.0, np.ceil(auto_terminal * 100))),
                            value=round(auto_terminal * 400) / 4,
                            step=0.25,
                            key=f"terminal_{ticker_input}"
                        ) / 100

                # Use the exact calculated values unless the user moved a slider
                if abs(growth_rate * 100 - round(auto_growth * 200) / 2) < 1e-9:
                    growth_rate = auto_growth
                if abs(discount_rate * 100 - round(auto_discount * 200) / 2) < 1e-9:
                    discount_rate = auto_discount
                if abs(terminal_growth * 100 - round(auto_terminal * 400) / 4) < 1e-9:
                    terminal_growth = auto_terminal

                if is_financial:
                    st.warning(
                        "This is a bank, insurer, or capital-markets firm, so "
                        "the cash-flow DCF above doesn't apply. It is valued "
                        "with a residual income (justified price-to-book) "
                        "model instead: value = book value per share × "
                        "(ROE − g) / (cost of equity − g)."
                    )

                    book_value_per_share = safe_value(info, "bookValue")

                    if (
                        book_value_per_share is None
                        or return_on_equity is None
                        or discount_rate <= terminal_growth
                    ):
                        st.error(
                            "Insufficient book value or ROE data to value "
                            "this company."
                        )
                    else:
                        intrinsic_value = residual_income_value(
                            float(book_value_per_share),
                            float(return_on_equity),
                            discount_rate,
                            terminal_growth,
                        )

                        st.write(
                            f"- Book value per share: ${float(book_value_per_share):,.2f}\n"
                            f"- Return on equity: {return_on_equity:.2%}\n"
                            f"- Cost of equity: {discount_rate:.2%}\n"
                            f"- Long-run growth: {terminal_growth:.2%}\n"
                            "- Justified price-to-book: "
                            f"{intrinsic_value / float(book_value_per_share):.2f}x"
                        )

                        show_intrinsic_value(
                            intrinsic_value, ticker_input, current_price
                        )

                elif base_fcf is None or shares is None:
                    st.error(
                        "Insufficient free cash flow or share data "
                        "to calculate a valuation."
                    )

                elif base_fcf <= 0:
                    show_ev_multiple_valuation(
                        ticker=ticker_input,
                        info=info,
                        financials=financials,
                        cashflow=cashflow,
                        market_cap=market_cap,
                        net_claims=net_claims,
                        shares=shares,
                        current_price=current_price,
                    )

                elif discount_rate <= terminal_growth:
                    st.error(
                        "Discount rate must exceed terminal growth."
                    )

                else:

                    dcf = calculate_dcf(
                        free_cash_flow=base_fcf,
                        shares_outstanding=shares,
                        net_claims=net_claims,
                        growth_rate=growth_rate,
                        discount_rate=discount_rate,
                        terminal_growth=terminal_growth
                    )

                    show_intrinsic_value(
                        dcf["intrinsic_value_per_share"], ticker_input,
                        current_price
                    )

                    st.caption(
                        f"Terminal value is {dcf['terminal_value_share']:.0%} "
                        "of enterprise value. The higher this is, the more "
                        "the result depends on the long-run assumptions."
                    )

                    projection_chart = go.Figure()

                    projection_chart.add_trace(
                        go.Bar(
                            x=[
                                f"Year {year}"
                                for year in range(1, PROJECTION_YEARS + 1)
                            ],
                            y=dcf["projected_cash_flows"],
                            customdata=dcf["growth_rates"],
                            hovertemplate=(
                                "%{x}: $%{y:,.0f}<br>"
                                "Growth: %{customdata:.1%}<extra></extra>"
                            ),
                            name="Projected Free Cash Flow"
                        )
                    )

                    projection_chart.update_layout(
                        template="plotly_dark",
                        height=350
                    )

                    st.plotly_chart(
                        projection_chart,
                        use_container_width=True
                    )

        else:

            # ====================================================
            # HOLDINGS TAB (ETFs and mutual funds)
            # ====================================================

            # The Growth tab's market-expected return: CAPM on the fund's
            # beta, the same formula the Valuation tab uses for stocks
            fund_beta = float(beta) if beta is not None else 1.0
            wacc_details = {
                "Cost of equity": (
                    get_risk_free_rate() + fund_beta * EQUITY_RISK_PREMIUM
                )
            }

            with tab_holdings:

                st.subheader("Fund Facts")

                def fund_pct(key, scale=1.0, signed=False):
                    value = safe_value(info, key)
                    if value is None:
                        return "N/A"
                    value = float(value) * scale
                    return f"{value:+.2%}" if signed else f"{value:.2%}"

                f1, f2, f3, f4 = st.columns(4)
                f1.metric(
                    "Expense ratio",
                    f"{fund_expense:.2%}"
                    if fund_expense is not None and pd.notna(fund_expense)
                    else "N/A",
                    delta=(
                        f"{fund_expense - fund_expense_category:+.2%} "
                        "vs category avg"
                        if fund_expense is not None
                        and fund_expense_category is not None
                        and pd.notna(fund_expense)
                        and pd.notna(fund_expense_category)
                        else None
                    ),
                    delta_color="inverse",
                    help="Lower is better: this comes out of your return "
                         "every year.",
                )
                f2.metric("Net assets", format_number(fund_assets))
                f3.metric(
                    "Yield",
                    f"{fund_yield:.2%}" if fund_yield is not None else "N/A",
                )

                if fund_nav and current_price:
                    premium = current_price / float(fund_nav) - 1
                    f4.metric(
                        "Price vs NAV",
                        f"{premium:+.2%}",
                        help=(
                            f"NAV ${float(fund_nav):,.2f}. Positive = "
                            "trading at a premium to the value of its "
                            "holdings, negative = a discount. NAV is "
                            "struck once a day, so intraday gaps are "
                            "normal."
                        ),
                    )
                else:
                    f4.metric("Price vs NAV", "N/A")

                f1, f2, f3, f4 = st.columns(4)
                # Yahoo quotes YTD return in percent, the averages as
                # fractions
                f1.metric("YTD return", fund_pct("ytdReturn", 0.01, True))
                f2.metric(
                    "3-year avg return",
                    fund_pct("threeYearAverageReturn", signed=True),
                )
                f3.metric(
                    "5-year avg return",
                    fund_pct("fiveYearAverageReturn", signed=True),
                )
                f4.metric(
                    "Beta (3-year)",
                    f"{float(beta):.2f}" if beta is not None else "N/A",
                )

                turnover = None
                if operations is not None and not operations.empty:
                    if "Annual Holdings Turnover" in operations.index:
                        turnover = pd.to_numeric(
                            operations.loc["Annual Holdings Turnover"].iloc[0],
                            errors="coerce",
                        )
                inception = safe_value(info, "fundInceptionDate")
                st.caption(
                    "Holdings turnover: "
                    + (
                        f"{turnover:.0%} a year"
                        if turnover is not None and pd.notna(turnover)
                        else "N/A"
                    )
                    + " · Inception: "
                    + (
                        datetime.fromtimestamp(int(inception)).strftime(
                            "%b %d, %Y"
                        )
                        if inception else "N/A"
                    )
                    + f" · Fund family: {md_escape(safe_value(info, 'fundFamily', 'N/A'))}"
                )

                # ---- Top holdings ----

                top = fund_data.get("top_holdings")
                if top is not None and not top.empty:
                    st.subheader("Top Holdings")

                    top = top.copy()
                    top["Holding Percent"] = pd.to_numeric(
                        top["Holding Percent"], errors="coerce"
                    )
                    concentration = top["Holding Percent"].sum()
                    st.caption(
                        f"The top {len(top)} holdings make up "
                        f"{concentration:.1%} of the fund."
                    )

                    ordered = top.sort_values("Holding Percent")
                    holdings_chart = go.Figure(
                        go.Bar(
                            x=ordered["Holding Percent"],
                            y=[
                                f"{name} ({symbol})"
                                for symbol, name in zip(
                                    ordered.index, ordered["Name"]
                                )
                            ],
                            orientation="h",
                            marker_color=COLOR_PRICE,
                            text=[
                                f"{v:.1%}" for v in ordered["Holding Percent"]
                            ],
                            textposition="outside",
                            hovertemplate="%{y}: %{x:.2%}<extra></extra>",
                        )
                    )
                    dark_layout(
                        holdings_chart,
                        height=max(300, 34 * len(ordered) + 80),
                        hovermode="closest",
                        showlegend=False,
                        xaxis_tickformat=".0%",
                    )
                    st.plotly_chart(holdings_chart, use_container_width=True)

                    pick_col, button_col = st.columns([3, 1])
                    holding_pick = pick_col.selectbox(
                        "Analyze a holding",
                        list(top.index),
                        format_func=lambda s: f"{s} · {top.loc[s, 'Name']}",
                        key="holding_pick",
                    )
                    button_col.button(
                        "Open",
                        on_click=open_ticker,
                        args=(holding_pick,),
                        use_container_width=True,
                        key="open_holding",
                    )

                # ---- Sector and asset allocation ----

                def weight_chart(weights, title):
                    series = pd.Series(weights, dtype=float).dropna()
                    series = series[series != 0].sort_values()
                    if series.empty:
                        return
                    labels = [
                        k.replace("Position", "")
                        .replace("_", " ")
                        .replace("realestate", "real estate")
                        .title()
                        for k in series.index
                    ]
                    fig = go.Figure(
                        go.Bar(
                            x=series.values,
                            y=labels,
                            orientation="h",
                            marker_color=COLOR_PRICE,
                            text=[f"{v:.1%}" for v in series.values],
                            textposition="outside",
                            hovertemplate="%{y}: %{x:.2%}<extra></extra>",
                        )
                    )
                    dark_layout(
                        fig,
                        height=max(240, 32 * len(series) + 90),
                        title=title,
                        hovermode="closest",
                        showlegend=False,
                        xaxis_tickformat=".0%",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                sectors = fund_data.get("sector_weightings") or {}
                assets = fund_data.get("asset_classes") or {}
                ratings = fund_data.get("bond_ratings") or {}
                # Equity funds come back as {'us_government': 0.0}
                if not any(float(v or 0) for v in ratings.values()):
                    ratings = {}

                if sectors or assets:
                    st.subheader("Allocation")
                    left, right = st.columns(2)
                    with left:
                        weight_chart(sectors, "Sector weights")
                    with right:
                        weight_chart(assets, "Asset classes")

                # ---- Bond funds ----

                if ratings:
                    st.subheader("Credit Quality")
                    # Yahoo reports the government share alongside the
                    # rating buckets (it overlaps them), so show it apart
                    government = ratings.get("us_government")
                    rating_buckets = {
                        k.upper().replace("_", " "): v
                        for k, v in ratings.items()
                        if k != "us_government"
                    }
                    if government is not None:
                        st.caption(
                            f"US government bonds: {float(government):.1%} "
                            "of the fund (overlaps the rating buckets)."
                        )
                    if any(float(v) < 0 for v in rating_buckets.values()):
                        st.caption(
                            "⚠️ Yahoo reports a negative weight in at "
                            "least one bucket, usually from short or "
                            "derivative positions. Shown as reported."
                        )
                    weight_chart(rating_buckets, "Bond ratings")

                bond_stats = fund_data.get("bond_holdings")
                if bond_stats is not None and not bond_stats.empty:
                    duration = pd.to_numeric(
                        bond_stats.iloc[:, 0], errors="coerce"
                    )
                    b1, b2, _, _ = st.columns(4)
                    if pd.notna(duration.get("Duration")):
                        b1.metric(
                            "Duration (years)",
                            f"{duration['Duration']:.2f}",
                            help=(
                                "Roughly the % price drop for a 1-point "
                                "rise in interest rates."
                            ),
                        )
                    if pd.notna(duration.get("Maturity")):
                        b2.metric(
                            "Avg maturity (years)",
                            f"{duration['Maturity']:.2f}",
                        )

                # ---- Valuation of the holdings ----

                equity_stats = fund_data.get("equity_holdings")
                if equity_stats is not None and not equity_stats.empty:
                    raw = pd.to_numeric(
                        equity_stats.iloc[:, 0], errors="coerce"
                    )
                    ratio_rows = [
                        "Price/Earnings", "Price/Book",
                        "Price/Sales", "Price/Cashflow",
                    ]
                    rows = []
                    for name in ratio_rows:
                        value = raw.get(name)
                        # Bond funds report 0.0 placeholders, not data
                        if value is None or pd.isna(value) or value == 0:
                            continue
                        rows.append({
                            "Ratio": name,
                            "Yahoo raw value": value,
                            "As a multiple": (
                                1 / value if value else None
                            ),
                        })
                    if rows:
                        st.subheader("Valuation of Holdings")
                        st.dataframe(
                            pd.DataFrame(rows),
                            hide_index=True,
                            use_container_width=True,
                            column_config={
                                "Yahoo raw value": st.column_config.NumberColumn(
                                    format="%.4f"
                                ),
                                "As a multiple": st.column_config.NumberColumn(
                                    format="%.2fx"
                                ),
                            },
                        )
                        st.caption(
                            "⚠️ Yahoo labels these as price ratios but "
                            "the raw values are their reciprocals "
                            "(e.g. earnings / price). 'As a multiple' "
                            "inverts them; check against the fund's "
                            f"trailing P/E of "
                            + (
                                f"{trailing_pe:.2f}."
                                if trailing_pe else "N/A."
                            )
                        )

        # ====================================================
        # GROWTH TAB
        # ====================================================

        with tab4:

            st.subheader("Hypothetical Investment Growth")

            investment_amount = st.number_input(
                "Initial investment ($)",
                min_value=1.0,
                value=1000.0,
                step=100.0,
                format="%.2f",
                key="growth_investment_amount",
            )
            years = 10

            # ---- Auto-calculated annual returns ----

            # 1) Track record: annualized return over the price history.
            #    Yahoo's prices are adjusted for dividends and splits.
            closes = history["Close"].dropna()
            history_years = (
                closes.index[-1] - closes.index[0]
            ).days / 365.25

            if history_years >= 1 and closes.iloc[0] > 0:
                historical_return = (
                    closes.iloc[-1] / closes.iloc[0]
                ) ** (1 / history_years) - 1
            else:
                historical_return = None

            # 2) Market-expected return: cost of equity from the
            #    Valuation tab (risk-free rate + beta x market premium)
            expected_return = wacc_details["Cost of equity"]

            # 3) Base case: average of the two
            if historical_return is not None:
                base_return = (historical_return + expected_return) / 2
            else:
                base_return = expected_return

            scenarios = {"Base case": base_return}
            if historical_return is not None:
                scenarios["Historical pace"] = historical_return
            scenarios["Market-expected"] = expected_return

            future_value = investment_amount * (
                (1 + base_return) ** years
            )

            total_gain = future_value - investment_amount

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Initial Investment",
                f"${investment_amount:,.2f}"
            )

            col2.metric(
                "Annual Return (Base Case)",
                f"{base_return:.2%}"
            )

            col3.metric(
                f"Projected Value ({years} yr)",
                f"${future_value:,.2f}"
            )

            col4.metric(
                "Projected Gain",
                f"${total_gain:,.2f}"
            )

            with st.expander("How these were calculated"):

                st.write(
                    f"- **Historical pace**: the stock's annualized "
                    f"return over the last {history_years:.1f} years, "
                    "including dividends, kept between -20% and 30%: "
                    + (
                        f"{historical_return:.2%}"
                        if historical_return is not None
                        else "not enough price history"
                    )
                )
                st.write(
                    "- **Market-expected**: the return investors "
                    "typically demand for this stock's risk "
                    "(10-year Treasury yield + beta × "
                    f"{EQUITY_RISK_PREMIUM:.1%} market premium): "
                    f"{expected_return:.2%}"
                )
                st.write(
                    "- **Base case**: the average of the two, since "
                    "past returns alone tend to overstate the future: "
                    f"{base_return:.2%}"
                )
                st.caption(
                    "Hypothetical illustration only, not a forecast "
                    "or investment advice."
                )

            growth_chart = go.Figure()

            for name, rate in scenarios.items():
                growth_chart.add_trace(
                    go.Scatter(
                        x=list(range(years + 1)),
                        y=[
                            investment_amount * (1 + rate) ** year
                            for year in range(years + 1)
                        ],
                        mode="lines+markers" if name == "Base case" else "lines",
                        line=dict(
                            width=3 if name == "Base case" else 1.5,
                            dash="solid" if name == "Base case" else "dash"
                        ),
                        name=f"{name} ({rate:.1%}/yr)"
                    )
                )

            growth_chart.update_layout(
                template="plotly_dark",
                height=400,
                xaxis_title="Years",
                yaxis_title="Investment Value ($)"
            )

            st.plotly_chart(
                growth_chart,
                use_container_width=True
            )

        # ====================================================
        # BUY / SELL SIGNALS TAB
        # ====================================================

        with tab_signals:

            st.subheader("Buy / Sell Signals")

            ind = compute_indicators(history)

            ctrl1, ctrl2 = st.columns([1, 2])
            signal_range = ctrl1.radio(
                "Chart range",
                list(LOOKBACK_OPTIONS),
                index=1,
                horizontal=True,
                key="signal_lookback",
            )
            strategy = ctrl2.selectbox(
                "Signal strategy (markers on the chart)",
                list(SIGNAL_STRATEGIES),
                key="signal_strategy",
            )
            st.caption(SIGNAL_STRATEGIES[strategy])

            offset = LOOKBACK_OPTIONS[signal_range]
            view_start = (
                ind.index[-1] - offset if offset is not None
                else ind.index[0]
            )
            view = ind[ind.index >= view_start]
            signals = strategy_signals(ind, strategy)
            view_signals = signals.loc[view.index]
            buy_points = view[view_signals == 1]
            sell_points = view[view_signals == -1]

            # ---- Current verdict ----

            score = ind["score"].iloc[-1]
            verdict, _, icon = signal_verdict(score)

            v1, v2, v3 = st.columns(3)
            v1.metric(
                "Technical signal (today)",
                f"{icon} {verdict}",
                help=(
                    f"BUY when the composite score is +{COMPOSITE_BUY} "
                    f"or higher, SELL at {COMPOSITE_SELL} or lower, "
                    "HOLD in between."
                ),
            )
            v2.metric(
                "Composite score",
                f"{score:+.0f} of ±5" if pd.notna(score) else "N/A",
                help=(
                    "Sum of five indicator readings, each +1 bullish, "
                    "-1 bearish or 0 neutral."
                ),
            )

            events = signals[signals != 0]
            if not events.empty:
                event_date = events.index[-1]
                event_sig = int(events.iloc[-1])
                event_price = float(ind["Close"].loc[event_date])
                since = float(ind["Close"].iloc[-1]) / event_price - 1
                v3.metric(
                    "Last signal from this strategy",
                    f"{'Buy' if event_sig == 1 else 'Sell'} · "
                    f"{event_date:%b %d, %Y}",
                    delta=f"{since:+.1%} price move since",
                    delta_color="normal" if event_sig == 1 else "inverse",
                    help=(
                        "Green means the price has moved in the "
                        "signal's favour since it fired."
                    ),
                )
            else:
                v3.metric("Last signal from this strategy", "None yet")

            # ---- Price + indicator chart ----

            signal_chart = make_subplots(
                rows=4,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.04,
                row_heights=[0.5, 0.16, 0.17, 0.17],
                subplot_titles=(
                    "Price with buy / sell signals",
                    "RSI (14)",
                    "MACD (12, 26, 9)",
                    "Composite score",
                ),
            )

            # Bollinger band envelope
            signal_chart.add_trace(
                go.Scatter(
                    x=view.index, y=view["BB_up"],
                    line=dict(width=0), showlegend=False,
                    hoverinfo="skip",
                ),
                row=1, col=1,
            )
            signal_chart.add_trace(
                go.Scatter(
                    x=view.index, y=view["BB_low"],
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(195, 194, 183, 0.12)",
                    name="Bollinger Bands (20, 2σ)",
                    hoverinfo="skip",
                ),
                row=1, col=1,
            )
            signal_chart.add_trace(
                go.Scatter(
                    x=view.index, y=view["Close"],
                    name="Close",
                    line=dict(color=COLOR_PRICE, width=2),
                    hovertemplate="$%{y:,.2f}",
                ),
                row=1, col=1,
            )
            signal_chart.add_trace(
                go.Scatter(
                    x=view.index, y=view["SMA50"],
                    name="50-day avg",
                    line=dict(color=COLOR_SMA_FAST, width=1.5),
                    hovertemplate="$%{y:,.2f}",
                ),
                row=1, col=1,
            )
            signal_chart.add_trace(
                go.Scatter(
                    x=view.index, y=view["SMA200"],
                    name="200-day avg",
                    line=dict(color=COLOR_SMA_SLOW, width=1.5),
                    hovertemplate="$%{y:,.2f}",
                ),
                row=1, col=1,
            )
            signal_chart.add_trace(
                go.Scatter(
                    x=buy_points.index, y=buy_points["Close"],
                    mode="markers",
                    name="▲ Buy",
                    marker=dict(
                        symbol="triangle-up", size=13, color=COLOR_BUY,
                        line=dict(color=CHART_SURFACE, width=2),
                    ),
                    hovertemplate="BUY at $%{y:,.2f}<extra></extra>",
                ),
                row=1, col=1,
            )
            signal_chart.add_trace(
                go.Scatter(
                    x=sell_points.index, y=sell_points["Close"],
                    mode="markers",
                    name="▼ Sell",
                    marker=dict(
                        symbol="triangle-down", size=13, color=COLOR_SELL,
                        line=dict(color=CHART_SURFACE, width=2),
                    ),
                    hovertemplate="SELL at $%{y:,.2f}<extra></extra>",
                ),
                row=1, col=1,
            )

            # RSI with overbought / oversold zones
            signal_chart.add_hrect(
                y0=70, y1=100, row=2, col=1,
                fillcolor=COLOR_SELL, opacity=0.08, line_width=0,
            )
            signal_chart.add_hrect(
                y0=0, y1=30, row=2, col=1,
                fillcolor=COLOR_BUY, opacity=0.08, line_width=0,
            )
            signal_chart.add_trace(
                go.Scatter(
                    x=view.index, y=view["RSI"],
                    name="RSI",
                    line=dict(color=COLOR_PRICE, width=1.5),
                    showlegend=False,
                    hovertemplate="%{y:.1f}",
                ),
                row=2, col=1,
            )
            for level in (30, 70):
                signal_chart.add_hline(
                    y=level, row=2, col=1,
                    line=dict(color=COLOR_MUTED, width=1, dash="dot"),
                )

            # MACD
            signal_chart.add_trace(
                go.Bar(
                    x=view.index, y=view["MACD_hist"],
                    name="MACD histogram",
                    marker_color=np.where(
                        view["MACD_hist"] >= 0, COLOR_BUY, COLOR_SELL
                    ),
                    showlegend=False,
                    hovertemplate="%{y:+.2f}",
                ),
                row=3, col=1,
            )
            signal_chart.add_trace(
                go.Scatter(
                    x=view.index, y=view["MACD"],
                    name="MACD",
                    line=dict(color=COLOR_PRICE, width=1.5),
                    showlegend=False,
                    hovertemplate="%{y:.2f}",
                ),
                row=3, col=1,
            )
            signal_chart.add_trace(
                go.Scatter(
                    x=view.index, y=view["MACD_signal"],
                    name="MACD signal",
                    line=dict(color=COLOR_SMA_FAST, width=1.5),
                    showlegend=False,
                    hovertemplate="%{y:.2f}",
                ),
                row=3, col=1,
            )

            # Composite score
            score_colors = np.select(
                [
                    view["score"] >= COMPOSITE_BUY,
                    view["score"] <= COMPOSITE_SELL,
                ],
                [COLOR_BUY, COLOR_SELL],
                COLOR_MUTED,
            )
            signal_chart.add_trace(
                go.Bar(
                    x=view.index, y=view["score"],
                    name="Composite score",
                    marker_color=score_colors,
                    showlegend=False,
                    hovertemplate="%{y:+.0f}",
                ),
                row=4, col=1,
            )
            for level in (COMPOSITE_BUY, COMPOSITE_SELL):
                signal_chart.add_hline(
                    y=level, row=4, col=1,
                    line=dict(color=COLOR_MUTED, width=1, dash="dot"),
                )

            dark_layout(signal_chart, height=900, bargap=0)
            signal_chart.update_yaxes(title_text="Price ($)", row=1, col=1)
            signal_chart.update_yaxes(range=[0, 100], row=2, col=1)
            signal_chart.update_yaxes(range=[-5.5, 5.5], row=4, col=1)
            signal_chart.update_xaxes(
                rangebreaks=[dict(bounds=["sat", "mon"])]
            )

            st.plotly_chart(signal_chart, use_container_width=True)

            # ---- Indicator readings ----

            st.markdown("**Today's indicator readings**")
            readings = current_readings(ind)
            st.dataframe(
                readings.assign(
                    Reading=readings["Reading"].map({
                        "Bullish": "🟢 Bullish",
                        "Bearish": "🔴 Bearish",
                        "Neutral": "🟡 Neutral",
                    }),
                    Score=readings["Score"].map("{:+d}".format),
                ),
                hide_index=True,
                use_container_width=True,
            )

            with st.expander("How to read this chart"):
                st.write(
                    "- **▲ green / ▼ red markers** are the buy and sell "
                    "points of the strategy chosen above.\n"
                    "- **Moving averages**: price above a rising 200-day "
                    "average is a long-term uptrend. The 50-day crossing "
                    "above the 200-day is a *golden cross*; crossing "
                    "below is a *death cross*.\n"
                    "- **Bollinger Bands**: the shaded envelope is ±2 "
                    "standard deviations around the 20-day average. "
                    "Closes outside it are statistically stretched.\n"
                    "- **RSI** above 70 (red zone) is overbought, below "
                    "30 (green zone) is oversold.\n"
                    "- **MACD** histogram above zero means short-term "
                    "momentum is beating longer-term momentum.\n"
                    "- **Composite score** adds up all five readings. "
                    f"+{COMPOSITE_BUY} or more is a BUY, "
                    f"{COMPOSITE_SELL} or less is a SELL."
                )
                st.caption(
                    "Technical signals describe price behaviour only. "
                    "They are not a forecast or investment advice. "
                    "Combine them with the Valuation tab."
                )

            # ---- Backtest ----

            st.subheader("Do the signals work? Backtest")
            st.caption(
                f"Long after each buy, in cash after each sell, trading "
                f"at the next day's close, over the {signal_range} chart "
                "range. Excludes trading costs and taxes."
            )

            bt = backtest_signals(ind["Close"], signals, view.index[0])
            trades = bt["trades"]
            win_rate = (
                sum(t > 0 for t in trades) / len(trades)
                if trades else None
            )

            b1, b2, b3, b4 = st.columns(4)
            b1.metric(
                "Strategy return",
                f"{bt['strategy_return']:+.1%}",
                delta=(
                    f"{bt['strategy_return'] - bt['hold_return']:+.1%} "
                    "vs buy & hold"
                ),
            )
            b2.metric("Buy & hold return", f"{bt['hold_return']:+.1%}")
            b3.metric("Time in market", f"{bt['time_in_market']:.0%}")
            b4.metric(
                "Completed trades",
                f"{len(trades)}",
                delta=(
                    f"{win_rate:.0%} winners"
                    if win_rate is not None else None
                ),
                delta_color="off",
            )

            bt_chart = go.Figure()
            bt_chart.add_trace(
                go.Scatter(
                    x=bt["strategy_equity"].index,
                    y=bt["strategy_equity"] * 10000,
                    name=f"{strategy} strategy",
                    line=dict(color=COLOR_PRICE, width=2),
                    hovertemplate="$%{y:,.0f}",
                )
            )
            bt_chart.add_trace(
                go.Scatter(
                    x=bt["hold_equity"].index,
                    y=bt["hold_equity"] * 10000,
                    name="Buy & hold",
                    line=dict(color=COLOR_BENCHMARK, width=2),
                    hovertemplate="$%{y:,.0f}",
                )
            )
            dark_layout(
                bt_chart, height=360,
                title="Growth of $10,000",
                yaxis_title="Value ($)",
            )
            st.plotly_chart(bt_chart, use_container_width=True)

            # Every strategy side by side over the same window
            comparison = []
            for name in SIGNAL_STRATEGIES:
                sigs = strategy_signals(ind, name)
                result = backtest_signals(ind["Close"], sigs, view.index[0])
                done = result["trades"]
                last_events = sigs[sigs != 0]
                comparison.append({
                    "Strategy": name,
                    "Return": result["strategy_return"],
                    "vs Buy & hold": (
                        result["strategy_return"] - result["hold_return"]
                    ),
                    "Trades": len(done),
                    "Win rate": (
                        sum(t > 0 for t in done) / len(done)
                        if done else None
                    ),
                    "Time in market": result["time_in_market"],
                    "Current position": (
                        "🟢 Long" if result["open_position"]
                        else "⚪ Cash"
                    ),
                    "Last signal": (
                        f"{'Buy' if last_events.iloc[-1] == 1 else 'Sell'}"
                        f" · {last_events.index[-1]:%b %d, %Y}"
                        if not last_events.empty else "None"
                    ),
                })

            st.markdown("**All strategies over this range**")
            st.dataframe(
                pd.DataFrame(comparison),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Return": st.column_config.NumberColumn(format="percent"),
                    "vs Buy & hold": st.column_config.NumberColumn(
                        format="percent"
                    ),
                    "Win rate": st.column_config.NumberColumn(
                        format="percent"
                    ),
                    "Time in market": st.column_config.NumberColumn(
                        format="percent"
                    ),
                },
            )
            st.caption(
                "Past signal performance does not guarantee future "
                "results. A strategy that beat buy & hold here may have "
                "been fitted to this stock's history by luck."
            )

        # ====================================================
        # QUANT ANALYSIS TAB
        # ====================================================

        with tab_quant:

            st.subheader("Quantitative Analysis")

            quant_range = st.radio(
                "Analysis window",
                ["1Y", "2Y", "3Y", "5Y"],
                index=2,
                horizontal=True,
                key="quant_lookback",
            )

            returns_all = to_daily_returns(history)
            bench_history = get_benchmark_history()
            bench_all = (
                to_daily_returns(bench_history)
                if not bench_history.empty
                else pd.Series(dtype=float)
            )

            q_offset = LOOKBACK_OPTIONS[quant_range]
            q_start = (
                returns_all.index[-1] - q_offset
                if q_offset is not None
                else returns_all.index[0]
            )
            q_returns = returns_all[returns_all.index > q_start]
            q_bench = bench_all[bench_all.index > q_start]

            rf_rate = get_risk_free_rate()
            metrics, drawdown, joined = quant_metrics(
                q_returns, q_bench, rf_rate
            )

            def pct(key, signed=False):
                value = metrics.get(key)
                if value is None or pd.isna(value):
                    return "N/A"
                return f"{value:+.2%}" if signed else f"{value:.2%}"

            def ratio(key):
                value = metrics.get(key)
                if value is None or pd.isna(value):
                    return "N/A"
                return f"{value:.2f}"

            st.caption(
                f"{len(q_returns):,} trading days · risk-free rate "
                f"{rf_rate:.2%} (10-year Treasury) · benchmark "
                f"{BENCHMARK_TICKER}"
            )

            st.markdown("**Return and risk**")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Total return", pct("Total return", True))
            q2.metric(
                "CAGR", pct("CAGR", True),
                help="Compound annual growth rate over the window.",
            )
            q3.metric(
                "Annualized volatility", pct("Annualized volatility"),
                help="Standard deviation of daily returns × √252.",
            )
            q4.metric(
                "Max drawdown", pct("Max drawdown"),
                help="Largest peak-to-trough fall in the window.",
            )

            st.markdown("**Risk-adjusted performance**")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric(
                "Sharpe ratio", ratio("Sharpe ratio"),
                help=(
                    "Excess return per unit of total volatility. "
                    "Above 1 is good, above 2 is excellent."
                ),
            )
            q2.metric(
                "Sortino ratio", ratio("Sortino ratio"),
                help=(
                    "Like Sharpe but only penalizes downside "
                    "volatility."
                ),
            )
            q3.metric(
                "Calmar ratio", ratio("Calmar ratio"),
                help="CAGR divided by the size of the max drawdown.",
            )
            q4.metric(
                "Information ratio", ratio("Information ratio"),
                help=(
                    "Excess return over SPY per unit of tracking "
                    "error. Measures consistency of outperformance."
                ),
            )

            st.markdown("**Market sensitivity (vs SPY)**")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric(
                "Beta", ratio("Beta (vs SPY)"),
                help=(
                    "How much the stock moves per 1% move in the "
                    "market, computed from daily returns in this window."
                ),
            )
            q2.metric(
                "Alpha (annualized)", pct("Alpha (annualized)", True),
                help=(
                    "Jensen's alpha: return beyond what beta and the "
                    "market explain."
                ),
            )
            q3.metric(
                "Correlation", ratio("Correlation (vs SPY)"),
                help=(
                    "R-squared " + ratio("R-squared")
                    + ": the share of daily moves explained by the "
                    "market."
                ),
            )
            q4.metric(
                "Tracking error", pct("Tracking error"),
                help="Annualized volatility of the return gap vs SPY.",
            )

            st.markdown("**Tail risk and distribution**")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric(
                "1-day VaR (95%)", pct("1-day VaR (95%)"),
                help=(
                    "On 95% of days the loss was no worse than this "
                    "(historical)."
                ),
            )
            q2.metric(
                "1-day CVaR (95%)", pct("1-day CVaR (95%)"),
                help="Average loss on the worst 5% of days.",
            )
            q3.metric(
                "Skewness", ratio("Skewness"),
                help=(
                    "Negative = larger down days than up days; "
                    "positive = occasional big up days."
                ),
            )
            q4.metric(
                "Excess kurtosis", ratio("Excess kurtosis"),
                help=(
                    "Above 0 means fatter tails (more extreme days) "
                    "than a normal distribution."
                ),
            )

            q1, q2, q3, _ = st.columns(4)
            q1.metric("Positive days", pct("Positive days"))
            q2.metric("Best day", pct("Best day", True))
            q3.metric("Worst day", pct("Worst day", True))

            # ---- Cumulative return vs benchmark ----

            if not joined.empty:
                cum_chart = go.Figure()
                cum_chart.add_trace(
                    go.Scatter(
                        x=joined.index,
                        y=(1 + joined["stock"]).cumprod() * 10000,
                        name=ticker_input,
                        line=dict(color=COLOR_PRICE, width=2),
                        hovertemplate="$%{y:,.0f}",
                    )
                )
                cum_chart.add_trace(
                    go.Scatter(
                        x=joined.index,
                        y=(1 + joined["bench"]).cumprod() * 10000,
                        name=BENCHMARK_TICKER,
                        line=dict(color=COLOR_BENCHMARK, width=2),
                        hovertemplate="$%{y:,.0f}",
                    )
                )
                dark_layout(
                    cum_chart, height=380,
                    title=f"Growth of $10,000: {ticker_input} vs "
                          f"{BENCHMARK_TICKER}",
                    yaxis_title="Value ($)",
                )
                st.plotly_chart(cum_chart, use_container_width=True)

            # ---- Drawdown + distribution ----

            left, right = st.columns(2)

            with left:
                dd_chart = go.Figure()
                dd_chart.add_trace(
                    go.Scatter(
                        x=drawdown.index,
                        y=drawdown,
                        fill="tozeroy",
                        fillcolor="rgba(208, 59, 59, 0.25)",
                        line=dict(color=COLOR_SELL, width=1.5),
                        name="Drawdown",
                        hovertemplate="%{y:.1%}",
                    )
                )
                dark_layout(
                    dd_chart, height=340,
                    title="Drawdown from previous peak",
                    yaxis_tickformat=".0%",
                    showlegend=False,
                )
                st.plotly_chart(dd_chart, use_container_width=True)

            with right:
                mean_r = q_returns.mean()
                std_r = q_returns.std()
                grid = np.linspace(q_returns.min(), q_returns.max(), 200)
                normal_pdf = (
                    np.exp(-0.5 * ((grid - mean_r) / std_r) ** 2)
                    / (std_r * np.sqrt(2 * np.pi))
                )

                dist_chart = go.Figure()
                dist_chart.add_trace(
                    go.Histogram(
                        x=q_returns,
                        nbinsx=80,
                        histnorm="probability density",
                        marker=dict(
                            color=COLOR_PRICE,
                            line=dict(color=CHART_SURFACE, width=1),
                        ),
                        name="Daily returns",
                        hovertemplate="%{x:.2%}<extra></extra>",
                    )
                )
                dist_chart.add_trace(
                    go.Scatter(
                        x=grid, y=normal_pdf,
                        name="Normal distribution",
                        line=dict(color=COLOR_BENCHMARK, width=2),
                        hoverinfo="skip",
                    )
                )
                dist_chart.add_vline(
                    x=metrics["1-day VaR (95%)"],
                    line=dict(color=COLOR_SELL, width=2, dash="dash"),
                    annotation_text="VaR 95%",
                    annotation_position="top left",
                )
                dark_layout(
                    dist_chart, height=340,
                    title="Daily return distribution",
                    xaxis_tickformat=".0%",
                    hovermode="closest",
                    bargap=0,
                )
                st.plotly_chart(dist_chart, use_container_width=True)

            # ---- Rolling statistics ----

            left, right = st.columns(2)

            rolling_vol = (
                returns_all.rolling(63).std() * np.sqrt(TRADING_DAYS)
            )
            rolling_vol = rolling_vol[rolling_vol.index > q_start]

            with left:
                vol_chart = go.Figure()
                vol_chart.add_trace(
                    go.Scatter(
                        x=rolling_vol.index, y=rolling_vol,
                        line=dict(color=COLOR_PRICE, width=2),
                        name="Volatility",
                        hovertemplate="%{y:.1%}",
                    )
                )
                dark_layout(
                    vol_chart, height=320,
                    title="Rolling 3-month volatility (annualized)",
                    yaxis_tickformat=".0%",
                    showlegend=False,
                )
                st.plotly_chart(vol_chart, use_container_width=True)

            with right:
                full_join = pd.concat(
                    [
                        returns_all.rename("stock"),
                        bench_all.rename("bench"),
                    ],
                    axis=1, join="inner",
                ).dropna()
                if not full_join.empty:
                    rolling_beta = (
                        full_join["stock"].rolling(126).cov(
                            full_join["bench"]
                        )
                        / full_join["bench"].rolling(126).var()
                    )
                    rolling_beta = rolling_beta[rolling_beta.index > q_start]

                    beta_chart = go.Figure()
                    beta_chart.add_trace(
                        go.Scatter(
                            x=rolling_beta.index, y=rolling_beta,
                            line=dict(color=COLOR_SMA_SLOW, width=2),
                            name="Beta",
                            hovertemplate="%{y:.2f}",
                        )
                    )
                    beta_chart.add_hline(
                        y=1,
                        line=dict(color=COLOR_MUTED, width=1, dash="dot"),
                        annotation_text="Market (β = 1)",
                        annotation_position="bottom right",
                    )
                    dark_layout(
                        beta_chart, height=320,
                        title=f"Rolling 6-month beta vs {BENCHMARK_TICKER}",
                        showlegend=False,
                    )
                    st.plotly_chart(beta_chart, use_container_width=True)
                else:
                    st.info("Benchmark data unavailable for rolling beta.")

            # ---- Monthly returns heatmap ----

            monthly = monthly_return_table(q_returns)
            month_cols = [c for c in monthly.columns if c != "Year"]
            year_labels = [
                f"{year} ({monthly.loc[year, 'Year']:+.1%})"
                for year in monthly.index
            ]
            z = monthly[month_cols].values
            limit = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 0.1

            heatmap = go.Figure(
                go.Heatmap(
                    z=z,
                    x=month_cols,
                    y=year_labels,
                    zmid=0,
                    zmin=-limit,
                    zmax=limit,
                    colorscale=[
                        [0, COLOR_SELL],
                        [0.5, "#383835"],
                        [1, COLOR_PRICE],
                    ],
                    text=[
                        [
                            f"{v:+.1%}" if pd.notna(v) else ""
                            for v in row
                        ]
                        for row in z
                    ],
                    texttemplate="%{text}",
                    hovertemplate="%{y} %{x}: %{text}<extra></extra>",
                    xgap=2,
                    ygap=2,
                    colorbar=dict(tickformat=".0%"),
                )
            )
            dark_layout(
                heatmap,
                height=max(260, 60 * len(year_labels) + 100),
                title="Monthly returns (year total in brackets)",
                hovermode="closest",
            )
            heatmap.update_yaxes(autorange="reversed")
            st.plotly_chart(heatmap, use_container_width=True)

            # ---- Monte Carlo ----

            st.subheader("Monte Carlo price simulation (1 year)")

            mc_start = float(current_price or latest_price)
            paths = monte_carlo_paths(mc_start, q_returns)
            final = paths[-1]
            pcts = np.percentile(paths, [5, 25, 50, 75, 95], axis=1)
            future_dates = pd.bdate_range(
                start=pd.Timestamp.today().normalize(),
                periods=paths.shape[0],
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Median price in 1 year",
                f"${np.median(final):,.2f}",
                delta=f"{np.median(final) / mc_start - 1:+.1%}",
            )
            m2.metric(
                "5th percentile (bad case)",
                f"${np.percentile(final, 5):,.2f}",
                delta=f"{np.percentile(final, 5) / mc_start - 1:+.1%}",
            )
            m3.metric(
                "95th percentile (good case)",
                f"${np.percentile(final, 95):,.2f}",
                delta=f"{np.percentile(final, 95) / mc_start - 1:+.1%}",
            )
            m4.metric(
                "Chance of ending higher",
                f"{(final > mc_start).mean():.0%}",
            )

            mc_chart = go.Figure()
            mc_chart.add_trace(
                go.Scatter(
                    x=future_dates, y=pcts[4],
                    line=dict(width=0), showlegend=False,
                    hoverinfo="skip",
                )
            )
            mc_chart.add_trace(
                go.Scatter(
                    x=future_dates, y=pcts[0],
                    line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(57, 135, 229, 0.15)",
                    name="5th–95th percentile",
                    hoverinfo="skip",
                )
            )
            mc_chart.add_trace(
                go.Scatter(
                    x=future_dates, y=pcts[3],
                    line=dict(width=0), showlegend=False,
                    hoverinfo="skip",
                )
            )
            mc_chart.add_trace(
                go.Scatter(
                    x=future_dates, y=pcts[1],
                    line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(57, 135, 229, 0.30)",
                    name="25th–75th percentile",
                    hoverinfo="skip",
                )
            )
            mc_chart.add_trace(
                go.Scatter(
                    x=future_dates, y=pcts[2],
                    line=dict(color=COLOR_PRICE, width=2),
                    name="Median path",
                    hovertemplate="$%{y:,.2f}",
                )
            )
            mc_chart.add_hline(
                y=mc_start,
                line=dict(color=COLOR_MUTED, width=1, dash="dot"),
                annotation_text=f"Today ${mc_start:,.2f}",
                annotation_position="top left",
            )
            dark_layout(
                mc_chart, height=400,
                yaxis_title="Simulated price ($)",
            )
            st.plotly_chart(mc_chart, use_container_width=True)
            st.caption(
                f"{paths.shape[1]:,} geometric Brownian motion paths "
                f"using the {quant_range} window's daily drift and "
                "volatility. Assumes returns are normal and stable, "
                "which understates the fat tails shown above. "
                "Illustration only, not a forecast."
            )

    except Exception:

        # Full traceback goes to the server log only; the page gets a
        # generic message so file paths and code aren't exposed
        logger.exception("Analysis failed for %s", ticker_input)
        st.error(
            f"Unable to analyze {ticker_input}. "
            "Please verify the ticker symbol, or try again later if "
            "Yahoo Finance is not responding."
        )

else:

    st.info("Enter a stock ticker in the sidebar to begin.")

    st.write(
        "Start by analyzing a company such as AAPL, MSFT, "
        "GOOGL, AMZN, or NVDA."
    )

    st.subheader("Your investment research platform is coming together")

# No live profile drew the starred list (no ticker, or an error)
if not starred_state["drawn"]:
    with starred_box:
        render_starred()
