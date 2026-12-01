import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json
from datetime import datetime
from pathlib import Path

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
    peer_tickers = tuple(dict.fromkeys(
        p.strip().upper() for p in peer_input.split(",")
        if p.strip() and p.strip().upper() != ticker
    ))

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

# SIDEBAR

# STARRED TICKERS
# Persisted to a JSON file beside the app so stars survive restarts.

WATCHLIST_PATH = Path(__file__).with_name("watchlist.json")


def load_starred():
    try:
        data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
        return [str(t).upper() for t in data if str(t).strip()]
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        return []


def save_starred(tickers):
    WATCHLIST_PATH.write_text(json.dumps(tickers, indent=2), encoding="utf-8")


def toggle_star(ticker):
    starred = st.session_state.starred
    if ticker in starred:
        starred.remove(ticker)
    else:
        starred.append(ticker)
    save_starred(starred)


def open_ticker(ticker):
    # Runs as a button callback, i.e. before the ticker widget is drawn.
    # The button lives in a fragment, so flag a full-app rerun too.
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
                "primary" if starred_ticker == st.session_state.ticker
                .upper().strip() else "secondary"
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

ticker_input = st.sidebar.text_input(
    "Enter stock ticker",
    key="ticker"
).upper().strip()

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

        market_cap = safe_value(info, "marketCap")
        trailing_pe = safe_value(info, "trailingPE")
        forward_pe = safe_value(info, "forwardPE")
        price_to_book = safe_value(info, "priceToBook")
        beta = safe_value(info, "beta")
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
            st.header(company_name)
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

        st.caption(
            f"{ticker_input} | "
            f"{safe_value(info, 'sector', 'N/A')} | "
            f"{safe_value(info, 'industry', 'N/A')}"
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
                "Stock Price",
                f"${price:,.2f}" if price else "N/A",
                delta=(
                    f"{change:+,.2f} "
                    f"({change / float(prior_close):+.2%})"
                    if change is not None else None
                ),
            )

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

        tab1, tab2, tab3, tab4 = st.tabs([
            "Overview",
            "Financials",
            "Valuation",
            "Growth"
        ])

        # ====================================================
        # OVERVIEW TAB
        # ====================================================

        with tab1:

            st.subheader("Historical Stock Performance")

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

            st.subheader("Company Description")

            description = safe_value(
                info,
                "longBusinessSummary",
                "Company description unavailable."
            )

            st.write(description)

            st.subheader("Company Metrics")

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

    except Exception as e:

        st.error(
            f"Unable to analyze {ticker_input}. "
            f"Please verify the ticker symbol."
        )

        st.exception(e)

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
