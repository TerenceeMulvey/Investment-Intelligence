import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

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

    # Only return plain data (dict / DataFrames). The yf.Ticker object itself
    # can't be pickled, and st.cache_data must pickle everything it returns.
    return info, history, financials, balance_sheet, cashflow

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
LONG_RUN_GROWTH = 0.025           # roughly long-run inflation / nominal GDP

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

def estimate_fcf_growth(cashflow, financials, info):
    """
    Blend historical FCF growth, historical revenue growth and analyst
    growth estimates. The median keeps one odd year from dominating.
    """
    signals = {}

    fcf_cagr = calculate_cagr(get_row_history(cashflow, "Free Cash Flow"))
    if fcf_cagr is not None:
        signals["Historical FCF growth"] = fcf_cagr

    revenue_cagr = calculate_cagr(get_row_history(financials, "Total Revenue"))
    if revenue_cagr is not None:
        signals["Historical revenue growth"] = revenue_cagr

    for key, label in [
        ("earningsGrowth", "Analyst earnings growth"),
        ("revenueGrowth", "Analyst revenue growth"),
    ]:
        value = safe_value(info, key)
        if value is not None:
            signals[label] = float(value)

    if not signals:
        return 0.05, signals

    growth = float(np.median(list(signals.values())))

    # Keep five-year growth within a realistic band
    return clamp(growth, -0.05, 0.20), signals

def estimate_discount_rate(info, financials, risk_free_rate):
    """Weighted average cost of capital (WACC) using CAPM for equity."""
    beta = safe_value(info, "beta")
    beta = clamp(float(beta), 0.5, 3.0) if beta is not None else 1.0

    cost_of_equity = risk_free_rate + beta * EQUITY_RISK_PREMIUM

    market_cap = safe_value(info, "marketCap", 0) or 0
    total_debt = safe_value(info, "totalDebt", 0) or 0

    tax_rate = get_latest_value(financials, "Tax Rate For Calcs")
    tax_rate = clamp(tax_rate, 0.0, 0.35) if tax_rate is not None else DEFAULT_TAX_RATE

    interest_expense = get_latest_value(financials, "Interest Expense")
    if interest_expense and total_debt > 0:
        cost_of_debt = clamp(abs(interest_expense) / total_debt, 0.02, 0.12)
    else:
        cost_of_debt = risk_free_rate + 0.015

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
        "Beta": beta,
        "Cost of equity": cost_of_equity,
        "After-tax cost of debt": after_tax_cost_of_debt,
        "Equity weight": equity_weight,
        "Debt weight": debt_weight,
    }

    return clamp(wacc, 0.07, 0.15), details

def estimate_terminal_growth(risk_free_rate, discount_rate):
    """
    Long-run growth forever can't outpace the economy, so cap it at
    roughly inflation, below the risk-free rate, and well below the
    discount rate (the DCF formula breaks if they get too close).
    """
    growth = min(LONG_RUN_GROWTH, risk_free_rate, discount_rate - 0.03)
    return clamp(growth, 0.01, LONG_RUN_GROWTH)

# PRELIMINARY DCF MODEL

def calculate_dcf(
    free_cash_flow,
    shares_outstanding,
    net_debt,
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

    projected_cash_flows = []
    current_fcf = free_cash_flow

    # Project free cash flow over the next five years
    for year in range(1, 6):
        current_fcf *= (1 + growth_rate)
        projected_cash_flows.append(current_fcf)

    # Discount projected cash flows
    present_value_cash_flows = sum(
        cash_flow / (1 + discount_rate) ** year
        for year, cash_flow in enumerate(projected_cash_flows, start=1)
    )

    # Terminal value
    terminal_fcf = projected_cash_flows[-1] * (1 + terminal_growth)

    terminal_value = terminal_fcf / (
        discount_rate - terminal_growth
    )

    present_terminal_value = terminal_value / (
        (1 + discount_rate) ** 5
    )

    enterprise_value = (
        present_value_cash_flows + present_terminal_value
    )

    equity_value = enterprise_value - net_debt

    intrinsic_value_per_share = equity_value / shares_outstanding

    return {
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "intrinsic_value_per_share": intrinsic_value_per_share,
        "projected_cash_flows": projected_cash_flows
    }

# SIDEBAR

st.sidebar.header("Company Analyzer")

ticker_input = st.sidebar.text_input(
    "Enter stock ticker",
    value="AAPL"
).upper().strip()

analyze_button = st.sidebar.button(
    "Analyze Company",
    type="primary",
    use_container_width=True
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
                cashflow
            ) = get_stock_data(ticker_input)

        if history.empty:
            st.error("No historical stock data found for this ticker.")
            st.stop()

        company_name = safe_value(
            info, "longName", ticker_input
        )

        current_price = safe_value(
            info, "currentPrice"
        )

        if current_price is None and not history.empty:
            current_price = float(history["Close"].iloc[-1])

        market_cap = safe_value(info, "marketCap")
        trailing_pe = safe_value(info, "trailingPE")
        forward_pe = safe_value(info, "forwardPE")
        price_to_book = safe_value(info, "priceToBook")
        dividend_yield = safe_value(info, "dividendYield")
        beta = safe_value(info, "beta")
        revenue = safe_value(info, "totalRevenue")
        profit_margin = safe_value(info, "profitMargins")
        return_on_equity = safe_value(info, "returnOnEquity")
        debt_to_equity = safe_value(info, "debtToEquity")

        # Price performance calculations
        start_price = float(history["Close"].iloc[0])
        latest_price = float(history["Close"].iloc[-1])

        total_price_return = (
            (latest_price / start_price) - 1
        ) * 100

        year_return = None

        if len(history) > 252:
            year_ago_price = float(history["Close"].iloc[-252])

            year_return = (
                (latest_price / year_ago_price) - 1
            ) * 100

        # ====================================================
        # COMPANY HEADER
        # ====================================================

        st.header(company_name)

        st.caption(
            f"{ticker_input} | "
            f"{safe_value(info, 'sector', 'N/A')} | "
            f"{safe_value(info, 'industry', 'N/A')}"
        )

        # ====================================================
        # TOP METRICS
        # ====================================================

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Stock Price",
            f"${current_price:,.2f}" if current_price else "N/A"
        )

        col2.metric(
            "Market Capitalization",
            format_number(market_cap)
        )

        col3.metric(
            "Trailing P/E",
            f"{trailing_pe:.2f}" if trailing_pe else "N/A"
        )

        col4.metric(
            "Forward P/E",
            f"{forward_pe:.2f}" if forward_pe else "N/A"
        )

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
                "5-Year Price Return",
                f"{total_price_return:.2f}%"
            )

            col2.metric(
                "1-Year Price Return",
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
                    f"{debt_to_equity:.2f}"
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

            latest_fcf = get_latest_value(
                cashflow, "Free Cash Flow"
            )

            if latest_fcf is None:
                operating_cash_flow = get_latest_value(
                    cashflow, "Operating Cash Flow"
                )

                capex = get_latest_value(
                    cashflow, "Capital Expenditure"
                )

                if operating_cash_flow is not None and capex is not None:
                    latest_fcf = operating_cash_flow - abs(capex)

            shares = safe_value(
                info, "sharesOutstanding"
            )

            total_debt = safe_value(
                info, "totalDebt", 0
            ) or 0

            cash = safe_value(
                info, "totalCash", 0
            ) or 0

            net_debt = total_debt - cash

            st.write(
                "Latest reported free cash flow:",
                format_number(latest_fcf)
            )

            st.write(
                "Shares outstanding:",
                f"{shares:,.0f}" if shares else "N/A"
            )

            # ---- Auto-calculated assumptions ----

            risk_free_rate = get_risk_free_rate()

            auto_growth, growth_signals = estimate_fcf_growth(
                cashflow, financials, info
            )

            auto_discount, wacc_details = estimate_discount_rate(
                info, financials, risk_free_rate
            )

            auto_terminal = estimate_terminal_growth(
                risk_free_rate, auto_discount
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Annual FCF Growth (5 yr)",
                f"{auto_growth:.2%}"
            )

            col2.metric(
                "Discount Rate (WACC)",
                f"{auto_discount:.2%}"
            )

            col3.metric(
                "Terminal Growth",
                f"{auto_terminal:.2%}"
            )

            with st.expander("How these were calculated"):

                st.markdown(
                    "**FCF growth**: median of the signals below, "
                    "kept between -5% and 20%."
                )
                for label, value in growth_signals.items():
                    st.write(f"- {label}: {value:.2%}")

                st.markdown(
                    "**Discount rate**: WACC. Cost of equity = "
                    "risk-free rate + beta × "
                    f"{EQUITY_RISK_PREMIUM:.1%} market premium, "
                    "blended with after-tax cost of debt by market "
                    "cap and debt. Kept between 7% and 15%."
                )
                for label, value in wacc_details.items():
                    if label == "Beta":
                        st.write(f"- {label}: {value:.2f}")
                    else:
                        st.write(f"- {label}: {value:.2%}")

                st.markdown(
                    "**Terminal growth**: long-run growth of "
                    f"{LONG_RUN_GROWTH:.1%} (about inflation), capped "
                    "below the risk-free rate and at least 3 points "
                    "below the discount rate."
                )

            # Optional manual override. Keys include the ticker so the
            # sliders reset to the calculated values for each company.
            with st.expander("Adjust assumptions (optional)"):

                adj1, adj2, adj3 = st.columns(3)

                with adj1:
                    growth_rate = st.slider(
                        "Annual FCF growth",
                        min_value=-10.0,
                        max_value=40.0,
                        value=round(auto_growth * 200) / 2,
                        step=0.5,
                        key=f"growth_{ticker_input}"
                    ) / 100

                with adj2:
                    discount_rate = st.slider(
                        "Discount rate",
                        min_value=5.0,
                        max_value=20.0,
                        value=round(auto_discount * 200) / 2,
                        step=0.5,
                        key=f"discount_{ticker_input}"
                    ) / 100

                with adj3:
                    terminal_growth = st.slider(
                        "Terminal growth rate",
                        min_value=0.0,
                        max_value=5.0,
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

            if latest_fcf is None or shares is None:
                st.error(
                    "Insufficient free cash flow or share data "
                    "to calculate a valuation."
                )

            elif latest_fcf <= 0:
                st.error(
                    "This preliminary DCF requires positive free "
                    "cash flow. We will later add alternative "
                    "valuation methods for companies with negative FCF."
                )

            elif discount_rate <= terminal_growth:
                st.error(
                    "Discount rate must exceed terminal growth."
                )

            else:

                dcf = calculate_dcf(
                    free_cash_flow=latest_fcf,
                    shares_outstanding=shares,
                    net_debt=net_debt,
                    growth_rate=growth_rate,
                    discount_rate=discount_rate,
                    terminal_growth=terminal_growth
                )

                intrinsic_value = dcf[
                    "intrinsic_value_per_share"
                ]

                upside = (
                    (intrinsic_value / current_price) - 1
                ) * 100

                margin_of_safety = (
                    (intrinsic_value - current_price)
                    / intrinsic_value
                ) * 100 if intrinsic_value > 0 else None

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

                projection_chart = go.Figure()

                projection_chart.add_trace(
                    go.Bar(
                        x=[
                            "Year 1",
                            "Year 2",
                            "Year 3",
                            "Year 4",
                            "Year 5"
                        ],
                        y=dcf["projected_cash_flows"],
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

            investment_amount = 1000.0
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
                # Keep extreme past runs from dominating
                historical_return = clamp(historical_return, -0.20, 0.30)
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
