import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import html
from typing import List

# Internal Modules
import data_engine
import analytics_engine
import risk_engine

# ----------------------------------------------------------------------------
# SESSION & STATE MANAGEMENT
# ----------------------------------------------------------------------------
CONFIG_FILE = "terminal_config.json"

def load_config() -> dict:
    """Safely loads cross-session configuration from local JSON."""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                data = json.load(f)
                # Defensive type checking
                if isinstance(data, dict):
                    return data
        except Exception:
            pass # Fallback to empty if corrupted
    return {"tickers": ["AAPL", "MSFT"]}

def save_config(config: dict):
    """Safely writes configuration to local JSON."""
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f)
    except Exception:
        pass

# Initialize Session State
if "config" not in st.session_state:
    st.session_state.config = load_config()

# ----------------------------------------------------------------------------
# UI CONFIGURATION & CUSTOM CSS (Dark Mode Retro Terminal)
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Open-Source Financial Terminal", layout="wide", initial_sidebar_state="expanded")

def inject_custom_css():
    """Injects high-contrast, dark-mode CSS directly into the Streamlit app to mitigate XSS and control styling."""
    st.markdown(
        """
        <style>
        /* Base Dark Theme overrides */
        .stApp {
            background-color: #0E1117;
            color: #C6D4DF;
            font-family: 'Courier New', monospace;
        }

        /* Headers & Accents */
        h1, h2, h3, h4 {
            color: #00FF00 !important; /* Neon Green */
        }

        /* Metric Cards */
        [data-testid="stMetricValue"] {
            color: #00BFFF !important; /* Sharp Blue */
        }

        /* Dataframes & Tables */
        .stDataFrame {
            background-color: #1A1F24;
            border: 1px solid #333;
        }

        /* Error Banners */
        .stAlert {
            color: #FFBF00 !important; /* Amber for warnings */
        }
        </style>
        """,
        unsafe_allow_html=True
    )

inject_custom_css()

# ----------------------------------------------------------------------------
# SIDEBAR / GLOBAL CONTROLS
# ----------------------------------------------------------------------------
st.sidebar.title("Terminal Controls")

# Ticker Input - Strictly Sanitized
raw_ticker_input = st.sidebar.text_input(
    "Add Asset Ticker",
    help="Enter a standard US equity ticker (1-5 alphanumeric characters). Whitespace is automatically stripped."
)

if st.sidebar.button("Add Ticker"):
    clean_t = data_engine.sanitize_ticker(raw_ticker_input)
    if clean_t and clean_t not in st.session_state.config["tickers"]:
        st.session_state.config["tickers"].append(clean_t)
        save_config(st.session_state.config)
        st.sidebar.success(f"Added {clean_t}")
    elif not clean_t:
        st.sidebar.error("Invalid ticker format.")

st.sidebar.subheader("Active Workspace")
# Render safely escaped tickers
for t in st.session_state.config["tickers"]:
    st.sidebar.text(html.escape(t))

if st.sidebar.button("Clear Workspace"):
    st.session_state.config["tickers"] = []
    save_config(st.session_state.config)
    st.rerun()

# ----------------------------------------------------------------------------
# MAIN LAYOUT: MULTI-TAB ASSEMBLY
# ----------------------------------------------------------------------------
st.title("FINANCIAL TERMINAL: O.S. EDITION")

tab1, tab2, tab3 = st.tabs(["[A] Market Charting", "[B] Fundamentals", "[C] Backtesting & Risk"])

# ---------------- TAB A: Market Charting ----------------
with tab1:
    st.header("Price & Volume Analytics")
    if not st.session_state.config["tickers"]:
        st.warning("Please add a ticker to the workspace via the sidebar.")
    else:
        # Select single asset for detailed chart
        selected_ticker = st.selectbox("Select Asset for Charting", st.session_state.config["tickers"])
        time_period = st.select_slider("Time Horizon", options=["1mo", "3mo", "6mo", "1y", "2y", "5y"], value="1y")

        with st.spinner(f"Fetching data for {selected_ticker}..."):
            prices_df, err_msg = data_engine.fetch_historical_prices(selected_ticker, period=time_period)

            if err_msg:
                st.error(html.escape(err_msg))
            elif not prices_df.empty:
                # Plotly Candlestick
                fig = go.Figure(data=[go.Candlestick(
                    x=prices_df.index,
                    open=prices_df['Open'],
                    high=prices_df['High'],
                    low=prices_df['Low'],
                    close=prices_df['Close'],
                    name=selected_ticker
                )])
                fig.update_layout(
                    title=f"{selected_ticker} - {time_period}",
                    template="plotly_dark",
                    paper_bgcolor="#0E1117",
                    plot_bgcolor="#1A1F24",
                    xaxis_rangeslider_visible=False
                )
                st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB B: Fundamentals ----------------
with tab2:
    st.header("Corporate Fundamentals")
    if not st.session_state.config["tickers"]:
        st.warning("Workspace empty.")
    else:
        f_ticker = st.selectbox("Select Asset for Statements", st.session_state.config["tickers"], key="f_tick")

        with st.spinner("Fetching financial statements..."):
            stats, f_err = data_engine.fetch_financial_statements(f_ticker)

            if f_err:
                st.error(html.escape(f_err))
            else:
                s_tab1, s_tab2, s_tab3 = st.tabs(["Income", "Balance Sheet", "Cash Flow"])

                with s_tab1:
                    st.dataframe(stats["income"], use_container_width=True)
                with s_tab2:
                    st.dataframe(stats["balance_sheet"], use_container_width=True)
                with s_tab3:
                    st.dataframe(stats["cash_flow"], use_container_width=True)

# ---------------- TAB C: Backtesting & Risk ----------------
with tab3:
    st.header("Quantitative Modeling")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Moving Average Backtester")
        bt_ticker = st.selectbox("Select Asset", st.session_state.config["tickers"], key="bt_tick") if st.session_state.config["tickers"] else None

        fast_ma = st.number_input("Fast MA Window (Days)", min_value=1, max_value=500, value=50,
                                  help="Lookback period for the short-term moving average.")
        slow_ma = st.number_input("Slow MA Window (Days)", min_value=1, max_value=500, value=200,
                                  help="Lookback period for the long-term moving average. Must be greater than Fast MA.")

        if st.button("Run Simulation"):
            if bt_ticker:
                with st.spinner("Simulating..."):
                    bt_df, e = data_engine.fetch_historical_prices(bt_ticker, period="5y")
                    if e:
                        st.error(html.escape(e))
                    else:
                        metrics, bt_err = analytics_engine.backtest_ma_crossover(bt_df['Close'], fast_ma, slow_ma)
                        if bt_err:
                            st.error(html.escape(bt_err))
                        else:
                            st.success("Simulation Complete")
                            st.metric("Total Return", f"{metrics['Total Return']*100:.2f}%")
                            st.metric("Max Drawdown", f"{metrics['Max Drawdown']*100:.2f}%")
                            st.metric("Win Rate", f"{metrics['Win Rate']*100:.2f}%")
                            st.metric("Total Trades", metrics['Total Trades'])

    with col2:
        st.subheader("2. MVO Portfolio Optimization")
        override_rfr = st.checkbox("Override Default Risk-Free Rate?")
        custom_rfr = st.number_input("Custom Rate (%)", value=4.0) / 100.0 if override_rfr else None

        if st.button("Optimize Active Workspace"):
            if len(st.session_state.config["tickers"]) < 2:
                st.warning("Please add at least 2 tickers to the workspace for portfolio optimization.")
            else:
                with st.spinner("Building covariance matrix and solving..."):
                    # Batch fetch 1y prices for all active tickers
                    price_dict = {}
                    for t in st.session_state.config["tickers"]:
                        df, _ = data_engine.fetch_historical_prices(t, period="1y")
                        if not df.empty:
                            price_dict[t] = df['Close']

                    if not price_dict:
                         st.error("Failed to retrieve price data for workspace assets.")
                    else:
                        multi_prices = pd.DataFrame(price_dict)
                        multi_prices.dropna(axis=1, how='all', inplace=True) # Drop assets with completely missing data
                        multi_prices.ffill(inplace=True) # Forward fill missing inner dates
                        multi_prices.bfill(inplace=True)

                        weights, opt_msg = risk_engine.optimize_portfolio(multi_prices, risk_free_rate=custom_rfr)

                        if opt_msg:
                            st.warning(html.escape(opt_msg))

                        # Display Weights
                        weight_df = pd.DataFrame(list(weights.items()), columns=["Asset", "Target Allocation"])
                        weight_df["Target Allocation"] = weight_df["Target Allocation"].apply(lambda x: f"{x*100:.2f}%")
                        st.table(weight_df)
