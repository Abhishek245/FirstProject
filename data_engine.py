import yfinance as yf
import pandas as pd
import re
import logging

logging.basicConfig(level=logging.INFO)

def sanitize_ticker(ticker_str: str) -> str:
    """
    Sanitizes user input for ticker symbols.
    Strips whitespace, converts to uppercase, restricts to A-Z, 0-9.
    Limits to 5 characters for US Equities.
    Returns the sanitized string, or an empty string if invalid.
    """
    if not isinstance(ticker_str, str):
        return ""

    # Strip whitespace and uppercase
    ticker_str = ticker_str.strip().upper()

    # Enforce standard alphanumeric, max 5 chars
    if not re.fullmatch(r"^[A-Z0-9]{1,5}$", ticker_str):
        return ""

    return ticker_str

def fetch_historical_prices(ticker: str, period: str = "1y", interval: str = "1d") -> tuple[pd.DataFrame, str]:
    """
    Fetches historical OHLCV data for a ticker using yfinance.

    Parameters:
        ticker (str): The stock ticker (e.g. "AAPL").
        period (str): The time period to fetch (e.g. "1mo", "1y").
        interval (str): The timeframe per candle (e.g. "1d", "1wk").

    Returns:
        tuple: (pandas.DataFrame containing price data, str containing alert message)
        If an error occurs, the DataFrame will be empty and the message will describe the error.
    """
    clean_ticker = sanitize_ticker(ticker)

    if not clean_ticker:
        return pd.DataFrame(), f"Invalid ticker symbol: '{ticker}'. Please use 1-5 alphanumeric characters (e.g. AAPL)."

    try:
        # Wrap yf call in exception handler for rate limits/network issues
        yf_ticker = yf.Ticker(clean_ticker)
        df = yf_ticker.history(period=period, interval=interval)

        if df.empty:
            return pd.DataFrame(), f"No historical data found for {clean_ticker}. The symbol may be delisted or invalid."

        return df, ""

    except Exception as e:
        logging.error(f"Error fetching historical data for {clean_ticker}: {e}")
        return pd.DataFrame(), "A network error or rate limit occurred while fetching price data. Please try again later."


def fetch_financial_statements(ticker: str) -> tuple[dict, str]:
    """
    Fetches income statement, balance sheet, and cash flow for a ticker using yfinance.

    Parameters:
        ticker (str): The stock ticker (e.g. "AAPL").

    Returns:
        tuple: (dict containing 'income', 'balance_sheet', 'cash_flow' DataFrames, str containing alert message)
        If an error occurs, the DataFrames will be empty and the message will describe the error.
    """
    clean_ticker = sanitize_ticker(ticker)

    empty_statements = {
        "income": pd.DataFrame(),
        "balance_sheet": pd.DataFrame(),
        "cash_flow": pd.DataFrame()
    }

    if not clean_ticker:
        return empty_statements, f"Invalid ticker symbol: '{ticker}'. Please use 1-5 alphanumeric characters (e.g. AAPL)."

    try:
        yf_ticker = yf.Ticker(clean_ticker)

        # yfinance statements can sometimes return None or empty dfs, we capture them safely
        income = yf_ticker.financials
        balance_sheet = yf_ticker.balance_sheet
        cash_flow = yf_ticker.cashflow

        if income.empty and balance_sheet.empty and cash_flow.empty:
             return empty_statements, f"No financial statements found for {clean_ticker}."

        return {
            "income": income,
            "balance_sheet": balance_sheet,
            "cash_flow": cash_flow
        }, ""

    except Exception as e:
        logging.error(f"Error fetching statements for {clean_ticker}: {e}")
        return empty_statements, "A network error or rate limit occurred while fetching financial statements. Please try again later."
