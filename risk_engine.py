import pandas as pd
import numpy as np
from pypfopt import expected_returns, risk_models, EfficientFrontier
import yfinance as yf
import logging

def get_risk_free_rate(default_rate: float = 0.04) -> float:
    """
    Attempts to fetch the live 10-Year Treasury Yield (^TNX) to use as the risk-free rate.
    Falls back to a safe default if network fails.
    """
    try:
        tnx = yf.Ticker("^TNX")
        history = tnx.history(period="5d")
        if not history.empty:
            # ^TNX is quoted in percentage points (e.g., 4.25), convert to decimal
            latest_yield = history['Close'].iloc[-1] / 100.0
            # Ensure it's a sane positive value, else fallback
            if 0.0 < latest_yield < 0.20:
                return float(latest_yield)
    except Exception as e:
        logging.warning(f"Failed to fetch live ^TNX yield, using default {default_rate}. Error: {e}")

    return default_rate

def optimize_portfolio(price_df: pd.DataFrame, risk_free_rate: float = None) -> tuple[dict, str]:
    """
    Executes a Mean-Variance Optimization to find the Maximum Sharpe Ratio allocation.

    Parameters:
        price_df (pd.DataFrame): Historical adjusted closing prices for multiple assets.
                                 Columns = Tickers, Rows = Dates.
        risk_free_rate (float): Optional override for the risk-free rate.

    Returns:
        tuple: (dict mapping tickers to weights, str containing alert message)
        Returns an equally weighted baseline if optimization fails mathematically.
    """
    if not isinstance(price_df, pd.DataFrame) or price_df.empty:
        return {}, "Empty price data provided for optimization."

    tickers = price_df.columns.tolist()
    num_assets = len(tickers)

    # Mathematical Input Validation:
    # Check for NaN, Inf, and ensure sufficient observations (rows > columns)
    if price_df.isnull().values.any():
        return _equal_weight_fallback(tickers, "Asset price history contains missing values (NaN).")

    if np.isinf(price_df.values).any():
        return _equal_weight_fallback(tickers, "Asset price history contains infinite values.")

    if len(price_df) <= num_assets:
        return _equal_weight_fallback(tickers, f"Insufficient historical data ({len(price_df)} days) to optimize {num_assets} assets.")

    if risk_free_rate is None:
        risk_free_rate = get_risk_free_rate()

    try:
        # Calculate expected annualized returns and sample covariance matrix
        # Covariance mapping is crucial as it measures how assets move together;
        # lower correlation across the matrix allows for better diversification.
        mu = expected_returns.mean_historical_return(price_df)
        S = risk_models.sample_cov(price_df)

        # Initialize Efficient Frontier solver
        ef = EfficientFrontier(mu, S)

        # Solve for Maximum Sharpe Ratio
        # Sharpe Ratio measures return per unit of risk. The higher the ratio, the better.
        raw_weights = ef.max_sharpe(risk_free_rate=risk_free_rate)

        # Clean weights to remove extremely small allocations
        cleaned_weights = ef.clean_weights()

        return dict(cleaned_weights), ""

    except Exception as e:
        logging.error(f"Optimization failure: {e}")
        return _equal_weight_fallback(tickers, "Covariance matrix is non-invertible or optimization failed to converge.")

def _equal_weight_fallback(tickers: list, reason: str) -> tuple[dict, str]:
    """
    Provides a safe, equally-weighted baseline portfolio when mathematical optimization fails.
    """
    num_assets = len(tickers)
    if num_assets == 0:
        return {}, "No assets available to allocate."

    weight = 1.0 / num_assets
    allocation = {ticker: weight for ticker in tickers}
    msg = f"Optimization failed: {reason}. Returning an equally-weighted baseline allocation."
    return allocation, msg
