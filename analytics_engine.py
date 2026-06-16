import pandas as pd
import vectorbt as vbt
import logging

def safe_int_cast(val, min_val: int = 1, max_val: int = 500, default: int = 50) -> int:
    """
    Safely casts an input to an integer within a strict boundary.
    Prevents algorithmic complexity DoS by rejecting extreme parameters.
    """
    try:
        val = int(val)
        if min_val <= val <= max_val:
            return val
    except (ValueError, TypeError):
        pass
    return default

def backtest_ma_crossover(price_series: pd.Series, fast_window: int = 50, slow_window: int = 200) -> tuple[dict, str]:
    """
    Executes a vectorized Moving Average (MA) crossover backtest using vectorbt.

    Parameters:
        price_series (pd.Series): Historical closing prices for a single asset.
        fast_window (int): Lookback period for the fast moving average.
        slow_window (int): Lookback period for the slow moving average.

    Returns:
        tuple: (dict containing performance metrics, str containing alert message)
        Returns empty metrics and an error message if the operation fails.
    """
    if not isinstance(price_series, pd.Series) or price_series.empty:
        return {}, "Invalid or empty price data provided for backtesting."

    # Enforce safe numeric boundaries
    fast_w = safe_int_cast(fast_window, 1, 500)
    slow_w = safe_int_cast(slow_window, 1, 500)

    if fast_w >= slow_w:
        return {}, "Fast moving average window must be strictly less than the slow window."

    if len(price_series) < slow_w:
        return {}, f"Not enough price history ({len(price_series)} days) to calculate the slow moving average ({slow_w} days)."

    try:
        # Calculate moving averages using vectorbt indicator factory
        fast_ma = vbt.MA.run(price_series, window=fast_w)
        slow_ma = vbt.MA.run(price_series, window=slow_w)

        # Generate boolean signals: True when fast crosses above slow, False when it crosses below
        entries = fast_ma.ma_crossed_above(slow_ma)
        exits = fast_ma.ma_crossed_below(slow_ma)

        # Build the portfolio from signals (isolated memory backtest, no external execution)
        portfolio = vbt.Portfolio.from_signals(price_series, entries, exits, freq='1d')

        # Extract easy-to-understand metrics
        # Total Return: Total percentage return of the strategy over the period
        total_return = portfolio.total_return()
        # Max Drawdown: Largest peak-to-trough drop in portfolio value
        max_drawdown = portfolio.max_drawdown()
        # Win Rate: Percentage of trades that resulted in a profit
        win_rate = portfolio.trades.win_rate()

        metrics = {
            "Total Return": total_return,
            "Max Drawdown": max_drawdown,
            "Win Rate": win_rate,
            "Total Trades": portfolio.trades.count(),
            # Expose the portfolio object for charting in the UI layer
            "portfolio_obj": portfolio
        }

        return metrics, ""

    except Exception as e:
        logging.error(f"Error executing backtest: {e}")
        return {}, "An error occurred during strategy simulation. Please check your parameters."

def screen_fundamentals(info_dict: dict, max_pe: float = 30.0, min_roe: float = 0.10) -> tuple[bool, str]:
    """
    Screens a single asset's fundamental dictionary against user-defined criteria.

    Parameters:
        info_dict (dict): Dictionary of fundamental metrics (typically from yfinance Ticker.info)
        max_pe (float): Maximum acceptable Price-to-Earnings ratio.
        min_roe (float): Minimum acceptable Return on Equity.

    Returns:
        tuple: (bool indicating if the asset passed the screen, str containing an alert/info message)
    """
    if not isinstance(info_dict, dict):
        return False, "Invalid fundamental data format."

    # Safely extract metrics, defaulting to None if missing
    pe = info_dict.get("trailingPE")
    roe = info_dict.get("returnOnEquity")

    reasons = []
    passed = True

    if pe is None:
        reasons.append("P/E missing")
        passed = False
    elif pe > max_pe:
        reasons.append(f"P/E ({pe:.2f}) > {max_pe}")
        passed = False

    if roe is None:
        reasons.append("ROE missing")
        passed = False
    elif roe < min_roe:
        reasons.append(f"ROE ({roe:.4f}) < {min_roe}")
        passed = False

    msg = "Passed criteria." if passed else "Failed criteria: " + ", ".join(reasons)
    return passed, msg
