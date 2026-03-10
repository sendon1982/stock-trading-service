# Project Overview

This is a Python-based service named `yfinance-service`, part of a larger `stock-trading-service` system. Its primary function is to interact with financial data using the `yfinance` library and implement day trading strategies based on price range analysis and opening price significance.

The project now contains a comprehensive backtesting script that analyzes S&P 500 stocks based on large/small price ranges and opening price behavior, with visualization capabilities.

## Building and Running

The project uses specific Python dependencies defined in `requirements.txt`.

To run the application, use the following command (with the Python interpreter located at `/home/mjiang/ai_env/`):

```bash
python3 main.py
```

## Trading Strategy

The implemented strategy follows these rules:
- If the opening price is higher than the previous day's close price -> LONG position
- If the opening price is lower than the previous day's close price -> SHORT position
- Hold position if price doesn't go against the open direction during the day
- Close position at market close

## HTML Report Generation

The system includes a separate script (generate_html_report.py) that creates an interactive HTML report for easy viewing of backtest results with color-coded win/loss indicators.

## Development Conventions

The project follows a systematic approach to:
- Fetch S&P 500 stock symbols dynamically
- Calculate large (20-day) and small (5-day) price ranges
- Identify breakout and breakdown patterns
- Implement day trading with proper position sizing
- Track comprehensive performance metrics
- Generate visualizations for strategy validation