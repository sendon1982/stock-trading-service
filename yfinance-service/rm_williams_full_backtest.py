import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')

def get_sp500_symbols():
    """
    Fetch S&P 500 symbols from Wikipedia
    """
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        response = requests.get(url, headers=headers)
        table = pd.read_html(response.content)[0]
        symbols = table['Symbol'].tolist()
        # Replace '.' with '-' in symbols (some exchanges use '-' instead of '.')
        symbols = [symbol.replace('.', '-') for symbol in symbols]
        return symbols
    except Exception as e:
        print(f"Error fetching S&P 500 symbols: {e}")
        # Return a small sample if Wikipedia fetch fails
        return ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']

def calculate_price_ranges(df):
    """
    Calculate large and small price ranges based on recent highs/lows
    """
    # Calculate rolling high and low for different periods
    df['large_range_high'] = df['High'].rolling(window=20).max()  # 20-day large range
    df['large_range_low'] = df['Low'].rolling(window=20).min()   # 20-day large range
    
    df['small_range_high'] = df['High'].rolling(window=5).max()  # 5-day small range
    df['small_range_low'] = df['Low'].rolling(window=5).min()    # 5-day small range
    
    # Calculate range sizes
    df['large_range_size'] = df['large_range_high'] - df['large_range_low']
    df['small_range_size'] = df['small_range_high'] - df['small_range_low']
    
    # Calculate midpoints
    df['large_range_mid'] = (df['large_range_high'] + df['large_range_low']) / 2
    df['small_range_mid'] = (df['small_range_high'] + df['small_range_low']) / 2
    
    return df

def identify_signals_open_based(df):
    """
    Identify trading signals based on the RM Williams strategy:
    - If open price is higher than previous day's close, consider LONG
    - If open price is lower than previous day's close, consider SHORT
    - Hold if price never goes against the open direction
    - Close at market close
    """
    # Initialize signal columns
    df['long_signal'] = False
    df['short_signal'] = False
    df['should_hold'] = False
    
    # Long signal: Open price is higher than previous day's close
    df['long_signal'] = df['Open'] > df['Close'].shift(1)
    
    # Short signal: Open price is lower than previous day's close
    df['short_signal'] = df['Open'] < df['Close'].shift(1)
    
    # Determine if we should hold: price doesn't go against the open direction during the day
    # For long positions: price never goes below open
    # For short positions: price never goes above open
    df['low_below_open'] = df['Low'] < df['Open']
    df['high_above_open'] = df['High'] > df['Open']
    
    return df

def backtest_open_strategy(df, initial_capital=1000, position_size_pct=0.1):
    """
    Backtest the RM Williams strategy:
    - If open price > previous day's close -> LONG
    - If open price < previous day's close -> SHORT
    - Hold if price doesn't go against the open direction
    - Close at market close
    """
    df['position'] = 0.0  # 0: no position, 1: long, -1: short (float to accommodate decimal values)
    df['cash'] = float(initial_capital)
    df['portfolio_value'] = float(initial_capital)
    df['shares'] = 0.0
    df['entry_price'] = 0.0
    df['exit_price'] = 0.0
    df['daily_pnl'] = 0.0
    df['trade_type'] = ''  # For logging trade types
    df['holding_status'] = ''  # Track holding status
    
    for i in range(1, len(df)):
        open_price = df['Open'].iloc[i]
        close_price = df['Close'].iloc[i]
        high_price = df['High'].iloc[i]
        low_price = df['Low'].iloc[i]
        
        # Get current state
        prev_cash = df['cash'].iloc[i-1]
        prev_portfolio_value = df['portfolio_value'].iloc[i-1]
        
        # Start each day with no position (since we're day trading)
        df.at[df.index[i], 'position'] = 0.0
        df.at[df.index[i], 'shares'] = 0.0
        df.at[df.index[i], 'entry_price'] = 0.0
        df.at[df.index[i], 'exit_price'] = 0.0
        df.at[df.index[i], 'daily_pnl'] = 0.0
        df.at[df.index[i], 'trade_type'] = ''
        df.at[df.index[i], 'holding_status'] = ''
        
        # New long signal for today - open price higher than previous day's close
        if df['long_signal'].iloc[i]:
            # Calculate position size based on percentage of portfolio
            position_size = min(prev_portfolio_value * position_size_pct, prev_cash)  # Don't over-leverage
            shares_to_buy = int(position_size / open_price)
            
            if shares_to_buy > 0 and prev_cash >= (shares_to_buy * open_price):
                entry_cost = shares_to_buy * open_price
                
                df.at[df.index[i], 'position'] = 1.0
                df.at[df.index[i], 'shares'] = float(shares_to_buy)
                df.at[df.index[i], 'entry_price'] = open_price
                df.at[df.index[i], 'cash'] = prev_cash - entry_cost
                df.at[df.index[i], 'trade_type'] = 'LONG_SIGNAL'
                df.at[df.index[i], 'holding_status'] = 'ENTER_LONG'
        
        # New short signal for today - open price lower than previous day's close
        elif df['short_signal'].iloc[i]:
            # Calculate position size based on percentage of portfolio
            position_size = min(prev_portfolio_value * position_size_pct, prev_cash)  # Don't over-leverage
            shares_to_short = int(position_size / open_price)
            
            if shares_to_short > 0 and prev_cash >= (shares_to_short * open_price):
                short_proceeds = shares_to_short * open_price  # Money received from shorting
                
                df.at[df.index[i], 'position'] = -1.0
                df.at[df.index[i], 'shares'] = float(shares_to_short)
                df.at[df.index[i], 'entry_price'] = open_price
                df.at[df.index[i], 'cash'] = prev_cash + short_proceeds
                df.at[df.index[i], 'trade_type'] = 'SHORT_SIGNAL'
                df.at[df.index[i], 'holding_status'] = 'ENTER_SHORT'
        
        # Check if we should hold today's position based on the rule:
        # For long: if price never goes under open price, hold until close
        if df['position'].iloc[i] == 1.0:  # Currently in a long position
            # Check if today's low has gone under the open price
            if low_price < open_price:
                # Price went under open, so we don't hold - sell immediately
                shares_held = df['shares'].iloc[i]
                exit_proceeds = shares_held * close_price
                entry_cost = shares_held * df['entry_price'].iloc[i]
                pnl = exit_proceeds - entry_cost
                
                df.at[df.index[i], 'position'] = 0.0
                df.at[df.index[i], 'shares'] = 0.0
                df.at[df.index[i], 'exit_price'] = close_price
                df.at[df.index[i], 'cash'] = df['cash'].iloc[i] - entry_cost + exit_proceeds
                df.at[df.index[i], 'daily_pnl'] = pnl
                df.at[df.index[i], 'trade_type'] = 'EXIT_LONG_EARLY'
                df.at[df.index[i], 'holding_status'] = 'LONG_NO_HOLD_BREAK'
            else:
                # Price did not go under open, so we continue holding until close
                # We sell at close price at the end of the day
                shares_held = df['shares'].iloc[i]
                exit_proceeds = shares_held * close_price
                entry_cost = shares_held * df['entry_price'].iloc[i]
                pnl = exit_proceeds - entry_cost
                
                df.at[df.index[i], 'position'] = 0.0
                df.at[df.index[i], 'shares'] = 0.0
                df.at[df.index[i], 'exit_price'] = close_price
                df.at[df.index[i], 'cash'] = df['cash'].iloc[i] - entry_cost + exit_proceeds
                df.at[df.index[i], 'daily_pnl'] = pnl
                df.at[df.index[i], 'trade_type'] = 'EXIT_LONG_HOLD_CLOSE'
                df.at[df.index[i], 'holding_status'] = 'LONG_HOLD_SELL_CLOSE'
        
        # Check if we should hold today's short position based on the rule:
        # For short: if price never goes over open price, hold until close
        elif df['position'].iloc[i] == -1.0:  # Currently in a short position
            # Check if today's high has gone over the open price
            if high_price > open_price:
                # Price went over open, so we don't hold - cover immediately
                shares_held = df['shares'].iloc[i]
                cover_cost = shares_held * close_price  # Cost to buy back shares
                short_proceeds = shares_held * df['entry_price'].iloc[i]  # Original proceeds from short
                pnl = short_proceeds - cover_cost
                
                df.at[df.index[i], 'position'] = 0.0
                df.at[df.index[i], 'shares'] = 0.0
                df.at[df.index[i], 'exit_price'] = close_price
                df.at[df.index[i], 'cash'] = df['cash'].iloc[i] + short_proceeds - cover_cost
                df.at[df.index[i], 'daily_pnl'] = pnl
                df.at[df.index[i], 'trade_type'] = 'EXIT_SHORT_EARLY'
                df.at[df.index[i], 'holding_status'] = 'SHORT_NO_HOLD_BREAK'
            else:
                # Price did not go over open, so we continue holding until close
                # We cover at close price at the end of the day
                shares_held = df['shares'].iloc[i]
                cover_cost = shares_held * close_price  # Cost to buy back shares
                short_proceeds = shares_held * df['entry_price'].iloc[i]  # Original proceeds from short
                pnl = short_proceeds - cover_cost
                
                df.at[df.index[i], 'position'] = 0.0
                df.at[df.index[i], 'shares'] = 0.0
                df.at[df.index[i], 'exit_price'] = close_price
                df.at[df.index[i], 'cash'] = df['cash'].iloc[i] + short_proceeds - cover_cost
                df.at[df.index[i], 'daily_pnl'] = pnl
                df.at[df.index[i], 'trade_type'] = 'EXIT_SHORT_HOLD_CLOSE'
                df.at[df.index[i], 'holding_status'] = 'SHORT_HOLD_COVER_CLOSE'
        
        # If no trade occurred, carry forward cash
        if df['position'].iloc[i] == 0.0 and df['trade_type'].iloc[i] == '':
            df.at[df.index[i], 'cash'] = prev_cash
        
        # Calculate portfolio value (cash + any gains from positions)
        # Since we close positions daily, portfolio value is just cash
        df.at[df.index[i], 'portfolio_value'] = df['cash'].iloc[i]
    
    return df

def analyze_stock_open_strategy(symbol, start_date="2015-01-01", end_date="2024-12-31", initial_capital=1000):
    """
    Analyze a single stock based on the RM Williams strategy
    """
    try:
        # Download stock data for 10 years
        stock = yf.Ticker(symbol)
        df = stock.history(start=start_date, end=end_date)
        
        if df.empty:
            print(f"No data found for {symbol}")
            return None
            
        # Calculate price ranges
        df = calculate_price_ranges(df)
        
        # Identify signals based on RM Williams strategy
        df = identify_signals_open_based(df)
        
        # Backtest strategy
        df = backtest_open_strategy(df, initial_capital=initial_capital)
        
        # Calculate performance metrics
        initial_value = df['portfolio_value'].iloc[0]
        final_value = df['portfolio_value'].iloc[-1]
        total_return = ((final_value / initial_value) - 1) * 100
        
        # Calculate drawdown
        cumulative_returns = df['portfolio_value']
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # Count trades
        trade_count = len(df[df['trade_type'] != ''])
        winning_trades = len(df[df['daily_pnl'] > 0])
        losing_trades = len(df[df['daily_pnl'] < 0])
        
        # Calculate additional metrics
        avg_win = df[df['daily_pnl'] > 0]['daily_pnl'].mean() if winning_trades > 0 else 0
        avg_loss = df[df['daily_pnl'] < 0]['daily_pnl'].mean() if losing_trades > 0 else 0
        profit_factor = abs(avg_win * winning_trades / (avg_loss * losing_trades)) if losing_trades > 0 else float('inf')
        
        # Separate long and short trades
        long_trades = df[df['trade_type'].str.contains('LONG', na=False)]
        short_trades = df[df['trade_type'].str.contains('SHORT', na=False)]
        long_wins = len(long_trades[long_trades['daily_pnl'] > 0])
        long_losses = len(long_trades[long_trades['daily_pnl'] < 0])
        short_wins = len(short_trades[short_trades['daily_pnl'] > 0])
        short_losses = len(short_trades[short_trades['daily_pnl'] < 0])
        
        results = {
            'symbol': symbol,
            'total_return': total_return,
            'max_drawdown': max_drawdown,
            'final_portfolio_value': final_value,
            'initial_portfolio_value': initial_value,
            'trade_count': trade_count,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': winning_trades / max(trade_count, 1) * 100 if trade_count > 0 else 0,
            'avg_return_per_trade': df['daily_pnl'].mean() if trade_count > 0 else 0,
            'profit_factor': profit_factor,
            'best_trade': df['daily_pnl'].max() if trade_count > 0 else 0,
            'worst_trade': df['daily_pnl'].min() if trade_count > 0 else 0,
            'sharpe_ratio': (df['daily_pnl'].mean() / df['daily_pnl'].std()) * np.sqrt(252) if df['daily_pnl'].std() != 0 else 0,
            'long_trades': len(long_trades),
            'short_trades': len(short_trades),
            'long_win_rate': long_wins / max(len(long_trades), 1) * 100,
            'short_win_rate': short_wins / max(len(short_trades), 1) * 100,
            'data': df
        }
        
        return results
    except Exception as e:
        print(f"Error analyzing {symbol}: {e}")
        return None

def backtest_rm_williams_all_stocks(start_date="2015-01-01", end_date="2024-12-31", initial_capital=1000):
    """
    Backtest the RM Williams strategy on ALL S&P 500 stocks for 10 years
    Starting with $1,000 investment per stock
    """
    print("RM Williams Day Trading Strategy - S&P 500 Full Index Backtest")
    print("=" * 70)
    print(f"Period: {start_date} to {end_date} (10 Years)")
    print(f"Starting Capital: ${initial_capital:,} per stock")
    print("Strategy: RM Williams Day Trading")
    print("- If open price > previous day's close -> LONG")
    print("- If open price < previous day's close -> SHORT")
    print("- Hold if price doesn't go against open direction, close at market close")
    print("-" * 70)
    
    print("Fetching S&P 500 symbols...")
    symbols = get_sp500_symbols()
    
    print(f"Total S&P 500 stocks to analyze: {len(symbols)}")
    
    results = []
    successful_analyses = 0
    failed_analyses = 0
    
    for i, symbol in enumerate(symbols):
        print(f"Analyzing {symbol} ({i+1}/{len(symbols)})...")
        result = analyze_stock_open_strategy(symbol, start_date=start_date, end_date=end_date, initial_capital=initial_capital)
        if result:
            results.append(result)
            successful_analyses += 1
            
            # Print summary for this stock
            print(f"  Total Return: {result['total_return']:.2f}%")
            print(f"  Max Drawdown: {result['max_drawdown']:.2f}%")
            print(f"  Trades: {result['trade_count']} ({result['winning_trades']}W/{result['losing_trades']}L)")
            print(f"  Win Rate: {result['win_rate']:.2f}%")
            print(f"  Long Trades: {result['long_trades']} (Win Rate: {result['long_win_rate']:.2f}%)")
            print(f"  Short Trades: {result['short_trades']} (Win Rate: {result['short_win_rate']:.2f}%)")
        else:
            failed_analyses += 1
            print(f"  Failed to analyze {symbol}")
        
        print("---")
        
        # Add a small delay to avoid overwhelming the API
        time.sleep(0.1)
    
    # Sort results by total return
    if results:
        results.sort(key=lambda x: x['total_return'], reverse=True)
        
        # Print top performers
        print(f"\nTop 20 Performers:")
        print("Rank | Symbol | Return (%) | Max DD (%) | Final Val | Trades | Win Rate | Long WR | Short WR | Profit Factor")
        print("-" * 110)
        for i, result in enumerate(results[:20]):
            pf_str = f"{result['profit_factor']:.2f}" if result['profit_factor'] != float('inf') else "Inf"
            print(f"{i+1:4d} | {result['symbol']:6s} | {result['total_return']:10.2f} | "
                  f"{result['max_drawdown']:9.2f} | ${result['final_portfolio_value']:7.2f} | "
                  f"{result['trade_count']:6d} | {result['win_rate']:7.2f} | {result['long_win_rate']:7.2f} | {result['short_win_rate']:7.2f} | {pf_str:>12s}")
        
        # Overall statistics
        avg_return = np.mean([r['total_return'] for r in results])
        avg_drawdown = np.mean([r['max_drawdown'] for r in results])
        avg_win_rate = np.mean([r['win_rate'] for r in results])
        total_trades = sum([r['trade_count'] for r in results])
        total_winning = sum([r['winning_trades'] for r in results])
        total_losing = sum([r['losing_trades'] for r in results])
        win_rate = len([r for r in results if r['total_return'] > 0]) / len(results) * 100
        
        print(f"\nOverall Statistics:")
        print(f"Total Stocks Analyzed: {len(results)}")
        print(f"Failed Analyses: {failed_analyses}")
        print(f"Total Trades: {total_trades} ({total_winning} winning, {total_losing} losing)")
        print(f"Average Return: {avg_return:.2f}%")
        print(f"Average Max Drawdown: {avg_drawdown:.2f}%")
        print(f"Average Win Rate: {avg_win_rate:.2f}%")
        print(f"Overall Win Rate: {win_rate:.2f}%")
        
        # Calculate total portfolio value if we had distributed $1,000 across all stocks
        total_final_value = sum([r['final_portfolio_value'] for r in results])
        total_initial_value = initial_capital * len(results)  # $1,000 per stock
        total_return_overall = ((total_final_value / total_initial_value) - 1) * 100
        
        print(f"\nCombined Portfolio Results:")
        print(f"Initial Investment: ${total_initial_value:,.2f}")
        print(f"Final Value: ${total_final_value:,.2f}")
        print(f"Total Return: {total_return_overall:.2f}%")
        
        # Show win/loss summary
        positive_returns = len([r for r in results if r['total_return'] > 0])
        negative_returns = len([r for r in results if r['total_return'] <= 0])
        print(f"\nWin/Loss Summary:")
        print(f"Stocks with Positive Returns: {positive_returns}")
        print(f"Stocks with Negative Returns: {negative_returns}")
        
        # Show best and worst individual performances
        if results:
            best_result = max(results, key=lambda x: x['total_return'])
            worst_result = min(results, key=lambda x: x['total_return'])
            print(f"\nBest Performer: {best_result['symbol']} ({best_result['total_return']:.2f}%)")
            print(f"Worst Performer: {worst_result['symbol']} ({worst_result['total_return']:.2f}%)")
    
    return results

def generate_summary_report(results, filename="rm_williams_10year_summary.html"):
    """
    Generate a comprehensive summary HTML report for the RM Williams 10-year backtest
    """
    if not results:
        print("No results to generate report from.")
        return
    
    # Sort results by total return
    sorted_results = sorted(results, key=lambda x: x['total_return'], reverse=True)
    
    # Calculate overall statistics
    total_stocks = len(results)
    total_trades = sum([r['trade_count'] for r in results])
    total_winning = sum([r['winning_trades'] for r in results])
    total_losing = sum([r['losing_trades'] for r in results])
    avg_return = np.mean([r['total_return'] for r in results])
    avg_drawdown = np.mean([r['max_drawdown'] for r in results])
    avg_win_rate = np.mean([r['win_rate'] for r in results])
    positive_return_stocks = len([r for r in results if r['total_return'] > 0])
    negative_return_stocks = len([r for r in results if r['total_return'] <= 0])
    
    # Calculate combined portfolio results
    total_final_value = sum([r['final_portfolio_value'] for r in results])
    total_initial_value = 1000 * len(results)  # $1,000 per stock
    total_return_overall = ((total_final_value / total_initial_value) - 1) * 100
    
    # Find best and worst performers
    best_result = max(results, key=lambda x: x['total_return'])
    worst_result = min(results, key=lambda x: x['total_return'])
    
    # Start building HTML
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RM Williams 10-Year S&P 500 Day Trading Strategy Summary</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            text-align: center;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }}
        .summary-card {{
            background-color: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            margin: 20px 0;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}
        .stat-card {{
            background-color: #3498db;
            color: white;
            padding: 15px;
            border-radius: 5px;
            text-align: center;
        }}
        .stat-value {{
            font-size: 24px;
            font-weight: bold;
        }}
        .stat-label {{
            font-size: 14px;
            margin-top: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .positive {{
            color: #27ae60;
            font-weight: bold;
        }}
        .negative {{
            color: #e74c3c;
            font-weight: bold;
        }}
        .win-rate {{
            background-color: #2ecc71;
            color: white;
            padding: 3px 6px;
            border-radius: 3px;
            font-size: 12px;
        }}
        .profit-factor {{
            background-color: #9b59b6;
            color: white;
            padding: 3px 6px;
            border-radius: 3px;
            font-size: 12px;
        }}
        .trade-count {{
            background-color: #f39c12;
            color: white;
            padding: 3px 6px;
            border-radius: 3px;
            font-size: 12px;
        }}
        .highlight-box {{
            background-color: #f8f9fa;
            border-left: 4px solid #3498db;
            padding: 15px;
            margin: 20px 0;
        }}
        .footer {{
            text-align: center;
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #eee;
            color: #7f8c8d;
            font-size: 12px;
        }}
        .strategy-info {{
            background-color: #e8f4fd;
            padding: 15px;
            border-radius: 5px;
            margin: 20px 0;
            border-left: 4px solid #2980b9;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>RM Williams Day Trading Strategy - 10-Year S&P 500 Full Index Backtest</h1>
        
        <div class="strategy-info">
            <h2>Strategy Overview</h2>
            <p><strong>RM Williams Day Trading Rules:</strong></p>
            <ul>
                <li>If open price > previous day's close → LONG position</li>
                <li>If open price < previous day's close → SHORT position</li>
                <li>Hold if price doesn't go against the open direction during the day</li>
                <li>Close position at market close</li>
            </ul>
            <p><strong>Period:</strong> January 1, 2015 - December 31, 2024 (10 Years)</p>
            <p><strong>Initial Investment:</strong> $1,000 per stock (Total: ${1000*total_stocks:,})</p>
        </div>
        
        <div class="highlight-box">
            <h3>Combined Portfolio Results</h3>
            <p><strong>Initial Investment:</strong> ${total_initial_value:,.2f}</p>
            <p><strong>Final Value:</strong> ${total_final_value:,.2f}</p>
            <p><strong>Total Return:</strong> <span class="{'positive' if total_return_overall >= 0 else 'negative'}">{total_return_overall:.2f}%</span></p>
        </div>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{total_stocks}</div>
                <div class="stat-label">Stocks Analyzed</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{total_trades}</div>
                <div class="stat-label">Total Trades</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{avg_return:.2f}%</div>
                <div class="stat-label">Avg Return</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{positive_return_stocks}/{negative_return_stocks}</div>
                <div class="stat-label">Winners/Losers</div>
            </div>
        </div>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{best_result['total_return']:.2f}%</div>
                <div class="stat-label">Best Performer ({best_result['symbol']})</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{worst_result['total_return']:.2f}%</div>
                <div class="stat-label">Worst Performer ({worst_result['symbol']})</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{avg_win_rate:.2f}%</div>
                <div class="stat-label">Avg Win Rate</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{avg_drawdown:.2f}%</div>
                <div class="stat-label">Avg Max Drawdown</div>
            </div>
        </div>
        
        <h2>Top 20 Performers</h2>
        <table>
            <thead>
                <tr>
                    <th>Rank</th>
                    <th>Symbol</th>
                    <th>Total Return</th>
                    <th>Max Drawdown</th>
                    <th>Final Value</th>
                    <th>Trades</th>
                    <th>Win Rate</th>
                    <th>Long WR</th>
                    <th>Short WR</th>
                    <th>Profit Factor</th>
                </tr>
            </thead>
            <tbody>
    """
    
    # Add top 20 performers
    for i, result in enumerate(sorted_results[:20]):
        return_class = "positive" if result['total_return'] >= 0 else "negative"
        pf_str = f"{result['profit_factor']:.2f}" if result['profit_factor'] != float('inf') else "Inf"
        
        html += f"""
                <tr>
                    <td>{i+1}</td>
                    <td><strong>{result['symbol']}</strong></td>
                    <td class="{return_class}">{result['total_return']:.2f}%</td>
                    <td class="negative">{result['max_drawdown']:.2f}%</td>
                    <td>${result['final_portfolio_value']:.2f}</td>
                    <td><span class="trade-count">{result['trade_count']}</span></td>
                    <td><span class="win-rate">{result['win_rate']:.2f}%</span></td>
                    <td><span class="win-rate">{result['long_win_rate']:.2f}%</span></td>
                    <td><span class="win-rate">{result['short_win_rate']:.2f}%</span></td>
                    <td><span class="profit-factor">{pf_str}</span></td>
                </tr>
        """
    
    html += """
            </tbody>
        </table>
        
        <h2>Bottom 20 Performers</h2>
        <table>
            <thead>
                <tr>
                    <th>Rank</th>
                    <th>Symbol</th>
                    <th>Total Return</th>
                    <th>Max Drawdown</th>
                    <th>Final Value</th>
                    <th>Trades</th>
                    <th>Win Rate</th>
                    <th>Long WR</th>
                    <th>Short WR</th>
                    <th>Profit Factor</th>
                </tr>
            </thead>
            <tbody>
    """
    
    # Add bottom 20 performers
    for i, result in enumerate(sorted_results[-20:]):
        return_class = "positive" if result['total_return'] >= 0 else "negative"
        pf_str = f"{result['profit_factor']:.2f}" if result['profit_factor'] != float('inf') else "Inf"
        
        rank = len(sorted_results) - 20 + i + 1
        html += f"""
                <tr>
                    <td>{rank}</td>
                    <td><strong>{result['symbol']}</strong></td>
                    <td class="{return_class}">{result['total_return']:.2f}%</td>
                    <td class="negative">{result['max_drawdown']:.2f}%</td>
                    <td>${result['final_portfolio_value']:.2f}</td>
                    <td><span class="trade-count">{result['trade_count']}</span></td>
                    <td><span class="win-rate">{result['win_rate']:.2f}%</span></td>
                    <td><span class="win-rate">{result['long_win_rate']:.2f}%</span></td>
                    <td><span class="win-rate">{result['short_win_rate']:.2f}%</span></td>
                    <td><span class="profit-factor">{pf_str}</span></td>
                </tr>
        """
    
    html += """
            </tbody>
        </table>
        
        <h2>Win/Loss Distribution</h2>
        <div style="display: flex; justify-content: space-around; margin: 20px 0;">
            <div style="text-align: center; padding: 15px; background-color: #d4edda; border-radius: 5px; flex: 1; margin: 0 5px;">
                <div style="font-size: 24px; font-weight: bold; color: #155724;">""" + str(positive_return_stocks) + """</div>
                <div style="color: #155724;">Stocks with Positive Returns</div>
            </div>
            <div style="text-align: center; padding: 15px; background-color: #f8d7da; border-radius: 5px; flex: 1; margin: 0 5px;">
                <div style="font-size: 24px; font-weight: bold; color: #721c24;">""" + str(negative_return_stocks) + """</div>
                <div style="color: #721c24;">Stocks with Negative Returns</div>
            </div>
        </div>
        
        <h2>Strategy Performance Metrics</h2>
        <table>
            <thead>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>Average Return</td>
                    <td>{:.2f}%</td>
                </tr>
                <tr>
                    <td>Average Max Drawdown</td>
                    <td>{:.2f}%</td>
                </tr>
                <td>Average Win Rate</td>
                <td>{:.2f}%</td>
                </tr>
                <tr>
                    <td>Overall Win Rate</td>
                    <td>{:.2f}%</td>
                </tr>
                <tr>
                    <td>Total Trades</td>
                    <td>{:,}</td>
                </tr>
                <tr>
                    <td>Winning Trades</td>
                    <td>{:,}</td>
                </tr>
                <tr>
                    <td>Losing Trades</td>
                    <td>{:,}</td>
                </tr>
            </tbody>
        </table>
        
        <div class="footer">
            Report generated on """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """ | 
            RM Williams 10-Year S&P 500 Day Trading Strategy Backtest
        </div>
    </div>
    <script>
        // Add interactivity to sort tables
        document.querySelectorAll('th').forEach(header => {
            header.style.cursor = 'pointer';
            header.addEventListener('click', () => {
                const table = header.closest('table');
                const columnIndex = Array.from(header.parentNode.children).indexOf(header);
                const rows = Array.from(table.querySelectorAll('tbody tr'));
                
                rows.sort((a, b) => {
                    const aValue = a.cells[columnIndex].textContent.trim();
                    const bValue = b.cells[columnIndex].textContent.trim();
                    
                    // Try to parse as number if possible
                    const aNum = parseFloat(aValue.replace(/[^0-9.-]/g, ''));
                    const bNum = parseFloat(bValue.replace(/[^0-9.-]/g, ''));
                    
                    if (!isNaN(aNum) && !isNaN(bNum)) {
                        return bNum - aNum; // Numeric sort descending
                    }
                    
                    return bValue.localeCompare(aValue); // String sort descending
                });
                
                rows.forEach(row => table.querySelector('tbody').appendChild(row));
            });
        });
    </script>
</body>
</html>
    """.format(
        avg_return, avg_drawdown, avg_win_rate, 
        (positive_return_stocks / total_stocks) * 100,
        total_trades, total_winning, total_losing
    )
    
    # Write HTML to file
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"Comprehensive report saved as {filename}")

def main():
    """
    Main function to run the 10-year RM Williams backtest on all S&P 500 stocks
    """
    print("Running 10-Year RM Williams Day Trading Strategy Backtest on ALL S&P 500 Stocks...")
    print("Starting with $1,000 investment per stock...")
    print("This may take a considerable amount of time due to the large dataset...")
    
    # Run backtest on all S&P 500 stocks for 10 years
    results = backtest_rm_williams_all_stocks(start_date="2015-01-01", end_date="2024-12-31", initial_capital=1000)
    
    # Generate comprehensive summary report
    if results:
        generate_summary_report(results, "rm_williams_10year_summary.html")
    
    print("\n10-year RM Williams backtesting completed! Comprehensive report generated.")

if __name__ == "__main__":
    main()