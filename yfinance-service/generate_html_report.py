import pandas as pd
import numpy as np
from datetime import datetime
import yfinance as yf
import requests
import os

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
    Identify trading signals based on the specific strategy:
    - If open price is high relative to recent prices, consider buy
    - Hold if price never goes under open price
    - Sell before market close
    """
    # Initialize signal columns
    df['long_signal'] = False
    df['should_hold'] = False
    
    # Define what constitutes a "high" open price
    # An open is considered high if it's above the upper quartile of recent prices
    df['recent_high_quartile'] = df['High'].rolling(window=10).quantile(0.75).shift(1)
    df['recent_low_quartile'] = df['Low'].rolling(window=10).quantile(0.25).shift(1)
    
    # Long signal: Open price is high relative to recent price action
    df['long_signal'] = (
        (df['Open'] > df['recent_high_quartile']) &  # Open is high compared to recent prices
        (df['Open'] > df['large_range_mid'].shift(1))  # Open is above large range midpoint
    )
    
    # Determine if we should hold: price never went under open price during the day
    df['low_below_open'] = df['Low'] < df['Open']
    
    return df

def backtest_open_strategy(df, initial_capital=10000, position_size_pct=0.1):
    """
    Backtest the specific strategy:
    - If open price is high then buy
    - If price never goes under open price, then hold before market close to sell
    """
    df['position'] = 0.0  # 0: no position, 1: long (float to accommodate decimal values)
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
        df.at[df.index[i], 'position'] = 0
        df.at[df.index[i], 'shares'] = 0
        df.at[df.index[i], 'entry_price'] = 0
        df.at[df.index[i], 'exit_price'] = 0
        df.at[df.index[i], 'daily_pnl'] = 0.0
        df.at[df.index[i], 'trade_type'] = ''
        df.at[df.index[i], 'holding_status'] = ''
        
        # Check for long signals from previous day (to act on current day)
        if i > 1 and df['long_signal'].iloc[i-1]:
            # Check if yesterday's low stayed above the open (condition for holding)
            prev_day_low = df['Low'].iloc[i-1]
            prev_day_open = df['Open'].iloc[i-1]
            
            # If previous day's low was above the open, we would have held
            if prev_day_low >= prev_day_open:
                # Today we sell at the close (end of holding period)
                if df['shares'].iloc[i-1] > 0:  # We had a position from previous signal
                    shares_held = df['shares'].iloc[i-1]
                    exit_proceeds = shares_held * close_price
                    entry_cost = shares_held * df['entry_price'].iloc[i-1]
                    pnl = exit_proceeds - entry_cost
                    
                    df.at[df.index[i], 'position'] = 0
                    df.at[df.index[i], 'shares'] = 0
                    df.at[df.index[i], 'exit_price'] = close_price
                    df.at[df.index[i], 'cash'] = prev_cash + exit_proceeds
                    df.at[df.index[i], 'daily_pnl'] = pnl
                    df.at[df.index[i], 'trade_type'] = 'SELL_HOLD'
                    df.at[df.index[i], 'holding_status'] = 'HOLD_PERIOD_END'
            else:
                # If the condition wasn't met, we don't hold, so no action needed
                df.at[df.index[i], 'cash'] = prev_cash
        
        # New long signal for today - check if open is high
        if df['long_signal'].iloc[i]:
            # Calculate position size based on percentage of portfolio
            position_size = min(prev_portfolio_value * position_size_pct, prev_cash)  # Don't over-leverage
            shares_to_buy = int(position_size / open_price)
            
            if shares_to_buy > 0 and prev_cash >= (shares_to_buy * open_price):
                entry_cost = shares_to_buy * open_price
                
                df.at[df.index[i], 'position'] = 1
                df.at[df.index[i], 'shares'] = shares_to_buy
                df.at[df.index[i], 'entry_price'] = open_price
                df.at[df.index[i], 'cash'] = prev_cash - entry_cost
                df.at[df.index[i], 'trade_type'] = 'BUY_SIGNAL'
                df.at[df.index[i], 'holding_status'] = 'ENTER_HOLD'
        
        # Check if we should hold today's position based on the rule:
        # "if price never go under open price, then hold it before market close to sell"
        if df['position'].iloc[i] == 1:  # Currently in a long position
            # Check if today's low has gone under the open price
            if low_price < open_price:
                # Price went under open, so we don't hold - sell immediately
                shares_held = df['shares'].iloc[i]
                exit_proceeds = shares_held * close_price
                entry_cost = shares_held * df['entry_price'].iloc[i]
                pnl = exit_proceeds - entry_cost
                
                df.at[df.index[i], 'position'] = 0
                df.at[df.index[i], 'shares'] = 0
                df.at[df.index[i], 'exit_price'] = close_price
                df.at[df.index[i], 'cash'] = df['cash'].iloc[i] + exit_proceeds
                df.at[df.index[i], 'daily_pnl'] = pnl
                df.at[df.index[i], 'trade_type'] = 'SELL_NO_HOLD'
                df.at[df.index[i], 'holding_status'] = 'NO_HOLD_BREAK'
            else:
                # Price did not go under open, so we continue holding until close
                # We sell at close price at the end of the day
                shares_held = df['shares'].iloc[i]
                exit_proceeds = shares_held * close_price
                entry_cost = shares_held * df['entry_price'].iloc[i]
                pnl = exit_proceeds - entry_cost
                
                df.at[df.index[i], 'position'] = 0
                df.at[df.index[i], 'shares'] = 0
                df.at[df.index[i], 'exit_price'] = close_price
                df.at[df.index[i], 'cash'] = df['cash'].iloc[i] + exit_proceeds
                df.at[df.index[i], 'daily_pnl'] = pnl
                df.at[df.index[i], 'trade_type'] = 'SELL_HOLD_END_DAY'
                df.at[df.index[i], 'holding_status'] = 'HOLD_SELL_CLOSE'
        
        # If no trade occurred, carry forward cash
        if df['position'].iloc[i] == 0 and df['trade_type'].iloc[i] == '':
            df.at[df.index[i], 'cash'] = prev_cash
        
        # Calculate portfolio value (cash + any gains from positions)
        # Since we close positions daily, portfolio value is just cash
        df.at[df.index[i], 'portfolio_value'] = df['cash'].iloc[i]
    
    return df

def analyze_stock_open_strategy(symbol, period="6mo"):
    """
    Analyze a single stock based on the open-price-specific strategy
    """
    try:
        # Download stock data
        stock = yf.Ticker(symbol)
        df = stock.history(period=period)
        
        if df.empty:
            print(f"No data found for {symbol}")
            return None
            
        # Calculate price ranges
        df = calculate_price_ranges(df)
        
        # Identify signals based on open price strategy
        df = identify_signals_open_based(df)
        
        # Backtest strategy
        df = backtest_open_strategy(df)
        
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
            'data': df
        }
        
        return results
    except Exception as e:
        print(f"Error analyzing {symbol}: {e}")
        return None

def generate_html_report(results, filename="backtest_report.html"):
    """
    Generate an HTML report for the backtest results
    """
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
    
    # Start building HTML
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>S&P 500 Open Price Strategy Backtest Report</title>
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
        .footer {{
            text-align: center;
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #eee;
            color: #7f8c8d;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>S&P 500 Open Price Strategy Backtest Report</h1>
        
        <div class="summary-card">
            <h2>Strategy Overview</h2>
            <p><strong>Rule:</strong> If open price is high relative to recent prices → BUY<br>
            If price never goes under open price during the day → HOLD<br>
            Sell before market close</p>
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
                <div class="stat-value">{positive_return_stocks}/{total_stocks}</div>
                <div class="stat-label">Positive Return Stocks</div>
            </div>
        </div>
        
        <h2>Top Performers</h2>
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
                    <th>Profit Factor</th>
                </tr>
            </thead>
            <tbody>
    """
    
    # Add top 10 performers
    for i, result in enumerate(sorted_results[:10]):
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
                    <td><span class="profit-factor">{pf_str}</span></td>
                </tr>
        """
    
    html += """
            </tbody>
        </table>
        
        <h2>All Results</h2>
        <table>
            <thead>
                <tr>
                    <th>Symbol</th>
                    <th>Total Return</th>
                    <th>Max Drawdown</th>
                    <th>Final Value</th>
                    <th>Trades</th>
                    <th>Win Rate</th>
                    <th>Profit Factor</th>
                    <th>Best Trade</th>
                    <th>Worst Trade</th>
                </tr>
            </thead>
            <tbody>
    """
    
    # Add all results
    for result in sorted_results:
        return_class = "positive" if result['total_return'] >= 0 else "negative"
        pf_str = f"{result['profit_factor']:.2f}" if result['profit_factor'] != float('inf') else "Inf"
        
        html += f"""
                <tr>
                    <td><strong>{result['symbol']}</strong></td>
                    <td class="{return_class}">{result['total_return']:.2f}%</td>
                    <td class="negative">{result['max_drawdown']:.2f}%</td>
                    <td>${result['final_portfolio_value']:.2f}</td>
                    <td>{result['trade_count']}</td>
                    <td>{result['win_rate']:.2f}%</td>
                    <td>{pf_str}</td>
                    <td class="positive">+${result['best_trade']:.2f}</td>
                    <td class="negative">${result['worst_trade']:.2f}</td>
                </tr>
        """
    
    html += """
            </tbody>
        </table>
        
        <div class="footer">
            Report generated on """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """ | 
            S&P 500 Open Price Strategy Backtest
        </div>
    </div>
</body>
</html>
    """
    
    # Write HTML to file
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"HTML report saved as {filename}")

def main():
    """
    Main function to run the backtest and generate HTML report
    """
    print("Running S&P 500 Open Price Strategy Backtest...")
    print("Generating HTML report for easy viewing of results...")
    
    # Get S&P 500 symbols
    symbols = get_sp500_symbols()
    
    # Analyze first 10 stocks for demo purposes
    symbols = symbols[:10]
    
    results = []
    for i, symbol in enumerate(symbols):
        print(f"Analyzing {symbol} ({i+1}/{len(symbols)})...")
        result = analyze_stock_open_strategy(symbol)
        if result:
            results.append(result)
    
    # Generate HTML report
    generate_html_report(results)
    
    print("Backtest completed! HTML report generated.")

if __name__ == "__main__":
    main()