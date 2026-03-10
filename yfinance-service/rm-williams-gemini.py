import yfinance as yf
import pandas as pd
import requests
import matplotlib

# 关键：使用 Agg 后端，确保在 Kubuntu/PyCharm 环境下稳定生成图片
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import random
import os
from datetime import datetime


# ==========================================
# 核心回测引擎
# ==========================================
class LarryWilliamsPortfolioBacktester:
    def __init__(self, start_date="2024-01-01", end_date="2026-03-01", k=0.6, invest_per_stock=1000):
        self.start_date = start_date
        self.end_date = end_date
        self.k = k
        self.investment = invest_per_stock
        self.portfolio_data = {}  # 存储每只股票的每日收益率序列
        self.summary_results = []  # 存储最终统计摘要

    def get_sp500_tickers(self):
        """爬取维基百科上的 S%P 500 表格，并伪装 User-Agent 解决 403 错误"""
        url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        }
        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            tables = pd.read_html(response.text, engine='lxml')
            df = tables[0]
            # 维基百科的 Ticker 中有些特殊符号（如 BF.B 改为 BF-B）
            tickers = df['Symbol'].str.replace('.', '-', regex=False).tolist()
            return tickers
        except Exception as e:
            print(f"⚠️ 爬取 S&P 500 列表失败: {e}，将使用保底列表。")
            return ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "UNH", "JNJ", "V"]

    def run_single_stock(self, ticker):
        """运行单只股票的回测逻辑"""
        try:
            df = yf.download(ticker, start=self.start_date, end=self.end_date, progress=False)
            if df.empty or len(df) < 20: return None

            # 修复 MultiIndex
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # --- 策略逻辑 ---
            # 计算前一日波幅 (昨日 High - 昨日 Low)
            df['prev_range'] = (df['High'] - df['Low']).shift(1)
            # 计算今日触发价
            df['buy_trigger'] = df['Open'] + (self.k * df['prev_range'])

            # 交易条件：最高价突破触发价，且开盘价未跳空直接穿过
            df['trade_signal'] = (df['High'] > df['buy_trigger']) & (df['Open'] < df['buy_trigger'])

            # 计算收益率：当日触发价买入，收盘卖出
            df['trade_ret'] = 0.0
            # 使用 .loc 进行向量化赋值，避免 SettingWithCopyWarning
            df.loc[df['trade_signal'], 'trade_ret'] = (df['Close'] - df['buy_trigger']) / df['buy_trigger']

            # 存储每日收益率，用于后续计算投资组合曲线
            self.portfolio_data[ticker] = df['trade_ret']

            # --- 统计摘要 ---
            # 计算复利收益
            total_ret = (1 + df['trade_ret']).prod()
            final_value = self.investment * total_ret

            # 计算胜率
            trades = df[df['trade_signal']]
            winning_trades = (trades['trade_ret'] > 0).sum()
            total_trades = len(trades)
            win_rate = winning_trades / total_trades if total_trades > 0 else 0

            return {
                'Ticker': ticker,
                'Initial': self.investment,
                'Final_Value': round(final_value, 2),
                'Profit': round(final_value - self.investment, 2),
                'Win_Rate': win_rate,
                'Trades': total_trades
            }
        except Exception as e:
            print(f"⚠️ 处理 {ticker} 时出错: {e}")
            return None

    def execute(self):
        """执行整个投资组合的回测"""
        print(f"正在准备回测 (时间: {self.start_date} 至 {self.end_date}, K={self.k})...")

        # 1. 获取并随机挑选
        all_tickers = self.get_sp500_tickers()
        selected = random.sample(all_tickers, 10)
        print(f"✅ 随机选取的 10 只股票: {selected}\n" + "-" * 60)

        # 2. 逐个运行策略
        for t in selected:
            res = self.run_single_stock(t)
            if res: self.summary_results.append(res)

        if not self.summary_results:
            print("❌ 没有找到有效的数据进行回测。")
            return

        # 3. 计算组合投资曲线
        # 将所有股票的每日收益率合并为一个 DataFrame
        port_returns_df = pd.DataFrame(self.portfolio_data).fillna(0)  # 缺失日视为无交易

        # 计算组合的平均每日收益（等权分配，每天重新平衡）
        # 这种计算方式最接近真实的组合表现
        daily_portfolio_ret = port_returns_df.mean(axis=1)

        # 计算累计资金曲线
        total_initial_capital = len(self.summary_results) * self.investment
        self.portfolio_curve = total_initial_capital * (1 + daily_portfolio_ret).cumprod()

        # 4. 打印结果表格
        results_df = pd.DataFrame(self.summary_results)
        # 格式化胜率显示
        results_df['Win_Rate'] = results_df['Win_Rate'].map(lambda x: f"{x:.1%}")
        print(results_df.to_string(index=False))

        total_final = self.portfolio_curve.iloc[-1]
        total_profit = total_final - total_initial_capital

        print("-" * 60)
        print(f"【组合战报】")
        print(f"总投入: ${total_initial_capital:,}")
        print(f"总回收: ${total_final:,.2f}")
        print(f"总净盈亏: ${total_profit:,.2f} ({(total_profit / total_initial_capital):.2%})")

    def generate_screenshot(self):
        """生成 Win/Loss 和资产曲线的截图"""
        if not self.summary_results or not hasattr(self, 'portfolio_curve'):
            print("❌ 无法生成截图：缺少回测数据。")
            return

        summary_df = pd.DataFrame(self.summary_results)

        # 创建一个 1行2列 的多图布局
        fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=150)
        plt.subplots_adjust(wspace=0.3)  # 调整子图间距

        # 设置全局样式（Kubuntu下兼容）
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['axes.edgecolor'] = '#333333'
        plt.rcParams['axes.linewidth'] = 1.2

        # --------------------------------------------------
        # 左图：Win/Loss 柱状图
        # --------------------------------------------------
        ax1 = axes[0]
        # 根据盈亏设置颜色：绿色盈利，红色亏损
        colors = ['#2ecc71' if p >= 0 else '#e74c3c' for p in summary_df['Profit']]

        bars = ax1.bar(summary_df['Ticker'], summary_df['Profit'], color=colors, edgecolor='#333333', linewidth=0.8)

        ax1.set_title(f'Final Profit/Loss per Stock ($)', fontsize=16, fontweight='bold', pad=20)
        ax1.set_ylabel('Net Profit ($)')
        ax1.grid(True, axis='y', linestyle='--', alpha=0.5)
        ax1.axhline(0, color='black', linewidth=1.5, alpha=0.8)  # 零线

        # 在柱状图上方添加具体金额标签
        for bar in bars:
            height = bar.get_height()
            label_color = '#27ae60' if height >= 0 else '#c0392b'
            ax1.text(bar.get_x() + bar.get_width() / 2, height,
                     f'${height:,.0f}',
                     ha='center', va='bottom' if height >= 0 else 'top',
                     fontsize=10, fontweight='bold', color=label_color)

        # --------------------------------------------------
        # 右图：资产曲线折线图
        # --------------------------------------------------
        ax2 = axes[1]

        ax2.plot(self.portfolio_curve.index, self.portfolio_curve, color='#3498db', linewidth=2.5,
                 label='Portfolio Value')

        # 绘制初始资金基准线
        initial_capital = self.portfolio_curve.iloc[0] / (
                    1 + self.portfolio_data[summary_df['Ticker'].iloc[0]].iloc[0])  # 逆向计算真正的初始
        # 这里为了图表美观，直接用计划的初始投入
        initial_capital = len(self.summary_results) * 1000
        ax2.axhline(initial_capital, color='#e67e22', linestyle='--', linewidth=1.8, label='Initial $10K', alpha=0.9)

        ax2.set_title('Total Portfolio Performance Over Time ($)', fontsize=16, fontweight='bold', pad=20)
        ax2.set_ylabel('Total Value ($)')
        ax2.grid(True, which='both', linestyle='--', alpha=0.5)
        ax2.legend(loc='upper left', frameon=True, fontsize=12)

        # 格式化Y轴为货币格式 ($10,000)
        formatter = mticker.StrMethodFormatter('${x:,.0f}')
        ax2.yaxis.set_major_formatter(formatter)

        # 填充收益/亏损区域
        ax2.fill_between(self.portfolio_curve.index, self.portfolio_curve, initial_capital,
                         where=(self.portfolio_curve >= initial_capital), interpolate=True, color='#2ecc71', alpha=0.15)
        ax2.fill_between(self.portfolio_curve.index, self.portfolio_curve, initial_capital,
                         where=(self.portfolio_curve < initial_capital), interpolate=True, color='#e74c3c', alpha=0.15)

        # --------------------------------------------------
        # 保存截图
        # --------------------------------------------------
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"lw_backtest_screenshot_{timestamp}.png"
        plt.savefig(filename, bbox_inches='tight')  # bbox_inches='tight' 确保图表不被裁切
        plt.close()  # 显式释放内存
        print(f"\n✅ 截图已保存为: {os.path.abspath(filename)}")


# ==========================================
# 主程序入口
# ==========================================
if __name__ == "__main__":
    # 创建回测器实例
    # 将K值设为 0.6，这通常能过滤掉很多随机噪音，使策略更稳健
    tester = LarryWilliamsPortfolioBacktester(
        start_date="2000-01-01",
        end_date="2026-03-01",
        k=0.6,
        invest_per_stock=1000
    )

    # 执行回测
    tester.execute()

    # 生成截图
    tester.generate_screenshot()