
from pathlib import Path
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "raw" / "stocks"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Company ticker and food category
companies = {
    "MCD": "Burger",
    "WEN": "Burger",
    "DPZ": "Pizza",
    "PZZA": "Pizza",
    "CMG": "Mexican",
    "YUM": "Mexican",
    "SBUX": "Coffee",
    "BROS": "Coffee",
    "WING": "Chicken",
    "LOCO": "Chicken",
}

categories = ["Burger", "Pizza", "Mexican", "Coffee", "Chicken"]

def download_daily(ticker):
    df = yf.download(
        ticker,
        start="2024-10-01",
        end="2026-01-01",
        interval="1d",
        auto_adjust=False,
        multi_level_index=False,
        progress=False
    )

    if df.empty:
        raise ValueError(f"No data downloaded for {ticker}")

    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"])

    # Monday of the calendar week
    df["Week Date"] = (
        df["Date"]
        - pd.to_timedelta(df["Date"].dt.weekday, unit="D")
    )

    # Daily close-to-close percentage change
    df["Daily %"] = df["Close"].pct_change() * 100

    return df


def build_weekly(df):
    weekly = df.groupby("Week Date").agg(
        Open=("Open", "first"),
        Close=("Close", "last"),
        Volume=("Volume", "sum"),
        Volatility=("Daily %", "std")
    ).reset_index()

    weekly["Weekly (%)"] = (
        weekly["Close"] / weekly["Open"] - 1
    ) * 100

    weekly["Surge/Dip"] = (
        weekly["Weekly (%)"] > 0
    ).astype(int)

    # Features use previous weeks only
    weekly["Prev Week (%)"] = (
        weekly["Weekly (%)"].shift(1)
    )

    weekly["4-Week Avg %"] = (
        weekly["Weekly (%)"].shift(1).rolling(4).mean()
    )

    weekly["Prev Week Volatility"] = (
        weekly["Volatility"].shift(1)
    )

    weekly["Relative Volume"] = (
        weekly["Volume"].shift(1)
        / weekly["Volume"].shift(2).rolling(4).mean()
    )

    return weekly.drop(columns=["Volatility"])


# Download S&P 500 first
print("Downloading S&P 500...")
sp500_daily = download_daily("^GSPC")
sp500_weekly = build_weekly(sp500_daily)

sp500_returns = sp500_weekly[
    ["Week Date", "Prev Week (%)"]
].rename(
    columns={"Prev Week (%)": "Prev S&P 500 (%)"}
)

all_daily = []
all_weekly = []

for ticker, category in companies.items():
    print(f"Downloading {ticker}...")

    try:
        df = download_daily(ticker)
        weekly = build_weekly(df)

        # Add company information to Daily
        daily = pd.DataFrame({
            "Ticker": ticker,
            **{
                c: int(c == category)
                for c in categories
            },
            "Date": df["Date"],
            "Close": df["Close"],
            "Daily %": df["Daily %"],
            "Week": df["Week Date"]
        })

        # Add S&P 500 feature to Weekly
        weekly = weekly.merge(
            sp500_returns,
            on="Week Date",
            how="left",
            validate="one_to_one"
        )

        # Add company information to Weekly
        weekly.insert(0, "Ticker", ticker)

        for i, c in enumerate(categories, start=1):
            weekly.insert(i, c, int(c == category))

        # Keep 2025 prediction weeks only
        weekly = weekly[
            (weekly["Week Date"] >= "2025-01-06")
            & (weekly["Week Date"] <= "2025-12-22")
        ].copy()

        all_daily.append(daily)
        all_weekly.append(weekly)

        print(f"  Daily: {len(daily)} rows")
        print(f"  Weekly: {len(weekly)} rows")

    except Exception as e:
        print(f"ERROR downloading {ticker}: {e}")
        raise

# Combine data from all 10 companies
daily_data = pd.concat(all_daily, ignore_index=True)
weekly_data = pd.concat(all_weekly, ignore_index=True)

daily_data = daily_data.sort_values(
    ["Ticker", "Date"]
)

weekly_data = weekly_data.sort_values(
    ["Week Date", "Ticker"]
)

# Export to a single Excel workbook
output_file = OUTPUT / "All_Stock_Data.xlsx"

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    daily_data.to_excel(
        writer, sheet_name="Daily", index=False
    )
    weekly_data.to_excel(
        writer, sheet_name="Weekly", index=False
    )

print("\nData collection completed!")
print(f"Daily rows: {len(daily_data)}")
print(f"Weekly rows: {len(weekly_data)}")
print(f"Saved to: {output_file}")
