"""
Project 03: Customer & Sales Trend Analysis
Dataset: UCI Online Retail
"""
from pathlib import Path
from io import BytesIO
import zipfile
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"

def load_data():
    """Download the official UCI archive if needed, then read its Excel workbook."""
    workbook = DATA_DIR / "Online Retail.xlsx"
    if not workbook.exists():
        print("Downloading the UCI Online Retail dataset...")
        response = requests.get(UCI_ZIP_URL, timeout=90)
        response.raise_for_status()
        with zipfile.ZipFile(BytesIO(response.content)) as archive:
            excel_names = [n for n in archive.namelist() if n.lower().endswith(".xlsx")]
            if not excel_names:
                raise FileNotFoundError("No Excel workbook found in the downloaded UCI archive.")
            workbook.write_bytes(archive.read(excel_names[0]))
    return pd.read_excel(workbook)

def main():
    sns.set_theme(style="whitegrid", palette="Set2")
    raw = load_data()
    print("Raw dataset shape:", raw.shape)
    print(raw.head())
    print("\nMissing values:\n", raw.isna().sum())

    df = raw.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate", "Description", "CustomerID"])
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df.drop_duplicates()

    # Feature engineering
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["MonthPeriod"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["MonthName"] = df["InvoiceDate"].dt.month_name()
    df["Weekday"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour

    # Monthly trend and pivot tables
    monthly_sales = df.groupby("MonthPeriod", as_index=False).agg(
        Revenue=("Revenue", "sum"),
        Orders=("InvoiceNo", "nunique"),
        ItemsSold=("Quantity", "sum")
    )
    monthly_sales.to_csv(OUTPUT_DIR / "monthly_sales_trend.csv", index=False)

    country_pivot = pd.pivot_table(
        df, index="Country", columns="Year", values="Revenue",
        aggfunc="sum", fill_value=0, margins=False
    )
    country_pivot.to_csv(OUTPUT_DIR / "revenue_pivot_country_year.csv")

    # Customer revenue and simple revenue-based segments
    customer_sales = df.groupby("CustomerID", as_index=False).agg(
        Revenue=("Revenue", "sum"),
        Orders=("InvoiceNo", "nunique"),
        ItemsPurchased=("Quantity", "sum")
    )
    q1, q2 = customer_sales["Revenue"].quantile([0.33, 0.67])
    customer_sales["CustomerSegment"] = pd.cut(
        customer_sales["Revenue"],
        bins=[float("-inf"), q1, q2, float("inf")],
        labels=["Low Value", "Medium Value", "High Value"],
        include_lowest=True
    )
    customer_sales.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)

    segment_summary = customer_sales.groupby("CustomerSegment", observed=False).agg(
        Customers=("CustomerID", "count"),
        Revenue=("Revenue", "sum"),
        AverageCustomerRevenue=("Revenue", "mean")
    ).reset_index()
    segment_summary.to_csv(OUTPUT_DIR / "customer_segment_summary.csv", index=False)

    top_countries = df.groupby("Country")["Revenue"].sum().nlargest(10).sort_values()

    # Charts
    plt.figure(figsize=(11, 5))
    sns.lineplot(data=monthly_sales, x="MonthPeriod", y="Revenue", marker="o", color="#2878B5")
    plt.title("Monthly E-commerce Revenue Trend", weight="bold")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_revenue_trend.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    top_countries.plot(kind="barh", color=sns.color_palette("Set2", len(top_countries)))
    plt.title("Top 10 Countries by Revenue", weight="bold")
    plt.xlabel("Revenue")
    plt.ylabel("Country")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_countries_revenue.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.barplot(data=segment_summary, x="CustomerSegment", y="Revenue",
                hue="CustomerSegment", palette="Set2", legend=False)
    plt.title("Revenue by Customer Value Segment", weight="bold")
    plt.xlabel("Customer segment")
    plt.ylabel("Total revenue")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_segment_revenue.png", dpi=300)
    plt.close()

    print("\nTop countries by revenue:\n", top_countries.sort_values(ascending=False))
    print("\nCustomer segment summary:\n", segment_summary)
    print("\nBusiness recommendations to consider:")
    print("- Prioritize retention campaigns for high-value customers.")
    print("- Review monthly peaks and plan inventory and promotions accordingly.")
    print("- Investigate countries with lower revenue for market-specific opportunities.")
    print("- Encourage repeat purchases with relevant bundles and follow-up offers.")
    print(f"\nAll summaries and charts saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
