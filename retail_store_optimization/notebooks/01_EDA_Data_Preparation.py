"""
Notebook 1: EDA & Data Preparation
====================================
Walmart Retail Store Optimization
Run: python 01_EDA_Data_Preparation.py
Outputs:
  - data/df_clean.csv
  - reports/  (PNG charts)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data")
RPT    = os.path.join(BASE, "reports")
os.makedirs(RPT, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
SAVE   = lambda name: plt.savefig(os.path.join(RPT, name), dpi=120,
                                   bbox_inches="tight")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. LOAD DATA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 60)
print("  STEP 1 – Loading data")
print("=" * 60)

stores   = pd.read_csv(os.path.join(DATA, "stores.csv"))
features = pd.read_csv(os.path.join(DATA, "features.csv"),
                        parse_dates=["Date"])
test     = pd.read_csv(os.path.join(DATA, "test.csv"),
                        parse_dates=["Date"])

# ── check for train.csv (optional) ─────────────────────────────────────────
train_path = os.path.join(DATA, "train.csv")
if os.path.exists(train_path):
    train = pd.read_csv(train_path, parse_dates=["Date"])
    print(f"train.csv  : {train.shape}")
    HAS_TRAIN = True
else:
    print("train.csv not found – generating synthetic Weekly_Sales for demo.")
    HAS_TRAIN = False

print(f"stores     : {stores.shape}")
print(f"features   : {features.shape}")
print(f"test       : {test.shape}")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. BUILD SALES DATA (real or synthetic)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 60)
print("  STEP 2 – Build / synthesise sales data")
print("=" * 60)

if HAS_TRAIN:
    sales_df = train.copy()
else:
    rng = np.random.default_rng(42)
    # Use test.csv rows as skeleton; add synthetic weekly sales
    df_synth = test.copy()

    # Store-type size effect
    store_base = stores.set_index("Store")["Size"]
    base_sales = df_synth["Store"].map(store_base) / 10.0          # rough scale
    noise      = rng.normal(0, 3000, len(df_synth))

    # Weekly seasonality – higher in Nov/Dec
    week_effect = df_synth["Date"].dt.month.map(
        {1:0.85, 2:0.80, 3:0.82, 4:0.88, 5:0.90, 6:0.93,
         7:0.92, 8:0.95, 9:0.93, 10:0.97, 11:1.15, 12:1.25}
    ).fillna(1.0)

    # Holiday boost
    holiday_bump = df_synth["IsHoliday"].map({True: 1.15, False: 1.0})

    # Dept effect (higher dept number ≈ larger category on average)
    dept_effect  = 1 + (df_synth["Dept"] % 10) * 0.02

    df_synth["Weekly_Sales"] = (
        base_sales * week_effect * holiday_bump * dept_effect + noise
    ).clip(lower=0).round(2)

    sales_df = df_synth

print(f"Sales records: {len(sales_df):,}")
print(sales_df[["Store","Dept","Date","Weekly_Sales","IsHoliday"]].head())

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. MERGE & CLEAN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 60)
print("  STEP 3 – Merge & clean")
print("=" * 60)

df = (sales_df
      .merge(stores,   on="Store",            how="left")
      .merge(features, on=["Store","Date"],    how="left",
             suffixes=("","_feat")))

# Resolve duplicate IsHoliday columns
if "IsHoliday_feat" in df.columns:
    df["IsHoliday"] = df["IsHoliday"].fillna(df["IsHoliday_feat"])
    df.drop(columns=["IsHoliday_feat"], inplace=True)

# Fill markdown NaN with 0
for col in ["MarkDown1","MarkDown2","MarkDown3","MarkDown4","MarkDown5"]:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# CPI & unemployment forward-fill per store
df.sort_values(["Store","Date"], inplace=True)
for col in ["CPI","Unemployment","Temperature","Fuel_Price"]:
    if col in df.columns:
        df[col] = df.groupby("Store")[col].transform(
            lambda s: s.ffill().bfill())

# Date features
df["Year"]  = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"]  = df["Date"].dt.isocalendar().week.astype(int)

# Remove negative sales
before = len(df)
df = df[df["Weekly_Sales"] >= 0].copy()
print(f"Rows removed (negative sales): {before - len(df)}")
print(f"Final shape: {df.shape}")
print(df.dtypes)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. EDA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 60)
print("  STEP 4 – Exploratory Data Analysis")
print("=" * 60)

# 4-a  Overall weekly sales trend
weekly_total = df.groupby("Date")["Weekly_Sales"].sum().reset_index()

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(weekly_total["Date"], weekly_total["Weekly_Sales"] / 1e6,
        lw=1.5, color="#2563eb")
ax.fill_between(weekly_total["Date"],
                weekly_total["Weekly_Sales"] / 1e6, alpha=0.15, color="#2563eb")
ax.set_title("Total Weekly Sales Across All Stores", fontsize=14, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Sales ($ Millions)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:.1f}M"))
plt.tight_layout()
SAVE("01_weekly_sales_trend.png")
plt.close()
print("  Saved: 01_weekly_sales_trend.png")

# 4-b  Sales by store type
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
type_sales = df.groupby("Type")["Weekly_Sales"].mean().sort_values(ascending=False)
axes[0].bar(type_sales.index, type_sales.values / 1e3,
            color=["#2563eb","#16a34a","#dc2626"])
axes[0].set_title("Avg Weekly Sales by Store Type")
axes[0].set_ylabel("Sales ($K)")
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:.0f}K"))

type_count = df.groupby("Type")["Store"].nunique()
axes[1].pie(type_count.values, labels=type_count.index, autopct="%1.0f%%",
            colors=["#2563eb","#16a34a","#dc2626"], startangle=90)
axes[1].set_title("Store Count by Type")
plt.suptitle("Store Type Analysis", fontsize=13, fontweight="bold")
plt.tight_layout()
SAVE("02_store_type_analysis.png")
plt.close()
print("  Saved: 02_store_type_analysis.png")

# 4-c  Monthly seasonality
monthly = df.groupby("Month")["Weekly_Sales"].mean()
month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]

fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(monthly.index, monthly.values / 1e3,
              color=plt.cm.Blues(np.linspace(0.4, 0.9, 12)))
ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_labels)
ax.set_title("Average Weekly Sales by Month (Seasonality)", fontsize=13, fontweight="bold")
ax.set_ylabel("Avg Sales ($K)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:.0f}K"))
# Annotate max
max_m = monthly.idxmax()
ax.bar(max_m, monthly[max_m] / 1e3, color="#dc2626", label="Peak month")
ax.legend()
plt.tight_layout()
SAVE("03_monthly_seasonality.png")
plt.close()
print("  Saved: 03_monthly_seasonality.png")

# 4-d  Holiday vs non-holiday
holiday_mean = df.groupby("IsHoliday")["Weekly_Sales"].mean()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["Non-Holiday","Holiday"],
       [holiday_mean.get(False, holiday_mean.get(0, 0)) / 1e3,
        holiday_mean.get(True,  holiday_mean.get(1, 0)) / 1e3],
       color=["#64748b","#f59e0b"])
ax.set_title("Avg Weekly Sales: Holiday vs Non-Holiday", fontsize=13, fontweight="bold")
ax.set_ylabel("Avg Sales ($K)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:.0f}K"))
pct = (holiday_mean.get(True, holiday_mean.get(1, 0)) /
       holiday_mean.get(False, holiday_mean.get(0, 1)) - 1) * 100
ax.text(1, holiday_mean.get(True, holiday_mean.get(1, 0)) / 1e3 * 0.95,
        f"+{pct:.1f}%", ha="center", fontweight="bold", color="white", fontsize=12)
plt.tight_layout()
SAVE("04_holiday_effect.png")
plt.close()
print("  Saved: 04_holiday_effect.png")

# 4-e  Top 10 stores by total sales
top_stores = (df.groupby("Store")["Weekly_Sales"].sum()
              .sort_values(ascending=False).head(10))
fig, ax = plt.subplots(figsize=(10, 4))
ax.barh([f"Store {s}" for s in top_stores.index],
        top_stores.values / 1e6, color="#2563eb")
ax.set_xlabel("Total Sales ($ Millions)")
ax.set_title("Top 10 Stores by Total Sales", fontsize=13, fontweight="bold")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:.0f}M"))
ax.invert_yaxis()
plt.tight_layout()
SAVE("05_top10_stores.png")
plt.close()
print("  Saved: 05_top10_stores.png")

# 4-f  Correlation heatmap
num_cols = ["Weekly_Sales","Temperature","Fuel_Price","CPI","Unemployment","Size"]
num_cols = [c for c in num_cols if c in df.columns]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, ax=ax, linewidths=0.5)
ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
SAVE("06_correlation_heatmap.png")
plt.close()
print("  Saved: 06_correlation_heatmap.png")

# 4-g  Sales distribution by dept (top 15 depts)
top_depts = (df.groupby("Dept")["Weekly_Sales"].mean()
             .sort_values(ascending=False).head(15).index)
fig, ax = plt.subplots(figsize=(13, 5))
dept_data = [df.loc[df["Dept"] == d, "Weekly_Sales"].values / 1e3
             for d in top_depts]
bp = ax.boxplot(dept_data, patch_artist=True, notch=False,
                medianprops=dict(color="black", lw=2))
for patch in bp["boxes"]:
    patch.set_facecolor("#bfdbfe")
ax.set_xticklabels([f"D{d}" for d in top_depts], rotation=45)
ax.set_title("Weekly Sales Distribution – Top 15 Departments", fontsize=13, fontweight="bold")
ax.set_ylabel("Weekly Sales ($K)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:.0f}K"))
plt.tight_layout()
SAVE("07_dept_sales_dist.png")
plt.close()
print("  Saved: 07_dept_sales_dist.png")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. SUMMARY STATS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 60)
print("  STEP 5 – Summary statistics")
print("=" * 60)
print(df[["Weekly_Sales","Temperature","CPI","Unemployment"]].describe().round(2))

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. SAVE CLEAN DATA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
out_path = os.path.join(DATA, "df_clean.csv")
df.to_csv(out_path, index=False)
print(f"\n✅  Clean data saved → {out_path}  ({df.shape})")
print("    Run notebook 2 next: python 02_Segmentation_Forecasting.py")
