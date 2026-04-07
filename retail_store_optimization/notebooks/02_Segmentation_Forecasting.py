"""
Notebook 2: Store Segmentation & Sales Forecasting
=====================================================
Walmart Retail Store Optimization
Run AFTER 01_EDA_Data_Preparation.py
Outputs:
  - data/store_clusters.csv
  - data/store_forecasts.csv
  - reports/ (PNG charts)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
RPT  = os.path.join(BASE, "reports")
os.makedirs(RPT, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
SAVE = lambda name: plt.savefig(os.path.join(RPT, name), dpi=120,
                                  bbox_inches="tight")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOAD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 60)
print("  Loading clean data …")
print("=" * 60)

clean_path = os.path.join(DATA, "df_clean.csv")
if not os.path.exists(clean_path):
    raise FileNotFoundError(
        "df_clean.csv not found. Run 01_EDA_Data_Preparation.py first.")

df = pd.read_csv(clean_path, parse_dates=["Date"])
print(f"Rows: {len(df):,}  |  Stores: {df['Store'].nunique()}")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PART A – KMEANS CLUSTERING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 60)
print("  PART A – KMeans Store Segmentation")
print("=" * 60)

# ── Build store-level feature matrix ───────────────────────────────────────
store_grp = df.groupby("Store")

store_features = pd.DataFrame({
    "avg_weekly_sales":  store_grp["Weekly_Sales"].mean(),
    "std_weekly_sales":  store_grp["Weekly_Sales"].std(),
    "total_sales":       store_grp["Weekly_Sales"].sum(),
    "num_depts":         store_grp["Dept"].nunique(),
}).reset_index()

# Merge store metadata
stores_meta = df[["Store","Type","Size"]].drop_duplicates("Store")
store_features = store_features.merge(stores_meta, on="Store", how="left")

# Encode store type
store_features["Type_enc"] = store_features["Type"].map({"A":3,"B":2,"C":1}).fillna(1)

# Holiday responsiveness
hol      = df.groupby(["Store","IsHoliday"])["Weekly_Sales"].mean().unstack(fill_value=0)
hol.columns = [str(c) for c in hol.columns]
holiday_col     = "True"  if "True"  in hol.columns else "1"
nonholiday_col  = "False" if "False" in hol.columns else "0"
hol["holiday_lift"] = (hol.get(holiday_col, 0) /
                        hol.get(nonholiday_col, 1).replace(0, np.nan)).fillna(1)
store_features = store_features.merge(
    hol[["holiday_lift"]].reset_index(), on="Store", how="left")

feature_cols = ["avg_weekly_sales","std_weekly_sales","Size","Type_enc","holiday_lift"]
X = store_features[feature_cols].fillna(0).values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Elbow method to choose k ───────────────────────────────────────────────
inertias, sil_scores = [], []
K_range = range(2, 8)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(K_range), inertias, "o-", color="#2563eb", lw=2)
axes[0].set_title("Elbow Curve (Inertia)", fontweight="bold")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")

axes[1].plot(list(K_range), sil_scores, "o-", color="#16a34a", lw=2)
axes[1].set_title("Silhouette Score", fontweight="bold")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Score")
plt.suptitle("Optimal Number of Clusters", fontsize=13, fontweight="bold")
plt.tight_layout()
SAVE("08_cluster_selection.png")
plt.close()
print("  Saved: 08_cluster_selection.png")

best_k = list(K_range)[np.argmax(sil_scores)]
print(f"  Best k (highest silhouette) = {best_k}")

# ── Fit final KMeans ────────────────────────────────────────────────────────
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
store_features["Cluster"] = km_final.fit_predict(X_scaled)

# ── PCA visualisation ───────────────────────────────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
store_features["PC1"] = X_pca[:, 0]
store_features["PC2"] = X_pca[:, 1]

palette = ["#2563eb","#16a34a","#dc2626","#f59e0b","#7c3aed","#0891b2"]
fig, ax = plt.subplots(figsize=(9, 6))
for c in sorted(store_features["Cluster"].unique()):
    mask = store_features["Cluster"] == c
    ax.scatter(store_features.loc[mask, "PC1"],
               store_features.loc[mask, "PC2"],
               label=f"Cluster {c}", s=120,
               color=palette[c % len(palette)], edgecolors="white", lw=0.8)
    for _, row in store_features[mask].iterrows():
        ax.annotate(str(int(row["Store"])),
                    (row["PC1"], row["PC2"]),
                    fontsize=7, ha="center", va="bottom",
                    color=palette[c % len(palette)])
ax.set_title("Store Clusters – PCA Projection", fontsize=13, fontweight="bold")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
ax.legend(title="Cluster")
plt.tight_layout()
SAVE("09_pca_clusters.png")
plt.close()
print("  Saved: 09_pca_clusters.png")

# ── Cluster profile ─────────────────────────────────────────────────────────
cluster_profile = store_features.groupby("Cluster")[
    ["avg_weekly_sales","std_weekly_sales","Size","holiday_lift"]
].mean().round(2)
cluster_profile["store_count"] = store_features.groupby("Cluster")["Store"].count()
cluster_profile["type_mode"]   = store_features.groupby("Cluster")["Type"].agg(
    lambda x: x.mode()[0])

print("\n  Cluster Profile:")
print(cluster_profile.to_string())

# ── Cluster avg sales bar chart ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].bar([f"C{c}" for c in cluster_profile.index],
            cluster_profile["avg_weekly_sales"] / 1e3,
            color=[palette[c] for c in cluster_profile.index])
axes[0].set_title("Avg Weekly Sales", fontweight="bold")
axes[0].set_ylabel("Sales ($K)")
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:.0f}K"))

axes[1].bar([f"C{c}" for c in cluster_profile.index],
            cluster_profile["Size"] / 1e3,
            color=[palette[c] for c in cluster_profile.index])
axes[1].set_title("Avg Store Size", fontweight="bold")
axes[1].set_ylabel("Size (K sq ft)")

axes[2].bar([f"C{c}" for c in cluster_profile.index],
            cluster_profile["holiday_lift"],
            color=[palette[c] for c in cluster_profile.index])
axes[2].set_title("Holiday Sales Lift", fontweight="bold")
axes[2].set_ylabel("Lift Ratio")
axes[2].axhline(1.0, linestyle="--", color="gray", lw=1.2, label="No lift")
axes[2].legend()

plt.suptitle("Cluster Comparison", fontsize=13, fontweight="bold")
plt.tight_layout()
SAVE("10_cluster_profiles.png")
plt.close()
print("  Saved: 10_cluster_profiles.png")

# ── Save cluster assignment ─────────────────────────────────────────────────
cluster_out = store_features[["Store","Cluster","avg_weekly_sales",
                               "Type","Size","holiday_lift"]]
cluster_out.to_csv(os.path.join(DATA, "store_clusters.csv"), index=False)
print(f"\n  Saved: store_clusters.csv")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PART B – FORECASTING (Moving Average + Simple ARIMA)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 60)
print("  PART B – Time Series Forecasting")
print("=" * 60)

# ── Aggregate weekly sales per store ───────────────────────────────────────
weekly_store = (df.groupby(["Store","Date"])["Weekly_Sales"]
                .sum().reset_index()
                .sort_values(["Store","Date"]))

FORECAST_WEEKS = 12   # weeks ahead

# ── Simple ARIMA (p=1, d=1, q=1) implemented from scratch ──────────────────
def diff_series(series, d=1):
    for _ in range(d):
        series = np.diff(series)
    return series

def arima_forecast(series, p=1, d=1, q=1, steps=12):
    """Minimal ARIMA(p,d,q) using OLS AR estimation on differenced series."""
    orig = np.array(series, dtype=float)
    s    = orig.copy()

    # Differencing
    diffs = []
    for _ in range(d):
        diffs.append(s[0])
        s = np.diff(s)

    n = len(s)
    if n < p + q + 5:
        # fallback to MA if too short
        return moving_average_forecast(orig, window=4, steps=steps)

    # AR estimation via OLS on differenced series
    lag = max(p, 1)
    X_ar = np.column_stack([s[lag - i - 1: n - i - 1] for i in range(lag)])
    y_ar = s[lag:]
    try:
        coef, *_ = np.linalg.lstsq(
            np.column_stack([np.ones(len(y_ar)), X_ar]), y_ar, rcond=None)
    except Exception:
        return moving_average_forecast(orig, window=4, steps=steps)

    intercept = coef[0]
    ar_coefs  = coef[1:]
    residuals = y_ar - (intercept + X_ar @ ar_coefs)

    # MA coef (simple: use mean of residuals lag)
    ma_coef = np.corrcoef(residuals[1:], residuals[:-1])[0, 1] if len(residuals) > 1 else 0

    # Generate forecast on differenced series
    history     = list(s)
    res_history = list(residuals)
    fc_diff = []
    for _ in range(steps):
        ar_part = intercept + sum(ar_coefs[i] * history[-i - 1]
                                   for i in range(min(lag, len(history))))
        ma_part = ma_coef * (res_history[-1] if res_history else 0)
        next_val = ar_part + ma_part
        fc_diff.append(next_val)
        history.append(next_val)
        res_history.append(0)

    # Invert differencing
    fc = np.array(fc_diff)
    last_val = orig[-1]
    for _ in range(d):
        fc = np.cumsum(np.concatenate([[last_val], fc]))[1:]
        last_val = fc[-1]

    return np.clip(fc, 0, None)

def moving_average_forecast(series, window=4, steps=12):
    """Rolling MA forecast: each step uses last `window` values."""
    s   = list(series)
    out = []
    for _ in range(steps):
        ma = np.mean(s[-window:])
        out.append(max(ma, 0))
        s.append(ma)
    return np.array(out)

def mape(actual, predicted):
    mask = actual != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100

# ── Forecast for every store ────────────────────────────────────────────────
all_forecasts = []
SAMPLE_STORES = sorted(df["Store"].unique())

for store_id in SAMPLE_STORES:
    ts = (weekly_store[weekly_store["Store"] == store_id]
          .set_index("Date")["Weekly_Sales"]
          .asfreq("W-FRI")
          .ffill())

    if len(ts) < 10:
        continue

    # Train/test split (last 8 weeks as holdout)
    n_test  = 8
    train_s = ts.iloc[:-n_test]
    test_s  = ts.iloc[-n_test:]

    ma_pred    = moving_average_forecast(train_s.values, window=4, steps=n_test)
    arima_pred = arima_forecast(train_s.values, steps=n_test)

    ma_mape    = mape(test_s.values, ma_pred)
    arima_mape = mape(test_s.values, arima_pred)

    # Future forecast (use full series)
    last_date = ts.index[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(weeks=1),
                                  periods=FORECAST_WEEKS, freq="W-FRI")
    arima_fc = arima_forecast(ts.values, steps=FORECAST_WEEKS)

    for i, (dt, fc) in enumerate(zip(future_dates, arima_fc)):
        all_forecasts.append({
            "Store": store_id, "Date": dt,
            "Forecast_Weekly_Sales": round(fc, 2),
            "MAPE_ARIMA": round(arima_mape, 2) if not np.isnan(arima_mape) else None,
        })

forecasts_df = pd.DataFrame(all_forecasts)
forecasts_df.to_csv(os.path.join(DATA, "store_forecasts.csv"), index=False)
print(f"  Forecast rows saved: {len(forecasts_df):,} → store_forecasts.csv")

# ── Plot sample store forecast ──────────────────────────────────────────────
sample_store = SAMPLE_STORES[0]
ts_sample = (weekly_store[weekly_store["Store"] == sample_store]
             .set_index("Date")["Weekly_Sales"]
             .asfreq("W-FRI").ffill())

n_test  = 8
train_s = ts_sample.iloc[:-n_test]
test_s  = ts_sample.iloc[-n_test:]

ma_pred_s    = moving_average_forecast(train_s.values, window=4, steps=n_test)
arima_pred_s = arima_forecast(train_s.values, steps=n_test)

last_date = ts_sample.index[-1]
future_dates = pd.date_range(last_date + pd.Timedelta(weeks=1),
                              periods=FORECAST_WEEKS, freq="W-FRI")
arima_future = arima_forecast(ts_sample.values, steps=FORECAST_WEEKS)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(train_s.index, train_s.values / 1e3, lw=1.8,
        color="#64748b", label="Train")
ax.plot(test_s.index, test_s.values / 1e3, lw=1.8,
        color="#2563eb", label="Actual (test)")
ax.plot(test_s.index, ma_pred_s / 1e3, lw=1.8, linestyle="--",
        color="#f59e0b", label=f"MA Forecast (MAPE={mape(test_s.values, ma_pred_s):.1f}%)")
ax.plot(test_s.index, arima_pred_s / 1e3, lw=1.8, linestyle="--",
        color="#16a34a", label=f"ARIMA Forecast (MAPE={mape(test_s.values, arima_pred_s):.1f}%)")
ax.plot(future_dates, arima_future / 1e3, lw=1.8, linestyle=":",
        color="#dc2626", label="Future Forecast (ARIMA)")
ax.axvline(test_s.index[0], linestyle="--", color="gray", lw=1, alpha=0.7,
           label="Train/Test Split")
ax.set_title(f"Store {sample_store} – Sales Forecast", fontsize=13, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Weekly Sales ($K)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:.0f}K"))
ax.legend(fontsize=9)
plt.tight_layout()
SAVE("11_store_forecast.png")
plt.close()
print("  Saved: 11_store_forecast.png")

# ── MAPE comparison bar chart ────────────────────────────────────────────────
mape_results = []
for store_id in SAMPLE_STORES[:20]:          # first 20 stores
    ts = (weekly_store[weekly_store["Store"] == store_id]
          .set_index("Date")["Weekly_Sales"]
          .asfreq("W-FRI").ffill())
    if len(ts) < 12:
        continue
    n_test  = 8
    train_s = ts.iloc[:-n_test]
    test_s  = ts.iloc[-n_test:]
    ma_pred    = moving_average_forecast(train_s.values, window=4, steps=n_test)
    arima_pred = arima_forecast(train_s.values, steps=n_test)
    mape_results.append({
        "Store":       store_id,
        "MA MAPE":     mape(test_s.values, ma_pred),
        "ARIMA MAPE":  mape(test_s.values, arima_pred),
    })

mape_df = pd.DataFrame(mape_results).set_index("Store")
x = np.arange(len(mape_df))
w = 0.35
fig, ax = plt.subplots(figsize=(13, 5))
ax.bar(x - w/2, mape_df["MA MAPE"],    width=w, label="Moving Average", color="#f59e0b")
ax.bar(x + w/2, mape_df["ARIMA MAPE"], width=w, label="ARIMA",          color="#16a34a")
ax.set_xticks(x)
ax.set_xticklabels([f"S{s}" for s in mape_df.index], rotation=45)
ax.set_title("Forecast Accuracy (MAPE) – MA vs ARIMA", fontsize=13, fontweight="bold")
ax.set_ylabel("MAPE (%)")
ax.axhline(10, linestyle="--", color="gray", lw=1, label="10% threshold")
ax.legend()
plt.tight_layout()
SAVE("12_forecast_accuracy.png")
plt.close()
print("  Saved: 12_forecast_accuracy.png")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PART C – BUSINESS INSIGHTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 60)
print("  PART C – Business Insights Summary")
print("=" * 60)

cluster_labels = {
    0: "High-Sales Large Stores",
    1: "Holiday-Sensitive Mid-Tier",
    2: "Under-Performing Small Stores",
    3: "Steady-Growth Stores",
    4: "Seasonal Niche Stores",
}

for c, row in cluster_profile.iterrows():
    label = cluster_labels.get(c, f"Cluster {c}")
    print(f"\n  Cluster {c} – {label}")
    print(f"    Stores     : {int(row['store_count'])}")
    print(f"    Avg Sales  : ${row['avg_weekly_sales']:,.0f}")
    print(f"    Avg Size   : {row['Size']:,.0f} sq ft")
    print(f"    Holiday ↑  : {row['holiday_lift']:.2f}x")
    if row["avg_weekly_sales"] >= cluster_profile["avg_weekly_sales"].quantile(0.67):
        print("    ➤ Strategy : Premium assortment, capacity investment")
    elif row["holiday_lift"] >= cluster_profile["holiday_lift"].quantile(0.67):
        print("    ➤ Strategy : Seasonal promotions, pre-holiday stock build-up")
    else:
        print("    ➤ Strategy : Loyalty programs, local marketing, cost optimisation")

print("\n✅  Notebook 2 complete.")
print("    Run the dashboard: streamlit run dashboard/app.py")
