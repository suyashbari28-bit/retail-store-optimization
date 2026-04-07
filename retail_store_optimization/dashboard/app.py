"""
Streamlit Dashboard – Retail Store Optimization
================================================
Run: streamlit run dashboard/app.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ── path setup ─────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
RPT  = os.path.join(BASE, "reports")

# ── streamlit ──────────────────────────────────────────────────────────────
try:
    import streamlit as st
except ImportError:
    sys.exit("Streamlit is not installed. Run: pip install streamlit")

# ── page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Retail Store Optimization",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid", palette="muted")
PALETTE = ["#2563eb","#16a34a","#dc2626","#f59e0b","#7c3aed","#0891b2"]

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# HELPERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@st.cache_data
def load_data():
    df_clean_path   = os.path.join(DATA, "df_clean.csv")
    clusters_path   = os.path.join(DATA, "store_clusters.csv")
    forecasts_path  = os.path.join(DATA, "store_forecasts.csv")

    missing = [p for p in [df_clean_path, clusters_path, forecasts_path]
               if not os.path.exists(p)]
    if missing:
        return None, None, None, missing

    df        = pd.read_csv(df_clean_path,   parse_dates=["Date"])
    clusters  = pd.read_csv(clusters_path)
    forecasts = pd.read_csv(forecasts_path,  parse_dates=["Date"])
    return df, clusters, forecasts, []


def fmt_millions(x, _): return f"${x:.1f}M"
def fmt_k(x, _):        return f"${x:.0f}K"


def moving_average_forecast(series, window=4, steps=12):
    s   = list(series)
    out = []
    for _ in range(steps):
        ma = np.mean(s[-window:])
        out.append(max(ma, 0))
        s.append(ma)
    return np.array(out)


def arima_forecast(series, p=1, d=1, q=1, steps=12):
    orig = np.array(series, dtype=float)
    s    = orig.copy()
    for _ in range(d):
        s = np.diff(s)
    n   = len(s)
    lag = max(p, 1)
    if n < lag + 5:
        return moving_average_forecast(orig, window=4, steps=steps)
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
    ma_coef   = np.corrcoef(residuals[1:], residuals[:-1])[0, 1] if len(residuals) > 1 else 0
    history   = list(s)
    res_h     = list(residuals)
    fc_diff   = []
    for _ in range(steps):
        ar_part  = intercept + sum(ar_coefs[i] * history[-i-1]
                                    for i in range(min(lag, len(history))))
        ma_part  = ma_coef * (res_h[-1] if res_h else 0)
        nv       = ar_part + ma_part
        fc_diff.append(nv)
        history.append(nv)
        res_h.append(0)
    fc       = np.array(fc_diff)
    last_val = orig[-1]
    for _ in range(d):
        fc       = np.cumsum(np.concatenate([[last_val], fc]))[1:]
        last_val = fc[-1]
    return np.clip(fc, 0, None)


def mape(actual, predicted):
    mask = actual != 0
    if mask.sum() == 0: return np.nan
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOAD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
df, clusters, forecasts, missing = load_data()

st.title("🛒 Retail Store Optimization Dashboard")
st.caption("Walmart Multi-Store Sales Analysis • EDA | Clustering | Forecasting | Insights")

if missing:
    st.error(
        "**Required data files not found.** Please run the notebooks first:\n\n"
        "```\ncd notebooks\n"
        "python 01_EDA_Data_Preparation.py\n"
        "python 02_Segmentation_Forecasting.py\n```"
    )
    st.stop()

# ─── sidebar ───────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Filters")
all_stores = sorted(df["Store"].unique())
sel_stores = st.sidebar.multiselect("Stores", all_stores,
                                     default=all_stores[:5])
if not sel_stores:
    sel_stores = all_stores[:5]

date_min = df["Date"].min()
date_max = df["Date"].max()
date_range = st.sidebar.date_input("Date range",
                                    value=(date_min, date_max),
                                    min_value=date_min,
                                    max_value=date_max)
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    d0, d1 = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    d0, d1 = date_min, date_max

mask = (df["Store"].isin(sel_stores) &
        df["Date"].between(d0, d1))
df_f = df[mask].copy()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TABS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "🗺️ Store Clusters",
    "📈 Forecasting",
    "💡 Business Insights",
])

# ══════════════════════════════════════════════════════════════════════════
# TAB 1 – OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("📊 Sales Overview")

    # KPI cards
    total_sales  = df_f["Weekly_Sales"].sum()
    avg_sales    = df_f.groupby("Date")["Weekly_Sales"].sum().mean()
    n_stores_sel = df_f["Store"].nunique()
    hol_lift     = (df_f[df_f["IsHoliday"] == True]["Weekly_Sales"].mean() /
                    df_f[df_f["IsHoliday"] == False]["Weekly_Sales"].mean()
                    if df_f["IsHoliday"].any() else 1.0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sales",          f"${total_sales/1e6:.1f}M")
    c2.metric("Avg Weekly Sales",     f"${avg_sales/1e3:.1f}K")
    c3.metric("Selected Stores",      n_stores_sel)
    c4.metric("Holiday Lift",         f"{hol_lift:.2f}x")

    st.markdown("---")

    # Weekly trend
    weekly_total = df_f.groupby("Date")["Weekly_Sales"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(13, 3.5))
    ax.plot(weekly_total["Date"], weekly_total["Weekly_Sales"] / 1e6,
            lw=1.5, color="#2563eb")
    ax.fill_between(weekly_total["Date"],
                    weekly_total["Weekly_Sales"] / 1e6, alpha=0.15, color="#2563eb")
    ax.set_title("Total Weekly Sales Trend", fontweight="bold")
    ax.set_ylabel("Sales ($ M)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    col_a, col_b = st.columns(2)

    with col_a:
        # Monthly seasonality
        monthly = df_f.groupby("Month")["Weekly_Sales"].mean()
        month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(monthly.index, monthly.values / 1e3,
               color=plt.cm.Blues(np.linspace(0.35, 0.9, len(monthly))))
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_labels, fontsize=8)
        ax.set_title("Avg Sales by Month", fontweight="bold")
        ax.set_ylabel("Sales ($K)")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_b:
        # Holiday comparison
        hol_data = df_f.groupby("IsHoliday")["Weekly_Sales"].mean()
        labels   = ["Non-Holiday" if not k else "Holiday" for k in hol_data.index]
        fig, ax  = plt.subplots(figsize=(5, 3.5))
        bars = ax.bar(labels, hol_data.values / 1e3,
                      color=["#64748b","#f59e0b"])
        for bar, v in zip(bars, hol_data.values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() * 0.5,
                    f"${v/1e3:.1f}K", ha="center", va="center",
                    color="white", fontweight="bold", fontsize=10)
        ax.set_title("Holiday vs Non-Holiday", fontweight="bold")
        ax.set_ylabel("Avg Sales ($K)")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # Per-store comparison
    store_totals = (df_f.groupby("Store")["Weekly_Sales"].sum()
                    .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(13, 3))
    ax.bar([f"S{s}" for s in store_totals.index],
           store_totals.values / 1e6,
           color=PALETTE[0])
    ax.set_title("Total Sales by Selected Store", fontweight="bold")
    ax.set_ylabel("Total Sales ($ M)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()


# ══════════════════════════════════════════════════════════════════════════
# TAB 2 – CLUSTERS
# ══════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("🗺️ Store Segmentation (KMeans Clustering)")

    # Merge clusters with store info
    merged_c = clusters.copy()

    # PCA from store features
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    feat_cols = ["avg_weekly_sales","Size"]
    avail = [c for c in feat_cols if c in merged_c.columns]
    if len(avail) >= 2:
        X = merged_c[avail].fillna(0).values
        sc = StandardScaler()
        X_s = sc.fit_transform(X)
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_s)
        merged_c["PC1"] = X_pca[:, 0]
        merged_c["PC2"] = X_pca[:, 1]

    n_clusters = merged_c["Cluster"].nunique()

    col1, col2 = st.columns([3, 2])
    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        for c in sorted(merged_c["Cluster"].unique()):
            mask = merged_c["Cluster"] == c
            ax.scatter(merged_c.loc[mask,"PC1"],
                       merged_c.loc[mask,"PC2"],
                       label=f"Cluster {c}",
                       s=130, color=PALETTE[c % len(PALETTE)],
                       edgecolors="white", lw=0.8)
            for _, row in merged_c[mask].iterrows():
                ax.annotate(str(int(row["Store"])),
                            (row["PC1"], row["PC2"]),
                            fontsize=7, ha="center", va="bottom",
                            color=PALETTE[c % len(PALETTE)])
        ax.set_title("Store Clusters – PCA Projection", fontweight="bold")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(title="Cluster")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        cluster_profile = (merged_c.groupby("Cluster")
                           [["avg_weekly_sales","Size","holiday_lift"]]
                           .mean().round(2))
        cluster_profile["count"] = merged_c.groupby("Cluster")["Store"].count()
        st.dataframe(cluster_profile.rename(columns={
            "avg_weekly_sales": "Avg Sales",
            "Size": "Avg Size",
            "holiday_lift": "Holiday Lift",
            "count": "# Stores",
        }), use_container_width=True)

        # Avg sales per cluster
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        ax2.bar([f"C{c}" for c in cluster_profile.index],
                cluster_profile["avg_weekly_sales"] / 1e3,
                color=[PALETTE[c % len(PALETTE)] for c in cluster_profile.index])
        ax2.set_title("Avg Weekly Sales / Cluster", fontweight="bold")
        ax2.set_ylabel("Sales ($K)")
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    # Full store-cluster table
    with st.expander("📋 Full Store–Cluster Assignment"):
        display_c = merged_c[["Store","Cluster","Type","Size",
                               "avg_weekly_sales","holiday_lift"]].copy()
        display_c["avg_weekly_sales"] = display_c["avg_weekly_sales"].map("${:,.0f}".format)
        display_c["holiday_lift"]     = display_c["holiday_lift"].map("{:.2f}x".format)
        st.dataframe(display_c.rename(columns={
            "avg_weekly_sales": "Avg Weekly Sales",
            "holiday_lift": "Holiday Lift"}),
            use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 3 – FORECASTING
# ══════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("📈 Sales Forecasting")

    col_s, col_w, col_m = st.columns([2, 1, 1])
    with col_s:
        fc_store = col_s.selectbox("Select Store", all_stores, index=0)
    with col_w:
        ma_window = st.slider("MA Window (weeks)", 2, 12, 4)
    with col_m:
        fc_weeks = st.slider("Forecast Horizon (weeks)", 4, 26, 12)

    # Build store time series
    ts_raw = (df[df["Store"] == fc_store]
              .groupby("Date")["Weekly_Sales"].sum()
              .sort_index()
              .asfreq("W-FRI")
              .ffill())

    n_test  = min(8, len(ts_raw) // 5)
    train_s = ts_raw.iloc[:-n_test]
    test_s  = ts_raw.iloc[-n_test:]

    ma_pred    = moving_average_forecast(train_s.values, window=ma_window, steps=n_test)
    arima_pred = arima_forecast(train_s.values, steps=n_test)
    ma_mape    = mape(test_s.values, ma_pred)
    arima_mape = mape(test_s.values, arima_pred)

    # Future
    last_date    = ts_raw.index[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(weeks=1),
                                  periods=fc_weeks, freq="W-FRI")
    ma_future    = moving_average_forecast(ts_raw.values, window=ma_window, steps=fc_weeks)
    arima_future = arima_forecast(ts_raw.values, steps=fc_weeks)

    # MAPE metrics
    m1, m2 = st.columns(2)
    m1.metric("MA MAPE",    f"{ma_mape:.1f}%"    if not np.isnan(ma_mape) else "N/A",
              help="Mean Absolute Percentage Error on test set")
    m2.metric("ARIMA MAPE", f"{arima_mape:.1f}%" if not np.isnan(arima_mape) else "N/A",
              help="Mean Absolute Percentage Error on test set")

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(train_s.index, train_s.values / 1e3, lw=1.8,
            color="#64748b", label="Historical (train)")
    ax.plot(test_s.index, test_s.values / 1e3,   lw=1.8,
            color="#2563eb", label="Actual (test)")
    ax.plot(test_s.index, ma_pred / 1e3, lw=1.8, linestyle="--",
            color="#f59e0b", label=f"MA (MAPE={ma_mape:.1f}%)")
    ax.plot(test_s.index, arima_pred / 1e3, lw=1.8, linestyle="--",
            color="#16a34a", label=f"ARIMA (MAPE={arima_mape:.1f}%)")
    ax.plot(future_dates, ma_future / 1e3,    lw=1.5, linestyle=":",
            color="#f59e0b", alpha=0.7, label="MA Future")
    ax.plot(future_dates, arima_future / 1e3, lw=1.5, linestyle=":",
            color="#16a34a", alpha=0.7, label="ARIMA Future")
    ax.axvline(test_s.index[0], linestyle="--", color="gray", lw=1, alpha=0.6)
    ax.axvline(last_date, linestyle="--", color="#dc2626", lw=1, alpha=0.6,
               label="Forecast start")
    ax.set_title(f"Store {fc_store} – Sales Forecast", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Weekly Sales ($K)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
    ax.legend(fontsize=9)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # Forecast table
    with st.expander("📋 Forecast Values"):
        fc_tbl = pd.DataFrame({
            "Date":                 future_dates,
            "MA Forecast ($)":      [f"${v:,.0f}" for v in ma_future],
            "ARIMA Forecast ($)":   [f"${v:,.0f}" for v in arima_future],
        })
        st.dataframe(fc_tbl, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 4 – INSIGHTS
# ══════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("💡 Business Insights & Recommendations")

    cluster_profile = (clusters.groupby("Cluster")
                       [["avg_weekly_sales","Size","holiday_lift"]]
                       .mean().round(2))
    cluster_profile["store_count"] = clusters.groupby("Cluster")["Store"].count()
    n_c = len(cluster_profile)

    rec_templates = [
        {
            "icon":     "🏆",
            "title":    "High-Sales Flagship Stores",
            "colour":   "#2563eb",
            "strategy": [
                "Expand premium product assortment to increase basket size.",
                "Invest in store capacity and layout optimisation.",
                "Pilot new product categories — data shows strong demand.",
                "Introduce VIP loyalty tiers to reward high-value customers.",
            ],
        },
        {
            "icon":     "🎄",
            "title":    "Holiday-Sensitive Stores",
            "colour":   "#f59e0b",
            "strategy": [
                "Launch targeted seasonal promotions 4–6 weeks before peak periods.",
                "Pre-build inventory for Q4 to avoid stock-outs.",
                "Run event-based marketing (Black Friday, Super Bowl) campaigns.",
                "Monitor competitor promotions and respond dynamically.",
            ],
        },
        {
            "icon":     "📈",
            "title":    "Growth-Opportunity Stores",
            "colour":   "#16a34a",
            "strategy": [
                "Introduce loyalty programmes to increase repeat-visit frequency.",
                "Invest in local community marketing to build brand awareness.",
                "Identify under-performing departments and reallocate shelf space.",
                "Consider markdown strategies on slow-moving SKUs.",
            ],
        },
        {
            "icon":     "🔬",
            "title":    "Niche / Specialist Stores",
            "colour":   "#7c3aed",
            "strategy": [
                "Focus on specialised product ranges aligned with local demographics.",
                "Use data-driven promotions tied to local events.",
                "Reduce operational costs through lean inventory management.",
                "Leverage online ordering / click-and-collect to drive foot traffic.",
            ],
        },
    ]

    for c in sorted(cluster_profile.index):
        row  = cluster_profile.loc[c]
        rec  = rec_templates[c % len(rec_templates)]
        high_sales   = row["avg_weekly_sales"] >= cluster_profile["avg_weekly_sales"].median()
        high_holiday = row["holiday_lift"]     >= cluster_profile["holiday_lift"].median()

        if high_sales and high_holiday:
            rec = rec_templates[0]
        elif high_holiday:
            rec = rec_templates[1]
        elif high_sales:
            rec = rec_templates[2]
        else:
            rec = rec_templates[2 + (c % 2)]

        with st.expander(
            f"{rec['icon']} Cluster {c} – {rec['title']}  "
            f"({int(row['store_count'])} stores | "
            f"Avg ${row['avg_weekly_sales']:,.0f}/wk | "
            f"Holiday {row['holiday_lift']:.2f}x)",
            expanded=(c == 0)
        ):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric("Stores",         int(row["store_count"]))
                st.metric("Avg Wkly Sales", f"${row['avg_weekly_sales']:,.0f}")
                st.metric("Avg Size",       f"{row['Size']:,.0f} sq ft")
                st.metric("Holiday Lift",   f"{row['holiday_lift']:.2f}x")

                cluster_stores = clusters[clusters["Cluster"] == c]["Store"].tolist()
                st.write("**Stores in cluster:**",
                         ", ".join([str(s) for s in sorted(cluster_stores)]))
            with c2:
                st.markdown(f"**Recommended Strategies:**")
                for strat in rec["strategy"]:
                    st.markdown(f"- {strat}")

    st.markdown("---")
    st.subheader("📊 Comparative Cluster Overview")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    clrs = [PALETTE[c % len(PALETTE)] for c in cluster_profile.index]

    axes[0].bar([f"C{c}" for c in cluster_profile.index],
                cluster_profile["avg_weekly_sales"] / 1e3, color=clrs)
    axes[0].set_title("Avg Weekly Sales", fontweight="bold")
    axes[0].set_ylabel("$K")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))

    axes[1].bar([f"C{c}" for c in cluster_profile.index],
                cluster_profile["Size"] / 1e3, color=clrs)
    axes[1].set_title("Avg Store Size", fontweight="bold")
    axes[1].set_ylabel("K sq ft")

    axes[2].bar([f"C{c}" for c in cluster_profile.index],
                cluster_profile["holiday_lift"], color=clrs)
    axes[2].axhline(1.0, linestyle="--", color="gray", lw=1.2)
    axes[2].set_title("Holiday Lift Ratio", fontweight="bold")
    axes[2].set_ylabel("Lift")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # Raw cluster data download
    st.markdown("---")
    csv_bytes = clusters.to_csv(index=False).encode()
    st.download_button(
        label="⬇️ Download Cluster Data (CSV)",
        data=csv_bytes,
        file_name="store_clusters.csv",
        mime="text/csv",
    )
