"""
Smart Meter Imputation — Data Viewer
=====================================
A Streamlit dashboard for exploring the input/output CSVs
from the PySpark missing-interval imputation pipeline.

Usage:
    pip install streamlit pandas plotly
    streamlit run smart_meter_viewer.py

Place this file in the same directory as your input/ and output/ folders.
"""

import glob
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Meter Imputation Viewer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom styling ───────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    code, .stCode, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }
    .block-container { padding-top: 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        color: #f8fafc;
        margin-bottom: 0.5rem;
    }
    .metric-card .label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .metric-card .value {
        font-size: 1.6rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-card .value.green { color: #4ade80; }
    .metric-card .value.amber { color: #fbbf24; }
    .metric-card .value.blue  { color: #60a5fa; }
    .metric-card .value.white { color: #f1f5f9; }
    
    div[data-testid="stSidebar"] {
        background: #0f172a;
    }
    div[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    h1, h2, h3 { font-family: 'Plus Jakarta Sans', sans-serif !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Helpers ──────────────────────────────────────────────────────────────────
def metric_card(label: str, value: str, color: str = "white") -> str:
    return (
        f'<div class="metric-card">'
        f'  <div class="label">{label}</div>'
        f'  <div class="value {color}">{value}</div>'
        f'</div>'
    )


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV; coerce 'timestamp' column if present."""
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def find_spark_csv(folder: str) -> str | None:
    """
    Spark writes CSVs as folders with part-* files inside.
    This finds the first part-*.csv inside a folder, or returns
    the path itself if it's already a plain CSV file.
    """
    p = Path(folder)
    if p.is_file() and p.suffix == ".csv":
        return str(p)
    parts = sorted(glob.glob(str(p / "part-*.csv")))
    return parts[0] if parts else None


# ── Sidebar: dataset selector ────────────────────────────────────────────────
st.sidebar.markdown("## ⚡ Smart Meter Viewer")
st.sidebar.markdown("---")

# ── Discover available runs ──────────────────────────────────────────────────
output_root = Path("output")
available_runs = sorted(
    [d.name for d in output_root.iterdir() if d.is_dir() and d.name.startswith("run_")],
    reverse=True,
) if output_root.exists() else []

if available_runs:
    selected_run = st.sidebar.selectbox(
        "Pipeline run",
        available_runs,
        index=0,
        format_func=lambda r: f"🕐 {r.replace('run_', '').replace('_', ' @ ')}",
    )
    output_csv_path = f"output/{selected_run}/imputed_meter_readings_csv"
else:
    selected_run = None
    # Fallback: flat output folder (before timestamped runs were added)
    output_csv_path = "output/imputed_meter_readings_csv"

st.sidebar.markdown("---")

dataset_choice = st.sidebar.radio(
    "Select dataset",
    [
        "📥 Input — Raw readings",
        "📊 Input — Data quality (daily)",
        "📤 Output — Imputed readings",
    ],
    index=0,
)

# Map choice → file path
PATHS = {
    "📥 Input — Raw readings": "input/smart_meter_readings.csv",
    "📊 Input — Data quality (daily)": "input/smart_meter_data_quality_daily.csv",
    "📤 Output — Imputed readings": output_csv_path,
}

chosen_path = PATHS[dataset_choice]
resolved = find_spark_csv(chosen_path)

if resolved is None:
    st.error(
        f"**File not found:** `{chosen_path}`\n\n"
        "Make sure you run this app from the project root that contains "
        "`input/` and `output/` folders."
    )
    st.stop()

# ── Load data ────────────────────────────────────────────────────────────────
df = load_csv(resolved)

st.markdown(f"# ⚡ {dataset_choice}")
st.caption(f"`{resolved}`  •  {len(df):,} rows  •  {len(df.columns)} columns")

# ── Top-level metrics ────────────────────────────────────────────────────────
if "reading_kwh" in df.columns and "imputed_kwh" in df.columns:
    # Output dataset — show imputation stats
    total = len(df)
    was_imputed = int(df["was_imputed"].sum()) if "was_imputed" in df.columns else 0
    still_null = int(df["imputed_kwh"].isna().sum())
    fill_rate = ((was_imputed - still_null) / was_imputed * 100) if was_imputed else 100.0

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Total rows", f"{total:,}", "white"), unsafe_allow_html=True)
    c2.markdown(metric_card("Imputed", f"{was_imputed:,}", "amber"), unsafe_allow_html=True)
    c3.markdown(metric_card("Still null after impute", f"{still_null:,}", "green" if still_null == 0 else "amber"), unsafe_allow_html=True)
    c4.markdown(metric_card("Fill rate", f"{fill_rate:.1f}%", "green"), unsafe_allow_html=True)

elif "is_missing" in df.columns:
    # Input raw dataset
    total = len(df)
    missing = int(df["is_missing"].sum())
    meters = df["meter_id"].nunique()
    pct = missing / total * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Total rows", f"{total:,}", "white"), unsafe_allow_html=True)
    c2.markdown(metric_card("Missing readings", f"{missing:,}", "amber"), unsafe_allow_html=True)
    c3.markdown(metric_card("Missing %", f"{pct:.2f}%", "amber"), unsafe_allow_html=True)
    c4.markdown(metric_card("Unique meters", f"{meters:,}", "blue"), unsafe_allow_html=True)

elif "completeness_pct" in df.columns:
    # Data quality daily
    avg_comp = df["completeness_pct"].mean()
    worst = df["completeness_pct"].min()
    meters = df["meter_id"].nunique()

    c1, c2, c3 = st.columns(3)
    c1.markdown(metric_card("Avg completeness", f"{avg_comp:.1f}%", "green"), unsafe_allow_html=True)
    c2.markdown(metric_card("Worst day", f"{worst:.1f}%", "amber"), unsafe_allow_html=True)
    c3.markdown(metric_card("Meters tracked", f"{meters:,}", "blue"), unsafe_allow_html=True)

st.markdown("---")

# ── Filters ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Filters")

    # Meter filter
    if "meter_id" in df.columns:
        all_meters = sorted(df["meter_id"].unique())
        default_meters = all_meters[:5]
        selected_meters = st.multiselect(
            "Meter IDs (pick a few for charts)",
            all_meters,
            default=default_meters,
            max_selections=10,
        )
    else:
        selected_meters = []

    # Row limit for table display
    row_limit = st.slider("Table preview rows", 100, 5000, 1000, step=100)

# Apply meter filter for charts
df_filtered = df[df["meter_id"].isin(selected_meters)] if selected_meters else df

# ── Data table ───────────────────────────────────────────────────────────────
st.markdown("### 📋 Data preview")
st.dataframe(df.head(row_limit), use_container_width=True, height=400)

# ── Charts ───────────────────────────────────────────────────────────────────
st.markdown("---")

if "timestamp" in df.columns and "meter_id" in df.columns and selected_meters:

    st.markdown("### 📈 Time-series view")

    if "imputed_kwh" in df_filtered.columns:
        # Output: show imputed vs original
        fig = go.Figure()
        for mid in selected_meters:
            mdf = df_filtered[df_filtered["meter_id"] == mid].sort_values("timestamp")
            # Original (with gaps)
            fig.add_trace(
                go.Scatter(
                    x=mdf["timestamp"],
                    y=mdf["reading_kwh"],
                    mode="lines",
                    name=f"{mid} original",
                    line=dict(width=1.2),
                    opacity=0.5,
                )
            )
            # Imputed points only
            imp = mdf[mdf["was_imputed"] == 1] if "was_imputed" in mdf.columns else mdf[mdf["reading_kwh"].isna()]
            fig.add_trace(
                go.Scatter(
                    x=imp["timestamp"],
                    y=imp["imputed_kwh"],
                    mode="markers",
                    name=f"{mid} imputed",
                    marker=dict(size=5, symbol="circle"),
                )
            )
        fig.update_layout(
            template="plotly_dark",
            height=480,
            xaxis_title="Timestamp",
            yaxis_title="kWh",
            legend=dict(orientation="h", y=-0.15),
            margin=dict(t=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    elif "reading_kwh" in df_filtered.columns:
        # Input: raw readings with missing gaps visible
        fig = px.line(
            df_filtered.sort_values("timestamp"),
            x="timestamp",
            y="reading_kwh",
            color="meter_id",
            template="plotly_dark",
            height=480,
        )
        fig.update_layout(
            yaxis_title="kWh",
            legend=dict(orientation="h", y=-0.15),
            margin=dict(t=30),
        )
        st.plotly_chart(fig, use_container_width=True)

# Completeness heatmap for DQ dataset
if "completeness_pct" in df.columns and "meter_id" in df.columns and "date" in df.columns:
    st.markdown("### 🗓️ Completeness heatmap (sample meters)")
    sample_meters = sorted(df["meter_id"].unique())[:20]
    hm = df[df["meter_id"].isin(sample_meters)].pivot_table(
        index="meter_id", columns="date", values="completeness_pct"
    )
    fig = px.imshow(
        hm,
        color_continuous_scale="RdYlGn",
        aspect="auto",
        template="plotly_dark",
        height=450,
        labels=dict(color="Completeness %"),
    )
    fig.update_layout(margin=dict(t=30))
    st.plotly_chart(fig, use_container_width=True)

# Missing distribution for input dataset
if "is_missing" in df.columns and "meter_id" in df.columns:
    st.markdown("### 📊 Missing readings per meter (top 30)")
    miss_per_meter = (
        df.groupby("meter_id")["is_missing"]
        .sum()
        .reset_index()
        .sort_values("is_missing", ascending=False)
        .head(30)
    )
    fig = px.bar(
        miss_per_meter,
        x="meter_id",
        y="is_missing",
        template="plotly_dark",
        height=380,
        labels={"is_missing": "Missing count"},
    )
    fig.update_layout(margin=dict(t=30), xaxis_tickangle=45)
    st.plotly_chart(fig, use_container_width=True)


# ── Footer ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown(
    "Built for the **PySpark Smart Meter Imputation** demo.  \n"
    "Data generated synthetically."
)