import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.loader import setup_database
from data.synthetic import generate_data
from intelligence.detector import IsolationForestDetector, ZScoreDetector
from intelligence.drift import KSDriftMonitor
from intelligence.evaluator import ModelEvaluator
from intelligence.sql_queries import (
    GET_PRICE_SERIES,
    GET_ROUTES,
    query_logger,
    run_query,
)

st.set_page_config(
    page_title="Travel Fare Intelligence",
    page_icon="✈️",
    layout="wide",
)


@st.cache_resource
def init_app():
    if not os.path.exists("data/flight_prices.csv"):
        generate_data(output_dir="data")
    conn = setup_database(csv_path="data/flight_prices.csv", db_path="data/flights.db")
    routes_df = run_query(conn, GET_ROUTES)
    return conn, routes_df["route"].tolist()


@st.cache_data
def load_price_series(_conn, route: str) -> pd.DataFrame:
    return run_query(_conn, GET_PRICE_SERIES, [route])


conn, routes = init_app()

with st.sidebar:
    st.title("Travel Fare Intelligence")
    selected_route = st.selectbox("Route", routes)
    detector_choice = st.radio("Detector", ["Z-Score", "Isolation Forest", "Both"])
    zscore_threshold = None
    if detector_choice in ("Z-Score", "Both"):
        zscore_threshold = st.slider("Z-Score Threshold", 1.5, 3.5, 2.0, step=0.1)
    st.divider()
    eval_threshold = st.slider("Eval Threshold", 0.0, 1.0, 0.5, step=0.01)

tab_trends, tab_drift, tab_eval, tab_sql = st.tabs(
    ["Price Trends", "Drift Monitor", "Model Evaluation", "SQL Log"]
)

with tab_trends:
    df = load_price_series(conn, selected_route)

    zscore_count = 0
    if_count = 0
    rolling_mean_col = None

    if detector_choice in ("Z-Score", "Both"):
        df = ZScoreDetector().detect(df, threshold=zscore_threshold)
        zscore_count = int(df["is_anomaly_zscore"].sum())
        rolling_mean_col = "rolling_mean"

    if detector_choice in ("Isolation Forest", "Both"):
        df = IsolationForestDetector().fit_predict(df)
        if_count = int(df["is_anomaly_if"].sum())

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["price"],
            mode="lines",
            line=dict(color="#4A90D9"),
            name="Price",
        )
    )

    if rolling_mean_col and rolling_mean_col in df.columns:
        mean_series = df[rolling_mean_col]
    else:
        mean_series = df["price"].rolling(30, min_periods=2).mean()

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=mean_series,
            mode="lines",
            line=dict(color="#888", dash="dash"),
            name="30d Mean",
        )
    )

    if detector_choice in ("Z-Score", "Both") and "is_anomaly_zscore" in df.columns:
        anomalies_z = df[df["is_anomaly_zscore"]]
        fig.add_trace(
            go.Scatter(
                x=anomalies_z["date"],
                y=anomalies_z["price"],
                mode="markers",
                marker=dict(color="red", size=8),
                name="Z-Score Anomaly",
            )
        )

    if detector_choice in ("Isolation Forest", "Both") and "is_anomaly_if" in df.columns:
        anomalies_if = df[df["is_anomaly_if"]]
        fig.add_trace(
            go.Scatter(
                x=anomalies_if["date"],
                y=anomalies_if["price"],
                mode="markers",
                marker=dict(color="orange", size=8, symbol="diamond"),
                name="IF Anomaly",
            )
        )

    fig.update_layout(
        title=f"Price Trend — {selected_route}",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
    )

    st.plotly_chart(fig, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.metric("Z-Score Anomalies", zscore_count)
    with col_right:
        st.metric("IF Anomalies", if_count)

with tab_drift:
    df_drift = load_price_series(conn, selected_route)
    drift_result = KSDriftMonitor().check(df_drift)

    ks_stat = drift_result["ks_stat"]
    p_value = drift_result["p_value"]
    is_drifting = drift_result["is_drifting"]
    current_n = drift_result["current_n"]
    baseline_n = drift_result["baseline_n"]
    current_prices = drift_result["current_prices"]
    baseline_prices = drift_result["baseline_prices"]

    if is_drifting:
        st.error(f"⚠️ Price Drift Detected — p={p_value:.4f}, KS stat={ks_stat:.3f}")
    else:
        st.success(f"✓ No significant drift — p={p_value:.4f}")

    col_ks, col_pv = st.columns(2)
    with col_ks:
        st.metric("KS Statistic", f"{ks_stat:.3f}")
    with col_pv:
        st.metric("p-value", f"{p_value:.4f}")

    fig_drift = go.Figure()
    fig_drift.add_trace(
        go.Histogram(
            x=baseline_prices,
            name="30d Baseline",
            marker_color="steelblue",
            opacity=0.6,
        )
    )
    fig_drift.add_trace(
        go.Histogram(
            x=current_prices,
            name="7d Current",
            marker_color="tomato",
            opacity=0.6,
        )
    )
    fig_drift.update_layout(
        barmode="overlay",
        title="Price Distribution: Current 7d vs 30d Baseline",
    )

    st.plotly_chart(fig_drift, use_container_width=True)
    st.caption(f"Current window: {current_n} prices | Baseline: {baseline_n} prices")

with tab_eval:
    evaluator = ModelEvaluator()

    try:
        labels_df = evaluator.load_labels("data/labeled_anomalies.csv")
    except FileNotFoundError:
        generate_data(output_dir="data")
        labels_df = evaluator.load_labels("data/labeled_anomalies.csv")

    origin, destination = selected_route.split("-", 1)
    route_labels = labels_df[
        (labels_df["origin"] == origin) & (labels_df["destination"] == destination)
    ].copy()

    if len(route_labels) < 5:
        st.info("Not enough labeled data for this route.")
    else:
        df_eval = load_price_series(conn, selected_route)
        df_eval = IsolationForestDetector().fit_predict(df_eval)

        df_eval["date"] = pd.to_datetime(df_eval["date"])
        route_labels["date"] = pd.to_datetime(route_labels["date"])

        merged = df_eval.merge(
            route_labels[["date", "carrier", "true_label"]],
            on=["date", "carrier"],
            how="left",
        )
        merged["true_label"] = merged["true_label"].fillna(0).astype(int)

        y_true = merged["true_label"].values
        y_scores = merged["anomaly_score"].values

        eval_result = evaluator.evaluate(y_true, y_scores, threshold=eval_threshold)

        col_p, col_r, col_f = st.columns(3)
        with col_p:
            st.metric("Precision", f"{eval_result['precision']:.3f}")
        with col_r:
            st.metric("Recall", f"{eval_result['recall']:.3f}")
        with col_f:
            st.metric("F1", f"{eval_result['f1']:.3f}")

        cm = eval_result["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted Normal", "Predicted Anomaly"],
                y=["Actual Normal", "Actual Anomaly"],
                colorscale="Blues",
                text=cm,
                texttemplate="%{text}",
                showscale=True,
            )
        )
        fig_cm.update_layout(title="Confusion Matrix")
        st.plotly_chart(fig_cm, use_container_width=True)

        curve_df = evaluator.threshold_curve(y_true, y_scores)

        fig_curve = go.Figure()
        fig_curve.add_trace(
            go.Scatter(
                x=curve_df["threshold"],
                y=curve_df["precision"],
                mode="lines",
                line=dict(color="blue"),
                name="Precision",
            )
        )
        fig_curve.add_trace(
            go.Scatter(
                x=curve_df["threshold"],
                y=curve_df["recall"],
                mode="lines",
                line=dict(color="green"),
                name="Recall",
            )
        )
        fig_curve.add_trace(
            go.Scatter(
                x=curve_df["threshold"],
                y=curve_df["f1"],
                mode="lines",
                line=dict(color="orange"),
                name="F1",
            )
        )
        fig_curve.add_vline(
            x=eval_threshold,
            line_dash="dash",
            line_color="gray",
            annotation_text=f"threshold={eval_threshold}",
        )
        fig_curve.update_layout(
            title="Precision / Recall / F1 vs Threshold",
            xaxis_title="Threshold",
            yaxis_title="Score",
        )
        st.plotly_chart(fig_curve, use_container_width=True)
        st.caption(
            f"Precision: {eval_result['precision']:.3f} | "
            f"Recall: {eval_result['recall']:.3f} | "
            f"F1: {eval_result['f1']:.3f} | "
            f"Threshold: {eval_threshold}"
        )

with tab_sql:
    st.subheader("Recent DuckDB Queries")
    logs = query_logger.get_log()
    if not logs:
        st.info("No queries logged yet — interact with other tabs to generate queries.")
    else:
        for entry in reversed(logs[-10:]):
            st.code(entry, language="sql")
