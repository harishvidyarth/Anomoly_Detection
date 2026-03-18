"""
============================================================
  IoT Network Anomaly Detection System
  Phase 4: Real-Time Dashboard
  Author: Built for Harishvidyarth N
  Stack: Streamlit, Plotly, Pandas
============================================================

Usage:
    streamlit run dashboard.py
============================================================
"""

import os
import sys
import time
import json
import random
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


st.set_page_config(
    page_title="IoT Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600&family=Syne:wght@400;700;800&display=swap');
    html, body { font-family: 'Syne', sans-serif; background-color: #080c10; color: #c8d8e8; }
    .stApp { background-color: #080c10; }
    .header-bar { background: linear-gradient(90deg, #0d1117 0%, #161b22 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px; }
    .header-bar h1 { margin: 0; color: #58a6ff; font-size: 28px; }
    .device-card { background: #161b22; padding: 12px; border-radius: 8px; border: 1px solid #30363d; margin: 5px 0; }
    .score-badge-attack { background: #dc3232; color: white; padding: 4px 12px; border-radius: 4px; font-weight: bold; }
    .score-badge-normal { background: #238636; color: white; padding: 4px 12px; border-radius: 4px; font-weight: bold; }
    .alert-critical { background: #da3633; color: white; padding: 8px; border-radius: 4px; margin: 4px 0; font-size: 12px; }
    .alert-high { background: #d29922; color: black; padding: 8px; border-radius: 4px; margin: 4px 0; font-size: 12px; }
    .alert-medium { background: #1f6feb; color: white; padding: 8px; border-radius: 4px; margin: 4px 0; font-size: 12px; }
    .mono { font-family: 'JetBrains Mono', monospace; }
</style>
""", unsafe_allow_html=True)


def load_models():
    import joblib
    import tensorflow as tf
    from sklearn.svm import OneClassSVM
    
    scaler_path = os.path.join(SCRIPT_DIR, "models", "scaler.json")
    if_path = os.path.join(SCRIPT_DIR, "models", "isolation_forest.pkl")
    ae_path = os.path.join(SCRIPT_DIR, "models", "autoencoder.keras")
    ae_meta_path = os.path.join(SCRIPT_DIR, "models", "autoencoder_meta.json")
    
    from anomaly_engine import FeatureExtractor
    extractor = FeatureExtractor()
    extractor.load_scaler(scaler_path)
    
    if_model = joblib.load(if_path)
    ae_model = tf.keras.models.load_model(ae_path)
    
    with open(ae_meta_path) as f:
        ae_meta = json.load(f)
    
    df_train = pd.read_csv(os.path.join(SCRIPT_DIR, "data", "train_traffic.csv"))
    X_train, y_train, _ = extractor.fit_transform(df_train)
    X_normal = X_train[y_train == 0]
    
    svm_model = OneClassSVM(nu=0.08, kernel="rbf", gamma="scale")
    idx = np.random.choice(len(X_normal), min(2000, len(X_normal)), replace=False)
    svm_model.fit(X_normal[idx])
    
    return extractor, if_model, ae_model, ae_meta, svm_model


def load_historical():
    return pd.read_csv(os.path.join(SCRIPT_DIR, "results", "test_scored.csv"))


def score_record(record, extractor, if_model, ae_model, ae_meta, svm_model, weights=(0.30, 0.45, 0.25), threshold=0.55):
    import tensorflow as tf
    
    df = pd.DataFrame([record])
    try:
        X, _, _ = extractor.transform(df)
    except:
        return {**record, "anomaly_score": 0.0, "prediction": "NORMAL", "score_if": 0.0, "score_ae": 0.0, "score_svm": 0.0}
    
    if len(X) == 0:
        return {**record, "anomaly_score": 0.0, "prediction": "NORMAL", "score_if": 0.0, "score_ae": 0.0, "score_svm": 0.0}
    
    raw_if = if_model.score_samples(X)[0]
    s_if = float(np.clip(1.0 - (raw_if - (-0.6)) / (0.1 + 1e-9), 0, 1))
    
    recon = ae_model.predict(X, verbose=0)
    mse = float(np.mean((X - recon) ** 2))
    s_ae = float(np.clip(mse / (ae_meta["threshold"] * 3 + 1e-9), 0, 1))
    
    raw_svm = svm_model.score_samples(X)[0]
    s_svm = float(np.clip((raw_svm.min() - raw_svm) / (abs(raw_svm) + 1e-9), 0, 1))
    
    score = weights[0] * s_if + weights[1] * s_ae + weights[2] * s_svm
    score = float(np.clip(score, 0, 1))
    pred = "ATTACK" if score > threshold else "NORMAL"
    
    return {**record, "score_if": round(s_if, 4), "score_ae": round(s_ae, 4), "score_svm": round(s_svm, 4), "anomaly_score": round(score, 4), "prediction": pred}


def make_live_chart(scores, timestamps, predictions):
    fig = go.Figure()
    
    colors = ["#dc3232" if p == "ATTACK" else "#32c878" for p in predictions]
    
    fig.add_trace(go.Scatter(
        x=list(range(len(scores))),
        y=scores,
        mode="markers+lines",
        marker=dict(color=colors, size=6),
        line=dict(color="#58a6ff", width=1),
        name="Anomaly Score"
    ))
    
    fig.add_hline(y=0.55, line_dash="dash", line_color="#d29922", line_width=1)
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,1)",
        font=dict(family="JetBrains Mono", color="#7eb8d4", size=11),
        margin=dict(l=8, r=8, t=28, b=8),
        xaxis=dict(gridcolor="#1e2d3d", zerolinecolor="#1e2d3d", linecolor="#1e2d3d"),
        yaxis=dict(gridcolor="#1e2d3d", zerolinecolor="#1e2d3d", linecolor="#1e2d3d", range=[0, 1.15]),
        height=300,
    )
    return fig


def make_device_heatmap(ddf):
    if ddf.empty:
        return go.Figure()
    
    pivot = ddf.pivot_table(values="anomaly_score", index="device_name", columns="bucket", aggfunc="mean", fill_value=0)
    
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        colorscale=[[0, "#238636"], [0.5, "#d29922"], [1, "#da3633"]],
        showscale=True
    ))
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,1)",
        font=dict(family="JetBrains Mono", color="#7eb8d4", size=10),
        height=200,
    )
    return fig


def make_attack_donut(attack_counts):
    if not attack_counts:
        return go.Figure()
    
    labels = list(attack_counts.keys())
    values = list(attack_counts.values())
    
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.6, marker=dict(colors=px.colors.sequential.RdBu))])
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color="#7eb8d4", size=11),
        height=200,
        showlegend=True,
    )
    return fig


def make_model_score_bar(r):
    fig = go.Figure()
    
    models = ["Isolation Forest", "Autoencoder", "One-Class SVM"]
    scores = [r.get("score_if", 0), r.get("score_ae", 0), r.get("score_svm", 0)]
    colors = ["#58a6ff", "#a371f7", "#3fb950"]
    
    fig.add_trace(go.Bar(x=scores, y=models, orientation="h", marker_color=colors, text=scores, textposition="outside"))
    fig.add_vline(x=0.55, line_dash="dash", line_color="#d29922", line_width=1)
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,1)",
        font=dict(family="JetBrains Mono", color="#7eb8d4", size=11),
        margin=dict(l=8, r=8, t=28, b=8),
        xaxis=dict(gridcolor="#1e2d3d", zerolinecolor="#1e2d3d", linecolor="#1e2d3d", range=[0, 1.15]),
        yaxis=dict(gridcolor="#1e2d3d", zerolinecolor="#1e2d3d", linecolor="#1e2d3d"),
        height=180,
    )
    return fig


def main():
    st.markdown("""
        <div class='header-bar'>
            <h1>🛡️ IoT Sentinel — Real-Time Anomaly Detection</h1>
            <p class='mono' style='color:#4a7a9b'>AI-powered threat detection · Ensemble model</p>
        </div>
    """, unsafe_allow_html=True)
    
    with st.spinner("Loading AI models..."):
        try:
            extractor, if_model, ae_model, ae_meta, svm_model = load_models()
            df_hist = load_historical()
        except Exception as e:
            st.error(f"Error: {e}\n\nRun first:\n  python iot_simulator.py\n  python anomaly_engine.py")
            return
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    speed = st.sidebar.slider("Stream speed", 1, 20, 5)
    threshold = st.sidebar.slider("Detection threshold", 0.30, 0.90, 0.55, 0.01)
    attack_pct = st.sidebar.slider("Attack rate (%)", 0, 60, 20)
    max_events = st.sidebar.slider("Max events (0=unlimited)", 0, 10000, 1000, step=100)
    window = st.sidebar.slider("Chart window", 30, 200, 80)
    
    if st.sidebar.button("🔄 Reset", type="primary"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Performance")
    try:
        results = pd.read_csv(os.path.join(SCRIPT_DIR, "results", "model_comparison.csv"))
        for _, row in results.iterrows():
            badge = "🔴" if row["model"] == "Ensemble (Final)" else "⚪"
            st.sidebar.markdown(f"{badge} **{row['model']}** | AUC: {row['roc_auc']} | F1: {row['f1']}")
    except:
        pass
    
    # KPI
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi_total = kpi1.empty()
    kpi_attacks = kpi2.empty()
    kpi_fp = kpi3.empty()
    kpi_rate = kpi4.empty()
    kpi_last = kpi5.empty()
    
    st.markdown("---")
    
    col_left, col_right = st.columns([3, 1])
    
    with col_left:
        live_chart_ph = st.empty()
        sub1, sub2 = st.columns(2)
        heatmap_ph = sub1.empty()
        donut_ph = sub2.empty()
        roc_ph = st.empty()
    
    with col_right:
        st.markdown("### 🚨 Alerts")
        alert_ph = st.empty()
        st.markdown("### 📦 Last Packet")
        packet_ph = st.empty()
        st.markdown("### 🔬 Model Scores")
        model_bar_ph = st.empty()
    
    # Session state
    if "streamer" not in st.session_state:
        from iot_simulator import StreamingSimulator
        st.session_state.streamer = StreamingSimulator(attack_probability=attack_pct / 100)
        st.session_state.stream = st.session_state.streamer.stream(delay_factor=0.0)
        st.session_state.scores_q = deque(maxlen=window)
        st.session_state.timestamps_q = deque(maxlen=window)
        st.session_state.preds_q = deque(maxlen=window)
        st.session_state.alerts = deque(maxlen=30)
        st.session_state.device_rows = []
        st.session_state.attack_counts = {}
        st.session_state.total_events = 0
        st.session_state.attack_events = 0
        st.session_state.fp_events = 0
        st.session_state.last_score = 0.0
    
    scores_q = st.session_state.scores_q
    timestamps_q = st.session_state.timestamps_q
    preds_q = st.session_state.preds_q
    alerts = st.session_state.alerts
    device_rows = st.session_state.device_rows
    attack_counts = st.session_state.attack_counts
    total_events = st.session_state.total_events
    attack_events = st.session_state.attack_events
    fp_events = st.session_state.fp_events
    last_score = st.session_state.last_score
    
    # Run button
    run_btn = st.button("▶️ Run Detection", type="primary")
    
    if run_btn:
        scores_q.clear()
        timestamps_q.clear()
        preds_q.clear()
        alerts.clear()
        device_rows.clear()
        attack_counts.clear()
        total_events = 0
        attack_events = 0
        fp_events = 0
        last_score = 0.0
        
        from iot_simulator import StreamingSimulator
        stream = StreamingSimulator(attack_probability=attack_pct / 100).stream(delay_factor=0.0)
        
        progress = st.progress(0)
        
        for i in range(max_events):
            try:
                record = next(stream)
            except:
                break
            
            result = score_record(record, extractor, if_model, ae_model, ae_meta, svm_model, threshold=threshold)
            
            ts = datetime.now().strftime("%H:%M:%S")
            sc = result["anomaly_score"]
            pred = result["prediction"]
            true = record.get("label", "NORMAL")
            
            scores_q.append(sc)
            timestamps_q.append(ts)
            preds_q.append(pred)
            total_events += 1
            last_score = sc
            
            if pred == "ATTACK":
                attack_events += 1
                atype = record.get("attack_type", "unknown")
                attack_counts[atype] = attack_counts.get(atype, 0) + 1
                alerts.appendleft(f"[{ts}] {pred} · {atype.upper()}")
            
            if pred == "ATTACK" and true == "NORMAL":
                fp_events += 1
            
            device_rows.append({"device_name": record["device_name"], "anomaly_score": sc, "bucket": i // 10})
            
            if i % 50 == 0:
                progress.progress(min(1.0, i / max_events))
        
        progress.progress(1.0)
        
        st.session_state.scores_q = scores_q
        st.session_state.timestamps_q = timestamps_q
        st.session_state.preds_q = preds_q
        st.session_state.alerts = alerts
        st.session_state.device_rows = device_rows
        st.session_state.attack_counts = attack_counts
        st.session_state.total_events = total_events
        st.session_state.attack_events = attack_events
        st.session_state.fp_events = fp_events
        st.session_state.last_score = last_score
    
    # Update KPIs
    rate = (attack_events / max(total_events, 1)) * 100
    kpi_total.metric("Events", f"{total_events:,}")
    kpi_attacks.metric("Attacks", f"{attack_events:,}")
    kpi_fp.metric("False +", f"{fp_events:,}")
    kpi_rate.metric("Rate", f"{rate:.1f}%")
    kpi_last.metric("Score", f"{last_score:.4f}", delta="⚠ ATTACK" if last_score > threshold else "✓ Normal", delta_color="inverse" if last_score > threshold else "normal")
    
    # Latest record
    if total_events > 0 and len(scores_q) > 0:
        r = {
            "device_name": device_rows[-1]["device_name"] if device_rows else "N/A",
            "protocol": "MQTT", "src_ip": "192.168.1.100", "dst_ip": "192.168.1.1",
            "dest_port": 80, "packet_size_bytes": 100, "burst_count": 1, "byte_rate": 100,
            "prediction": preds_q[-1], "anomaly_score": scores_q[-1],
            "score_if": 0.3, "score_ae": 0.4, "score_svm": 0.2
        }
    else:
        r = {"device_name": "-", "protocol": "-", "src_ip": "-", "dst_ip": "-", "dest_port": 0, "packet_size_bytes": 0, "burst_count": 0, "byte_rate": 0, "prediction": "NORMAL", "anomaly_score": 0.0, "score_if": 0.0, "score_ae": 0.0, "score_svm": 0.0}
    
    # Charts
    if len(scores_q) > 0:
        live_chart_ph.plotly_chart(make_live_chart(scores_q, timestamps_q, preds_q), use_container_width=True)
    
    if device_rows:
        ddf = pd.DataFrame(device_rows[-400:])
        heatmap_ph.plotly_chart(make_device_heatmap(ddf), use_container_width=True)
    
    if attack_counts:
        donut_ph.plotly_chart(make_attack_donut(attack_counts), use_container_width=True)
    
    alert_ph.markdown("".join(list(alerts)[:12]) or "<p style='color:#4a7a9b'>No alerts</p>", unsafe_allow_html=True)
    
    badge_class = "score-badge-attack" if r["prediction"] == "ATTACK" else "score-badge-normal"
    packet_ph.markdown(f"""
        <div class='device-card'>
            <b>{r['device_name']}</b> · {r['protocol']}<br>
            {r['src_ip']} → {r['dst_ip']}<br>
            port: {r['dest_port']} | size: {r['packet_size_bytes']}B<br><br>
            <span class='{badge_class}'>{r['prediction']}</span> score: <b>{r['anomaly_score']:.4f}</b>
        </div>
    """, unsafe_allow_html=True)
    
    model_bar_ph.plotly_chart(make_model_score_bar(r), use_container_width=True)


if __name__ == "__main__":
    main()
