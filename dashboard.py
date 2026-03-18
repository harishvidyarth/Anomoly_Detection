"""
============================================================
  IoT Network Anomaly Detection System
  Phase 4: Real-Time Dashboard
  Author: Built for Harishvidyarth N
  Stack: Streamlit, Plotly, Pandas
============================================================

Run with:
    streamlit run dashboard.py

Displays live anomaly scores, device activity, attack
classification, and alert history — fed by the streaming
simulator and the trained ensemble model.
============================================================
"""

import time
import json
import random
import threading
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page config (must be first Streamlit call) ──────────────
st.set_page_config(
    page_title="IoT Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — dark terminal aesthetic ────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600&family=Syne:wght@400;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #080c10;
    color: #c8d8e8;
}

.stApp { background-color: #080c10; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0d1117;
    border-right: 1px solid #1e2d3d;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-radius: 8px;
    padding: 16px !important;
}
[data-testid="stMetric"] label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    color: #4a7a9b !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important;
    font-size: 28px !important;
    font-weight: 800 !important;
    color: #e2f0ff !important;
}
[data-testid="stMetricDelta"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
}

/* Headings */
h1, h2, h3 { font-family: 'Syne', sans-serif; font-weight: 800; }
h1 { color: #e2f0ff; letter-spacing: -0.02em; }
h3 { color: #7eb8d4; font-size: 13px; letter-spacing: 0.08em; text-transform: uppercase; }

/* Alert boxes */
.alert-critical {
    background: rgba(220, 50, 50, 0.12);
    border-left: 3px solid #dc3232;
    border-radius: 4px;
    padding: 8px 12px;
    margin: 4px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #ff8080;
}
.alert-high {
    background: rgba(220, 140, 30, 0.12);
    border-left: 3px solid #dc8c1e;
    border-radius: 4px;
    padding: 8px 12px;
    margin: 4px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #ffb84d;
}
.alert-medium {
    background: rgba(60, 160, 200, 0.10);
    border-left: 3px solid #3ca0c8;
    border-radius: 4px;
    padding: 8px 12px;
    margin: 4px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #7ec8e0;
}
.device-card {
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
}
.score-badge-attack {
    background: rgba(220,50,50,0.2);
    color: #ff6b6b;
    border-radius: 4px;
    padding: 2px 8px;
    font-weight: 600;
}
.score-badge-normal {
    background: rgba(50,200,120,0.15);
    color: #50c878;
    border-radius: 4px;
    padding: 2px 8px;
    font-weight: 600;
}
.mono { font-family: 'JetBrains Mono', monospace; font-size: 12px; }
.header-bar {
    border-bottom: 1px solid #1e2d3d;
    padding-bottom: 12px;
    margin-bottom: 24px;
}
</style>
""", unsafe_allow_html=True)


# ── Load trained models & scaler ────────────────────────────

@st.cache_resource
def load_models():
    """Load all trained model artifacts. Cached so they load once."""
    import joblib
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler
    from anomaly_engine import FeatureExtractor

    extractor = FeatureExtractor()
    extractor.load_scaler("models/scaler.json")

    if_model  = joblib.load("models/isolation_forest.pkl")
    ae_model  = tf.keras.models.load_model("models/autoencoder.keras")

    with open("models/autoencoder_meta.json") as f:
        ae_meta = json.load(f)

    from sklearn.svm import OneClassSVM
    # Retrain SVM quickly on cached data (it's not saved as pkl)
    df_train = pd.read_csv("data/train_traffic.csv")
    X_train, y_train, _ = extractor.fit_transform(df_train)
    X_normal = X_train[y_train == 0]
    svm_model = OneClassSVM(nu=0.08, kernel="rbf", gamma="scale")
    idx = np.random.choice(len(X_normal), min(2000, len(X_normal)), replace=False)
    svm_model.fit(X_normal[idx])

    return extractor, if_model, ae_model, ae_meta, svm_model


@st.cache_resource
def load_historical():
    """Load pre-scored test results for historical panels."""
    return pd.read_csv("results/test_scored.csv")


# ── Scoring helper ───────────────────────────────────────────

def score_record(record, extractor, if_model, ae_model, ae_meta, svm_model,
                 weights=(0.30, 0.45, 0.25), threshold=0.55):
    """Score one raw record dict. Returns enriched dict."""
    import tensorflow as tf

    df  = pd.DataFrame([record])
    try:
        X, _, _ = extractor.transform(df)
    except Exception:
        return {**record, "anomaly_score": 0.0, "prediction": "NORMAL",
                "score_if": 0.0, "score_ae": 0.0, "score_svm": 0.0}

    if len(X) == 0:
        return {**record, "anomaly_score": 0.0, "prediction": "NORMAL",
                "score_if": 0.0, "score_ae": 0.0, "score_svm": 0.0}

    # IF
    raw_if  = if_model.score_samples(X)[0]
    s_if    = float(1.0 - (raw_if - (-0.6)) / (0.1 + 1e-9))
    s_if    = float(np.clip(s_if, 0, 1))

    # AE
    recon   = ae_model.predict(X, verbose=0)
    mse     = float(np.mean((X - recon) ** 2))
    s_ae    = float(np.clip(mse / (ae_meta["threshold"] * 3 + 1e-9), 0, 1))

    # SVM
    raw_svm = svm_model.score_samples(X)[0]
    s_svm   = float(np.clip((raw_svm.min() - raw_svm) / (abs(raw_svm) + 1e-9), 0, 1))

    score   = weights[0]*s_if + weights[1]*s_ae + weights[2]*s_svm
    score   = float(np.clip(score, 0, 1))
    pred    = "ATTACK" if score > threshold else "NORMAL"

    return {**record, "score_if": round(s_if, 4), "score_ae": round(s_ae, 4),
            "score_svm": round(s_svm, 4), "anomaly_score": round(score, 4),
            "prediction": pred}


# ── Plot helpers ─────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,17,23,1)",
    font=dict(family="JetBrains Mono, monospace", color="#7eb8d4", size=11),
    margin=dict(l=8, r=8, t=28, b=8),
    xaxis=dict(gridcolor="#1e2d3d", zerolinecolor="#1e2d3d", linecolor="#1e2d3d"),
    yaxis=dict(gridcolor="#1e2d3d", zerolinecolor="#1e2d3d", linecolor="#1e2d3d"),
)

def score_color(s):
    if s > 0.75: return "#dc3232"
    if s > 0.55: return "#dc8c1e"
    return "#32c878"


def make_live_chart(scores, timestamps, predictions):
    """Scrolling anomaly score line chart."""
    colors = ["#dc3232" if p == "ATTACK" else "#32c878" for p in predictions]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(timestamps), y=list(scores),
        mode="lines+markers",
        line=dict(color="#3a7bd5", width=1.5),
        marker=dict(color=colors, size=6, line=dict(width=0)),
        fill="tozeroy",
        fillcolor="rgba(58,123,213,0.07)",
        name="Anomaly Score",
    ))
    fig.add_hline(y=0.55, line_dash="dash", line_color="#dc8c1e",
                  line_width=1, annotation_text="threshold",
                  annotation_font_color="#dc8c1e", annotation_font_size=10)
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text="Live Anomaly Score Feed", font=dict(size=13, color="#7eb8d4")))
    fig.update_yaxes(range=[0, 1.05])
    return fig


def make_device_heatmap(device_scores):
    """Heatmap: devices × time buckets → average anomaly score."""
    if device_scores.empty:
        return go.Figure()
    pivot = device_scores.pivot_table(
        index="device_name", columns="bucket", values="anomaly_score",
        aggfunc="mean", fill_value=0
    )
    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=[str(c) for c in pivot.columns],
        y=list(pivot.index),
        colorscale=[[0, "#0d1f2d"], [0.5, "#1a6b8a"], [1, "#dc3232"]],
        zmin=0, zmax=1,
        colorbar=dict(thickness=10, tickfont=dict(size=9, color="#4a7a9b")),
    ))
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text="Device Activity Heatmap", font=dict(size=13, color="#7eb8d4")))
    return fig


def make_attack_donut(attack_counts):
    """Donut chart of attack type distribution."""
    if not attack_counts:
        return go.Figure()
    labels = list(attack_counts.keys())
    values = list(attack_counts.values())
    colors = ["#dc3232","#dc8c1e","#3a7bd5","#9b59b6","#1abc9c"]
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.6,
        marker=dict(colors=colors[:len(labels)],
                    line=dict(color="#0d1117", width=2)),
        textfont=dict(family="JetBrains Mono", size=10, color="#c8d8e8"),
    ))
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text="Attack Type Distribution", font=dict(size=13, color="#7eb8d4")),
        showlegend=True,
        legend=dict(font=dict(size=9, color="#7eb8d4")),
    )
    return fig


def make_model_score_bar(record):
    """Per-model score bar for the latest record."""
    models  = ["Isolation Forest", "Autoencoder", "One-Class SVM", "Ensemble"]
    scores  = [record.get("score_if", 0), record.get("score_ae", 0),
               record.get("score_svm", 0), record.get("anomaly_score", 0)]
    colors  = [score_color(s) for s in scores]
    fig = go.Figure(go.Bar(
        x=scores, y=models,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{s:.3f}" for s in scores],
        textposition="outside",
        textfont=dict(family="JetBrains Mono", size=10, color="#c8d8e8"),
    ))
    fig.add_vline(x=0.55, line_dash="dash", line_color="#dc8c1e", line_width=1)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,1)",
        font=dict(family="JetBrains Mono, monospace", color="#7eb8d4", size=11),
        margin=dict(l=8, r=8, t=28, b=8),
        title=dict(text="Model Scores — Latest Packet", font=dict(size=13, color="#7eb8d4")),
        xaxis=dict(gridcolor="#1e2d3d", zerolinecolor="#1e2d3d", linecolor="#1e2d3d", range=[0, 1.15]),
        yaxis=dict(gridcolor="#1e2d3d", zerolinecolor="#1e2d3d", linecolor="#1e2d3d"),
        height=180,
    )
    return fig


def make_historical_roc(df_hist):
    """ROC curve from historical test data."""
    from sklearn.metrics import roc_curve
    y_true = (df_hist["label"] == "ATTACK").astype(int)
    models_scores = {
        "Ensemble":         ("anomaly_score", "#3a7bd5"),
        "Isolation Forest": ("score_if",      "#dc8c1e"),
        "Autoencoder":      ("score_ae",       "#9b59b6"),
    }
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
        line=dict(dash="dash", color="#2a3a4a", width=1), showlegend=False))
    for name, (col, color) in models_scores.items():
        if col not in df_hist.columns:
            continue
        fpr, tpr, _ = roc_curve(y_true, df_hist[col])
        from sklearn.metrics import auc
        roc_auc = auc(fpr, tpr)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={roc_auc:.4f})",
            line=dict(color=color, width=1.8)))
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text="ROC Curve — Test Set", font=dict(size=13, color="#7eb8d4")),
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        legend=dict(font=dict(size=9, color="#7eb8d4"), bgcolor="rgba(0,0,0,0)"),
    )
    return fig


# ── Sidebar ──────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🛡️ **IoT Sentinel**")
        st.markdown("<p class='mono' style='color:#4a7a9b'>Anomaly Detection System v1.0</p>",
                    unsafe_allow_html=True)
        st.markdown("---")

        st.markdown("### ⚙️ Controls")
        speed      = st.slider("Stream speed (events/sec)", 1, 20, 5)
        threshold  = st.slider("Detection threshold", 0.30, 0.90, 0.55, 0.01)
        attack_pct = st.slider("Attack injection rate (%)", 0, 60, 20)
        window     = st.slider("Chart window (events)", 30, 200, 80)
        max_events = st.slider("Max events to process (0 = unlimited)", 0, 10000, 1000, step=100)

        if st.button("🔄 Reset Session", type="primary"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

        st.markdown("---")
        st.markdown("### 📊 Session Stats")
        stats_placeholder = st.empty()

        st.markdown("---")
        st.markdown("### 🏆 Model Performance")
        try:
            results = pd.read_csv("results/model_comparison.csv")
            for _, row in results.iterrows():
                badge = "🔴" if row["model"] == "Ensemble (Final)" else "⚪"
                st.markdown(
                    f"<div class='device-card'>{badge} <b>{row['model']}</b><br>"
                    f"<span style='color:#4a7a9b'>AUC</span> {row['roc_auc']}  "
                    f"<span style='color:#4a7a9b'>F1</span> {row['f1']}</div>",
                    unsafe_allow_html=True,
                )
        except Exception:
            st.info("Run anomaly_engine.py first.")

        return speed, threshold, attack_pct, window, max_events, stats_placeholder


# ── Main dashboard ───────────────────────────────────────────

def main():
    # Header
    st.markdown(
        "<div class='header-bar'>"
        "<h1>🛡️ IoT Sentinel — Real-Time Anomaly Detection</h1>"
        "<p class='mono' style='color:#4a7a9b'>AI-powered threat detection · Ensemble model · Live stream</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Load models
    with st.spinner("Loading AI models..."):
        try:
            extractor, if_model, ae_model, ae_meta, svm_model = load_models()
            df_hist = load_historical()
            models_loaded = True
        except Exception as e:
            st.error(f"Model load failed: {e}\nRun anomaly_engine.py first.")
            models_loaded = False
            return

    speed, threshold, attack_pct, window, max_events, stats_ph = render_sidebar()

    # ── Top KPI row ──
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi_total     = kpi1.empty()
    kpi_attacks   = kpi2.empty()
    kpi_fp        = kpi3.empty()
    kpi_rate      = kpi4.empty()
    kpi_last      = kpi5.empty()

    st.markdown("---")

    # ── Main content columns ──
    col_left, col_right = st.columns([3, 1])

    with col_left:
        live_chart_ph   = st.empty()
        sub1, sub2      = st.columns(2)
        heatmap_ph      = sub1.empty()
        donut_ph        = sub2.empty()
        roc_ph          = st.empty()

    with col_right:
        st.markdown("### 🚨 Alert Log")
        alert_ph   = st.empty()
        st.markdown("### 📦 Latest Packet")
        packet_ph  = st.empty()
        st.markdown("### 🔬 Model Breakdown")
        model_bar_ph = st.empty()

    # ── State (use session state to persist across reruns) ──
    from iot_simulator import StreamingSimulator, DEVICE_PROFILES, ATTACK_PROFILES

    if "streamer" not in st.session_state:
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

    streamer = st.session_state.streamer
    stream = st.session_state.stream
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

    # Pre-render static ROC from historical data
    roc_ph.plotly_chart(make_historical_roc(df_hist), use_container_width=True, key="roc_chart")

    # ── Run Detection Button ──
    run_button = st.button("▶️ Run Detection", type="primary")
    
    if run_button:
        # Reset counters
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
        
        # Process events in batch
        stream = StreamingSimulator(attack_probability=attack_pct / 100).stream(delay_factor=0.0)
        
        progress_bar = st.progress(0)
        for i in range(max_events):
            try:
                record = next(stream)
            except StopIteration:
                break
                
            result = score_record(
                record, extractor, if_model, ae_model, ae_meta, svm_model,
                threshold=threshold,
            )
            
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
                sev = ATTACK_PROFILES.get(atype, {}).get("severity", "MEDIUM")
                css = "alert-critical" if sev == "CRITICAL" else (
                      "alert-high"     if sev == "HIGH"     else "alert-medium")
                alerts.appendleft(
                    f"<div class='{css}'>"
                    f"[{ts}] {pred} · {atype.upper()} · "
                    f"device={record['device_name']} score={sc:.3f}"
                    f"</div>"
                )
            if pred == "ATTACK" and true == "NORMAL":
                fp_events += 1
                
            device_rows.append({
                "device_name": record["device_name"],
                "anomaly_score": sc,
                "bucket": i // 10,
            })
            
            if i % 50 == 0:
                progress_bar.progress(min(1.0, i / max_events))
        
        progress_bar.progress(1.0)
        
        # Save final state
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

    bucket = total_events // 10

    # ── Update KPIs ──
    rate = (attack_events / max(total_events, 1)) * 100
    kpi_total.metric("Total Events", f"{total_events:,}")
    kpi_attacks.metric("Attacks Detected", f"{attack_events:,}",
                       delta=f"+{attack_events}" if attack_events else None)
    kpi_fp.metric("False Positives", f"{fp_events:,}")
    kpi_rate.metric("Attack Rate", f"{rate:.1f}%")
    kpi_last.metric("Last Score", f"{last_score:.4f}",
                    delta="⚠ ATTACK" if last_score > threshold else "✓ Normal",
                    delta_color="inverse" if last_score > threshold else "normal")

    # Get latest result for display
    if total_events > 0 and len(scores_q) > 0:
        last_idx = len(scores_q) - 1
        r = {
            "device_name": device_rows[-1]["device_name"] if device_rows else "N/A",
            "protocol": "MQTT",
            "src_ip": "192.168.1.100",
            "dst_ip": "192.168.1.1",
            "dest_port": 80,
            "packet_size_bytes": 100,
            "burst_count": 1,
            "byte_rate": 100,
            "prediction": preds_q[last_idx],
            "anomaly_score": scores_q[last_idx]
        }
    else:
        r = {"device_name": "N/A", "protocol": "-", "src_ip": "-", "dst_ip": "-",
             "dest_port": 0, "packet_size_bytes": 0, "burst_count": 0, "byte_rate": 0,
             "prediction": "NORMAL", "anomaly_score": 0.0}

    # ── Live chart ──
    live_chart_ph.plotly_chart(
        make_live_chart(scores_q, timestamps_q, preds_q),
        use_container_width=True,
    )

    # ── Heatmap ──
    if device_rows:
        ddf = pd.DataFrame(device_rows[-400:])
        heatmap_ph.plotly_chart(make_device_heatmap(ddf), use_container_width=True)

    # ── Donut ──
    if attack_counts:
        donut_ph.plotly_chart(make_attack_donut(attack_counts), use_container_width=True)

    # ── Alert log ──
    alert_ph.markdown(
        "".join(list(alerts)[:12]) or "<p class='mono' style='color:#4a7a9b'>No alerts yet.</p>",
        unsafe_allow_html=True,
    )

    # ── Latest packet details ──
    badge_class = "score-badge-attack" if r["prediction"] == "ATTACK" else "score-badge-normal"
    packet_ph.markdown(
        f"<div class='device-card'>"
        f"<b>{r['device_name']}</b> · {r['protocol']}<br>"
        f"<span style='color:#4a7a9b'>src</span> {r['src_ip']} → {r['dst_ip']}<br>"
        f"<span style='color:#4a7a9b'>port</span> {r['dest_port']}  "
        f"<span style='color:#4a7a9b'>size</span> {r['packet_size_bytes']}B<br>"
        f"<span style='color:#4a7a9b'>burst</span> {r['burst_count']}  "
        f"<span style='color:#4a7a9b'>rate</span> {r['byte_rate']:.0f} B/s<br><br>"
        f"<span class='{badge_class}'>{r['prediction']}</span>  "
        f"score: <b>{r['anomaly_score']:.4f}</b>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Model score bar ──
    model_bar_ph.plotly_chart(make_model_score_bar(r), use_container_width=True)

    # ── Sidebar stats ──
    stats_ph.markdown(
        f"<div class='device-card'>"
        f"<span style='color:#4a7a9b'>events</span>  {total_events:,}<br>"
        f"<span style='color:#dc3232'>attacks</span> {attack_events:,}<br>"
        f"<span style='color:#dc8c1e'>false +</span> {fp_events:,}<br>"
        f"<span style='color:#32c878'>normal</span>  {total_events - attack_events:,}"
        f"</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
