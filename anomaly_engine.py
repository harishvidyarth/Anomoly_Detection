"""
============================================================
  IoT Network Anomaly Detection System
  Phase 2: Feature Extraction Pipeline
  Phase 3: AI Anomaly Detection Engine
  Author: Built for Harishvidyarth N
  Stack: Scikit-learn, TensorFlow, Pandas, NumPy
============================================================

Loads simulated traffic CSVs → extracts/engineers features →
trains Isolation Forest + Autoencoder + One-Class SVM →
fuses scores via ensemble → evaluates & saves models.
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────
#  PHASE 2 — FEATURE EXTRACTION & ENGINEERING
# ─────────────────────────────────────────────────────────────

class FeatureExtractor:
    """
    Loads raw traffic CSV → engineers rich ML-ready features.
    Raw columns already have basic features from the simulator;
    this layer adds derived/interaction features and normalises.
    """

    # Columns we'll use as model input features
    FEATURE_COLS = [
        "byte_rate",
        "packet_rate",
        "flow_duration_sec",
        "avg_packet_size",
        "port_entropy",
        "is_external_dst",
        "burst_count",
        "interval_sec",
        # Engineered below ↓
        "log_byte_rate",
        "log_packet_rate",
        "size_x_burst",
        "rate_ratio",
        "is_high_port",
        "is_mqtt",
        "is_http",
        "packets_per_sec_norm",
    ]

    def __init__(self):
        self.scaler = None   # fitted in fit_transform, reused in transform
        self._fitted = False

    def load(self, csv_path: str) -> pd.DataFrame:
        """Load CSV and sanity-check it."""
        print(f"\n  Loading: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"  Rows: {len(df):,}   Columns: {len(df.columns)}")
        print(f"  Label distribution:\n{df['label'].value_counts().to_string()}")
        return df

    def engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add derived features on top of the simulator's raw columns.
        All transformations are deterministic — same input = same output.
        """
        df = df.copy()

        # Log transforms: compress heavy-tailed distributions
        # (DDoS creates extreme byte_rate values — log keeps them comparable)
        df["log_byte_rate"]    = np.log1p(df["byte_rate"])
        df["log_packet_rate"]  = np.log1p(df["packet_rate"])

        # Interaction: large packets sent in big bursts = camera OR attacker
        df["size_x_burst"] = df["avg_packet_size"] * df["burst_count"]

        # Ratio: how does payload size relate to rate?
        # Normal devices have consistent ratios; attacks break this.
        df["rate_ratio"] = df["byte_rate"] / (df["packet_rate"] + 1e-6)

        # Binary: ephemeral/suspicious port range
        df["is_high_port"] = (df["dest_port"] > 1024).astype(int)

        # Protocol one-hot (MQTT vs HTTP behaviour is very different)
        df["is_mqtt"] = (df["protocol"] == "MQTT").astype(int)
        df["is_http"] = (df["protocol"] == "HTTP").astype(int)

        # Normalised packet rate (relative to interval)
        df["packets_per_sec_norm"] = df["burst_count"] / (df["interval_sec"] + 1e-6)

        return df

    def fit_transform(self, df: pd.DataFrame):
        """
        Engineer features + fit StandardScaler on training data.
        Returns (X_scaled, y, feature_df).
        """
        from sklearn.preprocessing import StandardScaler

        df = self.engineer(df)

        # Drop any rows with NaN in feature cols (shouldn't happen, but safe)
        df = df.dropna(subset=self.FEATURE_COLS)

        X = df[self.FEATURE_COLS].values
        y = (df["label"] == "ATTACK").astype(int).values   # 1=attack, 0=normal

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self._fitted = True

        print(f"\n  Features engineered: {len(self.FEATURE_COLS)}")
        print(f"  Normal samples:  {(y == 0).sum():,}")
        print(f"  Attack samples:  {(y == 1).sum():,}")

        return X_scaled, y, df

    def transform(self, df: pd.DataFrame):
        """Apply engineering + fitted scaler to new data (test / live stream)."""
        assert self._fitted, "Call fit_transform() on training data first."
        df = self.engineer(df)
        df = df.dropna(subset=self.FEATURE_COLS)
        X = df[self.FEATURE_COLS].values
        X_scaled = self.scaler.transform(X)
        y = (df["label"] == "ATTACK").astype(int).values
        return X_scaled, y, df

    def save_scaler(self, path="models/scaler.json"):
        """Persist scaler parameters as JSON (no joblib dependency)."""
        import json
        data = {
            "mean_": self.scaler.mean_.tolist(),
            "scale_": self.scaler.scale_.tolist(),
            "feature_cols": self.FEATURE_COLS,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  Scaler saved → {path}")

    def load_scaler(self, path="models/scaler.json"):
        """Reload scaler from JSON for inference."""
        from sklearn.preprocessing import StandardScaler
        with open(path) as f:
            data = json.load(f)
        self.scaler = StandardScaler()
        self.scaler.mean_  = np.array(data["mean_"])
        self.scaler.scale_ = np.array(data["scale_"])
        self._fitted = True
        return data["feature_cols"]


# ─────────────────────────────────────────────────────────────
#  PHASE 3A — ISOLATION FOREST
# ─────────────────────────────────────────────────────────────

class IsolationForestDetector:
    """
    Trained ONLY on normal traffic.
    Isolation Forest isolates anomalies in fewer splits → high anomaly score.
    Best for: fast, interpretable baseline; works well on tabular IoT data.
    """

    def __init__(self, contamination=0.08, n_estimators=200, random_state=42):
        from sklearn.ensemble import IsolationForest
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,   # expected fraction of anomalies
            max_samples="auto",
            random_state=random_state,
            n_jobs=-1,
        )
        self.name = "IsolationForest"

    def fit(self, X_normal: np.ndarray):
        """Train on NORMAL traffic only (unsupervised — no labels used)."""
        print(f"\n  Training {self.name} on {len(X_normal):,} normal samples...")
        t0 = time.time()
        self.model.fit(X_normal)
        print(f"  Done in {time.time()-t0:.2f}s")

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Returns anomaly scores in [0, 1].
        sklearn returns negative scores (more negative = more anomalous),
        we flip and normalise so 1 = most anomalous.
        """
        raw = self.model.score_samples(X)          # [-1, 0] range
        normalised = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
        return 1.0 - normalised                    # flip: high = anomalous

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns binary 0/1 predictions (1 = anomaly)."""
        return (self.model.predict(X) == -1).astype(int)

    def save(self, path="models/isolation_forest.json"):
        """Save key model params (lightweight serialisation)."""
        # For production: use joblib. For portability: we save metadata.
        import joblib
        joblib.dump(self.model, path.replace(".json", ".pkl"))
        print(f"  {self.name} saved → {path.replace('.json','.pkl')}")


# ─────────────────────────────────────────────────────────────
#  PHASE 3B — AUTOENCODER (TensorFlow)
# ─────────────────────────────────────────────────────────────

class AutoencoderDetector:
    """
    Neural network trained to RECONSTRUCT normal traffic.
    Anomalies have high reconstruction error (MSE) because the network
    was never trained on attack patterns.
    Best for: catching subtle, low-and-slow attacks (C2 beacons, exfil).
    """

    def __init__(self, input_dim=16, encoding_dim=6, epochs=50, batch_size=64):
        self.input_dim   = input_dim
        self.encoding_dim = encoding_dim
        self.epochs      = epochs
        self.batch_size  = batch_size
        self.model       = None
        self.threshold   = None   # set during training via validation
        self.name        = "Autoencoder"

    def _build(self):
        """Build a symmetric encoder-decoder architecture."""
        import tensorflow as tf
        from tensorflow.keras import layers, Model

        inp = tf.keras.Input(shape=(self.input_dim,))

        # Encoder: compress to latent representation
        x = layers.Dense(32, activation="relu")(inp)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.1)(x)
        x = layers.Dense(16, activation="relu")(x)
        encoded = layers.Dense(self.encoding_dim, activation="relu", name="bottleneck")(x)

        # Decoder: reconstruct from compressed representation
        x = layers.Dense(16, activation="relu")(encoded)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.1)(x)
        x = layers.Dense(32, activation="relu")(x)
        decoded = layers.Dense(self.input_dim, activation="linear")(x)

        self.model = Model(inp, decoded, name="IoT_Autoencoder")
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss="mse",
        )
        return self.model

    def fit(self, X_normal: np.ndarray):
        """Train on normal traffic only. Threshold = 95th percentile of training MSE."""
        print(f"\n  Training {self.name}...")
        print(f"  Architecture: {self.input_dim}→32→16→{self.encoding_dim}→16→32→{self.input_dim}")

        self._build()

        # Split 10% for validation (check reconstruction error isn't overfitting)
        split = int(len(X_normal) * 0.9)
        X_train, X_val = X_normal[:split], X_normal[split:]

        import tensorflow as tf
        cb = [
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, verbose=0),
            tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=0),
        ]

        history = self.model.fit(
            X_train, X_train,          # input = target (reconstruction)
            validation_data=(X_val, X_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=cb,
            verbose=0,
        )

        # Anomaly threshold: anything above 95th percentile of normal MSE = anomaly
        recon = self.model.predict(X_normal, verbose=0)
        mse   = np.mean(np.power(X_normal - recon, 2), axis=1)
        self.threshold = float(np.percentile(mse, 95))

        final_loss = history.history["val_loss"][-1]
        epochs_run = len(history.history["loss"])
        print(f"  Trained {epochs_run} epochs  |  val_loss: {final_loss:.6f}")
        print(f"  Anomaly threshold (95th pct MSE): {self.threshold:.6f}")

    def score(self, X: np.ndarray) -> np.ndarray:
        """Returns anomaly scores in [0, 1] based on reconstruction MSE."""
        recon = self.model.predict(X, verbose=0)
        mse   = np.mean(np.power(X - recon, 2), axis=1)
        # Clip and normalise relative to threshold
        score = mse / (self.threshold * 3 + 1e-9)
        return np.clip(score, 0, 1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary: 1 if MSE > threshold."""
        recon = self.model.predict(X, verbose=0)
        mse   = np.mean(np.power(X - recon, 2), axis=1)
        return (mse > self.threshold).astype(int)

    def save(self, path="models/autoencoder"):
        """Save full Keras model."""
        self.model.save(path + ".keras")
        meta = {"threshold": self.threshold, "input_dim": self.input_dim}
        with open(path + "_meta.json", "w") as f:
            json.dump(meta, f)
        print(f"  {self.name} saved → {path}.keras")


# ─────────────────────────────────────────────────────────────
#  PHASE 3C — ONE-CLASS SVM
# ─────────────────────────────────────────────────────────────

class OneClassSVMDetector:
    """
    Learns a tight decision boundary around normal traffic.
    More sensitive to outliers than Isolation Forest.
    Best for: port scans and brute force (boundary violations).
    """

    def __init__(self, nu=0.08, kernel="rbf", gamma="scale"):
        from sklearn.svm import OneClassSVM
        self.model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
        self.name  = "OneClassSVM"

    def fit(self, X_normal: np.ndarray):
        # SVM is slow on large datasets → subsample to 3000 max
        if len(X_normal) > 3000:
            idx = np.random.choice(len(X_normal), 3000, replace=False)
            X_fit = X_normal[idx]
        else:
            X_fit = X_normal
        print(f"\n  Training {self.name} on {len(X_fit):,} samples (subsampled)...")
        t0 = time.time()
        self.model.fit(X_fit)
        print(f"  Done in {time.time()-t0:.2f}s")

    def score(self, X: np.ndarray) -> np.ndarray:
        raw = self.model.score_samples(X)
        normalised = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
        return 1.0 - normalised

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.model.predict(X) == -1).astype(int)


# ─────────────────────────────────────────────────────────────
#  PHASE 3D — ENSEMBLE SCORE FUSION
# ─────────────────────────────────────────────────────────────

class EnsembleDetector:
    """
    Combines scores from all three models using weighted average.
    Autoencoder gets higher weight (better on subtle attacks).
    Final score in [0, 1]: > threshold → flag as anomaly.
    """

    def __init__(self, weights=None, threshold=0.5):
        # Weights: [IsolationForest, Autoencoder, OneClassSVM]
        self.weights   = weights or [0.30, 0.45, 0.25]
        self.threshold = threshold

    def fuse(self, scores_if, scores_ae, scores_svm) -> np.ndarray:
        """Weighted average of three anomaly score vectors."""
        w = self.weights
        ensemble = w[0]*scores_if + w[1]*scores_ae + w[2]*scores_svm
        return ensemble

    def predict(self, ensemble_scores: np.ndarray) -> np.ndarray:
        return (ensemble_scores > self.threshold).astype(int)


# ─────────────────────────────────────────────────────────────
#  EVALUATION
# ─────────────────────────────────────────────────────────────

def evaluate(y_true, y_pred, scores, model_name, attack_types=None):
    from sklearn.metrics import (
        classification_report, confusion_matrix,
        roc_auc_score, average_precision_score, f1_score
    )

    print(f"\n{'─'*55}")
    print(f"  Results: {model_name}")
    print(f"{'─'*55}")

    # Guard: if only one class in y_true, AUC is undefined
    try:
        auc  = roc_auc_score(y_true, scores)
        ap   = average_precision_score(y_true, scores)
    except Exception:
        auc, ap = float("nan"), float("nan")

    f1   = f1_score(y_true, y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)

    print(f"  ROC-AUC:   {auc:.4f}")
    print(f"  Avg Prec:  {ap:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"              Predicted")
    print(f"              Normal  Attack")
    print(f"  Actual Normal  {tn:5d}  {fp:5d}")
    print(f"  Actual Attack  {fn:5d}  {tp:5d}")

    # Per-attack-type breakdown
    if attack_types is not None:
        print(f"\n  Per-attack detection rate:")
        for atype in sorted(set(attack_types)):
            if atype == "none":
                continue
            mask = np.array(attack_types) == atype
            detected = y_pred[mask].sum()
            total    = mask.sum()
            rate     = detected / (total + 1e-9)
            bar = "█" * int(rate * 10) + "░" * (10 - int(rate * 10))
            print(f"    {atype:<22} [{bar}] {rate:.0%}  ({detected}/{total})")

    return {
        "model": model_name,
        "roc_auc": round(auc, 4),
        "avg_precision": round(ap, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


# ─────────────────────────────────────────────────────────────
#  LIVE STREAM INFERENCE (used by dashboard in Phase 4)
# ─────────────────────────────────────────────────────────────

class LiveInferenceEngine:
    """
    Wraps all three fitted models + scaler for real-time scoring.
    Call .infer(record_dict) to get an anomaly score for one packet.
    """

    def __init__(self, extractor, if_model, ae_model, svm_model, ensemble):
        self.extractor = extractor
        self.if_model  = if_model
        self.ae_model  = ae_model
        self.svm_model = svm_model
        self.ensemble  = ensemble

    def infer(self, record: dict) -> dict:
        """Score one raw traffic record. Returns enriched dict with scores."""
        df  = pd.DataFrame([record])
        X, _, df_eng = self.extractor.transform(df)

        if len(X) == 0:
            return {**record, "anomaly_score": 0.0, "prediction": "NORMAL"}

        s_if  = self.if_model.score(X)[0]
        s_ae  = self.ae_model.score(X)[0]
        s_svm = self.svm_model.score(X)[0]
        score = self.ensemble.fuse(
            np.array([s_if]),
            np.array([s_ae]),
            np.array([s_svm])
        )[0]
        pred = "ATTACK" if score > self.ensemble.threshold else "NORMAL"

        return {
            **record,
            "score_isolation_forest": round(float(s_if), 4),
            "score_autoencoder":      round(float(s_ae), 4),
            "score_svm":              round(float(s_svm), 4),
            "anomaly_score":          round(float(score), 4),
            "prediction":             pred,
            "inferred_at":            datetime.now().strftime("%H:%M:%S.%f")[:-3],
        }


# ─────────────────────────────────────────────────────────────
#  MAIN PIPELINE — runs all phases in sequence
# ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("  IoT Anomaly Detection — Training Pipeline")
    print("="*60)

    # ── Phase 2: Load + extract features ──
    extractor = FeatureExtractor()

    df_train = extractor.load("data/train_traffic.csv")
    X_train, y_train, df_train_eng = extractor.fit_transform(df_train)
    extractor.save_scaler()

    df_test  = extractor.load("data/test_traffic.csv")
    X_test,  y_test,  df_test_eng  = extractor.transform(df_test)

    # Train ONLY on normal samples (unsupervised anomaly detection)
    X_normal = X_train[y_train == 0]
    print(f"\n  Training on {len(X_normal):,} normal samples only.")

    # ── Phase 3A: Isolation Forest ──
    if_detector = IsolationForestDetector(contamination=0.08, n_estimators=200)
    if_detector.fit(X_normal)
    if_detector.save()

    # ── Phase 3B: Autoencoder ──
    n_features = X_normal.shape[1]
    ae_detector = AutoencoderDetector(input_dim=n_features, encoding_dim=6, epochs=60)
    ae_detector.fit(X_normal)
    ae_detector.save()

    # ── Phase 3C: One-Class SVM ──
    svm_detector = OneClassSVMDetector(nu=0.08)
    svm_detector.fit(X_normal)

    # ── Phase 3D: Ensemble ──
    ensemble = EnsembleDetector(weights=[0.30, 0.45, 0.25], threshold=0.50)

    # ── Score the test set ──
    print("\n\n  Scoring test set...")
    scores_if  = if_detector.score(X_test)
    scores_ae  = ae_detector.score(X_test)
    scores_svm = svm_detector.score(X_test)
    scores_ens = ensemble.fuse(scores_if, scores_ae, scores_svm)

    preds_if   = if_detector.predict(X_test)
    preds_ae   = ae_detector.predict(X_test)
    preds_svm  = svm_detector.predict(X_test)
    preds_ens  = ensemble.predict(scores_ens)

    attack_types = df_test_eng["attack_type"].values

    # ── Evaluate each model ──
    results = []
    results.append(evaluate(y_test, preds_if,  scores_if,  "Isolation Forest", attack_types))
    results.append(evaluate(y_test, preds_ae,  scores_ae,  "Autoencoder",      attack_types))
    results.append(evaluate(y_test, preds_svm, scores_svm, "One-Class SVM",    attack_types))
    results.append(evaluate(y_test, preds_ens, scores_ens, "Ensemble (Final)", attack_types))

    # ── Save results ──
    results_df = pd.DataFrame(results)
    results_df.to_csv("results/model_comparison.csv", index=False)

    # Save test scores for dashboard
    df_scored = df_test_eng.copy()
    df_scored["score_if"]       = scores_if
    df_scored["score_ae"]       = scores_ae
    df_scored["score_svm"]      = scores_svm
    df_scored["anomaly_score"]  = scores_ens
    df_scored["prediction"]     = np.where(preds_ens == 1, "ATTACK", "NORMAL")
    df_scored.to_csv("results/test_scored.csv", index=False)

    print(f"\n\n  Results saved → results/model_comparison.csv")
    print(f"  Scored test data → results/test_scored.csv")

    # ── Build the live inference engine ──
    live_engine = LiveInferenceEngine(
        extractor=extractor,
        if_model=if_detector,
        ae_model=ae_detector,
        svm_model=svm_detector,
        ensemble=ensemble,
    )

    # Quick smoke test on one live record
    print("\n  Live inference smoke test:")
    from iot_simulator import DEVICE_PROFILES, build_packet
    test_rec = build_packet("smart_camera", DEVICE_PROFILES["smart_camera"], is_attack=False)
    result   = live_engine.infer(test_rec)
    print(f"  Normal packet → score: {result['anomaly_score']:.4f}  pred: {result['prediction']}")

    test_rec2 = build_packet("temp_sensor", DEVICE_PROFILES["temp_sensor"],
                              is_attack=True, attack_type="ddos_flood")
    result2   = live_engine.infer(test_rec2)
    print(f"  DDoS packet   → score: {result2['anomaly_score']:.4f}  pred: {result2['prediction']}")

    print("\n" + "="*60)
    print("  Phase 2 & 3 complete! Next: run dashboard.py (Phase 4)")
    print("="*60 + "\n")

    return live_engine, results_df


if __name__ == "__main__":
    live_engine, results = main()
