"""
============================================================
  IoT Network Anomaly Detection System
  Phase 2: Feature Extraction
  Phase 3: AI Anomaly Detection Engine
  Author: Built for Harishvidyarth N
  Stack: Scikit-learn, TensorFlow, Pandas, NumPy
============================================================

Usage:
    python anomaly_engine.py
============================================================
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


class FeatureExtractor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False

    def load(self, path):
        return pd.read_csv(path)

    def _engineer_features(self, df):
        df = df.copy()
        
        df["log_byte_rate"] = np.log1p(df["byte_rate"])
        df["log_packet_rate"] = np.log1p(df["packet_rate"])
        df["size_x_burst"] = df["avg_packet_size"] * df["burst_count"]
        df["rate_ratio"] = df["byte_rate"] / np.where(df["packet_rate"] > 0, df["packet_rate"], 1)
        df["is_high_port"] = (df["dest_port"] > 1024).astype(int)
        df["is_mqtt"] = (df["protocol"] == "MQTT").astype(int)
        df["is_http"] = (df["protocol"] == "HTTP").astype(int)
        df["packets_per_sec_norm"] = df["burst_count"] / np.where(df["interval_sec"] > 0, df["interval_sec"], 1)
        
        return df

    def fit_transform(self, df):
        df_eng = self._engineer_features(df)
        
        feature_cols = [
            "byte_rate", "packet_rate", "flow_duration_sec", "avg_packet_size",
            "port_entropy", "is_external_dst", "burst_count", "interval_sec",
            "log_byte_rate", "log_packet_rate", "size_x_burst", "rate_ratio",
            "is_high_port", "is_mqtt", "is_http", "packets_per_sec_norm"
        ]
        
        X = df_eng[feature_cols].values
        y = (df_eng["label"] == "ATTACK").astype(int).values
        
        X_normal = X[y == 0]
        self.scaler.fit(X_normal)
        
        X_scaled = self.scaler.transform(X)
        self.feature_names = feature_cols
        self.is_fitted = True
        
        self._save_scaler()
        
        return X_scaled, y, df_eng

    def transform(self, df):
        df_eng = self._engineer_features(df)
        
        feature_cols = self.feature_names
        X = df_eng[feature_cols].values
        y = (df_eng["label"] == "ATTACK").astype(int).values
        
        X_scaled = self.scaler.transform(X)
        
        return X_scaled, y, df_eng

    def _save_scaler(self):
        path = os.path.join(SCRIPT_DIR, "models", "scaler.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        data = {
            "mean": self.scaler.mean_.tolist(),
            "scale": self.scaler.scale_.tolist(),
            "feature_names": self.feature_names
        }
        
        with open(path, "w") as f:
            json.dump(data, f)

    def load_scaler(self, path=None):
        if path is None:
            path = os.path.join(SCRIPT_DIR, "models", "scaler.json")
        
        with open(path, "r") as f:
            data = json.load(f)
        
        self.scaler.mean_ = np.array(data["mean"])
        self.scaler.scale_ = np.array(data["scale"])
        self.feature_names = data["feature_names"]
        self.is_fitted = True


class IsolationForestDetector:
    def __init__(self, contamination=0.08, n_estimators=200):
        self.name = "IsolationForest"
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42,
            n_jobs=-1
        )
        self.threshold = None

    def fit(self, X):
        self.model.fit(X)
        return self

    def score_samples(self, X):
        scores = self.model.score_samples(X)
        scores = 1.0 - (scores - (-0.6)) / (0.1 + 1e-9)
        return np.clip(scores, 0, 1)

    def predict(self, X):
        return (self.model.predict(X) == -1).astype(int)

    def save(self, path=None):
        if path is None:
            path = os.path.join(SCRIPT_DIR, "models", "isolation_forest.pkl")
        import joblib
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)


class AutoencoderDetector:
    def __init__(self, input_dim=16):
        self.name = "Autoencoder"
        self.input_dim = input_dim
        self.threshold = None
        self.model = self._build_model()

    def _build_model(self):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
        
        inputs = keras.Input(shape=(self.input_dim,))
        x = layers.Dense(32, activation="relu")(inputs)
        x = layers.Dense(16, activation="relu")(x)
        bottleneck = layers.Dense(6, activation="relu")(x)
        x = layers.Dense(16, activation="relu")(bottleneck)
        x = layers.Dense(32, activation="relu")(x)
        outputs = layers.Dense(self.input_dim, activation="linear")(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer="adam", loss="mse")
        return model

    def fit(self, X, epochs=60, val_split=0.1):
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        
        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        )
        
        self.model.fit(
            X, X,
            epochs=epochs,
            batch_size=32,
            validation_split=val_split,
            callbacks=[early_stop],
            verbose=0
        )
        
        recon = self.model.predict(X, verbose=0)
        mse = np.mean(np.power(X - recon, 2), axis=1)
        self.threshold = np.percentile(mse, 95)
        
        return self

    def score_samples(self, X):
        recon = self.model.predict(X, verbose=0)
        mse = np.mean(np.power(X - recon, 2), axis=1)
        scores = mse / (self.threshold * 3 + 1e-9)
        return np.clip(scores, 0, 1)

    def predict(self, X):
        mse = np.mean(np.power(X - self.model.predict(X, verbose=0), 2), axis=1)
        return (mse > self.threshold).astype(int)

    def save(self, path=None):
        if path is None:
            path = os.path.join(SCRIPT_DIR, "models", "autoencoder")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        self.model.save(path + ".keras")
        
        meta = {"threshold": float(self.threshold), "input_dim": self.input_dim}
        with open(path + "_meta.json", "w") as f:
            json.dump(meta, f)


class OneClassSVMDetector:
    def __init__(self, nu=0.08, kernel="rbf", gamma="scale"):
        self.name = "OneClassSVM"
        self.model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
        self.threshold = None

    def fit(self, X):
        sample_size = min(2000, len(X))
        idx = np.random.choice(len(X), sample_size, replace=False)
        self.model.fit(X[idx])
        return self

    def score_samples(self, X):
        scores = self.model.score_samples(X)
        scores = (scores.min() - scores) / (abs(scores) + 1e-9)
        return np.clip(scores, 0, 1)

    def predict(self, X):
        return (self.model.predict(X) == -1).astype(int)


def main():
    print("=" * 60)
    print("  IoT Anomaly Detection - Training Pipeline")
    print("=" * 60)
    
    # Load data
    train_path = os.path.join(SCRIPT_DIR, "data", "train_traffic.csv")
    test_path = os.path.join(SCRIPT_DIR, "data", "test_traffic.csv")
    
    print(f"\nLoading: {train_path}")
    df_train = pd.read_csv(train_path)
    print(f"  Rows: {len(df_train):,}")
    
    print(f"\nLoading: {test_path}")
    df_test = pd.read_csv(test_path)
    print(f"  Rows: {len(df_test):,}")
    
    # Feature extraction
    print("\n[Phase 2] Extracting features...")
    extractor = FeatureExtractor()
    X_train, y_train, df_train_eng = extractor.fit_transform(df_train)
    X_test, y_test, df_test_eng = extractor.transform(df_test)
    
    X_normal = X_train[y_train == 0]
    print(f"  Normal samples: {len(X_normal):,}")
    print(f"  Features: {X_train.shape[1]}")
    
    # Train models
    print("\n[Phase 3] Training models...")
    
    # Isolation Forest
    print("  Training Isolation Forest...")
    if_detector = IsolationForestDetector(contamination=0.08, n_estimators=200)
    if_detector.fit(X_normal)
    if_detector.save()
    
    # Autoencoder
    print("  Training Autoencoder...")
    ae_detector = AutoencoderDetector(input_dim=X_train.shape[1])
    ae_detector.fit(X_normal, epochs=60)
    ae_detector.save()
    
    # One-Class SVM
    print("  Training One-Class SVM...")
    svm_detector = OneClassSVMDetector(nu=0.08)
    svm_detector.fit(X_normal)
    
    # Evaluate
    print("\n[Evaluation] Testing models...")
    
    scores_if = if_detector.score_samples(X_test)
    scores_ae = ae_detector.score_samples(X_test)
    scores_svm = svm_detector.score_samples(X_test)
    
    # Ensemble
    weights = (0.30, 0.45, 0.25)
    scores_ens = weights[0] * scores_if + weights[1] * scores_ae + weights[2] * scores_svm
    preds_ens = (scores_ens > 0.55).astype(int)
    
    results = []
    
    for name, scores, preds in [
        ("Isolation Forest", scores_if, (scores_if > 0.55).astype(int)),
        ("Autoencoder", scores_ae, (scores_ae > 0.55).astype(int)),
        ("One-Class SVM", scores_svm, (scores_svm > 0.55).astype(int)),
        ("Ensemble (Final)", scores_ens, preds_ens)
    ]:
        auc = roc_auc_score(y_test, scores)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        
        results.append({
            "model": name,
            "roc_auc": round(auc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4)
        })
        
        print(f"\n  {name}:")
        print(f"    AUC: {auc:.4f}  F1: {f1:.4f}  Precision: {prec:.4f}  Recall: {rec:.4f}")
    
    # Save results
    results_dir = os.path.join(SCRIPT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(results_dir, "model_comparison.csv"), index=False)
    
    df_scored = df_test_eng.copy()
    df_scored["score_if"] = scores_if
    df_scored["score_ae"] = scores_ae
    df_scored["score_svm"] = scores_svm
    df_scored["anomaly_score"] = scores_ens
    df_scored["prediction"] = np.where(preds_ens == 1, "ATTACK", "NORMAL")
    df_scored.to_csv(os.path.join(results_dir, "test_scored.csv"), index=False)
    
    print("\n" + "=" * 60)
    print("  Done! Run: streamlit run dashboard.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
