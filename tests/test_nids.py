"""Synthetic-data tests for the X-NIDS preprocessing and inference pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.explain import predict_with_explanation
from src.live_monitor import FlowStats, LiveFlowMonitor
from src.preprocess import load_csvs, preprocess_data
from src.train import train_and_evaluate


def synthetic_flows() -> pd.DataFrame:
    """Create reproducible numeric benign and attack flow records."""
    rng = np.random.default_rng(2026)
    benign = pd.DataFrame(
        {
            " Flow Duration ": rng.normal(100.0, 10.0, 60),
            "Packet Length": rng.normal(40.0, 5.0, 60),
            "Destination Port": rng.normal(80.0, 8.0, 60),
            "Label": ["BENIGN"] * 60,
        }
    )
    attack = pd.DataFrame(
        {
            " Flow Duration ": rng.normal(300.0, 15.0, 20),
            "Packet Length": rng.normal(150.0, 10.0, 20),
            "Destination Port": rng.normal(443.0, 12.0, 20),
            "Label": ["DoS"] * 20,
        }
    )
    return pd.concat([benign, attack], ignore_index=True)


def test_full_synthetic_pipeline(tmp_path: Path) -> None:
    """Preprocess, train, evaluate, and explain one synthetic flow."""
    models_dir = tmp_path / "models"
    processed = preprocess_data(synthetic_flows(), models_dir=models_dir)
    metrics = train_and_evaluate(processed, models_dir=models_dir)

    assert set(metrics) == {"BENIGN", "DoS"}
    assert all(set(values) == {"precision", "recall", "f1_score", "fpr"} for values in metrics.values())
    assert (models_dir / "scaler.joblib").exists()
    assert (models_dir / "label_encoder.joblib").exists()
    assert (models_dir / "feature_names.json").exists()
    assert (models_dir / "xgb_nids.json").exists()

    result = predict_with_explanation(
        {"Flow Duration": 110.0, "Packet Length": 43.0, "Destination Port": 85.0},
        models_dir=models_dir,
    )
    assert result["prediction"] in {"BENIGN", "DoS", "Needs_Review"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["top_features"]) == 3
    assert all("feature" in item and "shap_value" in item for item in result["top_features"])


def test_low_confidence_is_flagged_for_review(tmp_path: Path, monkeypatch) -> None:
    """A confidence below threshold returns Needs_Review."""
    models_dir = tmp_path / "models"
    processed = preprocess_data(synthetic_flows(), models_dir=models_dir)
    train_and_evaluate(processed, models_dir=models_dir)

    from src import explain

    def low_confidence(_model, _values: np.ndarray) -> np.ndarray:
        return np.array([[0.60, 0.40]])

    monkeypatch.setattr(explain.XGBClassifier, "predict_proba", low_confidence)
    result = predict_with_explanation(
        {"Flow Duration": 110.0, "Packet Length": 43.0, "Destination Port": 85.0},
        threshold=0.75,
        models_dir=models_dir,
    )
    assert result["prediction"] == "Needs_Review"
    assert result["needs_review"] is True


def test_scaler_and_label_encoder_fit_training_split_only(tmp_path: Path) -> None:
    """Preprocessing statistics and label vocabulary come only from training rows."""
    flows = synthetic_flows()
    flows.loc[0, " Flow Duration "] = 1_000_000.0
    models_dir = tmp_path / "models"
    processed = preprocess_data(flows, models_dir=models_dir, random_state=19)

    import joblib

    scaler = joblib.load(models_dir / "scaler.joblib")
    encoder = joblib.load(models_dir / "label_encoder.joblib")
    raw_mean = flows[" Flow Duration "].mean()
    assert not np.isclose(scaler.mean_[0], raw_mean)
    assert np.isclose(
        scaler.mean_[0],
        flows.loc[processed.x_train.index, " Flow Duration "].mean(),
    )
    assert set(encoder.classes_) == set(flows.loc[processed.x_train.index, "Label"])
    assert set(json.loads((models_dir / "feature_names.json").read_text(encoding="utf-8"))) == {
        "Flow Duration",
        "Packet Length",
        "Destination Port",
    }
    assert processed.x_train.shape[0] + processed.x_test.shape[0] == len(flows)


def test_csv_loader_builds_bounded_stratified_sample(tmp_path: Path) -> None:
    """Chunked loading respects the row cap and preserves class proportions."""
    synthetic_flows().to_csv(tmp_path / "flows.csv", index=False)
    sample = load_csvs(
        tmp_path,
        max_rows=20,
        chunk_size=13,
        random_state=5,
        min_rows_per_class=2,
    )

    assert len(sample) == 20
    assert sample["Label"].value_counts().to_dict() == {"BENIGN": 14, "DoS": 6}


def test_csv_loader_keeps_every_rare_class_row(tmp_path: Path) -> None:
    """The bounded sample retains all rows from rare classes when available."""
    frame = pd.concat(
        [
            pd.DataFrame({"Flow": np.arange(1000), "Label": ["BENIGN"] * 1000}),
            pd.DataFrame({"Flow": np.arange(36), "Label": ["Infiltration"] * 36}),
            pd.DataFrame({"Flow": np.arange(11), "Label": ["Heartbleed"] * 11}),
            pd.DataFrame({"Flow": np.arange(20), "Label": ["Web Attack \ufffd XSS"] * 20}),
        ],
        ignore_index=True,
    )
    frame.to_csv(tmp_path / "rare.csv", index=False)
    sample = load_csvs(
        tmp_path,
        max_rows=100,
        min_rows_per_class=25,
        random_state=7,
    )
    counts = sample["Label"].value_counts().to_dict()

    assert len(sample) == 100
    assert counts["Heartbleed"] == 11
    assert counts["Infiltration"] == 25
    assert counts["Web Attack - XSS"] == 20
    assert counts["BENIGN"] == 44


def test_live_flow_stats_match_model_feature_schema() -> None:
    """Header-only flow aggregation produces every model feature in order."""
    feature_names = json.loads(
        (Path(__file__).resolve().parents[1] / "models" / "feature_names.json").read_text(
            encoding="utf-8"
        )
    )
    flow = FlowStats(
        protocol="TCP",
        source_address="192.0.2.10",
        destination_address="198.51.100.20",
        source_port=51_000,
        destination_port=443,
        first_seen=1.0,
        last_seen=1.0,
    )
    flow.add_packet(
        "192.0.2.10", "198.51.100.20", 51_000, 443,
        60, 40, 20, 1.0, flags=0x02, window=8192,
    )
    flow.add_packet(
        "198.51.100.20", "192.0.2.10", 443, 51_000,
        80, 40, 40, 1.1, flags=0x12, window=4096,
    )
    flow.add_packet(
        "192.0.2.10", "198.51.100.20", 51_000, 443,
        100, 40, 60, 1.2, flags=0x18, window=8192,
    )

    features = flow.to_features()

    assert list(features) == feature_names
    assert features["Total Fwd Packets"] == 2.0
    assert features["Total Backward Packets"] == 1.0
    assert np.isclose(features["Flow Duration"], 200_000.0)
    assert features["SYN Flag Count"] == 2.0
    assert features["ACK Flag Count"] == 2.0
    assert features["Init_Win_bytes_forward"] == 8192.0
    assert features["Init_Win_bytes_backward"] == 4096.0


def test_local_dashboard_and_monitor_status_routes() -> None:
    """The browser dashboard and read-only monitor endpoints are available."""
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        page = client.get("/")
        interfaces = client.get("/monitor/interfaces")
        status = client.get("/monitor/status")
        events = client.get("/monitor/events")

    assert page.status_code == 200
    assert "Start monitoring" in page.text
    assert interfaces.status_code == 200
    assert any("Wi-Fi" in interface["name"] for interface in interfaces.json())
    assert status.json()["running"] is False
    assert events.json() == []


def test_live_monitor_extracts_packet_headers_without_capture() -> None:
    """A synthetic Scapy packet updates flow counts without starting a sniffer."""
    from scapy.all import IP, TCP

    monitor = LiveFlowMonitor(on_result=lambda _event: None)
    packet = IP(src="192.0.2.10", dst="198.51.100.20") / TCP(
        sport=51_000,
        dport=443,
        flags="S",
        window=8192,
    )
    packet.time = 10.0
    monitor._handle_packet(packet)

    status = monitor.status()

    assert status["packets_captured"] == 1
    assert status["active_flows"] == 1
    assert status["last_error"] is None
