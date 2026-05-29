"""
SIN SCADA Synthetic Data Generator — Web Application

Flask-based API server for running SCADA power system simulations,
generating synthetic datasets, training the CNN–LSTM IDS, and
retrieving results.  Designed for deployment on DigitalOcean App Platform.

Endpoints
---------
GET  /                  — Landing page / health check
GET  /health            — JSON health status
POST /api/run           — Run a scenario and return generated data summary
POST /api/train         — Train the CNN–LSTM IDS on generated data
GET  /api/scenarios     — List available scenario configs
POST /api/export        — Run scenario and export data as downloadable CSV/JSON
"""

from __future__ import annotations

import json
import os
import io
import csv
import time
import traceback
from typing import Any, Dict

import yaml
from flask import Flask, jsonify, request, render_template_string, send_file
import numpy as np

from environment.sin_power_env import SINPowerEnv, SIMULATION_ONLY
from environment.logger import DataLogger
from ids.evaluation import prepare_dataset, evaluate_model, run_experiments
from ids.cnn_lstm_model import CNNLSTMModel

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# Store last run results in memory for quick retrieval
_last_run: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# HTML landing page
# ---------------------------------------------------------------------------

LANDING_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SIN SCADA — Synthetic Data Generator</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', system-ui, sans-serif;
      background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 40%, #24243e 100%);
      color: #e0e0e0;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .container {
      max-width: 720px;
      width: 90%;
      padding: 2.5rem;
      background: rgba(255,255,255,0.04);
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 20px;
      backdrop-filter: blur(16px);
      box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    .badge {
      display: inline-block;
      padding: 4px 12px;
      font-size: 0.7rem;
      font-weight: 600;
      letter-spacing: 1.2px;
      text-transform: uppercase;
      border-radius: 20px;
      background: linear-gradient(90deg, #00c9ff, #92fe9d);
      color: #0f0c29;
      margin-bottom: 1rem;
    }
    h1 {
      font-size: 2rem;
      font-weight: 700;
      background: linear-gradient(90deg, #00c9ff, #92fe9d);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 0.5rem;
    }
    p.subtitle { color: #aaa; margin-bottom: 2rem; font-size: 0.95rem; }
    .endpoints { list-style: none; }
    .endpoints li {
      padding: 0.85rem 1rem;
      margin-bottom: 0.6rem;
      background: rgba(255,255,255,0.04);
      border: 1px solid rgba(255,255,255,0.06);
      border-radius: 12px;
      display: flex;
      gap: 0.8rem;
      align-items: center;
      transition: background 0.2s;
    }
    .endpoints li:hover { background: rgba(255,255,255,0.08); }
    .method {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.7rem;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 6px;
      min-width: 48px;
      text-align: center;
    }
    .get  { background: #1b5e20; color: #a5d6a7; }
    .post { background: #e65100; color: #ffcc80; }
    .path {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.85rem;
      color: #92fe9d;
      flex-shrink: 0;
    }
    .desc { color: #999; font-size: 0.82rem; }
    .status-bar {
      margin-top: 2rem;
      padding: 1rem;
      background: rgba(0,201,255,0.06);
      border: 1px solid rgba(0,201,255,0.15);
      border-radius: 12px;
      display: flex;
      justify-content: space-between;
      font-size: 0.82rem;
    }
    .dot {
      display: inline-block;
      width: 8px; height: 8px;
      border-radius: 50%;
      background: #92fe9d;
      margin-right: 6px;
      animation: pulse 2s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.4; }
    }
  </style>
</head>
<body>
  <div class="container">
    <span class="badge">Simulation Only</span>
    <h1>SIN SCADA Generator</h1>
    <p class="subtitle">Synthetic SCADA power-system data generation &amp; CNN–LSTM IDS evaluation API</p>
    <ul class="endpoints">
      <li>
        <span class="method get">GET</span>
        <span class="path">/health</span>
        <span class="desc">Health check &amp; system info</span>
      </li>
      <li>
        <span class="method post">POST</span>
        <span class="path">/api/run</span>
        <span class="desc">Run a scenario &amp; get data summary</span>
      </li>
      <li>
        <span class="method post">POST</span>
        <span class="path">/api/train</span>
        <span class="desc">Train CNN–LSTM IDS on generated data</span>
      </li>
      <li>
        <span class="method get">GET</span>
        <span class="path">/api/scenarios</span>
        <span class="desc">List available scenario configs</span>
      </li>
      <li>
        <span class="method post">POST</span>
        <span class="path">/api/export</span>
        <span class="desc">Export generated data as CSV/JSON</span>
      </li>
    </ul>
    <div class="status-bar">
      <span><span class="dot"></span> Simulation engine online</span>
      <span>SIMULATION_ONLY = {{ sim_flag }}</span>
    </div>
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Landing page with API documentation."""
    return render_template_string(LANDING_HTML, sim_flag=SIMULATION_ONLY)


@app.route("/health")
def health():
    """Health check endpoint (used by DigitalOcean for readiness probes)."""
    return jsonify({
        "status": "healthy",
        "simulation_only": SIMULATION_ONLY,
        "service": "sin-scada-generator",
        "version": "1.0.0",
        "timestamp": time.time(),
    })


@app.route("/api/scenarios", methods=["GET"])
def list_scenarios():
    """List available scenario YAML files."""
    scenario_dir = os.path.join(os.path.dirname(__file__), "scenarios")
    files = []
    if os.path.isdir(scenario_dir):
        for fname in sorted(os.listdir(scenario_dir)):
            if fname.endswith((".yaml", ".yml")):
                fpath = os.path.join(scenario_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                files.append({
                    "filename": fname,
                    "duration": cfg.get("duration"),
                    "num_events": len(cfg.get("events", [])),
                })
    return jsonify({"scenarios": files})


@app.route("/api/run", methods=["POST"])
def run_scenario():
    """Run a simulation scenario.

    Accepts JSON body with optional fields:
      - scenario_file: str  (filename from scenarios/ directory)
      - scenario: dict      (inline scenario config — overrides file)
      - seed: int           (random seed for reproducibility)
    """
    global _last_run
    body = request.get_json(silent=True) or {}

    try:
        config = _resolve_scenario(body)
        seed = body.get("seed", 42)

        env = SINPowerEnv(config, seed=seed)
        t0 = time.time()
        logger = env.run_scenario(verbose=False)
        elapsed = round(time.time() - t0, 3)

        summary = logger.summary()
        _last_run = {
            "logger": logger,
            "config": config,
            "summary": summary,
            "elapsed_s": elapsed,
        }

        # Sample records for preview
        sample_phys = logger.physical_logs[:3] if logger.physical_logs else []
        sample_net = logger.network_logs[:3] if logger.network_logs else []

        return jsonify({
            "status": "success",
            "elapsed_seconds": elapsed,
            "summary": summary,
            "events_logged": [
                {"time": e.get("time"), "action": e.get("action")}
                for e in logger.event_logs
            ],
            "sample_physical": _sanitise(sample_phys),
            "sample_network": _sanitise(sample_net),
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc),
                        "traceback": traceback.format_exc()}), 500


@app.route("/api/train", methods=["POST"])
def train_ids():
    """Train the CNN–LSTM IDS on the last (or a new) simulation run.

    Accepts JSON body with optional fields:
      - window_size: int (default 50)
      - epochs: int      (default 10)
      - learning_rate: float (default 0.001)
      - scenario_file: str  (run new scenario first if provided)
    """
    global _last_run
    body = request.get_json(silent=True) or {}

    try:
        # If a scenario is specified, run it first
        if body.get("scenario_file") or body.get("scenario"):
            config = _resolve_scenario(body)
            env = SINPowerEnv(config, seed=body.get("seed", 42))
            logger = env.run_scenario()
            _last_run = {"logger": logger, "config": config,
                         "summary": logger.summary()}
        elif not _last_run.get("logger"):
            return jsonify({"status": "error",
                            "message": "No data available. Run /api/run first."}), 400

        logger = _last_run["logger"]
        window_size = body.get("window_size", 50)
        epochs = body.get("epochs", 10)
        lr = body.get("learning_rate", 1e-3)

        X, y = prepare_dataset(logger, window_size=window_size)
        if X.shape[0] == 0:
            return jsonify({"status": "error",
                            "message": "Not enough data for windowing."}), 400

        # Split 70/30
        split = int(len(X) * 0.7)
        X_train, y_train = X[:split], y[:split]
        X_test, y_test = X[split:], y[split:]

        model = CNNLSTMModel(
            n_features=X.shape[2],
            window_size=window_size,
            epochs=epochs,
            learning_rate=lr,
        )
        history = model.fit(X_train, y_train, verbose=False)
        metrics = evaluate_model(model, X_test, y_test)

        return jsonify({
            "status": "success",
            "dataset": {
                "total_windows": int(X.shape[0]),
                "train_windows": int(X_train.shape[0]),
                "test_windows": int(X_test.shape[0]),
                "n_features": int(X.shape[2]),
                "attack_ratio": float(round(y.mean(), 4)),
            },
            "training_history": history,
            "test_metrics": metrics,
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc),
                        "traceback": traceback.format_exc()}), 500


@app.route("/api/export", methods=["POST"])
def export_data():
    """Export the last simulation's data as a downloadable file.

    Accepts JSON body with:
      - format: "csv" | "json"  (default "json")
      - stream: "physical" | "network" | "events" | "all" (default "all")
    """
    if not _last_run.get("logger"):
        return jsonify({"status": "error",
                        "message": "No data available. Run /api/run first."}), 400

    body = request.get_json(silent=True) or {}
    fmt = body.get("format", "json")
    stream = body.get("stream", "all")
    logger: DataLogger = _last_run["logger"]

    streams = {
        "physical": logger.physical_logs,
        "network": logger.network_logs,
        "events": logger.event_logs,
    }
    if stream != "all" and stream in streams:
        data = {stream: streams[stream]}
    else:
        data = streams

    if fmt == "csv":
        buf = io.StringIO()
        for name, rows in data.items():
            buf.write(f"# --- {name} ---\n")
            if rows:
                writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()),
                                        extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            buf.write("\n")
        buf.seek(0)
        return send_file(
            io.BytesIO(buf.getvalue().encode("utf-8")),
            mimetype="text/csv",
            as_attachment=True,
            download_name="scada_data.csv",
        )
    else:
        return jsonify(_sanitise_dict(data))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_scenario(body: dict) -> dict:
    """Load a scenario config from file or inline body."""
    if "scenario" in body and isinstance(body["scenario"], dict):
        return body["scenario"]

    fname = body.get("scenario_file", "example_scenario.yaml")
    scenario_dir = os.path.join(os.path.dirname(__file__), "scenarios")
    fpath = os.path.join(scenario_dir, fname)

    if not os.path.isfile(fpath):
        raise FileNotFoundError(f"Scenario file not found: {fname}")

    with open(fpath, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _sanitise(obj):
    """Convert numpy / non-JSON types to plain Python."""
    if isinstance(obj, list):
        return [_sanitise(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _sanitise(v) for k, v in obj.items()}
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _sanitise_dict(d):
    return _sanitise(d)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
