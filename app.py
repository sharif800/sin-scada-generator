"""
SIN SCADA Synthetic Data Generator — Researcher Web Application

Full-featured Flask application with:
- Researcher authentication (login/logout)
- Dashboard for experiment management
- Scenario configuration & baseline data generation
- CNN–LSTM IDS training with iterative re-testing
- Experiment history & comparison
- Results visualization
"""

from __future__ import annotations

import json
from datetime import timedelta
import os
import io
import csv
import time
import uuid
import hashlib
import secrets
import traceback
from datetime import datetime
from functools import wraps
from typing import Any, Dict, List, Optional

import yaml
import numpy as np
from flask import (
    Flask, jsonify, request, render_template, redirect,
    url_for, session, flash, send_file, abort,
)

from environment.sin_power_env import SINPowerEnv, SIMULATION_ONLY
from environment.logger import DataLogger
from ids.evaluation import prepare_dataset, evaluate_model
from ids.cnn_lstm_model import CNNLSTMModel

# ---------------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------------

app = Flask(__name__)
# IMPORTANT: Use a fixed key so all gunicorn workers share the same session signer.
# Override via SECRET_KEY env var in production.
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "sin-scada-lab-default-secret-2026-change-in-production",
)
app.config["JSON_SORT_KEYS"] = False
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=24)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_HTTPONLY"] = True

# Data directories
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
EXPERIMENTS_DIR = os.path.join(DATA_DIR, "experiments")
SCENARIOS_DIR = os.path.join(os.path.dirname(__file__), "scenarios")
os.makedirs(EXPERIMENTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# User management (file-based, suitable for small research teams)
# ---------------------------------------------------------------------------

USERS_FILE = os.path.join(DATA_DIR, "users.json")


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def _load_users() -> Dict[str, Any]:
    if os.path.isfile(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    # Create default researcher account on first run
    default_users = {
        "researcher": {
            "password": _hash_password("scada2026"),
            "name": "Lead Researcher",
            "role": "admin",
            "created": datetime.utcnow().isoformat(),
        }
    }
    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
    with open(USERS_FILE, "w") as f:
        json.dump(default_users, f, indent=2)
    return default_users


def _save_users(users: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


# ---------------------------------------------------------------------------
# Auth decorator
# ---------------------------------------------------------------------------

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ---------------------------------------------------------------------------
# Experiment persistence
# ---------------------------------------------------------------------------

def _save_experiment(exp: Dict[str, Any]) -> str:
    exp_id = exp.get("id", str(uuid.uuid4())[:8])
    exp["id"] = exp_id
    path = os.path.join(EXPERIMENTS_DIR, f"{exp_id}.json")
    with open(path, "w") as f:
        json.dump(exp, f, indent=2, default=str)
    return exp_id


def _load_experiment(exp_id: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(EXPERIMENTS_DIR, f"{exp_id}.json")
    if os.path.isfile(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def _list_experiments() -> List[Dict[str, Any]]:
    experiments = []
    if os.path.isdir(EXPERIMENTS_DIR):
        for fname in sorted(os.listdir(EXPERIMENTS_DIR), reverse=True):
            if fname.endswith(".json"):
                path = os.path.join(EXPERIMENTS_DIR, fname)
                with open(path, "r") as f:
                    experiments.append(json.load(f))
    return experiments


def _delete_experiment(exp_id: str) -> bool:
    path = os.path.join(EXPERIMENTS_DIR, f"{exp_id}.json")
    if os.path.isfile(path):
        os.remove(path)
        return True
    return False


# ---------------------------------------------------------------------------
# Scenario helpers
# ---------------------------------------------------------------------------

def _list_scenarios() -> List[Dict[str, Any]]:
    scenarios = []
    if os.path.isdir(SCENARIOS_DIR):
        for fname in sorted(os.listdir(SCENARIOS_DIR)):
            if fname.endswith((".yaml", ".yml")):
                fpath = os.path.join(SCENARIOS_DIR, fname)
                with open(fpath, "r") as f:
                    cfg = yaml.safe_load(f)
                scenarios.append({
                    "filename": fname,
                    "config": cfg,
                    "duration": cfg.get("duration"),
                    "num_events": len(cfg.get("events", [])),
                })
    return scenarios


def _load_scenario(filename: str) -> Dict[str, Any]:
    fpath = os.path.join(SCENARIOS_DIR, filename)
    if not os.path.isfile(fpath):
        raise FileNotFoundError(f"Scenario not found: {filename}")
    with open(fpath, "r") as f:
        return yaml.safe_load(f)


def _save_scenario(filename: str, config: Dict[str, Any]) -> None:
    if not filename.endswith((".yaml", ".yml")):
        filename += ".yaml"
    fpath = os.path.join(SCENARIOS_DIR, filename)
    with open(fpath, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


# ---------------------------------------------------------------------------
# Numpy serialisation helper
# ---------------------------------------------------------------------------

def _sanitise(obj):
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
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return obj


# ===================================================================
# ROUTES — Authentication
# ===================================================================

@app.route("/login", methods=["GET", "POST"])
def login():
    # If already logged in, go straight to dashboard
    if "user" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        users = _load_users()
        user = users.get(username)
        if user and user["password"] == _hash_password(password):
            session.clear()  # Clear any stale session data first
            session.permanent = True
            session["user"] = username
            session["name"] = user.get("name", username)
            session["role"] = user.get("role", "researcher")
            flash("Welcome back!", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


@app.route("/register", methods=["POST"])
@login_required
def register_user():
    """Allow admin to create new researcher accounts."""
    if session.get("role") != "admin":
        abort(403)
    data = request.get_json()
    username = data.get("username", "").strip()
    password = data.get("password", "")
    name = data.get("name", username)
    if not username or not password:
        return jsonify({"error": "Username and password required"}), 400
    users = _load_users()
    if username in users:
        return jsonify({"error": "User already exists"}), 409
    users[username] = {
        "password": _hash_password(password),
        "name": name,
        "role": "researcher",
        "created": datetime.utcnow().isoformat(),
    }
    _save_users(users)
    return jsonify({"status": "created", "username": username})


# ===================================================================
# ROUTES — Dashboard pages
# ===================================================================

@app.route("/")
@login_required
def dashboard():
    experiments = _list_experiments()
    scenarios = _list_scenarios()
    return render_template(
        "dashboard.html",
        user=session.get("name"),
        role=session.get("role"),
        experiments=experiments,
        scenarios=scenarios,
        sim_flag=SIMULATION_ONLY,
    )


@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "simulation_only": SIMULATION_ONLY,
        "service": "sin-scada-generator",
        "version": "1.0.0",
    })


# ===================================================================
# ROUTES — Scenario management
# ===================================================================

@app.route("/api/scenarios", methods=["GET"])
@login_required
def api_list_scenarios():
    return jsonify({"scenarios": _list_scenarios()})


@app.route("/api/scenarios/<filename>", methods=["GET"])
@login_required
def api_get_scenario(filename):
    try:
        config = _load_scenario(filename)
        return jsonify({"filename": filename, "config": config})
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404


@app.route("/api/scenarios", methods=["POST"])
@login_required
def api_save_scenario():
    data = request.get_json()
    filename = data.get("filename", "")
    config = data.get("config", {})
    if not filename or not config:
        return jsonify({"error": "filename and config required"}), 400
    _save_scenario(filename, config)
    return jsonify({"status": "saved", "filename": filename})


@app.route("/api/scenarios/<filename>", methods=["DELETE"])
@login_required
def api_delete_scenario(filename):
    fpath = os.path.join(SCENARIOS_DIR, filename)
    if os.path.isfile(fpath):
        os.remove(fpath)
        return jsonify({"status": "deleted"})
    return jsonify({"error": "not found"}), 404


# ===================================================================
# ROUTES — Run simulation (generate baseline data)
# ===================================================================

@app.route("/api/run", methods=["POST"])
@login_required
def api_run():
    body = request.get_json(silent=True) or {}
    try:
        # Resolve scenario
        if "scenario" in body:
            config = body["scenario"]
        else:
            fname = body.get("scenario_file", "example_scenario.yaml")
            config = _load_scenario(fname)

        # Apply baseline overrides
        overrides = body.get("overrides", {})
        if overrides:
            config = _apply_overrides(config, overrides)

        seed = body.get("seed", 42)
        exp_name = body.get("name", f"run_{datetime.utcnow().strftime('%H%M%S')}")

        env = SINPowerEnv(config, seed=seed)
        t0 = time.time()
        logger = env.run_scenario(verbose=False)
        elapsed = round(time.time() - t0, 3)

        summary = logger.summary()

        # Collect sample data for visualisation
        phys_samples = _extract_timeseries(logger.physical_logs)
        event_timeline = [
            {"time": e.get("time"), "action": e.get("action"), "source": e.get("source", "")}
            for e in logger.event_logs
        ]

        # Save experiment
        exp = {
            "id": str(uuid.uuid4())[:8],
            "name": exp_name,
            "type": "baseline",
            "scenario_file": body.get("scenario_file", "inline"),
            "scenario_config": config,
            "seed": seed,
            "overrides": overrides,
            "timestamp": datetime.utcnow().isoformat(),
            "researcher": session.get("user", "unknown"),
            "elapsed_s": elapsed,
            "summary": summary,
            "event_timeline": event_timeline,
            "physical_timeseries": phys_samples,
            "network_sample": _sanitise(logger.network_logs[:5]),
            "training": None,
            "metrics": None,
            "iterations": [],
        }
        exp_id = _save_experiment(exp)

        return jsonify({"status": "success", "experiment": _sanitise(exp)})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc),
                        "trace": traceback.format_exc()}), 500


# ===================================================================
# ROUTES — Train CNN-LSTM on experiment data
# ===================================================================

@app.route("/api/train/<exp_id>", methods=["POST"])
@login_required
def api_train(exp_id):
    exp = _load_experiment(exp_id)
    if not exp:
        return jsonify({"error": "Experiment not found"}), 404

    body = request.get_json(silent=True) or {}
    try:
        # Re-run simulation to get logger data
        config = exp["scenario_config"]
        seed = exp.get("seed", 42)
        env = SINPowerEnv(config, seed=seed)
        logger = env.run_scenario()

        window_size = body.get("window_size", 50)
        epochs = body.get("epochs", 10)
        lr = body.get("learning_rate", 0.001)
        train_ratio = body.get("train_ratio", 0.7)

        X, y = prepare_dataset(logger, window_size=window_size)
        if X.shape[0] == 0:
            return jsonify({"error": "Insufficient data for windowing. Increase duration or decrease window_size."}), 400

        split = int(len(X) * train_ratio)
        X_train, y_train = X[:split], y[:split]
        X_test, y_test = X[split:], y[split:]

        model = CNNLSTMModel(
            n_features=X.shape[2],
            window_size=window_size,
            epochs=epochs,
            learning_rate=lr,
        )
        t0 = time.time()
        history = model.fit(X_train, y_train, verbose=False)
        train_time = round(time.time() - t0, 3)

        metrics = evaluate_model(model, X_test, y_test)

        # Store training results in experiment
        training_result = {
            "timestamp": datetime.utcnow().isoformat(),
            "params": {
                "window_size": window_size,
                "epochs": epochs,
                "learning_rate": lr,
                "train_ratio": train_ratio,
            },
            "dataset": {
                "total_windows": int(X.shape[0]),
                "train_windows": int(X_train.shape[0]),
                "test_windows": int(X_test.shape[0]),
                "n_features": int(X.shape[2]),
                "attack_ratio": float(round(y.mean(), 4)),
                "normal_count": int((y == 0).sum()),
                "attack_count": int((y == 1).sum()),
            },
            "history": history,
            "metrics": _sanitise(metrics),
            "train_time_s": train_time,
        }

        exp["training"] = training_result
        exp["metrics"] = _sanitise(metrics)
        _save_experiment(exp)

        return jsonify({"status": "success", "training": _sanitise(training_result)})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc),
                        "trace": traceback.format_exc()}), 500


# ===================================================================
# ROUTES — Iterate: modify baseline & re-test
# ===================================================================

@app.route("/api/iterate/<exp_id>", methods=["POST"])
@login_required
def api_iterate(exp_id):
    """Create a new iteration from an existing experiment with modified parameters."""
    parent_exp = _load_experiment(exp_id)
    if not parent_exp:
        return jsonify({"error": "Parent experiment not found"}), 404

    body = request.get_json(silent=True) or {}
    try:
        # Start from parent scenario config
        config = parent_exp["scenario_config"].copy()

        # Apply new overrides
        overrides = body.get("overrides", {})
        if overrides:
            config = _apply_overrides(config, overrides)

        # Allow changing events
        if "events" in body:
            config["events"] = body["events"]

        # Allow changing duration
        if "duration" in body:
            config["duration"] = body["duration"]

        seed = body.get("seed", parent_exp.get("seed", 42))
        iter_name = body.get("name", f"iter_{len(parent_exp.get('iterations', []))+1}")

        # Run simulation
        env = SINPowerEnv(config, seed=seed)
        t0 = time.time()
        logger = env.run_scenario()
        elapsed = round(time.time() - t0, 3)

        # Train if requested
        training_result = None
        metrics = None
        train_params = body.get("training", {})
        if train_params.get("auto_train", True):
            window_size = train_params.get("window_size", 50)
            epochs = train_params.get("epochs", 10)
            lr = train_params.get("learning_rate", 0.001)

            X, y = prepare_dataset(logger, window_size=window_size)
            if X.shape[0] > 0:
                split = int(len(X) * 0.7)
                X_train, y_train = X[:split], y[:split]
                X_test, y_test = X[split:], y[split:]

                model = CNNLSTMModel(
                    n_features=X.shape[2],
                    window_size=window_size,
                    epochs=epochs,
                    learning_rate=lr,
                )
                history = model.fit(X_train, y_train)
                metrics = _sanitise(evaluate_model(model, X_test, y_test))
                training_result = {
                    "params": {"window_size": window_size, "epochs": epochs, "learning_rate": lr},
                    "dataset": {
                        "total_windows": int(X.shape[0]),
                        "attack_ratio": float(round(y.mean(), 4)),
                    },
                    "history": history,
                    "metrics": metrics,
                }

        # Build iteration record
        iteration = {
            "id": str(uuid.uuid4())[:8],
            "name": iter_name,
            "parent_id": exp_id,
            "timestamp": datetime.utcnow().isoformat(),
            "researcher": session.get("user", "unknown"),
            "overrides": overrides,
            "scenario_config": config,
            "seed": seed,
            "elapsed_s": elapsed,
            "summary": logger.summary(),
            "event_timeline": [
                {"time": e.get("time"), "action": e.get("action")}
                for e in logger.event_logs
            ],
            "physical_timeseries": _extract_timeseries(logger.physical_logs),
            "training": training_result,
            "metrics": metrics,
        }

        # Save as child of parent experiment
        if "iterations" not in parent_exp:
            parent_exp["iterations"] = []
        parent_exp["iterations"].append(iteration)
        _save_experiment(parent_exp)

        # Also save as standalone experiment for independent access
        standalone = {**iteration, "type": "iteration", "iterations": []}
        _save_experiment(standalone)

        return jsonify({"status": "success", "iteration": _sanitise(iteration)})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc),
                        "trace": traceback.format_exc()}), 500


# ===================================================================
# ROUTES — Experiment management
# ===================================================================

@app.route("/api/experiments", methods=["GET"])
@login_required
def api_list_experiments():
    return jsonify({"experiments": _sanitise(_list_experiments())})


@app.route("/api/experiments/<exp_id>", methods=["GET"])
@login_required
def api_get_experiment(exp_id):
    exp = _load_experiment(exp_id)
    if not exp:
        return jsonify({"error": "not found"}), 404
    return jsonify({"experiment": _sanitise(exp)})


@app.route("/api/experiments/<exp_id>", methods=["DELETE"])
@login_required
def api_delete_experiment(exp_id):
    if _delete_experiment(exp_id):
        return jsonify({"status": "deleted"})
    return jsonify({"error": "not found"}), 404


@app.route("/api/experiments/<exp_id>/export", methods=["GET"])
@login_required
def api_export_experiment(exp_id):
    exp = _load_experiment(exp_id)
    if not exp:
        return jsonify({"error": "not found"}), 404

    buf = io.BytesIO()
    buf.write(json.dumps(_sanitise(exp), indent=2, default=str).encode("utf-8"))
    buf.seek(0)
    return send_file(
        buf,
        mimetype="application/json",
        as_attachment=True,
        download_name=f"experiment_{exp_id}.json",
    )


@app.route("/api/compare", methods=["POST"])
@login_required
def api_compare():
    """Compare metrics across multiple experiments."""
    body = request.get_json(silent=True) or {}
    exp_ids = body.get("experiment_ids", [])
    comparison = []
    for eid in exp_ids:
        exp = _load_experiment(eid)
        if exp:
            comparison.append({
                "id": exp["id"],
                "name": exp.get("name", ""),
                "type": exp.get("type", ""),
                "timestamp": exp.get("timestamp", ""),
                "metrics": exp.get("metrics"),
                "summary": exp.get("summary"),
                "overrides": exp.get("overrides", {}),
            })
    return jsonify({"comparison": _sanitise(comparison)})


# ===================================================================
# Helpers
# ===================================================================

def _apply_overrides(config: dict, overrides: dict) -> dict:
    """Deep-merge overrides into scenario config."""
    config = config.copy()
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(config.get(key), dict):
            config[key] = _apply_overrides(config[key], val)
        else:
            config[key] = val
    return config


def _extract_timeseries(physical_logs: list, max_points: int = 500) -> dict:
    """Extract key time-series arrays for chart rendering."""
    if not physical_logs:
        return {}

    step = max(1, len(physical_logs) // max_points)
    sampled = physical_logs[::step]

    ts: Dict[str, list] = {"time": []}
    for record in sampled:
        ts["time"].append(record.get("sim_time", record.get("time_step", 0)))
        for key, val in record.items():
            if key in ("is_synthetic", "sim_time", "time_step", "log_type"):
                continue
            if isinstance(val, (int, float)):
                ts.setdefault(key, []).append(round(float(val), 4))

    return ts


# ===================================================================
# Entry point
# ===================================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
