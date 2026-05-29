# SIN SCADA Power System — Synthetic Data Generation & IDS Evaluation

> **⚠️ SIMULATION ONLY** — This code is designed exclusively for research
> simulation.  It must **never** be connected to real SCADA / ICS
> infrastructure.  A hard safety gate (`SIMULATION_ONLY = True`) prevents
> accidental misuse at import time.

## Overview

This repository provides a modular, extensible Python framework for:

1. **Generating synthetic SCADA / power-system data** inspired by the
   Brazilian *Sistema Interligado Nacional* (SIN).
2. **Training a CNN–LSTM Intrusion Detection System (IDS)** on the
   generated data.
3. **Explaining IDS decisions with SHAP** to support human-factors
   evaluation.

The framework is designed to support rigorous, reproducible, and ethical
PhD-level experimentation at the intersection of cybersecurity, power
systems, and explainable AI.

---

## Repository Structure

```
project-root/
├── environment/               # Core simulation environment & orchestration
│   ├── __init__.py
│   ├── sin_power_env.py       # Gym-like SCADA power environment
│   ├── orchestrator.py        # Event scheduler & injection controller
│   ├── power_sim_adapter.py   # Adapter for power system simulator
│   ├── scada_net_adapter.py   # Adapter for SCADA network emulation
│   └── logger.py              # Data logging and output schema
├── ids/                       # Intrusion Detection & Explainability
│   ├── __init__.py
│   ├── cnn_lstm_model.py      # CNN–LSTM model definition & training
│   ├── shap_explainer.py      # SHAP explanation utilities
│   └── evaluation.py          # IDS evaluation & experiment runner
├── scenarios/
│   └── example_scenario.yaml  # Sample scenario configuration
├── tests/
│   ├── test_env.py            # Environment unit tests
│   ├── test_data_quality.py   # Statistical realism checks
│   └── test_ids_integration.py# IDS pipeline integration tests
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Optional extras:**
> - `torch` — enables real CNN–LSTM training (otherwise runs in dummy mode)
> - `shap` — enables SHAP explanations
> - `gymnasium` — provides Gym-compatible action/observation spaces

### 2. Run a scenario

```python
import yaml
from environment import SINPowerEnv

with open("scenarios/example_scenario.yaml") as f:
    config = yaml.safe_load(f)

env = SINPowerEnv(config, seed=42)
logger = env.run_scenario(verbose=True)

# Export data to CSV
logger.export(output_dir="output", fmt="csv")

print(logger.summary())
```

### 3. Train & evaluate the IDS

```python
from ids.evaluation import run_experiments

results = run_experiments(
    scenario_configs=[config],
    window_size=50,
    model_kwargs={"epochs": 10, "learning_rate": 1e-3},
    verbose=True,
)

print(results["metrics"])
```

### 4. Explain predictions with SHAP

```python
from ids.shap_explainer import SHAPExplainer
from ids.evaluation import prepare_dataset

X, y = prepare_dataset(logger, window_size=50)
model = results["model"]

explainer = SHAPExplainer(model, background_data=X[:50])
report = explainer.explain_single(X[100])
print(report["top_features"])
```

### 5. Run tests

```bash
python -m pytest tests/ -v
```

---

## Scenario Configuration

Scenarios are defined in YAML and support:

| Field               | Description                                      |
|---------------------|--------------------------------------------------|
| `duration`          | Total simulation steps (≈1 s per step)           |
| `power_system`      | Grid parameters (base load, buses, frequency)    |
| `network_topology`  | SCADA node list and protocol                     |
| `action_meanings`   | Discrete action space for RL / adversarial agent |
| `events`            | Timeline of benign and malicious events          |

See [`scenarios/example_scenario.yaml`](scenarios/example_scenario.yaml)
for a fully commented example.

---

## Architecture Highlights

- **Dependency inversion** — adapters (`PowerSimulatorAdapter`,
  `SCADANetworkAdapter`) abstract external simulators; swap GridLAB-D,
  OpenDSS, NS-3, or Mininet without touching environment logic.
- **Config-driven scenarios** — edit YAML files to create new experiments;
  no code changes required.
- **Synthetic watermarking** — every logged record carries
  `is_synthetic = True` for downstream traceability.
- **Graceful degradation** — the project runs without PyTorch, SHAP, or
  Gym installed (stubs/dummy outputs are used instead).
- **Gym-compatible** — `SINPowerEnv` exposes `reset()` / `step()` /
  `close()` for direct use with RL libraries.

---

## Safety & Ethics

- `SIMULATION_ONLY = True` is enforced at module import — setting it to
  `False` raises `RuntimeError`.
- All adapters are local stubs with no real network or hardware I/O.
- This artifact is intended for **offline research only** and must not be
  deployed against live critical infrastructure.

---

## License

This project is provided for academic and research purposes.
