# Churn Early-Warning System

End-to-end churn prediction pipeline with time-aware modeling, feature engineering, and a business decision layer.

---

## Overview

This project implements a full churn prediction system designed to replicate a real-world subscription business environment — from raw behavioral data to actionable retention targeting.

The focus is not just on model accuracy, but on building a realistic, production-style pipeline: leakage-safe feature engineering, temporal validation, and a configurable decision layer that translates model scores into business interventions (threshold selection, top-K targeting).

Built as a personal project to consolidate hands-on experience from a churn modeling internship at SKY Italia (1M+ active customers) into a clean, reproducible codebase.

The system is designed to bridge the gap between predictive modeling and business decision-making.

---

## Key Design Decisions

### Behavior-driven simulation
Churn is not randomly assigned — it emerges from behavioral patterns:
- **Engagement decay** in the weeks before churn
- **Payment failure spikes** as a leading indicator
- Configurable parameters for calibration and stress-testing

### Leakage-free time design
- Weekly snapshot framework with forward 30-day churn labels
- All features computed strictly from data prior to the prediction date
- Time-based train / validation / test split — no random sampling

### Feature engineering
| Category | Features |
|----------|----------|
| Usage | Recency, frequency, session intensity |
| Billing | Payment failures, lateness |
| Content | Diversity score, category breadth |

### Business decision layer
Post-prediction layer with converts model predictions into actionable retention strategies (threshold selection, top-K targeting, and simple ROI simulation) — outputting a prioritized retention list ready for campaign use.

---

## Results

| Metric | Value |
|--------|-------|
| ROC-AUC | ~0.96 |
| PR-AUC | ~0.61 |
| Churn rate | ~1.5% |

Strong separation achieved despite heavy class imbalance. PR-AUC is the primary metric given the imbalanced setting — ROC-AUC alone is misleading at ~1.5% churn rate. PR-AUC of ~0.61 represents approximately **40x lift** over the baseline positive rate (~1.5%).

---

## Project Structure

```
churn-early-warning/
│
├── src/churn_ews/
│   ├── sim/            # Synthetic data generator
│   ├── features/       # Snapshot framework + feature engineering
│   ├── modeling/       # Model training and evaluation
│   ├── io/             # Data loaders
│   └── config.py       # Global parameters
│
├── data/
│   ├── raw/            # Generated data
│   ├── interim/        # Snapshot labels
│   └── processed/      # Training table
│
├── notebooks/          # Analysis and visualization
├── docs/               # Data card and documentation
├── pyproject.toml      # Dependencies (Poetry)
└── README.md
```

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_model_report.ipynb` | Model evaluation, ROC/PR curves, feature importance, and stability analysis |
| `02_business_summary.ipynb` | Business-oriented analysis: threshold selection, top-K targeting, and retention strategy simulation |

---

## How to Run

**1. Install dependencies**
```bash
poetry install
```

**2. Generate synthetic data**
```bash
poetry run python -m churn_ews.pipeline --seed 123
```

**3. Build snapshot labels**
```bash
poetry run python -m churn_ews.features.build_snapshots
```

**4. Build training dataset**
```bash
poetry run python -m churn_ews.features.build_training_table
```

**5. Train baseline model**
```bash
poetry run python -m churn_ews.modeling.train_logreg
```

---

## Roadmap

- [x] Model stability analysis over time (monthly evaluation)
- [ ] Gradient boosting models (LightGBM / XGBoost)
- [ ] Threshold optimization under retention budget constraints
- [ ] Interactive dashboard for business decision support

---

## Author

**Pier Giorgio Scalia**  
MSc Big Data & Business Analytics — ESCP Business School  
[linkedin.com/in/piergiorgioscalia](https://linkedin.com/in/piergiorgioscalia)
