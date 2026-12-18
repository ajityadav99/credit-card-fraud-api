# Credit Card Fraud Detection API

![CI](https://github.com/ajityadav99/credit-card-fraud-api/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

Scores card transactions for fraud and flags the ones worth reviewing. Only about **1 in 600** transactions is fraud, so a model that approves everything would be 99.8% accurate and useless. This project is built around that problem: how it splits the data, how it measures success, and how it chooses when to raise an alert.

## Results

Measured on the final 20% of transactions by time (56,746 transactions, 74 of them fraud), which were not used for any decision:

| | Cost-based threshold (0.354) | Default threshold (0.5) |
|---|---:|---:|
| Fraud caught | **54 of 74 (73%)** | 52 of 74 (70%) |
| False alarms | 7 | 3 |
| Alerts that were fraud | 89% | 95% |
| Total cost | **€3,192** | €4,198 |

With no model, the fraud in this period would have cost €7,728. Average precision is **0.791** (95% bootstrap interval 0.708 to 0.872).

| Precision and recall | Cost by threshold |
|---|---|
| ![Precision-recall curve](reports/figures/precision_recall.png) | ![Cost curve](reports/figures/cost_curve.png) |

### Model comparison (validation period)

| Model | Average precision | ROC-AUC |
|---|---:|---:|
| **hist gradient boosting** | **0.784** | 0.981 |
| random forest | 0.759 | 0.965 |
| logistic regression | 0.752 | 0.969 |

The validation period has only 57 frauds, so these gaps are small compared with the uncertainty.

## Design decisions

- **Split by time, not at random.** The model trains on the earliest 60% of transactions, is chosen on the next 20%, and is tested on the last 20%. That matches real use, where a model only ever sees the past.
- **Duplicates removed first.** The raw file has 1,081 exact duplicate rows, which could otherwise appear in both training and test data.
- **Average precision instead of accuracy.** It measures how well fraud is ranked above legitimate payments. ROC-AUC looks excellent for every model here and hides the differences.
- **The threshold minimises money lost.** A missed fraud costs its full amount, and every alert costs an assumed €5 review. The threshold is set on validation data only. Change `REVIEW_COST` in [`src/costs.py`](src/costs.py) to match a real team.

## Quick start

```bash
git clone https://github.com/ajityadav99/credit-card-fraud-api.git
cd credit-card-fraud-api
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m src.train          # downloads 150 MB, then trains (a few minutes)
pytest -q
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** for interactive docs, or use Docker:

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/model-info` | Model, threshold and test metrics |
| POST | `/score` | Score one transaction |
| POST | `/score/batch` | Score up to 1,000 transactions |

```bash
curl -X POST http://127.0.0.1:8000/score \
     -H "Content-Type: application/json" \
     -d @examples/fraud.json
```

The response has `fraud_score`, `flagged` and `threshold`. Missing, unknown or non-numeric fields and negative amounts are rejected.

## Project structure

```
├── app/main.py            FastAPI service
├── src/download_data.py   download with SHA-256 check
├── src/costs.py           cost function and threshold selection
├── src/train.py           time split, model comparison, figures
├── tests/                 cost logic and API tests
├── examples/              one fraudulent and one legitimate transaction
└── reports/               metrics.json and figures
```

## Limitations

- The data covers two days in 2013. Fraud patterns change, so a real system would need regular retraining and monitoring.
- The 28 main features are anonymised, so the model's reasons can't be explained in business terms.
- With 57 frauds to tune on, the best threshold is uncertain. The cost curve is nearly flat from about 0.1 to 0.7, so nearby thresholds cost almost the same on validation data.
- `fraud_score` ranks transactions. It is not a calibrated probability.

## Dataset

Credit Card Fraud Detection, Machine Learning Group, Université Libre de Bruxelles (ULB) and Worldline. See A. Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced Classification* (2015). Downloaded from the copy hosted for TensorFlow's tutorials.

## License

MIT (code only)
