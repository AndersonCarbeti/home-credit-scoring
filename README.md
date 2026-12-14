# Home Credit: Credit Scoring Model, API and Dashboard

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)

Predicting whether a loan applicant will have **payment difficulties**, from the application and the credit history of **307,511 clients**, with a decision threshold set by a **business cost**. The model is served by a **FastAPI** API and explained to relationship managers in a **Streamlit** dashboard.

![Dashboard](reports/figures/06_dashboard.jpg)

## Executive summary

- **Question:** Home Credit lends to people with little or no credit history. It needs a score that decides whether to grant a loan, and a way to explain each decision to the client.
- **Business cost:** approving a client who then defaults (false negative) costs about **10 times** more than refusing a good client (false positive). Models are compared on this cost, not on accuracy: 92% of clients repay, so approving everyone is 92% "accurate" and loses every default.
- **Data:** all 307,511 labelled applications and **all rows of the six history tables** (58 million rows), aggregated into 795 features.
- **Model:** LightGBM beats XGBoost, logistic regression and a random forest on the out-of-fold business cost. On a 20% holdout never used for training, it reaches an **AUC of 0.79** and cuts the business cost by **40%** compared with approving everyone (0.48 vs 0.81 per client).
- **Decision:** with the 0.426 threshold chosen on training data, the model refuses 33% of the applications and catches **73% of the defaults**.
- **One model end to end:** the training script saves one model file with its threshold and feature list; the notebook, the API and the dashboard all load that file, and a test checks that it is the model the comparison selected.

## Business problem

*Home Credit* (called "Prêt à dépenser" in the original OpenClassrooms brief) wants to:

1. **Predict** the probability that a client will have payment difficulties;
2. **Decide** automatically whether to grant the loan, with a threshold that reflects the cost of each type of error;
3. **Explain** the decision to relationship managers and clients, who ask for transparency.

## Data

| | |
|---|---|
| Source | [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) (Kaggle competition) |
| License | [Competition rules](https://www.kaggle.com/competitions/home-credit-default-risk/rules): **no redistribution**. No Kaggle data is versioned in this repository |
| Content | 8 CSV files, 2.7 GB: 307,511 labelled applications (8.1% with difficulties), credits at other institutions, previous applications, monthly balances and repayments |

Download the data with the Kaggle CLI after accepting the competition rules:

```bash
pip install kaggle   # needs an API token in ~/.kaggle/kaggle.json
kaggle competitions download -c home-credit-default-risk -p data/raw
unzip data/raw/home-credit-default-risk.zip -d data/raw
```

Details in [`data/README.md`](data/README.md).

## Methodology

| Step | Details |
|---|---|
| 1. Features | `src/home_credit/features.py`: one row per client. Application data, ratios (payment rate, income per person, annuity / income), and aggregates of the six history tables (counts, min, max, mean, share of each category), following the public Kaggle kernel *LightGBM with Simple Features*. Float32 storage keeps the peak memory at 6.4 GB |
| 2. Split | Stratified 80/20: 246,008 clients for training, 61,503 for the holdout, used once at the end |
| 3. Feature selection | Features more than 80% empty or constant on the training set dropped: 727 kept |
| 4. Candidates | Logistic regression (median imputation, scaling), random forest, XGBoost, LightGBM. Class imbalance handled by class weights |
| 5. Tuning | Randomised search, 3-fold CV, scored by the business cost at the best threshold of each fold |
| 6. Threshold and selection | 5-fold **out-of-fold** probabilities on the training set; for each model, the threshold that minimises `10 x FN + 1 x FP`; the model with the lowest cost is selected |
| 7. Final model | Refitted on the whole training set, evaluated once on the holdout, saved to `models/model.joblib` + `models/model_card.json` (threshold, costs, feature list, metrics) |
| 8. Interpretation | SHAP values (LightGBM `pred_contrib`): global importance in the notebook, top contributions per client in the API and the dashboard |

## Results

### Model comparison (out-of-fold, training set)

| Model | Cost per client | AUC | Threshold | Defaults caught | Refusal rate |
|---|---:|---:|---:|---:|---:|
| **LightGBM** | **0.487** | **0.787** | 0.426 | 72% | 32% |
| XGBoost | 0.496 | 0.782 | 0.518 | 67% | 28% |
| Logistic regression | 0.509 | 0.771 | 0.532 | 66% | 29% |
| Random forest | 0.541 | 0.748 | 0.442 | 65% | 31% |
| Baseline: approve everyone | 0.807 | 0.500 | | 0% | 0% |

![Model comparison](reports/figures/02_model_comparison.png)

### Selected model on the holdout (61,503 clients)

| | Cost per client | AUC | Defaults caught | Precision on defaults | Refusal rate |
|---|---:|---:|---:|---:|---:|
| **LightGBM, threshold 0.426** | **0.485** | **0.791** | **73%** | 18% | 33% |
| LightGBM, threshold 0.5 | 0.485 | 0.791 | 64% | 21% | 25% |
| Approve everyone | 0.807 | 0.500 | 0% | | 0% |

The cost curve is flat between 0.43 and 0.50: the bank can refuse fewer clients for almost the same cost.

![Business cost by threshold](reports/figures/03_cost_vs_threshold.png)

### What drives the score

![SHAP values](reports/figures/05_shap_summary.png)

The three external credit scores (`EXT_SOURCE_*`) dominate, followed by gender, the payment rate (annuity / credit), the length of employment, the age and the late payments on previous loans.

## What changed vs. the original version

This repository rebuilds my OpenClassrooms project from scratch, without its git history (the original repositories contained the raw Kaggle data).

| | Original version | This version |
|---|---|---|
| Training data | `num_rows=10000` applied to **every** table: 10,000 applications, and only the first 10,000 rows of each history table, so most clients had no history joined | All 307,511 applications and all 58 million history rows |
| Model served | The notebook chose **LightGBM** (threshold 0.527), but the API served an **XGBoost** model (threshold 0.402) exported from another run | One model file, with its threshold and feature list, loaded by the notebook, the API and the dashboard; a test checks it is the selected model |
| Holdout AUC | 0.71 | 0.79 |
| Model selection | Best run picked by its cost on the test set | Picked by the out-of-fold cost on the training set; the holdout is used once |
| Paths and data | Absolute paths (`/Users/...`) in the model metadata; raw data versioned | Relative paths; no Kaggle data in the repository |
| API | Required all 236 features, MLflow run paths | Missing features accepted (treated as unknown), unknown names rejected, `/clients/{id}/explain` route, 21 tests |
| Dashboard | French, partly duplicated in a second app | One English app; every score and explanation comes from the API |

The business cost (10:1) and the feature engineering are the same as in the original project.

## Tech stack

Python 3.11 · pandas · NumPy · scikit-learn · LightGBM · XGBoost · SHAP · FastAPI · Pydantic · Uvicorn · Streamlit · Plotly · pytest · Ruff · GitHub Actions · Jupyter

## Installation and reproduction

```bash
git clone https://github.com/AndersonCarbeti/home-credit-scoring.git
cd home-credit-scoring
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # macOS: brew install libomp first (LightGBM)
```

**Use the trained model** (versioned in `models/`, 2.6 MB):

```bash
pytest                                   # 21 tests, no Kaggle data needed
uvicorn api.main:app --reload            # API on http://localhost:8000 (docs at /docs)
streamlit run dashboard/app.py           # dashboard on http://localhost:8501
```

The `/clients` routes and the dashboard need the demo clients, which are built from the Kaggle data by the training script. Without them, `/predict` still works.

**Rebuild everything** (download the data first, see above):

```bash
python -m src.home_credit.features       # ~1 min, 6.4 GB of RAM at peak
python -m src.home_credit.train          # ~45 min on a laptop; writes models/ and reports/
jupyter nbconvert --to notebook --execute --inplace notebooks/01_credit_scoring.ipynb
```

`python -m src.home_credit.train --quick` runs the whole pipeline on 20,000 clients in about 4 minutes without saving the model. All random seeds are fixed. Training used up to 12 GB of memory (swap on an 8 GB Mac).

### API

| Route | Description |
|---|---|
| `GET /health` | Status and model name |
| `GET /model-info` | Model, threshold, business costs, holdout metrics, feature list |
| `POST /predict` | `{"features": {"EXT_SOURCE_2": 0.55, ...}}` → probability of default and decision |
| `POST /predict-batch` | Up to 1,000 clients in one call |
| `GET /clients` | Identifiers of the demo clients |
| `GET /clients/{id}` | Features of a demo client |
| `GET /clients/{id}/predict` | Decision for a demo client |
| `GET /clients/{id}/explain` | Features that push the score up or down the most (SHAP) |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"features": {"EXT_SOURCE_2": 0.1, "EXT_SOURCE_3": 0.1}}'
# {"probability_of_default":0.7918,"threshold":0.426,"decision":"REFUSED","predicted_default":1}
```

## Repository structure

```
home-credit-scoring/
├── data/
│   ├── README.md                    # source, license, download
│   ├── raw/                         # Kaggle CSV files (not versioned)
│   └── processed/                   # features, holdout and demo clients (not versioned)
├── src/home_credit/
│   ├── features.py                  # feature engineering on the 7 tables
│   ├── business.py                  # business cost and threshold search
│   ├── train.py                     # model comparison, selection and export
│   └── predict.py                   # model loading, scoring and explanations (shared)
├── models/
│   ├── model.joblib                 # selected pipeline (LightGBM)
│   └── model_card.json              # threshold, costs, features, metrics, versions
├── api/main.py                      # FastAPI application
├── dashboard/app.py                 # Streamlit dashboard (calls the API)
├── notebooks/01_credit_scoring.ipynb
├── tests/                           # API, business cost and model checks
├── reports/
│   ├── model_comparison.csv, holdout_metrics.csv
│   └── figures/
├── .github/workflows/tests.yml      # ruff + pytest on every push
├── pyproject.toml                   # ruff configuration
├── requirements.txt
└── LICENSE
```

## Limitations and next steps

- **Gender is a feature** (`CODE_GENDER`, fourth by importance). A lender may not be allowed to use it: retrain without it and measure the cost of removing it.
- **Cost ratio:** the 10:1 ratio comes from the project brief. It should be estimated from real loss and margin figures; the threshold follows from it.
- **Calibration:** class weights distort the probabilities. Calibrating them would make the "probability of default" shown to managers a true probability.
- **Monitoring:** compare the distribution of incoming applications with the training data (data drift) and retrain when it moves.
- **Deployment:** a Dockerfile and a cloud deployment (API and dashboard) would make the demo public.
- **Experiment tracking:** the original project used MLflow; this version keeps the comparison in `reports/` and the model card.

## Author

**Anderson Carbeti**, Data Scientist (OpenClassrooms Data Scientist path).

Code under the [MIT License](LICENSE). Data: Home Credit Group via Kaggle, not redistributed.
