"""Compare the candidate models with the business cost and export the selected one.

Protocol (all on the 307,511 labelled clients):

1. Stratified 80/20 split: the 20% holdout is used once, at the end.
2. Features more than 80% empty or constant on the training set are dropped.
3. LightGBM, XGBoost and logistic regression get a small randomised search
   (3-fold CV, business scorer); the random forest keeps fixed settings.
4. Each candidate gets 5-fold out-of-fold (OOF) probabilities on the training set.
   Its decision threshold is the one that minimises the business cost on these
   OOF probabilities, and the candidate with the lowest OOF cost is selected.
5. The selected pipeline is refitted on the whole training set, evaluated once on
   the holdout with the OOF threshold, and saved with its threshold and feature
   list. The API and the dashboard load exactly these files.

Usage, from the repository root::

    python -m src.home_credit.train            # full run
    python -m src.home_credit.train --quick    # 20,000-client smoke test
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .business import COST_FN, COST_FP, business_scorer, cost_report, find_best_threshold
from .features import FEATURES_FILE, ID_COL, PROJECT_ROOT, TARGET

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_FILE = MODELS_DIR / "model.joblib"
MODEL_CARD = MODELS_DIR / "model_card.json"

SEED = 42
MAX_MISSING = 0.8
N_DEMO_CLIENTS = 1_000


def load_labelled(n_rows: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Clients of ``application_train`` (with a target), optionally subsampled."""
    df = pd.read_parquet(FEATURES_FILE)
    df = df[df[TARGET].notna()]
    if n_rows is not None:
        df = df.sample(n_rows, random_state=SEED)
    df = df.set_index(ID_COL)
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET])
    return X, y


def select_features(X_train: pd.DataFrame) -> list[str]:
    """Keep the features less than 80% empty and not constant on the training set."""
    keep = X_train.columns[X_train.isna().mean() < MAX_MISSING]
    return [c for c in keep if X_train[c].nunique(dropna=True) > 1]


def candidates(pos_weight: float) -> dict[str, tuple[Pipeline, dict]]:
    """Candidate pipelines and the hyperparameters to search (empty = fixed)."""
    return {
        "Logistic regression": (
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
                ]
            ),
            {"model__C": [0.01, 0.1, 1.0]},
        ),
        "Random forest": (
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=12,
                            min_samples_leaf=50,
                            max_samples=0.3,
                            max_features="sqrt",
                            class_weight="balanced_subsample",
                            n_jobs=-1,
                            random_state=SEED,
                        ),
                    ),
                ]
            ),
            {},
        ),
        "XGBoost": (
            Pipeline(
                [
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=600,
                            tree_method="hist",
                            scale_pos_weight=pos_weight,
                            eval_metric="auc",
                            n_jobs=-1,
                            random_state=SEED,
                        ),
                    )
                ]
            ),
            {
                "model__n_estimators": [300, 600],
                "model__learning_rate": [0.02, 0.05],
                "model__max_depth": [4, 6],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.3, 0.6],
                "model__min_child_weight": [1, 20],
            },
        ),
        "LightGBM": (
            Pipeline(
                [
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=800,
                            class_weight="balanced",
                            subsample_freq=1,
                            n_jobs=-1,
                            random_state=SEED,
                            verbose=-1,
                        ),
                    )
                ]
            ),
            {
                "model__n_estimators": [400, 800],
                "model__learning_rate": [0.02, 0.05],
                "model__num_leaves": [15, 31, 63],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.3, 0.6],
                "model__reg_lambda": [0.0, 5.0],
                "model__min_child_samples": [20, 100],
            },
        ),
    }


def tune(pipe: Pipeline, grid: dict, X: pd.DataFrame, y: pd.Series, n_iter: int) -> Pipeline:
    """Randomised search with the business scorer (3-fold CV); return the best pipeline."""
    if not grid:
        return pipe
    n_combinations = int(np.prod([len(v) for v in grid.values()]))
    search = RandomizedSearchCV(
        pipe,
        grid,
        n_iter=min(n_iter, n_combinations),
        scoring=business_scorer,
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=1,
        refit=False,
    )
    search.fit(X, y)
    print(f"    best params: {search.best_params_}", flush=True)
    return pipe.set_params(**search.best_params_)


def main(quick: bool = False, n_iter: int = 8) -> None:
    """Run the comparison and export the selected model."""
    start = time.time()
    X, y = load_labelled(20_000 if quick else None)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    features = select_features(X_train)
    X_train, X_test = X_train[features], X_test[features]
    print(
        f"{len(X):,} clients ({y.mean():.1%} defaults) | train {len(X_train):,} | "
        f"holdout {len(X_test):,} | {len(features)} features",
        flush=True,
    )

    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    oof_cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}

    dummy_proba = np.zeros(len(y_train))
    rows.append({"model": "Baseline: approve everyone", **cost_report(y_train, dummy_proba, 0.5)})

    for name, (pipe, grid) in candidates(pos_weight).items():
        t0 = time.time()
        print(f"{name}", flush=True)
        pipe = tune(pipe, grid, X_train, y_train, n_iter=2 if quick else n_iter)
        proba = cross_val_predict(pipe, X_train, y_train, cv=oof_cv, method="predict_proba")[:, 1]
        threshold, _ = find_best_threshold(y_train, proba)
        report = cost_report(y_train, proba, threshold)
        rows.append({"model": name, **report, "train_minutes": (time.time() - t0) / 60})
        fitted[name] = (pipe, threshold)
        print(
            f"    OOF cost/client {report['cost_per_client']:.4f} | AUC {report['auc']:.4f} | "
            f"threshold {threshold:.3f} | {(time.time() - t0) / 60:.1f} min",
            flush=True,
        )

    comparison = pd.DataFrame(rows).set_index("model").sort_values("cost_per_client")
    best_name = comparison.drop(index="Baseline: approve everyone").index[0]
    pipe, threshold = fitted[best_name]
    print(f"Selected: {best_name} (threshold {threshold:.3f})", flush=True)

    pipe.fit(X_train, y_train)
    proba_test = pipe.predict_proba(X_test)[:, 1]
    holdout = cost_report(y_test, proba_test, threshold)
    holdout_default = cost_report(y_test, proba_test, 0.5)
    holdout_dummy = cost_report(y_test, np.zeros(len(y_test)), 0.5)
    print(
        f"Holdout cost/client {holdout['cost_per_client']:.4f} (approve everyone: "
        f"{holdout_dummy['cost_per_client']:.4f}) | AUC {holdout['auc']:.4f}",
        flush=True,
    )

    suffix = "_quick" if quick else ""
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(REPORTS_DIR / f"model_comparison{suffix}.csv")
    holdout_table = pd.DataFrame(
        {
            f"{best_name}, threshold {threshold:.3f}": holdout,
            f"{best_name}, threshold 0.5": holdout_default,
            "Baseline: approve everyone": holdout_dummy,
        }
    ).T
    holdout_table.to_csv(REPORTS_DIR / f"holdout_metrics{suffix}.csv")

    if quick:
        print(f"Quick run done in {(time.time() - start) / 60:.1f} min (model not saved)")
        return

    joblib.dump(pipe, MODEL_FILE, compress=3)
    card = {
        "model": best_name,
        "threshold": round(threshold, 3),
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "features": features,
        "params": {k: v for k, v in pipe.get_params().items() if k.startswith("model__")},
        "training_clients": int(len(X_train)),
        "holdout_clients": int(len(X_test)),
        "holdout": {k: round(float(v), 4) for k, v in holdout.items()},
        "trained_on": date.today().isoformat(),
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    MODEL_CARD.write_text(json.dumps(card, indent=2, default=str))

    # Holdout clients for the notebook, the API and the dashboard (not versioned).
    demo = X_test.assign(TARGET=y_test, PROBA=proba_test).reset_index()
    demo.to_parquet(PROCESSED_DIR / "holdout.parquet", index=False)
    demo.sample(N_DEMO_CLIENTS, random_state=SEED).drop(columns=[TARGET, "PROBA"]).to_parquet(
        PROCESSED_DIR / "demo_clients.parquet", index=False
    )
    print(f"Saved {MODEL_FILE.relative_to(PROJECT_ROOT)} in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and select the credit scoring model.")
    parser.add_argument("--quick", action="store_true", help="20,000-client smoke test")
    parser.add_argument("--n-iter", type=int, default=8, help="random search iterations")
    args = parser.parse_args()
    main(quick=args.quick, n_iter=args.n_iter)
