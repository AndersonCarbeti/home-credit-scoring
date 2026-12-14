"""Credit scoring dashboard for relationship managers.

Run from the repository root, with the API running::

    streamlit run dashboard/app.py

The dashboard asks the API for every score and explanation, so it always shows
the decisions of the model the API serves. It reads the demo clients file only
to compare a client with the other clients.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.home_credit.predict import clean_record  # noqa: E402

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")
DEMO_CLIENTS = Path(
    os.getenv("DEMO_CLIENTS_PATH", PROJECT_ROOT / "data" / "processed" / "demo_clients.parquet")
)
#: Features a relationship manager can read and change in the simulation.
KEY_FEATURES = [
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_INCOME_TOTAL",
    "PAYMENT_RATE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
]


def api_get(base: str, path: str):
    """GET a JSON resource from the API."""
    response = requests.get(f"{base}{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def api_post(base: str, path: str, payload: dict):
    """POST a JSON payload to the API."""
    response = requests.post(f"{base}{path}", json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


@st.cache_data
def load_population() -> pd.DataFrame:
    """Demo clients used for the comparisons (empty if the file is missing)."""
    return pd.read_parquet(DEMO_CLIENTS) if DEMO_CLIENTS.exists() else pd.DataFrame()


def gauge(proba: float, threshold: float) -> go.Figure:
    """Probability of default with the decision threshold."""
    color = "#c0392b" if proba >= threshold else "#27ae60"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=100 * proba,
            number={"suffix": " %", "valueformat": ".1f"},
            title={"text": "Probability of default"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 100 * threshold], "color": "#e8f6ee"},
                    {"range": [100 * threshold, 100], "color": "#fbeaea"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "value": 100 * threshold},
            },
        )
    )
    fig.update_layout(height=260, margin={"t": 50, "b": 10, "l": 30, "r": 30})
    return fig


def contributions_chart(explanation: list[dict]) -> go.Figure:
    """Horizontal bars of the main contributions to the score."""
    data = pd.DataFrame(explanation).iloc[::-1]
    colors = ["#c0392b" if c > 0 else "#27ae60" for c in data["contribution"]]
    fig = go.Figure(
        go.Bar(x=data["contribution"], y=data["feature"], orientation="h", marker_color=colors)
    )
    fig.update_layout(
        height=380,
        margin={"t": 10, "b": 30, "l": 10, "r": 40},
        yaxis={"automargin": True},
        xaxis_title="Red: towards default",
    )
    return fig


def comparison_chart(population: pd.DataFrame, feature: str, value: float | None) -> go.Figure:
    """Distribution of a feature among the demo clients, with the client's value."""
    fig = go.Figure(
        go.Histogram(
            x=population[feature].dropna(), nbinsx=40, marker_color="#95a5a6", name="Other clients"
        )
    )
    if value is not None:
        fig.add_vline(x=value, line_color="#2c3e50", line_width=3, annotation_text="This client")
    fig.update_layout(
        height=300,
        margin={"t": 30, "b": 30},
        xaxis_title=feature,
        yaxis_title="Clients",
        showlegend=False,
    )
    return fig


def main() -> None:
    """Build the page."""
    st.set_page_config(page_title="Credit scoring", layout="wide")
    st.title("Credit scoring dashboard")

    with st.sidebar:
        api_url = st.text_input("API URL", DEFAULT_API_URL).rstrip("/")
        try:
            info = api_get(api_url, "/model-info")
        except requests.RequestException as err:
            st.error(f"API not reachable at {api_url}: {err}")
            st.stop()
        st.caption(
            f"Model: **{info['model']}** · threshold **{info['threshold']:.3f}** · "
            f"cost FN/FP {info['cost_fn']:.0f}/{info['cost_fp']:.0f}"
        )
        client_ids = api_get(api_url, "/clients?limit=1000")
        if not client_ids:
            st.error("No demo clients. Run the training script first.")
            st.stop()
        client_id = st.selectbox("Client", client_ids)

    features = api_get(api_url, f"/clients/{client_id}")
    score = api_get(api_url, f"/clients/{client_id}/predict")
    proba, threshold = score["probability_of_default"], score["threshold"]

    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(gauge(proba, threshold), use_container_width=True)
        if score["decision"] == "APPROVED":
            st.success(
                f"Approved: {proba:.1%} probability of default, below the "
                f"{threshold:.1%} threshold."
            )
        else:
            st.error(
                f"Refused: {proba:.1%} probability of default, above the {threshold:.1%} threshold."
            )
        st.caption(f"Distance to the threshold: {100 * (proba - threshold):+.1f} points.")
    with right:
        st.subheader("Why this score")
        explanation = api_get(api_url, f"/clients/{client_id}/explain?top_n=10")
        st.plotly_chart(contributions_chart(explanation), use_container_width=True)

    st.subheader("Client profile")
    shown = [f for f in KEY_FEATURES if f in features]
    st.dataframe(
        pd.DataFrame({"feature": shown, "value": [features[f] for f in shown]}),
        hide_index=True,
        use_container_width=True,
    )

    population = load_population()
    if not population.empty:
        st.subheader("Comparison with the other clients")
        options = [e["feature"] for e in explanation] + [
            f for f in shown if f not in {e["feature"] for e in explanation}
        ]
        feature = st.selectbox("Feature", options)
        st.plotly_chart(
            comparison_chart(population, feature, features.get(feature)), use_container_width=True
        )

    st.subheader("What if")
    st.caption("Change some values and score the application again.")
    edited = dict(features)
    cols = st.columns(3)
    for i, name in enumerate(shown):
        current = features.get(name)
        # Unknown values stay empty (not 0), so they stay unknown for the model.
        edited[name] = cols[i % 3].number_input(
            name,
            value=None if current is None else float(current),
            format="%.4f",
            key=f"{client_id}-{name}",
        )
    if st.button("Score again"):
        new = api_post(api_url, "/predict", {"features": clean_record(edited)})
        delta = new["probability_of_default"] - proba
        st.metric(
            "New probability of default",
            f"{new['probability_of_default']:.1%}",
            f"{100 * delta:+.1f} points",
            delta_color="inverse",
        )
        st.write(f"Decision: **{new['decision']}**")


if __name__ == "__main__":
    main()
