"""Streamlit dashboard for identity activity and model review."""
from __future__ import annotations

import os
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import streamlit as st

from identity_threat.dashboard.api_client import browser_api_base_url, get_json, score_one
from identity_threat.dashboard.config import load_config
from identity_threat.dashboard.data import feature_payload, load_dashboard_data, load_feature_rows


st.set_page_config(page_title="EITD | Identity Security", page_icon="🛡️", layout="wide")


@st.cache_data(show_spinner="Loading dashboard data…", ttl=60)
def _cached_bundle(config_path: str, root_path: str):
    cfg = load_config(config_path, root=Path(root_path))
    return load_dashboard_data(cfg)


@st.cache_data(show_spinner=False, ttl=5)
def _cached_get(base_url: str, path: str):
    return get_json(base_url, path)


def _metric(label: str, value, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def _format_pct(value) -> str:
    return f"{float(value):.1%}"


def _candidate_table(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "window_id", "event_id", "time_seconds", "source_user", "anomaly_score",
        "window_rank_min", "window_high_score_percentile", "reference_score_percentile", "label_status",
    ]
    result = frame.loc[:, [column for column in columns if column in frame.columns]].copy()
    result = result.rename(columns={
        "window_id": "Window",
        "event_id": "Event ID",
        "time_seconds": "LANL time (s)",
        "source_user": "Source user",
        "anomaly_score": "Anomaly score",
        "window_rank_min": "Rank",
        "window_high_score_percentile": "Window percentile",
        "reference_score_percentile": "Reference percentile",
        "label_status": "Match status",
    })
    if "Match status" in result.columns:
        result["Match status"] = result["Match status"].replace({
            "redteam_key_match": "Known-key match",
            "unverified": "Unlabeled",
        })
    return result


def _sensitivity_table(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "feature", "observed_value", "reference_median", "reference_p10", "reference_p90",
        "score_reduction_to_reference_median", "feature_rank_by_abs_change",
    ]
    result = frame.loc[:, [column for column in columns if column in frame.columns]].copy()
    return result.rename(columns={
        "feature": "Feature",
        "observed_value": "Observed",
        "reference_median": "Reference median",
        "reference_p10": "Reference P10",
        "reference_p90": "Reference P90",
        "score_reduction_to_reference_median": "Score change",
        "feature_rank_by_abs_change": "Rank",
    })


def _api_status(base_url: str):
    try:
        health = _cached_get(base_url, "/health/ready")
        catalog = _cached_get(base_url, "/v1/models")
        return health, catalog, None
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return None, None, str(exc)


def _window_labels(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.sort_values("window_id").copy()
    ordinal = result.groupby("window_kind", sort=False).cumcount() + 1
    result["window_label"] = np.where(
        result["window_kind"].eq("reference"),
        "Reference " + ordinal.astype(str),
        "Case " + ordinal.astype(str),
    )
    return result


def main() -> None:
    root = Path.cwd().resolve()
    config_path = os.environ.get("EITD_DASHBOARD_CONFIG", "configs/dashboard_real.yaml")
    try:
        cfg = load_config(config_path, root=root)
        api_browser_url = browser_api_base_url(cfg.api_base_url)
        bundle = _cached_bundle(config_path, str(root))
    except Exception as exc:
        st.error(f"Could not load dashboard data: {exc}")
        st.caption("Check the dashboard configuration and try again.")
        st.stop()
        return

    st.title("Enterprise Identity Threat Detection")
    st.caption("Identity activity and anomaly review")
    st.caption("Research use only · Scores are not probabilities of compromise")

    health, catalog, api_error = _api_status(cfg.api_base_url)
    with st.sidebar:
        st.header("Services")
        if health:
            loaded_models = health.get("loaded_models", [])
            st.success(f"API connected · {len(loaded_models)} models")
        else:
            st.warning("API unavailable")
        st.markdown(f"[API docs]({api_browser_url}/docs)")
        st.markdown(f"[MLflow]({cfg.mlflow_url})")
        if st.button("Refresh", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    candidates = bundle.candidates.copy()
    windows = bundle.window_profiles.copy()
    unlabeled_count = int(windows.unverified_rows.sum())
    scored_count = int(bundle.cases_audit.get("scored_events", len(bundle.case_scores)))
    top_k = int(bundle.cases_audit.get("top_k", 100))
    candidate_top_k = int(bundle.cases_audit.get("known_candidates_in_top_k_including_ties", 0))

    tab_overview, tab_cases, tab_explain, tab_models = st.tabs(
        ["Overview", "Investigation", "Explanations", "Models"]
    )

    with tab_overview:
        st.subheader("Activity")
        metric_columns = st.columns(5)
        with metric_columns[0]:
            _metric("Events scored", f"{scored_count:,}")
        with metric_columns[1]:
            _metric("Known-key matches", f"{len(candidates):,}", "Matches against the LANL reference list")
        with metric_columns[2]:
            _metric("Unlabeled events", f"{unlabeled_count:,}", "No known-key match")
        with metric_columns[3]:
            _metric("Windows", f"{len(windows)}")
        with metric_columns[4]:
            _metric(f"Matches in top {top_k}", f"{candidate_top_k}")

        st.subheader("Anomaly scores by window")
        chart = _window_labels(windows)
        chart = chart.set_index("window_label")[["score_median", "score_p90", "score_p99"]]
        chart.columns = ["Median", "90th percentile", "99th percentile"]
        st.line_chart(chart, height=300)

        st.subheader("Matched records")
        st.dataframe(_candidate_table(candidates), width="stretch", hide_index=True)

    with tab_cases:
        st.subheader("Record details")
        options = candidates.event_id.astype(str).tolist()
        selected_id = st.selectbox("Record", options, key="eitd_candidate_select")
        selected = candidates.loc[candidates.event_id.astype(str) == selected_id].iloc[0]

        metrics = st.columns(4)
        with metrics[0]:
            _metric("Window", f"{int(selected.window_id)}")
        with metrics[1]:
            _metric("Anomaly score", f"{float(selected.anomaly_score):.6f}")
        with metrics[2]:
            _metric("Rank", f"{int(selected.window_rank_min):,}")
        with metrics[3]:
            _metric("Reference percentile", _format_pct(selected.reference_score_percentile))

        label_text = "Known-key match" if selected.label_status == "redteam_key_match" else "Unlabeled"
        details = st.columns(3)
        with details[0]:
            st.caption("Match")
            st.write(label_text)
        with details[1]:
            st.caption("LANL time")
            st.write(f"{int(selected.time_seconds):,}")
        with details[2]:
            st.caption("Source user")
            st.write(str(selected.source_user) if "source_user" in selected.index else "Not available")

        sensitivity = bundle.sensitivity.loc[bundle.sensitivity.event_id.astype(str) == selected_id].copy()
        if not sensitivity.empty:
            st.subheader("Feature sensitivity")
            ranked = sensitivity.sort_values("feature_rank_by_abs_change").head(8)
            chart_data = ranked.rename(columns={
                "feature": "Feature",
                "score_reduction_to_reference_median": "Score change",
            })
            st.bar_chart(
                chart_data,
                x="Score change",
                y="Feature",
                horizontal=True,
                height=300,
            )
            st.dataframe(_sensitivity_table(ranked), width="stretch", hide_index=True)

        st.subheader("Score check")
        if not health:
            st.warning("API unavailable")
        if st.button("Check score", disabled=not bool(health), type="primary"):
            try:
                schema = _cached_get(cfg.api_base_url, "/v1/models/lanl_isolation_forest/schema")
                feature_names = schema["required_features_in_order"]
                selected_features = load_feature_rows(cfg.analysis_features, [selected_id], feature_names)
                feature_dict = feature_payload(selected_features.iloc[0], feature_names)
                response = score_one(cfg.api_base_url, "lanl_isolation_forest", feature_dict, feature_names)
                live_score = float(response["scores"][0])
                saved_score = float(selected.anomaly_score)
                difference = abs(live_score - saved_score)

                score_columns = st.columns(3)
                with score_columns[0]:
                    _metric("Live score", f"{live_score:.10f}")
                with score_columns[1]:
                    _metric("Saved score", f"{saved_score:.10f}")
                with score_columns[2]:
                    _metric("Difference", f"{difference:.2e}")

                if np.isclose(live_score, saved_score, rtol=1e-8, atol=1e-10):
                    st.success("Scores match.")
                else:
                    st.warning("Scores do not match.")
                with st.expander("Response details"):
                    st.json({
                        "model_id": response.get("model_id"),
                        "model_sha256": response.get("model_sha256"),
                        "score_type": response.get("score_type"),
                        "model_refitted": response.get("model_refitted"),
                    })
            except Exception as exc:
                st.error(f"Scoring failed: {exc}")

    with tab_explain:
        st.subheader("LANL feature sensitivity")
        explain_event_ids = bundle.sensitivity.event_id.astype(str).drop_duplicates().tolist()
        chosen_explain = st.selectbox("Record", explain_event_ids, key="eitd_explain_event")
        explain_rows = bundle.sensitivity.loc[bundle.sensitivity.event_id.astype(str) == chosen_explain].copy()
        explain_rows = explain_rows.sort_values("feature_rank_by_abs_change").head(12)
        if not explain_rows.empty:
            sensitivity_chart = explain_rows.rename(columns={
                "feature": "Feature",
                "score_reduction_to_reference_median": "Score change",
            })
            st.bar_chart(
                sensitivity_chart,
                x="Score change",
                y="Feature",
                horizontal=True,
                height=420,
            )
            st.dataframe(_sensitivity_table(explain_rows), width="stretch", hide_index=True)
        with st.expander("About this view"):
            st.caption("Each bar changes one feature at a time. The results are not causal explanations.")

        st.divider()
        st.subheader("Synthetic XGBoost")
        shap_df = bundle.synthetic_global_shap.head(12).copy()
        shap_chart = shap_df.rename(columns={
            "feature": "Feature",
            "mean_abs_tree_shap_log_odds": "Mean absolute SHAP (log-odds)",
        })
        st.bar_chart(
            shap_chart,
            x="Mean absolute SHAP (log-odds)",
            y="Feature",
            horizontal=True,
            height=420,
        )
        st.dataframe(shap_chart, width="stretch", hide_index=True)

    with tab_models:
        st.subheader("Available models")
        if catalog:
            model_names = {
                "lanl_isolation_forest": "LANL Isolation Forest",
                "synthetic_xgboost": "Synthetic XGBoost",
            }
            score_labels = {
                "uncalibrated_anomaly_score_higher_is_less_typical": "Anomaly score · higher means less typical",
                "uncalibrated_synthetic_classifier_score": "Classifier score · synthetic data",
            }
            for model in catalog.get("models", []):
                model_id = model.get("model_id", "model")
                with st.expander(model_names.get(model_id, model_id.replace("_", " ").title()), expanded=True):
                    details = st.columns(2)
                    with details[0]:
                        st.caption("Features")
                        st.write(model.get("feature_count"))
                        st.caption("Data")
                        st.write(model.get("domain"))
                    with details[1]:
                        st.caption("Score")
                        st.write(score_labels.get(model.get("score_type"), model.get("score_type")))
                        st.caption("Model hash")
                        st.code(model.get("sha256", "Unavailable"), language=None)
        else:
            st.error(f"Model catalog unavailable: {api_error}")

        with st.expander("Data notes"):
            st.write("Known-key matches are not confirmed incidents. Unmatched records are unverified.")
            st.write("LANL scores are rankings, not probabilities. XGBoost results apply to synthetic data only.")

    st.divider()
    st.caption("EITD")


if __name__ == "__main__":
    st.markdown(
        """
        <style>
        .block-container {max-width: 1600px; padding-top: 2.75rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {background: #f7f9fc; border: 1px solid #e3e8ef; border-radius: 10px; padding: .8rem 1rem;}
        [data-testid="stMetricLabel"] {color: #52657a;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    main()
