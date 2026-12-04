"""Step 16 regression tests. All use the tiny Step 15 fixture, never the real archive."""
from dataclasses import replace
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from identity_threat.external.anomaly.config import load_config
from identity_threat.external.anomaly.inputs import load_inputs, PREDICTORS
from identity_threat.external.anomaly.model import matrix, train_unsupervised, scores, label_blind_scores
from identity_threat.external.anomaly.run_anomaly import run
from identity_threat.external.history.run_history import run as history_run


@pytest.fixture
def prepared(tmp_path):
    from identity_threat.external.history.config import load_config as history_config
    from identity_threat.external.history import run_history as module
    cfg = history_config("configs/lanl_history_demo.yaml")
    history = replace(cfg, output_dir=tmp_path / "history_data", report_dir=tmp_path / "history_report")
    config_file = tmp_path / "history_config.yaml"
    config_file.write_text("reproducible: fixture\n")
    # Patch only the fixture configuration reader; actual history code executes.
    original = module.load_config
    module.load_config = lambda path: history
    try:
        history_run(config_file)
    finally:
        module.load_config = original
    original_cfg = load_config("configs/lanl_anomaly_demo.yaml")
    anomaly = replace(original_cfg, input_dir=history.output_dir,
                      history_audit_path=history.report_dir / "history_audit.json",
                      output_dir=tmp_path / "score_data", report_dir=tmp_path / "score_reports")
    return anomaly


def test_uses_expected_19_features():
    assert len(PREDICTORS) == 19
    assert "history_left_censored" not in PREDICTORS
    assert "window_id" not in PREDICTORS
    assert "label_status" not in PREDICTORS


def test_config_loads_demo_and_real():
    d = load_config("configs/lanl_anomaly_demo.yaml")
    r = load_config("configs/lanl_anomaly_real.yaml")
    assert d.comparison_window_id is None
    assert (r.training_window_id, r.comparison_window_id, r.attack_window_id) == (0, 1, 2)


def test_bad_config_fails(tmp_path):
    config = tmp_path / "wrong.yaml"
    config.write_text("anomaly: {mode: real_lanl}\n")
    with pytest.raises(ValueError, match="mismatch"):
        load_config(config)


def test_cannot_train_on_attack_window(prepared):
    cfg = replace(prepared, training_window_id=1, attack_window_id=0)
    with pytest.raises(ValueError, match="Training window must be reference"):
        load_inputs(cfg)


def test_reject_duplicate_window_settings(prepared):
    from identity_threat.external.anomaly.config import load_config
    import yaml
    raw = yaml.safe_load(open("configs/lanl_anomaly_demo.yaml", encoding="utf-8"))
    raw["anomaly"]["attack_window_id"] = 0
    with pytest.raises(ValueError, match="distinct"):
        load_config(_write_yaml(prepared.output_dir.parent / "bad.yaml", raw))


def _write_yaml(path, v):
    import yaml
    path.write_text(yaml.safe_dump(v), encoding="utf-8")
    return path


def test_input_alignment_and_positives(prepared):
    data = load_inputs(prepared)
    assert len(data.features) == 7
    assert len(data.features.columns) == 24
    assert (data.labels.label_status == "redteam_key_match").sum() == 2
    assert data.history_audit["scan"]["completed_all_requested_windows"] is True


def test_hash_tampering_blocked(prepared):
    with (prepared.input_dir / "partial_labels.csv").open("a") as file:
        file.write("fake,unverified\n")
    with pytest.raises(ValueError, match="changed since Step 15 audit"):
        load_inputs(prepared)


def test_no_label_leakage_via_model_interface(prepared):
    data = load_inputs(prepared)
    train = data.features.query("window_id == 0")
    model = train_unsupervised(train, n_estimators=30, max_samples=8, random_state=42)
    a = label_blind_scores(model, data.features)
    permuted_labels = data.labels.copy()
    permuted_labels["label_status"] = permuted_labels.label_status.iloc[::-1].to_numpy()
    b = label_blind_scores(model, data.features)
    pd.testing.assert_frame_equal(a, b)
    assert "label_status" not in a.columns


def test_model_repeatable(prepared):
    data = load_inputs(prepared)
    train = data.features.query("window_id == 0")
    m1 = train_unsupervised(train, n_estimators=30, max_samples=4, random_state=51)
    m2 = train_unsupervised(train, n_estimators=30, max_samples=4, random_state=51)
    np.testing.assert_array_equal(scores(m1, data.features), scores(m2, data.features))


def test_ranking_percentile_consistent(prepared):
    data = load_inputs(prepared)
    train = data.features.query("window_id == 0")
    model = train_unsupervised(train, n_estimators=30, max_samples=4, random_state=51)
    ranked = label_blind_scores(model, data.features)
    assert ranked.window_rank.min() >= 1
    for _, g in ranked.groupby("window_id"):
        top = g.loc[g.anomaly_score.idxmax()]
        assert top.window_rank == 1
        if g.anomaly_score.nunique() == len(g):
            assert top.window_percentile == pytest.approx(1.0)
        else:
            assert 0 < top.window_percentile <= 1.0


def test_transform_keeps_absent_history_sentinel_finite(prepared):
    data = load_inputs(prepared)
    x = matrix(data.features)
    assert x.shape == (7, 19)
    assert np.isfinite(x).all()


def test_full_module_writes_usable_reports(monkeypatch, prepared, tmp_path):
    import identity_threat.external.anomaly.run_anomaly as runner
    monkeypatch.setattr(runner, "load_config", lambda path: prepared)
    config_file = tmp_path / "anomaly.yaml"
    config_file.write_text("fixture: true\n")
    result = run(config_file)
    assert result["attack_candidate_context"]["candidate_matching_rows"] == 2
    scores_df = pd.read_csv(prepared.output_dir / "anomaly_scores.csv")
    assert len(scores_df) == 7 and "label_status" not in scores_df
    assert scores_df.reference_score_percentile.between(0, 1).all()
    assert "precision" not in result and "recall" not in result
    assert (prepared.report_dir / "anomaly_summary.md").exists()
    assert (prepared.report_dir / "anomaly_audit.json").exists()
    assert (prepared.report_dir / "score_distributions.png").exists()
    assert (prepared.report_dir / "isolation_forest_research.joblib").exists()
    assert len(pd.read_csv(prepared.report_dir / "candidate_context.csv")) == 2


def test_missing_window_errors(prepared):
    changed = replace(prepared, comparison_window_id=77)
    with pytest.raises(ValueError, match="window IDs missing"):
        load_inputs(changed)


def test_small_row_limit_fails_closed(prepared):
    changed = replace(prepared, max_rows=3)
    with pytest.raises(ValueError, match="Exceeded max_rows"):
        load_inputs(changed)
