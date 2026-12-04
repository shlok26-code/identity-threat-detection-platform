"""Step 20: no-retraining explanations; self-contained fabricated data only."""
from dataclasses import replace
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from xgboost import XGBClassifier

from identity_threat.explain.config import load_config
from identity_threat.explain.lanl import verify_lanl_inputs, select_cases, isolated_feature_sensitivity, run_lanl
from identity_threat.explain.synthetic import tree_shap, run_synthetic
from identity_threat.explain.run_explanations import run
from identity_threat.external.cases.inputs import load_inputs
from identity_threat.external.cases.scoring import load_frozen_model
from identity_threat.external.anomaly.inputs import PREDICTORS


@pytest.fixture(scope="module")
def research_case(tmp_path_factory):
    base = tmp_path_factory.mktemp("explanation_case")
    from identity_threat.external.history import run_history as hist_module
    from identity_threat.external.history.config import load_config as hist_load
    from identity_threat.external.anomaly import run_anomaly as anom_module
    from identity_threat.external.anomaly.config import load_config as anom_load
    from identity_threat.external.cohort import run_cohort as cohort_module
    from identity_threat.external.cohort.config import load_config as cohort_load
    from identity_threat.external.cases import run_cases as cases_module
    from identity_threat.external.cases.config import load_config as cases_load
    hcfg = replace(hist_load("configs/lanl_history_demo.yaml"),
                   output_dir=base / "old_history", report_dir=base / "old_history_reports")
    acfg = replace(anom_load("configs/lanl_anomaly_demo.yaml"),
                   input_dir=hcfg.output_dir, history_audit_path=hcfg.report_dir / "history_audit.json",
                   output_dir=base / "old_scores", report_dir=base / "old_model_reports")
    ccfg = cohort_load("configs/lanl_cohort_demo.yaml")
    ccfg = replace(ccfg, history=replace(ccfg.history, output_dir=base / "cohort",
                                         report_dir=base / "cohort_reports"))
    for i, (module, cfg) in enumerate(((hist_module, hcfg), (anom_module, acfg), (cohort_module, ccfg))):
        placeholder = base / f"run_{i}.yaml"
        placeholder.write_text("fixture_phase: yes\n")
        with patch.object(module, "load_config", return_value=cfg):
            module.run(placeholder)
    ca = cases_load("configs/lanl_cases_demo.yaml")
    ca = replace(ca, cohort_data_dir=ccfg.history.output_dir,
                 cohort_history_audit=ccfg.history.report_dir / "history_audit.json",
                 cohort_audit=ccfg.history.report_dir / "cohort_audit.json",
                 step16_training_data_dir=hcfg.output_dir,
                 step16_audit=acfg.report_dir / "anomaly_audit.json",
                 frozen_model_path=acfg.report_dir / "isolation_forest_research.joblib",
                 output_dir=base / "case_data", report_dir=base / "case_reports")
    ph = base / "cases_config_placeholder.yaml"
    ph.write_text("dummy: true\n")
    with patch.object(cases_module, "load_config", return_value=ca):
        cases_module.run(ph)
    ec = load_config("configs/lanl_explain_demo.yaml")
    ec = replace(ec, source_config=ph, cases_audit_path=ca.report_dir / "cases_audit.json",
                 cases_scores_path=ca.output_dir / "case_scores.csv",
                 output_dir=base / "explain_data", report_dir=base / "explain_reports")
    return ca, ec


@pytest.fixture
def lanl_patched(research_case):
    from identity_threat.explain import lanl
    case_cfg, cfg = research_case
    with patch.object(lanl, "load_cases_config", return_value=case_cfg):
        yield cfg


def test_config_loads_three_modes():
    assert load_config("configs/lanl_explain_demo.yaml").mode == "lanl_demo"
    assert load_config("configs/lanl_explain_real.yaml").mode == "lanl_real"
    assert load_config("configs/synthetic_explain.yaml").mode == "synthetic_validation"


def test_config_rejects_unexpected_key(tmp_path):
    obj = yaml.safe_load(Path("configs/lanl_explain_demo.yaml").read_text())
    obj["explain"]["not_valid"] = 3
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(obj))
    with pytest.raises(ValueError, match="mismatch"):
        load_config(p)


@pytest.mark.parametrize("path", ["/tmp/rooted.db", "C:\\Windows\\evil.db", "../unsafe.json", "\\\\server\\share\\evil.csv"])
def test_config_rejects_nonlocal_paths(tmp_path, path):
    obj = yaml.safe_load(Path("configs/lanl_explain_demo.yaml").read_text())
    obj["explain"]["cases_audit_path"] = path
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(obj))
    with pytest.raises(ValueError, match="relative"):
        load_config(p)


def test_config_rejects_invalid_events(tmp_path):
    obj = yaml.safe_load(Path("configs/lanl_explain_demo.yaml").read_text())
    obj["explain"]["max_events"] = 0
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(obj))
    with pytest.raises(ValueError, match="positive"):
        load_config(p)


def test_model_and_scores_provenance(lanl_patched):
    _, bundle, audit, scored = verify_lanl_inputs(lanl_patched)
    assert len(scored) == len(bundle.features) == 8
    assert audit["model_refitted"] is False


def test_lanl_selection_never_calls_unverified_benign(lanl_patched):
    c, bundle, _, scored = verify_lanl_inputs(lanl_patched)
    view = select_cases(bundle, scored, c.attack_window_ids, 1, 20)
    assert (view.label_status == "redteam_key_match").sum() == 3
    assert (view.label_status == "unverified").sum() >= 1
    assert not view.label_status.isin(["benign", "false_positive"]).any()


def test_lanl_selection_rejects_truncation(lanl_patched):
    c, bundle, _, scored = verify_lanl_inputs(lanl_patched)
    with pytest.raises(ValueError, match="max_events"):
        select_cases(bundle, scored, c.attack_window_ids, 2, 1)


def test_sensitivity_is_not_additive_shap(lanl_patched):
    c, bundle, _, scored = verify_lanl_inputs(lanl_patched)
    sel = select_cases(bundle, scored, c.attack_window_ids, 0, 20)
    m = load_frozen_model(c.frozen_model_path)
    rows = bundle.features.set_index("event_id").loc[sel.event_id].reset_index()
    ref = bundle.features.loc[bundle.features.window_id == 0]
    table = isolated_feature_sensitivity(m, ref, rows, top_features=4,
                                         expected_scores=sel.anomaly_score)
    assert len(table) == len(sel)*len(PREDICTORS)
    assert table.feature_rank_by_abs_change.between(1,len(PREDICTORS)).all()
    assert set(table.feature) == set(PREDICTORS)
    assert table.score_reduction_to_reference_median.abs().max() <= 1  # scale of score


def test_sensitivity_rejects_mismatched_saved_score(lanl_patched):
    c, bundle, _, scored = verify_lanl_inputs(lanl_patched)
    sel = select_cases(bundle, scored, c.attack_window_ids, 0, 20)
    rows = bundle.features.set_index("event_id").loc[sel.event_id].reset_index()
    ref = bundle.features.loc[bundle.features.window_id == 0]
    with pytest.raises(ValueError, match="Frozen scores differ"):
        isolated_feature_sensitivity(load_frozen_model(c.frozen_model_path), ref, rows,
                                     top_features=2, expected_scores=np.full(len(sel), 2.0))


def test_tampered_case_scores_fail_provenance(lanl_patched, tmp_path):
    replacement = tmp_path / "case_scores.csv"
    replacement.write_bytes(lanl_patched.cases_scores_path.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="scores changed"):
        verify_lanl_inputs(replace(lanl_patched, cases_scores_path=replacement))


def test_end_to_end_lanl_reports(lanl_patched):
    r = run_lanl(lanl_patched)
    assert r["trained"] is False and r["shap"] is False
    assert r["known_candidate_rows"] == 3
    table = pd.read_csv(lanl_patched.output_dir / "lanl_feature_sensitivity.csv")
    assert "label_status" not in table.columns
    md = (lanl_patched.report_dir / "explanation_summary.md").read_text()
    assert "not SHAP" in md
    assert "NOT benign" in md
    assert "precision" in md  # only as explicit disclaimer


@pytest.fixture
def xgb_fixture(tmp_path):
    names = ["prior_count", "is_unusual", "long_history"]
    rng = np.random.default_rng(47)
    raw = rng.normal(size=(120, 3))
    frame = pd.DataFrame(raw, columns=names)
    y = ((raw[:,0] + 0.4*raw[:,1] - 0.2*raw[:,2]) > 0).astype(int)
    model = XGBClassifier(n_estimators=10, max_depth=2, random_state=7, objective="binary:logistic", n_jobs=1)
    model.fit(frame, y)
    validation = frame.iloc[:34].copy()
    validation.insert(0, "event_id", [f"SYN-{i:04d}" for i in range(len(validation))])
    fake_data = type("FakeData", (), {"validation": validation, "feature_names": names})()
    model_path = tmp_path / "xgb.joblib"
    joblib.dump(model, model_path)
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"dataset":"synthetic", "test_evaluated":False,
                         "models":{"xgboost":{"artifact":"models/xgboost.joblib", "feature_names":names}}}))
    predictions = tmp_path / "predictions.csv"
    pd.DataFrame({"event_id":validation.event_id, "xgboost_score":model.predict_proba(validation[names])[:,1]}).to_csv(predictions, index=False)
    c = load_config("configs/synthetic_explain.yaml")
    c = replace(c, model_path=model_path, registry_path=registry, validation_predictions_path=predictions,
                output_dir=tmp_path / "xgb_data", report_dir=tmp_path / "xgb_reports")
    return c, fake_data, model


def test_native_treeshap_is_additive_on_raw_margin(xgb_fixture):
    _, fake, model = xgb_fixture
    shap, margin, prob = tree_shap(model, fake.validation, fake.feature_names)
    assert shap.shape == (len(fake.validation),len(fake.feature_names)+1)
    np.testing.assert_allclose(shap.sum(axis=1), margin, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(prob, model.predict_proba(fake.validation[fake.feature_names])[:,1])


def test_treeshap_rejects_missing_features(xgb_fixture):
    _, fake, model = xgb_fixture
    with pytest.raises(ValueError, match="Missing declared"):
        tree_shap(model, fake.validation, ["inexistent"])


def test_treeshap_rejects_nonfinite_features(xgb_fixture):
    _, fake, model = xgb_fixture
    corrupt = fake.validation.copy()
    corrupt.loc[0,"prior_count"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        tree_shap(model, corrupt, fake.feature_names)


def test_end_to_end_synthetic_validation_only(xgb_fixture):
    cfg, fake, _ = xgb_fixture
    with patch("identity_threat.explain.synthetic.load_model_data", return_value=fake):
        audit = run_synthetic(cfg)
    assert audit["test_evaluated"] is False
    assert audit["model_refitted"] is False
    assert audit["max_margin_reconstruction_error"] < 1e-5
    assert (cfg.output_dir / "synthetic_global_tree_shap.csv").exists()
    assert (cfg.output_dir / "synthetic_example_tree_shap.csv").exists()
    assert (cfg.report_dir / "synthetic_tree_shap_global.png").exists()
    assert "not been calibrated" in (cfg.report_dir / "explanation_summary.md").read_text()


def test_synthetic_prediction_mismatch_fails(xgb_fixture):
    cfg, fake, _ = xgb_fixture
    saved = pd.read_csv(cfg.validation_predictions_path)
    saved["xgboost_score"] = 0.0
    saved.to_csv(cfg.validation_predictions_path, index=False)
    with patch("identity_threat.explain.synthetic.load_model_data", return_value=fake):
        with pytest.raises(ValueError, match="differ"):
            run_synthetic(cfg)


def test_synthetic_row_limit_is_fail_closed(xgb_fixture):
    cfg, fake, _ = xgb_fixture
    with patch("identity_threat.explain.synthetic.load_model_data", return_value=fake):
        with pytest.raises(ValueError, match="max_events"):
            run_synthetic(replace(cfg, max_events=5))


def test_synthetic_accepts_windows_registry_artifact(xgb_fixture):
    """Step 8 writes model artifact paths with Windows separators on Windows."""
    cfg, fake, _ = xgb_fixture
    registry = json.loads(cfg.registry_path.read_text(encoding="utf-8"))
    registry["models"]["xgboost"]["artifact"] = r"models\xgboost.joblib"
    cfg.registry_path.write_text(json.dumps(registry), encoding="utf-8")
    with patch("identity_threat.explain.synthetic.load_model_data", return_value=fake):
        audit = run_synthetic(cfg)
    assert audit["test_evaluated"] is False
    assert audit["validation_rows"] == len(fake.validation)
    assert (cfg.report_dir / "explanation_summary.md").exists()


@pytest.mark.parametrize("bad_path", [
    r"..\models\xgboost.joblib",
    r"models\..\xgboost.joblib",
    r"C:\temp\xgboost.joblib",
    r"\\server\share\xgboost.joblib",
    "/tmp/xgboost.joblib",
    r"other\xgboost.joblib",
    r"models\xgboost-other.joblib",
])
def test_synthetic_rejects_unexpected_registry_artifact(xgb_fixture, bad_path):
    cfg, _, _ = xgb_fixture
    registry = json.loads(cfg.registry_path.read_text(encoding="utf-8"))
    registry["models"]["xgboost"]["artifact"] = bad_path
    cfg.registry_path.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(ValueError, match="Wrong synthetic model declaration"):
        run_synthetic(cfg)


def test_synthetic_rejects_non_string_registry_artifact(xgb_fixture):
    cfg, _, _ = xgb_fixture
    registry = json.loads(cfg.registry_path.read_text(encoding="utf-8"))
    registry["models"]["xgboost"]["artifact"] = ["models", "xgboost.joblib"]
    cfg.registry_path.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(ValueError, match="Wrong synthetic model declaration"):
        run_synthetic(cfg)
