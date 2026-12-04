"""Step 18 tests: tiny fabricated LANL fixture, never the large external archive."""
from dataclasses import replace
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from identity_threat.external.cases.config import load_config
from identity_threat.external.cases.inputs import load_inputs
from identity_threat.external.cases.scoring import load_frozen_model, score_frozen
from identity_threat.external.cases.report import summarize
from identity_threat.external.cases.run_cases import run


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    base = tmp_path_factory.mktemp("frozen_cases")
    from identity_threat.external.history import run_history as hist_module
    from identity_threat.external.history.config import load_config as hist_load
    from identity_threat.external.anomaly import run_anomaly as anom_module
    from identity_threat.external.anomaly.config import load_config as anom_load
    from identity_threat.external.cohort import run_cohort as cohort_module
    from identity_threat.external.cohort.config import load_config as cohort_load
    hcfg = replace(hist_load("configs/lanl_history_demo.yaml"),
                   output_dir=base / "old_history", report_dir=base / "old_history_reports")
    acfg = replace(anom_load("configs/lanl_anomaly_demo.yaml"),
                   input_dir=hcfg.output_dir, history_audit_path=hcfg.report_dir / "history_audit.json",
                   output_dir=base / "old_scores", report_dir=base / "old_model_reports")
    ccfg = cohort_load("configs/lanl_cohort_demo.yaml")
    ccfg = replace(ccfg, history=replace(ccfg.history, output_dir=base / "cohort",
                                         report_dir=base / "cohort_reports"))
    for ix, (module, config) in enumerate(((hist_module, hcfg), (anom_module, acfg), (cohort_module, ccfg))):
        fake_config = base / f"config_{ix}.yaml"
        fake_config.write_text(f"fixture_phase: {ix}\n")
        with patch.object(module, "load_config", return_value=config):
            module.run(fake_config)
    c = load_config("configs/lanl_cases_demo.yaml")
    return replace(c, cohort_data_dir=ccfg.history.output_dir,
                   cohort_history_audit=ccfg.history.report_dir / "history_audit.json",
                   cohort_audit=ccfg.history.report_dir / "cohort_audit.json",
                   step16_training_data_dir=hcfg.output_dir,
                   step16_audit=acfg.report_dir / "anomaly_audit.json",
                   frozen_model_path=acfg.report_dir / "isolation_forest_research.joblib",
                   output_dir=base / "case_data", report_dir=base / "case_reports")


def test_loads_exact_config():
    cfg = load_config("configs/lanl_cases_real.yaml")
    assert cfg.reference_window_ids == (0, 1, 2)
    assert cfg.attack_window_ids == (3, 4, 5, 6)
    assert cfg.training_reference_id == 0


def test_config_rejects_ambiguous_window_mapping(tmp_path):
    raw = yaml.safe_load(Path("configs/lanl_cases_demo.yaml").read_text())
    raw["cases"]["attack_window_ids"] = [0, 2]
    p = tmp_path / "invalid.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="disjoint"):
        load_config(p)


def test_config_rejects_missing_fields(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("cases: {mode: demo_fixture}\n")
    with pytest.raises(ValueError, match="mismatch"):
        load_config(p)


def test_integrity_and_training_reference_match(demo):
    data = load_inputs(demo)
    assert len(data.features) == 8
    assert sorted(data.features.window_id.unique().tolist()) == [0, 1, 2]
    assert len(data.features.columns) == 24
    assert (data.labels.label_status == "redteam_key_match").sum() == 3


def test_reference_model_is_not_refit(demo):
    bundle = load_inputs(demo)
    model = load_frozen_model(demo.frozen_model_path)
    before = model.estimators_[0].tree_.threshold.copy()
    score_frozen(model, bundle.features, batch_size=2, training_reference_id=0)
    np.testing.assert_array_equal(before, model.estimators_[0].tree_.threshold)


def test_scoring_is_label_blind(demo):
    bundle = load_inputs(demo)
    model = load_frozen_model(demo.frozen_model_path)
    score_a = score_frozen(model, bundle.features, batch_size=2, training_reference_id=0)
    new_labels = bundle.labels.copy()
    new_labels["label_status"] = list(reversed(new_labels.label_status.tolist()))
    score_b = score_frozen(model, bundle.features, batch_size=99, training_reference_id=0)
    pd.testing.assert_frame_equal(score_a, score_b)
    assert "label_status" not in score_a.columns
    assert "window_kind" not in score_a.columns
    assert "source_user" not in score_a.columns


def test_frozen_model_hash_mismatch_fails_before_loading(demo, tmp_path):
    untrusted = tmp_path / "replacement.joblib"
    untrusted.write_bytes(b"not actually a model")
    with pytest.raises(ValueError, match="model hash mismatch"):
        load_inputs(replace(demo, frozen_model_path=untrusted))


def test_reject_modified_cohort_labels(demo, tmp_path):
    newdir = tmp_path / "changed"
    shutil.copytree(demo.cohort_data_dir, newdir)
    with (newdir / "partial_labels.csv").open("a") as f:
        f.write("INJECTED,unverified\n")
    with pytest.raises(ValueError, match="output hash mismatch"):
        load_inputs(replace(demo, cohort_data_dir=newdir))


def test_reject_incomplete_cohort(demo, tmp_path):
    newaudit = tmp_path / "audit.json"
    audit = json.loads(demo.cohort_audit.read_text())
    audit["streaming_coverage"]["completed_all_requested_windows"] = False
    newaudit.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="incomplete"):
        load_inputs(replace(demo, cohort_audit=newaudit))


def test_wrong_window_ids_fail(demo):
    with pytest.raises(ValueError, match="Window selection mismatch"):
        load_inputs(replace(demo, attack_window_ids=(1, 9)))


def test_ranking_handles_ties_and_percentiles(demo):
    feats = load_inputs(demo).features
    model = load_frozen_model(demo.frozen_model_path)
    got = score_frozen(model, feats, batch_size=3, training_reference_id=0)
    assert got.window_rank_min.ge(1).all()
    assert got.reference_score_percentile.between(0, 1).all()
    for _, g in got.groupby("window_id"):
        assert g.loc[g.anomaly_score.idxmax()].window_rank_min == 1
        assert g.window_high_score_percentile.between(0, 1).all()


def test_descriptive_report_has_no_classifier_claim(demo):
    bundle = load_inputs(demo)
    scored = score_frozen(load_frozen_model(demo.frozen_model_path), bundle.features,
                          batch_size=2, training_reference_id=0)
    payload, summary, known = summarize(demo, bundle, scored)
    assert payload["candidate_matching_rows"] == 3
    assert len(summary) == 3 and len(known) == 3
    assert "precision" not in payload and "recall" not in payload and "false_positive_rate" not in payload
    assert not (summary.window_kind == "reference").all()


def test_end_to_end_creates_model_traceable_artifacts(demo, tmp_path):
    import identity_threat.external.cases.run_cases as runner
    cfg_file = tmp_path / "cases.yaml"
    cfg_file.write_text("test_fixture: true\n")
    with patch.object(runner, "load_config", return_value=demo):
        result = run(cfg_file)
    assert result["model_refitted"] is False
    assert (demo.report_dir / "cases_summary.md").exists()
    assert (demo.report_dir / "cases_audit.json").exists()
    assert (demo.report_dir / "known_candidate_context.csv").exists()
    assert (demo.report_dir / "window_score_profiles.csv").exists()
    assert (demo.report_dir / "window_score_profiles.png").exists()
    df = pd.read_csv(demo.output_dir / "case_scores.csv")
    assert len(df) == 8 and "label_status" not in df.columns
    assert "accuracy" not in result
