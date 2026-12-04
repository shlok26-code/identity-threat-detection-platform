"""Step 11: No false real-world claims; test parser, partial labels, and temporal features."""
import gzip
from pathlib import Path

import pandas as pd
import pytest

from identity_threat.external.adapter import coverage_profile, validate_native
from identity_threat.external.config import LANLConfig, load_config
from identity_threat.external.features import build_lanl_features
from identity_threat.external.labels import attach_partial_labels, load_redteam_keys
from identity_threat.external.lanl_parser import read_auth_sample
from identity_threat.external.run_lanl import run


DEMO_CONFIG = "configs/lanl_demo.yaml"


def dataset():
    cfg = load_config(DEMO_CONFIG)
    events, report = read_auth_sample(cfg)
    return cfg, events, report


def test_config_and_fixture_sample():
    cfg, events, info = dataset()
    assert cfg.mode == "demo_fixture"
    assert len(events) == 12
    assert events["event_id"].is_unique
    assert info["stop_reason"] == "end_of_input"
    assert info["observed_min_seconds"] == 1
    assert validate_native(events)["rows"] == 12


def test_partial_labels_do_not_invent_negatives():
    cfg, events, _ = dataset()
    labels, metadata = attach_partial_labels(events, load_redteam_keys(cfg.redteam_path))
    assert metadata["matched_auth_rows"] == 4
    assert metadata["unverified_auth_rows"] == 8
    assert metadata["redteam_keys_in_sample"] == 3
    assert metadata["ambiguous_duplicate_auth_keys"] == 1
    assert set(labels["label_status"]) == {"redteam_key_match", "unverified"}
    assert "is_malicious" not in labels.columns


def test_feature_schema_does_not_fabricate_values():
    _, events, _ = dataset()
    features = build_lanl_features(events)
    assert len(features) == len(events)
    assert len(features.columns) == 21  # 3 metadata + 18 numeric
    assert "source_ip" not in features
    assert "is_mfa_failed" not in features
    assert "is_new_country" not in features
    assert not features.isna().any().any()
    assert "country" in coverage_profile()["unavailable_from_lanl_auth"]


def test_same_second_events_cannot_learn_from_each_other():
    _, events, _ = dataset()
    f = build_lanl_features(events)
    rows = f[(f["time_seconds"] == 151648) & (f["source_user"] == "U748@DOM1")]
    assert len(rows) == 3
    assert rows["prior_user_events"].tolist() == [3, 3, 3]
    assert len(set(rows["prior_user_logons_15m"])) == 1


def test_future_events_do_not_change_past_features():
    _, events, _ = dataset()
    before = build_lanl_features(events.iloc[:-2])
    after = build_lanl_features(events)
    pd.testing.assert_frame_equal(before, after.iloc[:len(before)].reset_index(drop=True))


def test_labels_cannot_enter_feature_builder():
    cfg, events, _ = dataset()
    labels, _ = attach_partial_labels(events, load_redteam_keys(cfg.redteam_path))
    with pytest.raises(ValueError, match="Label columns"):
        build_lanl_features(events.assign(label_status=labels["label_status"]))


def test_gzip_parser(tmp_path):
    cfg, events, _ = dataset()
    path = tmp_path / "auth.txt.gz"
    with gzip.open(path, "wt", encoding="utf-8") as out:
        out.write(cfg.auth_path.read_text(encoding="utf-8"))
    replacement = LANLConfig(**{**cfg.__dict__, "auth_path": path})
    compressed_events, _ = read_auth_sample(replacement)
    pd.testing.assert_frame_equal(events, compressed_events)


def test_bounded_sample_and_cold_start():
    cfg, _, _ = dataset()
    limited = LANLConfig(**{**cfg.__dict__, "min_seconds": 151648, "max_events": 2})
    events, info = read_auth_sample(limited)
    assert len(events) == 2
    assert info["history_is_cold_start"]
    assert info["stop_reason"] == "max_events"
    assert (build_lanl_features(events)["prior_user_events"] == 0).all()


def test_bad_row_rejected(tmp_path):
    cfg, _, _ = dataset()
    broken = tmp_path / "auth_bad.txt"
    broken.write_text("1,A,A,C1,C2,Kerberos,Network,LogOn\n")
    with pytest.raises(ValueError, match="expected 9"):
        read_auth_sample(LANLConfig(**{**cfg.__dict__, "auth_path": broken}))


def test_unsorted_data_rejected(tmp_path):
    cfg, _, _ = dataset()
    broken = tmp_path / "auth_unsorted.txt"
    broken.write_text("3,A,A,C1,C2,Kerberos,Network,LogOn,Success\n2,A,A,C1,C2,Kerberos,Network,LogOn,Success\n")
    with pytest.raises(ValueError, match="not ordered"):
        read_auth_sample(LANLConfig(**{**cfg.__dict__, "auth_path": broken}))


def test_missing_real_data_gives_helpful_message(tmp_path):
    import yaml
    cfg = load_config(DEMO_CONFIG)
    d = {**cfg.__dict__, "mode": "real_lanl", "auth_path": tmp_path / "no_auth.txt.gz",
         "redteam_path": tmp_path / "no_redteam.txt.gz"}
    new_cfg = tmp_path / "missing.yaml"
    new_cfg.write_text(yaml.safe_dump({"lanl": {k: str(v) if isinstance(v, Path) else v
                                             for k, v in d.items()}}))
    with pytest.raises(FileNotFoundError, match="LANL input"):
        run(str(new_cfg))


def test_demo_end_to_end_outputs_are_not_real_metrics(tmp_path):
    import yaml
    cfg = load_config(DEMO_CONFIG)
    d = {**cfg.__dict__, "auth_path": cfg.auth_path.resolve(),
         "redteam_path": cfg.redteam_path.resolve(),
         "output_dir": tmp_path / "processed", "report_dir": tmp_path / "reports"}
    new_cfg = tmp_path / "demo.yaml"
    new_cfg.write_text(yaml.safe_dump({"lanl": {k: str(v) if isinstance(v, Path) else v
                                             for k, v in d.items()}}))
    report = run(str(new_cfg))
    assert report["classification_metrics_permitted"] is False
    assert report["negative_ground_truth_available"] is False
    assert report["mode"] == "demo_fixture"
    md = (tmp_path / "reports" / "external_summary.md").read_text(encoding="utf-8")
    assert "FORMAT FIXTURE ONLY" in md
    assert "unverified" in md.lower()
    assert (tmp_path / "processed" / "identity_features.csv").is_file()


def test_configuration_must_be_explicit(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("lanl:\n  mode: demo_fixture\n")
    with pytest.raises(ValueError, match="keys mismatch"):
        load_config(p)
