"""Fail-closed alignment, provenance and schema checks for Step 15 outputs."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from identity_threat.external.history.feature_engine import FEATURES, META
from identity_threat.external.anomaly.config import AnomalyConfig

FILES = ("analysis_events.csv", "analysis_features.csv", "partial_labels.csv", "window_membership.csv")
PREDICTORS = tuple(f for f in FEATURES if f != "history_left_censored")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class InputBundle:
    features: pd.DataFrame
    labels: pd.DataFrame
    membership: pd.DataFrame
    history_audit: dict
    manifest: dict
    hashes: dict[str, str]


def load_inputs(cfg: AnomalyConfig) -> InputBundle:
    manifest_path = cfg.input_dir / "feature_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(cfg.history_audit_path.read_text(encoding="utf-8"))
    if audit.get("mode") != cfg.mode:
        raise ValueError("Selected Step 15 history audit mode differs from Step 16 configuration")
    if manifest.get("schema") != "LANL_BEHAVIOR_V1" or manifest.get("features") != list(FEATURES):
        raise ValueError("Step 15 feature schema does not match LANL_BEHAVIOR_V1; do not coerce")
    if manifest.get("metadata") != list(META) or manifest.get("labels_in_features") is not False:
        raise ValueError("Invalid feature manifest / label isolation")
    if audit.get("scan", {}).get("completed_all_requested_windows") is not True:
        raise ValueError("Step 15 incomplete; refuse to evaluate a partial extraction")
    source_hashes = audit.get("provenance", {}).get("output_files", {})
    actual_hashes = {}
    for name in FILES:
        fp = cfg.input_dir / name
        actual_hashes[name] = sha256(fp)
        if source_hashes.get(name) != actual_hashes[name]:
            raise ValueError(f"File changed since Step 15 audit or hash missing: {name}")
    frames = {name: pd.read_csv(cfg.input_dir / name) for name in FILES}
    feat = frames["analysis_features.csv"]
    events = frames["analysis_events.csv"]
    labels = frames["partial_labels.csv"]
    membership = frames["window_membership.csv"]
    if list(feat.columns) != list(META) + list(FEATURES):
        raise ValueError("Unexpected feature columns/order; labels and metadata cannot be predictors")
    if list(labels.columns) != ["event_id", "label_status"]:
        raise ValueError("Unexpected partial-label schema")
    if list(membership.columns) != ["event_id", "window_id", "window_kind"]:
        raise ValueError("Unexpected membership schema")
    if not {"event_id", "time_seconds", "source_user"}.issubset(events.columns):
        raise ValueError("Missing source event alignment fields")
    if len(feat) != len(events) or len(feat) != len(labels) or len(feat) != len(membership):
        raise ValueError("Event/feature/label/membership row-count mismatch")
    if len(feat) > cfg.max_rows:
        raise ValueError(f"Exceeded max_rows={cfg.max_rows}; reject rather than downsample silently")
    if feat.event_id.isna().any() or feat.event_id.duplicated().any():
        raise ValueError("Missing or duplicate event_id")
    if not (feat.event_id.equals(events.event_id) and feat.event_id.equals(labels.event_id) and feat.event_id.equals(membership.event_id)):
        raise ValueError("Input event IDs/order do not match")
    if not (feat.time_seconds.equals(events.time_seconds) and feat.source_user.equals(events.source_user) and feat.window_id.equals(membership.window_id)):
        raise ValueError("Input timestamp / user / window alignment mismatch")
    if (membership.groupby("window_id").window_kind.nunique() != 1).any():
        raise ValueError("Conflicting window kinds for one window ID")
    if not set(membership.window_kind.unique()).issubset({"reference", "attack_targeted"}):
        raise ValueError("Unexpected window kinds")
    if not set(labels.label_status.unique()).issubset({"unverified", "redteam_key_match"}):
        raise ValueError("No certified negatives exist; unexpected label status")
    if not np.isfinite(feat[list(FEATURES)].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature value")
    if (feat["history_left_censored"] != 1).any():
        raise ValueError("History-censoring flag unexpected: investigate schema change")
    if not (feat.window_id.astype(int) == feat.window_id).all():
        raise ValueError("Nonintegral window ids")
    if any((feat.loc[feat.window_id == w, "time_seconds"].diff().dropna() < 0).any() for w in feat.window_id.unique()):
        raise ValueError("Nonchronological rows inside window")
    available = set(membership.window_id.unique())
    needed = {cfg.training_window_id, cfg.attack_window_id}
    if cfg.comparison_window_id is not None:
        needed.add(cfg.comparison_window_id)
    if not needed.issubset(available):
        raise ValueError(f"Configured window IDs missing: {needed-available}")
    kinds = dict(zip(membership.window_id, membership.window_kind))
    if kinds[cfg.training_window_id] != "reference" or kinds[cfg.attack_window_id] != "attack_targeted":
        raise ValueError("Training window must be reference; attack window must be attack_targeted")
    if cfg.comparison_window_id is not None and kinds[cfg.comparison_window_id] != "reference":
        raise ValueError("Comparison window must be reference")
    time_min = feat.groupby("window_id").time_seconds.min()
    time_max = feat.groupby("window_id").time_seconds.max()
    if time_max.loc[cfg.training_window_id] >= time_min.loc[cfg.attack_window_id]:
        raise ValueError("Training reference must be chronologically before attack-selected window")
    if cfg.comparison_window_id is not None:
        if not (time_max.loc[cfg.training_window_id] < time_min.loc[cfg.comparison_window_id] and
                time_max.loc[cfg.comparison_window_id] < time_min.loc[cfg.attack_window_id]):
            raise ValueError("Expected training reference, comparison reference, attack window in time order")
    if ((membership.window_id == cfg.training_window_id) & (labels.label_status == "redteam_key_match")).any():
        raise ValueError("Known candidate key present in training reference; stop for manual review")
    return InputBundle(feat, labels, membership, audit, manifest, actual_hashes)
