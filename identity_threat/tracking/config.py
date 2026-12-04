"""Validated local-only tracking configuration (no external tracking servers)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any
import yaml

KINDS = {"synthetic_validation", "synthetic_development", "lanl_anomaly", "lanl_case_series"}


@dataclass(frozen=True)
class Source:
    name: str
    kind: str
    audit: Path
    summary: Path
    figure: Path | None


@dataclass(frozen=True)
class Config:
    root: Path
    experiment_name: str
    db: Path
    artifact_store: Path
    manifest: Path
    sources: tuple[Source, ...]


def _under_root(root: Path, val: str, *, ext: str | None = None) -> Path:
    if not isinstance(val, str) or not val.strip():
        raise ValueError("Each path must be a nonempty string")
    item = Path(val)
    # Windows treats /tmp/foo as rooted to the current drive, even though
    # Path.is_absolute() is False for that form. Reject *any* anchored or
    # drive-qualified path on every OS, including Windows UNC and C:foo.
    if item.anchor or PureWindowsPath(val).anchor:
        raise ValueError("Only relative local project paths are allowed")
    resolved = (root / item).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("Path escapes project root") from exc
    if ext and resolved.suffix.lower() != ext:
        raise ValueError(f"Expected a {ext} file: {val}")
    return resolved


def load_config(config_path: str | Path, root: str | Path | None = None) -> Config:
    base = Path(root or Path.cwd()).resolve()
    cp = _under_root(base, str(config_path), ext=".yaml")
    data: Any = yaml.safe_load(cp.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("tracking"), dict):
        raise ValueError("Missing tracking section")
    t = data["tracking"]
    name = t.get("experiment_name")
    if not isinstance(name, str) or not name.strip() or len(name) > 160:
        raise ValueError("Invalid experiment_name")
    raw = data.get("sources")
    if not isinstance(raw, list) or not raw:
        raise ValueError("sources must be a nonempty list")
    sources: list[Source] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError("Invalid source definition")
        kind, nm = entry.get("kind"), entry.get("name")
        if kind not in KINDS or not isinstance(nm, str) or not nm or len(nm) > 100:
            raise ValueError("Invalid source kind/name")
        sources.append(Source(
            name=nm, kind=kind,
            audit=_under_root(base, entry.get("audit"), ext=".json"),
            summary=_under_root(base, entry.get("summary"), ext=".md"),
            figure=_under_root(base, entry["figure"], ext=".png") if entry.get("figure") else None,
        ))
    if len({s.name for s in sources}) != len(sources):
        raise ValueError("Duplicate source names")
    return Config(
        root=base, experiment_name=name,
        db=_under_root(base, t.get("sqlite_db", "artifacts/mlflow/tracking.db"), ext=".db"),
        artifact_store=_under_root(base, t.get("artifact_store", "artifacts/mlflow/run_artifacts")),
        manifest=_under_root(base, t.get("manifest", "artifacts/tracking/import_manifest.json"), ext=".json"),
        sources=tuple(sources),
    )
