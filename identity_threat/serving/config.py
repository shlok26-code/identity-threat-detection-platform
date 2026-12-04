"""Strict local-only serving configuration; all artifact paths stay in repository."""
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
import os

import yaml


@dataclass(frozen=True)
class ServingConfig:
    mode: str
    host: str
    port: int
    max_batch: int
    max_body_bytes: int
    root: Path
    lanl_model: Path
    lanl_audit: Path
    lanl_explanation_audit: Path
    synthetic_enabled: bool
    synthetic_model: Path | None
    synthetic_registry: Path | None
    synthetic_explanation_audit: Path | None
    demo_features: Path | None


def safe_local_path(root: Path, raw: str | None, *, optional: bool = False) -> Path | None:
    if optional and raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Artifact path must be a nonempty relative project path")
    native = Path(raw)
    win = PureWindowsPath(raw)
    if native.anchor or win.anchor or '..' in native.parts or '..' in win.parts or '\\' in raw:
        raise ValueError("Artifact path must be a relative local project path")
    target = (root / native).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("Artifact path escapes project root")
    return target


def load_config(config_path: str | Path, root: Path | None = None) -> ServingConfig:
    root = (root or Path.cwd()).resolve()
    cfg_path = safe_local_path(root, str(config_path))
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing serving config: {cfg_path}")
    document = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or set(document) != {'serving'} or not isinstance(document['serving'], dict):
        raise ValueError("Expected only a serving: YAML mapping")
    data = document['serving']
    expected = {'mode', 'host', 'port', 'max_batch', 'max_body_bytes', 'lanl_model', 'lanl_audit',
                'lanl_explanation_audit', 'synthetic_enabled', 'synthetic_model',
                'synthetic_registry', 'synthetic_explanation_audit', 'demo_features'}
    if set(data) != expected:
        raise ValueError(f"Serving config fields differ: missing={sorted(expected-set(data))}, extra={sorted(set(data)-expected)}")
    if data['mode'] not in ('demo_fixture', 'real_lanl'):
        raise ValueError("Unsupported serving mode")
    container_mode = os.environ.get('EITD_CONTAINER_MODE') == '1'
    allowed_host = data['host'] == '127.0.0.1' or (container_mode and data['host'] == '0.0.0.0')
    if not allowed_host:
        raise ValueError("Research API must bind 127.0.0.1 locally; 0.0.0.0 is allowed only inside the guarded Docker mode")
    if type(data['port']) is not int or not 1024 <= data['port'] <= 65535:
        raise ValueError('Port must be an integer between 1024 and 65535')
    if type(data['max_batch']) is not int or not 1 <= data['max_batch'] <= 100:
        raise ValueError('Batch limit must be 1-100')
    if type(data['max_body_bytes']) is not int or not 1024 <= data['max_body_bytes'] <= 1_000_000:
        raise ValueError('Invalid body byte cap')
    if type(data['synthetic_enabled']) is not bool:
        raise ValueError('synthetic_enabled must be Boolean')
    if data['mode'] == 'demo_fixture' and data['synthetic_enabled']:
        raise ValueError('Demo cannot load real synthetic model')
    if data['mode'] == 'real_lanl' and not data['synthetic_enabled']:
        raise ValueError('Real mode serves both frozen models')
    lanl = {k: safe_local_path(root, data[k]) for k in ('lanl_model','lanl_audit','lanl_explanation_audit')}
    synth = {k: safe_local_path(root, data[k], optional=True) for k in ('synthetic_model','synthetic_registry','synthetic_explanation_audit')}
    if data['synthetic_enabled'] and any(value is None for value in synth.values()):
        raise ValueError('Synthetic serving requires model, registry and explanation audit')
    return ServingConfig(mode=data['mode'], host=data['host'], port=data['port'],
                         max_batch=data['max_batch'], max_body_bytes=data['max_body_bytes'], root=root,
                         synthetic_enabled=data['synthetic_enabled'],
                         demo_features=safe_local_path(root, data['demo_features'], optional=True), **lanl, **synth)
