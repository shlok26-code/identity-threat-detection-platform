"""HTTP client for the local inference API."""
from __future__ import annotations

from urllib.parse import urlparse
from typing import Any
import os

import httpx


def validate_api_base_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    allowed_hosts = {"127.0.0.1", "localhost", "::1"}
    if os.environ.get("EITD_CONTAINER_MODE") == "1":
        allowed_hosts.add("api")  # Internal Compose DNS; not permitted in native Windows mode.
    if parsed.scheme != "http" or parsed.hostname not in allowed_hosts:
        raise ValueError("Dashboard may connect only to loopback or the guarded Docker API service")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
        raise ValueError("API base URL must not include credentials, path, query, or fragment")
    return base_url.rstrip("/")


def browser_api_base_url(default_base_url: str) -> str:
    """Return a browser-reachable loopback URL for clickable Swagger links.

    Inside Docker, API calls use http://api:8001, but the user's browser must use
    the host-published loopback address (normally http://127.0.0.1:8001).
    """
    raw = os.environ.get("EITD_API_BROWSER_URL", default_base_url)
    parsed = urlparse(raw)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in ("", "/")):
        raise ValueError("EITD_API_BROWSER_URL must be a loopback HTTP base URL")
    return raw.rstrip("/")


def get_json(base_url: str, path: str, *, timeout: float = 4.0, transport: httpx.BaseTransport | None = None) -> dict:
    base = validate_api_base_url(base_url)
    if not path.startswith("/") or ".." in path.split("/"):
        raise ValueError("API path must be a project-defined absolute route")
    with httpx.Client(base_url=base, timeout=timeout, transport=transport) as client:
        response = client.get(path)
        response.raise_for_status()
        result = response.json()
    if not isinstance(result, dict):
        raise ValueError("API returned a non-object JSON response")
    return result


def post_json(base_url: str, path: str, payload: dict, *, timeout: float = 8.0,
              transport: httpx.BaseTransport | None = None) -> dict:
    base = validate_api_base_url(base_url)
    if not path.startswith("/") or ".." in path.split("/"):
        raise ValueError("API path must be a project-defined absolute route")
    with httpx.Client(base_url=base, timeout=timeout, transport=transport) as client:
        response = client.post(path, json=payload)
        response.raise_for_status()
        result = response.json()
    if not isinstance(result, dict):
        raise ValueError("API returned a non-object JSON response")
    return result


def score_one(base_url: str, model_id: str, features: dict[str, float], expected_features: list[str],
              *, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    if model_id not in {"lanl_isolation_forest", "synthetic_xgboost"}:
        raise ValueError("Unsupported model ID")
    if list(features) != expected_features:
        # The API accepts object keys independent of order, but ordering here
        # provides a reproducible request that mirrors the model schema.
        if set(features) != set(expected_features):
            raise ValueError("Feature keys do not exactly match the API schema")
        features = {name: features[name] for name in expected_features}
    payload = {"samples": [{"features": features}]}
    return post_json(base_url, f"/v1/score/{model_id}", payload, transport=transport)
