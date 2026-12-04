"""Optional, read-only localhost health/catalog probe for the existing FastAPI."""
from __future__ import annotations

import json
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen


def _get_json(url: str, timeout: float) -> dict:
    request = Request(url, headers={"Accept": "application/json"}, method="GET")
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"GET {url} returned HTTP {response.status}")
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"GET {url} returned a non-object JSON response")
    return value


def probe_api(base_url: str, timeout: float, expected_lanl_sha256: str) -> dict:
    """Read health/readiness/catalog only; this function never submits scoring requests."""
    result = {"base_url": base_url, "read_only": True, "scoring_requests_sent": 0}
    try:
        live = _get_json(f"{base_url}/health/live", timeout)
        ready = _get_json(f"{base_url}/health/ready", timeout)
        catalog = _get_json(f"{base_url}/v1/models", timeout)
        models = {x.get("model_id"): x for x in catalog.get("models", [])}
        lanl = models.get("lanl_isolation_forest")
        result.update({
            "live_status": live.get("status"),
            "ready_status": ready.get("status"),
            "loaded_models": sorted(ready.get("loaded_models", [])),
            "catalog_model_ids": sorted(models),
            "lanl_model_sha256": None if lanl is None else lanl.get("sha256"),
            "expected_lanl_model_sha256": expected_lanl_sha256,
            "lanl_model_hash_matches": bool(lanl and lanl.get("sha256") == expected_lanl_sha256),
        })
        result["status"] = "healthy" if live.get("status") == "alive" and ready.get("status") == "ready" and lanl and lanl.get("sha256") == expected_lanl_sha256 else "review_required"
    except (OSError, URLError, HTTPError, TimeoutError, ValueError, RuntimeError) as exc:
        result.update({"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"})
    return result
