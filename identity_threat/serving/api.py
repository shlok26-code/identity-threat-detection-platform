"""Local-only FastAPI inference with exact engineered feature schemas.

No raw authentication events, personal identifiers, labels, or training endpoint.
"""
import math
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from identity_threat.serving.config import load_config
from identity_threat.serving.models import load_models

LANL_FLAGS = frozenset({
    'is_failure','is_machine_account','is_network_logon','auth_type_missing',
    'logon_type_missing','has_observed_user_history','is_first_observed_source_for_user',
    'is_first_observed_destination_for_user','is_first_observed_edge_for_user',
})


class FeatureSample(BaseModel):
    model_config = ConfigDict(extra='forbid')
    features: dict[str, Any]


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    samples: list[FeatureSample]


def validate_sample(values: dict, names: tuple[str, ...], model_id: str) -> dict[str, float]:
    if set(values) != set(names):
        missing = sorted(set(names) - set(values))
        extra = sorted(set(values) - set(names))
        raise ValueError(f'Exact schema required; missing={missing}; unexpected={extra}')
    clean = {}
    for name in names:
        raw = values[name]
        if type(raw) not in (float, int) or not math.isfinite(float(raw)):
            raise ValueError(f'{name}: finite JSON number required (no strings, booleans, NaN or Infinity)')
        value = float(raw)
        if model_id == 'lanl_isolation_forest':
            if name in LANL_FLAGS and value not in (0, 1):
                raise ValueError(f'{name}: binary 0/1 required')
            if name.startswith('observed_') and (value < 0 or not value.is_integer()):
                raise ValueError(f'{name}: nonnegative integer count required')
            if name == 'seconds_since_last_observed_user_event' and (value < -1 or not value.is_integer()):
                raise ValueError(f'{name}: -1 sentinel or nonnegative integer seconds required')
        clean[name] = value
    return clean


def create_app(config_path='configs/serving_demo.yaml', *, project_root=None) -> FastAPI:
    cfg = load_config(config_path, root=project_root)
    models = load_models(cfg)  # fail closed before binding network port
    app = FastAPI(title='EITD Research Scoring API', version='0.21.0',
                  description='Local research-only, pre-engineered feature vectors. No production threat prediction.',
                  docs_url='/docs', redoc_url=None, openapi_url='/openapi.json')
    app.state.models = models
    app.state.config = cfg

    @app.middleware('http')
    async def guard_request_size(request: Request, call_next):
        raw_length = request.headers.get('content-length')
        if raw_length:
            try:
                nbytes = int(raw_length)
            except ValueError:
                return JSONResponse({'detail': 'Invalid Content-Length'}, status_code=400)
            if nbytes > cfg.max_body_bytes:
                return JSONResponse({'detail': 'Request too large'}, status_code=413)
        if request.method in ('POST','PUT','PATCH'):
            body = await request.body()
            if len(body) > cfg.max_body_bytes:
                return JSONResponse({'detail': 'Request too large'}, status_code=413)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    @app.get('/health/live')
    def health_live():
        return {'status': 'alive', 'service': 'eitd-research-scoring', 'version': '0.21.0'}

    @app.get('/health/ready')
    def health_ready():
        return {'status': 'ready', 'loaded_models': sorted(models), 'research_only': True}

    @app.get('/v1/models')
    def model_catalog():
        return {'models': [{
            'model_id': model.model_id, 'sha256': model.sha256,
            'feature_count': len(model.features), 'score_type': model.score_type,
            'domain': model.source_domain, 'warning': model.warning,
        } for model in models.values()], 'serving_mode': cfg.mode}

    @app.get('/v1/models/{model_id}/schema')
    def model_schema(model_id: str):
        if model_id not in models:
            raise HTTPException(404, 'Unknown or disabled model')
        model = models[model_id]
        return {'model_id': model_id, 'model_sha256': model.sha256,
                'required_features_in_order': list(model.features),
                'max_samples_per_request': cfg.max_batch,
                'input_type': 'pre_engineered_numeric_features_only',
                'score_type': model.score_type, 'warning': model.warning}

    @app.post('/v1/score/{model_id}')
    def score_batch(model_id: str, req: BatchRequest):
        model = models.get(model_id)
        if model is None:
            raise HTTPException(404, 'Unknown or disabled model')
        if not 1 <= len(req.samples) <= cfg.max_batch:
            raise HTTPException(422, f'Provide between 1 and {cfg.max_batch} samples')
        try:
            rows = [validate_sample(s.features, model.features, model_id) for s in req.samples]
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        values = model.predict(rows)
        return {'model_id': model_id, 'model_sha256': model.sha256,
                'score_type': model.score_type, 'scores': values,
                'research_only': True, 'interpretation': model.warning,
                'samples_scored': len(rows), 'model_refitted': False,
                'no_labels_or_thresholds_used': True}

    return app
