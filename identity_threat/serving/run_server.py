"""Run local EITD scoring API with a SINGLE Uvicorn worker on Windows."""
import argparse
import uvicorn
from identity_threat.serving.api import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    app = create_app(args.config)
    cfg = app.state.config
    print(f'EITD Step 21: {cfg.mode}; loaded models: {sorted(app.state.models)}')
    print('LOCAL ONLY / RESEARCH ONLY: no authentication, TLS, raw-event ingestion, or security-incident classification.')
    print(f'API docs: http://{cfg.host}:{cfg.port}/docs')
    uvicorn.run(app, host=cfg.host, port=cfg.port, workers=1, reload=False,
                access_log=False, log_level='info')


if __name__ == '__main__':
    main()
