# Shared runtime image for the API, Streamlit analyst dashboard, and MLflow UI.
# Build context is the existing Code/ directory.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# XGBoost's Linux wheel needs the GNU OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-container.txt ./
RUN python -m pip install --no-cache-dir -r requirements-container.txt

COPY . /app

# Non-root default for API and dashboard. The MLflow service overrides to root
# only because its named persistent volume must be initialized/written locally.
RUN groupadd --gid 10001 eitd \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/eitd --shell /usr/sbin/nologin eitd \
    && mkdir -p /tmp/streamlit \
    && chown -R eitd:eitd /app /tmp/streamlit /home/eitd

ENV HOME=/tmp/streamlit \
    XDG_CACHE_HOME=/tmp/streamlit/.cache
USER 10001:10001

EXPOSE 8001 8501 5000
