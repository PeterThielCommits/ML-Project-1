FROM ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d AS uv
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/bikeshare
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1
COPY pyproject.toml uv.lock ./
RUN --mount=type=secret,id=ca_bundle,target=/run/secrets/ca_bundle \
    if [ -f /run/secrets/ca_bundle ]; then export SSL_CERT_FILE=/run/secrets/ca_bundle; fi; \
    uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=secret,id=ca_bundle,target=/run/secrets/ca_bundle \
    if [ -f /run/secrets/ca_bundle ]; then export SSL_CERT_FILE=/run/secrets/ca_bundle; fi; \
    uv sync --locked --no-dev --no-editable

FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS release
ARG CODE_REVISION=unavailable
LABEL org.opencontainers.image.source="https://github.com/PeterThielCommits/ML-Project-1" \
      org.opencontainers.image.revision=$CODE_REVISION
ENV PATH="/opt/bikeshare/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
    BIKESHARE_CODE_REVISION=$CODE_REVISION \
    BIKESHARE_STATE=/var/lib/bikeshare BIKESHARE_REGISTRY=/opt/bikeshare/registry
WORKDIR /opt/bikeshare
RUN mkdir -p /var/lib/bikeshare && chown 10001:10001 /var/lib/bikeshare
COPY --from=build /opt/bikeshare/.venv ./.venv
COPY --chown=10001:10001 --from=model / ./registry
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=4s --start-period=15s \
  CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8080/readyz', timeout=3).close()"]
CMD ["uvicorn", "bikeshare.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
