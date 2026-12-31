# The containerised endpoint (docs/endpoint-spec.md §3; build step 7).
# The base is pinned by its index digest; the ARG is redeclared after FROM so the same
# reference is recorded as BASE_IMAGE_DIGEST (D3). CODE_COMMIT comes from the build
# argument (D2): build only from a clean tree. No provider key is set in any layer.
ARG BASE_IMAGE=python:3.14.11-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG CODE_COMMIT
ENV BASE_IMAGE_DIGEST=${BASE_IMAGE} \
    CODE_COMMIT=${CODE_COMMIT} \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --require-hashes --no-deps --only-binary=:all: -r /app/requirements.txt && python -m pip check

# Only the scripts the endpoint imports, by name (test 71 holds this list to the import closure).
COPY scripts/embeddings.py scripts/endpoint_app.py scripts/endpoint_guard.py \
     scripts/endpoint_log.py scripts/endpoint_ranking.py scripts/endpoint_startup.py scripts/endpoint_versions.py \
     scripts/pool_candidates.py /app/scripts/
RUN python -c "import sys; sys.path.insert(0, '/app/scripts'); import endpoint_app"

USER 65534:65534
EXPOSE 8000
ENTRYPOINT ["python", "/app/scripts/endpoint_app.py", "--host", "0.0.0.0", "--port", "8000"]
