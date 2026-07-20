# chat-memory app image.
# All dependencies ship pre-built linux wheels (asyncpg, tiktoken, etc.), so a slim base
# works without a compiler.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Non-root user for runtime.
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

# Install the package first (better layer caching when code changes but deps don't).
COPY --chown=appuser:appuser pyproject.toml README.md ./
COPY --chown=appuser:appuser src ./src
RUN pip install .            # build isolation fetches setuptools/wheel; installs into site-packages

# Runtime assets (migrations + raw schema).
COPY --chown=appuser:appuser alembic.ini ./
COPY --chown=appuser:appuser alembic ./alembic
COPY --chown=appuser:appuser sql ./sql

USER appuser
EXPOSE 8000

# NOTE: .env is intentionally NOT copied. Provide config via compose environment / env_file.
CMD ["uvicorn", "chat_memory.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=15s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=3).status==200 else 1)"
