# syntax=docker/dockerfile:1
# Imagen de producción de la API. Dos etapas: en la primera se instalan las dependencias con uv; la
# segunda copia solo el resultado, sin uv ni cachés, y corre con un usuario sin privilegios.

ARG PYTHON_VERSION=3.12

# ---------- 1. build ----------
FROM python:${PYTHON_VERSION}-slim-trixie AS build

# uv fijado a la misma versión que se usa en local, copiado desde su imagen oficial.
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /bin/uv

# Bytecode compilado al instalar (arranque más rápido), copiar y no enlazar desde la caché (que no
# llega a la imagen final), y usar el Python de la imagen en vez de descargar otro.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Primero solo las dependencias: esta capa se reutiliza mientras uv.lock no cambie, aunque cambie el
# código. --no-default-groups deja afuera dev (pytest, ruff...) y local (fastembed, ~0.5 GB).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-default-groups --no-install-project

# Después el proyecto.
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups

# ---------- 2. runtime ----------
# El CI no cachea esta etapa (no-cache-filters en ci.yml): si no, el `apt-get upgrade` de abajo quedaría
# congelado en la caché y los parches nuevos de Debian no llegarían a la imagen.
FROM python:${PYTHON_VERSION}-slim-trixie AS runtime

# Parches de seguridad de Debian: la imagen oficial de Python se reconstruye cada tanto, y entre medio
# Debian publica arreglos (Trivy encontró uno en libzstd1 que la última imagen base aún no traía).
# Sin pip: la app no lo usa, y es una herramienta menos para quien lograra entrar al contenedor.
# Usuario sin privilegios: si alguien lograra ejecutar código en el contenedor, no sería root.
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall -y pip \
    && groupadd --system app \
    && useradd --system --gid app --no-create-home app

WORKDIR /app
# El código queda de solo lectura para el usuario que corre la app (dueño: root).
COPY --from=build /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    # Los logs salen en el momento, sin buffer: si el proceso muere, no se pierden.
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Esta imagen no trae el modelo local (grupo "local"): solo puede usar embeddings por API.
    EMBEDDING_MODEL=gemini-embedding-2:768 \
    RERANK_ENABLED=false

# El commit del que salió la imagen: /health lo devuelve, y el deploy espera a verlo para saber que
# producción ya corre la versión nueva.
ARG GIT_SHA=dev
ENV APP_VERSION=${GIT_SHA}

USER app
EXPOSE 8000

# Render (y otras plataformas) dicen en $PORT dónde escuchar. `exec` hace que uvicorn sea el proceso
# 1 y reciba las señales de apagado: termina los requests en curso en vez de cortarlos.
CMD ["sh", "-c", "exec uvicorn ldr.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
