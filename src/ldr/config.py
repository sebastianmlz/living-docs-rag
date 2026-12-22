import os
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuración leída de variables de entorno o de .env (las variables de entorno ganan)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://ldr:ldr@localhost:5433/ldr"
    # SecretStr evita que la key aparezca en logs o en un print(settings).
    gemini_api_key: SecretStr | None = None

    # Recomendados por Google para proyectos nuevos (ai.google.dev/gemini-api/docs/models, oct-2026).
    # gemini-3.8-flash es el recomendado, pero el 2026-10-29 daba 504/timeout en el free tier: 3.6 es la
    # generación anterior estable. Se cambia con GEMINI_MODEL en .env.
    gemini_model: str = "gemini-3.6-flash"  # responde
    # Tareas auxiliares: juez de los evals, reescritura de consultas.
    gemini_fast_model: str = "gemini-3.5-flash-lite"

    # Orígenes que pueden llamar a la API desde un navegador (el frontend Next.js). En .env va como JSON:
    # CORS_ORIGINS='["https://mi-front.vercel.app"]'.
    cors_origins: list[str] = ["http://localhost:3000"]
    # Además, los que calcen COMPLETOS con este regex: las URLs de preview de Vercel cambian en cada
    # deploy. Tiene que ser específico (proyecto + equipo): ".*\.vercel\.app" dejaría pasar la app de
    # cualquiera en Vercel.
    cors_origin_regex: str | None = None

    # Límite de POST /ask por visitante y por día (el de Gemini: medianoche del Pacífico). 0 = sin límite.
    ask_daily_limit: int = 5
    # Segundos desde que llega la pregunta hasta el primer texto de la respuesta, contando la búsqueda y
    # los reintentos. Sin esto, con Gemini caído el usuario esperaba más de 80 s para ver un error.
    ask_first_text_timeout_s: float = 45.0
    # Header con la IP real del visitante cuando hay un proxy delante. En Vercel:
    # x-vercel-forwarded-for. Vacío: la IP de la conexión (desarrollo local). Nunca X-Forwarded-For: el
    # cliente lo puede falsificar.
    client_ip_header: str | None = None
    # Sal del hash de las IPs en la tabla ask_usage. En producción, un valor largo y aleatorio:
    # con CLIENT_IP_HEADER y límite diario, la API no arranca sin ella.
    client_hash_salt: SecretStr = SecretStr("")

    corpus_dir: Path = Path("data/fastapi")
    # Local (fastembed) o por API: "gemini-embedding-2:768" (modelo:dimensión). En producción va el de
    # API: el local ocupa ~590 MB de RAM y no viene en la imagen (ver ldr.embed.factory).
    embedding_model: str = "google/embeddinggemma-300m"
    # Por defecto fastembed usa %TEMP%, que Windows puede limpiar solo (y habría que bajar 1.2 GB otra vez).
    models_dir: Path = Path(".cache/models")
    # Cross-encoder multilingüe cuantizado a int8 (~0.57 GB): reordena los candidatos de la búsqueda.
    reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    # En producción, false: el reranker usó ~4 GB de RAM en los evals y no mejoró el recall. Si
    # quedara habilitado, un request con rerank=true podría tumbar el servidor.
    rerank_enabled: bool = True
    warmup_models: bool = True
    # Commit desplegado (VERCEL_GIT_COMMIT_SHA en Vercel, o APP_VERSION si se define).
    # /health lo devuelve: así el deploy puede comprobar que producción ya corre la versión nueva.
    app_version: str = "dev"

    @model_validator(mode="after")
    def _fallback_vercel_sha(self) -> "Settings":
        # El Dockerfile deja APP_VERSION=dev por defecto si no se pasa GIT_SHA en build;
        # en Vercel Container Runtime el commit llega en VERCEL_GIT_COMMIT_SHA en runtime.
        if self.app_version == "dev" and (sha := os.getenv("VERCEL_GIT_COMMIT_SHA")):
            self.app_version = sha
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
