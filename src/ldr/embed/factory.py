from ldr.config import Settings
from ldr.embed.base import Embedder


def make_embedder(settings: Settings, model: str | None = None) -> Embedder:
    """El embedder que pide la configuración (EMBEDDING_MODEL), o `model` si se pasa.

    - "google/embeddinggemma-300m": local, con fastembed (desarrollo y evals sin gastar cuota).
    - "gemini-embedding-2:768": por API, modelo y dimensión (producción: no ocupa RAM).

    Los imports van adentro: la API en producción no debe cargar fastembed ni onnxruntime si no los usa.
    """
    name = model or settings.embedding_model
    if name.startswith("gemini-"):
        from ldr.embed.gemini_impl import GeminiEmbedder

        if settings.gemini_api_key is None:
            raise ValueError(f"{name} necesita GEMINI_API_KEY en .env")
        base, _, dim = name.partition(":")
        return GeminiEmbedder(settings.gemini_api_key.get_secret_value(), base, int(dim or 768))

    from ldr.embed.fastembed_impl import FastembedEmbedder

    return FastembedEmbedder(name, settings.models_dir)
