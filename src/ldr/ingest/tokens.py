"""Con qué se miden los chunks: un tokenizer FIJO, el mismo para cualquier modelo de embeddings.

Antes se medían con el tokenizer del embedder. Al agregar un segundo modelo (Gemini por API) eso
hubiera cortado los documentos distinto según el modelo, y la base guarda los chunks por estrategia,
no por modelo: los vectores de un modelo hubieran borrado los del otro, y comparar los dos con los
evals no sería justo (cambiarían dos cosas a la vez: el modelo y los textos).

Se usa el tokenizer de embeddinggemma porque con él se midió todo hasta ahora: los chunks no cambian.
Solo se descargan sus archivos de texto (unos MB), no el modelo ONNX.
"""

from pathlib import Path

from ldr.ingest.chunkers import TokenCounter

TOKENIZER_REPO = "onnx-community/embeddinggemma-300m-ONNX"  # el mismo que descarga fastembed
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config.json",
]


def chunk_token_counter(cache_dir: Path) -> TokenCounter:
    from fastembed.common.preprocessor_utils import load_tokenizer
    from huggingface_hub import snapshot_download

    model_dir = Path(
        snapshot_download(TOKENIZER_REPO, allow_patterns=TOKENIZER_FILES, cache_dir=cache_dir)
    )
    # La misma función con la que fastembed arma el tokenizer (truncado y tokens especiales
    # incluidos): así cuenta exactamente igual que cuando los chunks se midieron con el modelo.
    tokenizer, _ = load_tokenizer(model_dir)
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
