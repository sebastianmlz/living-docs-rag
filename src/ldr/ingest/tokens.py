"""Con qué se miden los chunks: un tokenizer FIJO, el mismo para cualquier modelo de embeddings.

Antes se medían con el tokenizer del embedder. Al agregar un segundo modelo (Gemini por API) eso
hubiera cortado los documentos distinto según el modelo, y la base guarda los chunks por estrategia,
no por modelo: los vectores de un modelo hubieran borrado los del otro, y comparar los dos con los
evals no sería justo (cambiarían dos cosas a la vez: el modelo y los textos).

Se usa el tokenizer de embeddinggemma porque con él se midió todo hasta ahora: los chunks no cambian.
Solo se descarga su tokenizer.json (unos MB), no el modelo ONNX, y se lee con `tokenizers`: así la
ingesta con embeddings por API no necesita fastembed ni onnxruntime (~0.5 GB).
"""

from pathlib import Path

from ldr.ingest.chunkers import TokenCounter

TOKENIZER_REPO = "onnx-community/embeddinggemma-300m-ONNX"  # el mismo que descarga fastembed
# Un commit fijo: si el archivo cambiara, los chunks se cortarían distinto y habría que embeber todo.
TOKENIZER_REVISION = "5090578d9565bb06545b4552f76e6bc2c93e4a66"


def chunk_token_counter(cache_dir: Path) -> TokenCounter:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(
        TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REVISION, cache_dir=cache_dir
    )
    tokenizer = Tokenizer.from_file(path)
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
