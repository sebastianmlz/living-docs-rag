"""Comparar textos sin que importe el formato."""

import re

_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")  # [texto](url) -> texto
_FORMATTING = re.compile(r"[*`]")  # negritas, cursivas y código en línea
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lo que se compara al buscar un fragmento dentro de un chunk.

    El LLM que genera el golden set copia el texto "como se lee": suele quitar los ** de una negrita o
    los ` de un nombre de código, y los saltos de línea no le importan. Si se comparara byte a byte,
    un fragmento bien copiado fallaría por formato. Ojo: el _ NO se quita, en código significa algo
    (response_model).
    """
    text = _LINK.sub(r"\1", text)
    text = _FORMATTING.sub("", text)
    return _SPACES.sub(" ", text).strip().casefold()
