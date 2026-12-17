"""Detección simple y determinista de idioma (español vs. inglés) para preguntas sobre FastAPI.

El system prompt está en español; cuando el modelo decide solo en qué idioma responder, a veces
contesta en español a preguntas cortas o informales en inglés. Decidirlo antes en código permite
darle una orden explícita sin sumar dependencias externas.
"""

import re
from typing import Literal

_TOKEN_RE = re.compile(r"\w+")
_SPANISH_PUNCT = frozenset("¿¡")
_SPANISH_LETTERS = frozenset("ñáéíóúü")

# Palabras funcionales y de pregunta frecuentes en cada idioma (sin tildes ni solapamientos entre
# ambos conjuntos; por ejemplo, se excluye "a" porque es común tanto en español como en inglés).
_ES_WORDS = frozenset(
    [
        "al",
        "como",
        "con",
        "cual",
        "cuales",
        "cuando",
        "de",
        "debe",
        "deben",
        "debes",
        "debo",
        "del",
        "desde",
        "donde",
        "el",
        "en",
        "entre",
        "es",
        "esa",
        "ese",
        "eso",
        "esta",
        "estan",
        "estar",
        "estas",
        "este",
        "esto",
        "estos",
        "funciona",
        "hace",
        "hacer",
        "hago",
        "hasta",
        "hay",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "mi",
        "mis",
        "necesito",
        "ni",
        "ocurre",
        "para",
        "pero",
        "por",
        "porque",
        "puede",
        "pueden",
        "puedes",
        "puedo",
        "que",
        "quien",
        "quienes",
        "quiero",
        "se",
        "ser",
        "si",
        "sin",
        "sirve",
        "sobre",
        "son",
        "su",
        "sus",
        "tengo",
        "tiene",
        "tienen",
        "tu",
        "tus",
        "un",
        "una",
        "unas",
        "unos",
        "usa",
        "usar",
        "uso",
    ]
)

_EN_WORDS = frozenset(
    [
        "about",
        "add",
        "after",
        "an",
        "and",
        "are",
        "at",
        "be",
        "been",
        "before",
        "between",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "learn",
        "make",
        "must",
        "my",
        "need",
        "not",
        "of",
        "on",
        "or",
        "our",
        "should",
        "that",
        "the",
        "their",
        "these",
        "they",
        "this",
        "those",
        "to",
        "use",
        "using",
        "want",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "without",
        "work",
        "works",
        "would",
        "you",
        "your",
    ]
)


def _is_code_token(token: str) -> bool:
    # Identificadores de código (response_model, FastAPI, APIRouter, OAuth2, JWT, GET): no aportan
    # señal de idioma. Se permite una sola mayúscula inicial para no descartar inicio de oración.
    return "_" in token or any(ch.isupper() for ch in token[1:])


def detect_language(text: str) -> Literal["es", "en"] | None:
    """Devuelve 'es', 'en' o None si no hay señal suficiente (o hay empate)."""
    # Los signos de apertura ¿ y ¡ son exclusivos del español incluso si el resto es solo código.
    es = int(any(ch in _SPANISH_PUNCT for ch in text))
    en = 0

    for token in _TOKEN_RE.findall(text):
        if _is_code_token(token):
            continue
        word = token.lower()
        if any(ch in _SPANISH_LETTERS for ch in word) or word in _ES_WORDS:
            es += 1
        elif word in _EN_WORDS:
            en += 1

    if es == en:
        return None
    return "es" if es > en else "en"
