from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Delta:
    """Un pedazo de la respuesta en streaming. El último trae `usage` (los tokens que se cobran)."""

    text: str = ""
    usage: Usage | None = None
    # Por qué el proveedor cortó la respuesta antes de su final normal (límite de tokens, filtros...).
    # None: terminó bien, o no dijo nada.
    cut_reason: str | None = None


class LLMUnavailableError(Exception):
    """El proveedor no respondió después de los reintentos (límite de cuota, caída, key inválida)."""


class QuotaExhaustedError(LLMUnavailableError):
    """Se acabó la cuota del DÍA: no vuelve en un momento sino al renovarse (medianoche del Pacífico).

    Es un caso aparte para poder decírselo así al usuario, en vez de "intenta en un momento".
    """


class LLMClient(Protocol):
    """Lo que la app necesita de un LLM. Gemini hoy; cambiar de proveedor es otra clase con este método.

    `deadline` (de `time.monotonic()`): hasta cuándo esperar el PRIMER texto, contando los reintentos.
    Una respuesta que ya empezó no se corta. None: solo los límites de cada intento.
    """

    model: str

    def stream(
        self, system: str, user: str, *, deadline: float | None = None
    ) -> Iterator[Delta]: ...
