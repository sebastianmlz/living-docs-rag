"""Respuesta en streaming: primero las fuentes, luego el texto pedazo a pedazo, al final las métricas."""

import json
import logging
import time
from collections.abc import Callable, Iterator

from ldr.generate.abstention import classify
from ldr.generate.llm import LLMClient, LLMUnavailableError, QuotaExhaustedError
from ldr.generate.prompts import NO_ANSWER, SYSTEM_PROMPT, build_user_message
from ldr.retrieve.hit import Hit

logger = logging.getLogger(__name__)

# Mensajes para el usuario, con un `code` estable para que el frontend decida qué mostrar sin parsear
# el texto. Nunca el detalle del error: puede traer datos internos (modelo, cuota, proyecto de Google).
UNAVAILABLE = {
    "code": "unavailable",
    "message": "El modelo no está disponible ahora. Intenta en un momento.",
}
QUOTA_EXHAUSTED = {
    "code": "quota_exhausted",
    "message": "Se alcanzó el límite diario de preguntas de la demo. Vuelve mañana.",
}


def _event(name: str, data: object) -> dict[str, str]:
    """Formato de sse-starlette: cada dict se envía como `event: <name>\\ndata: <json>`."""
    return {"event": name, "data": json.dumps(data, ensure_ascii=False)}


def answer_events(
    llm: LLMClient,
    question: str,
    hits: list[Hit],
    retrieval_ms: float,
    *,
    deadline: float | None = None,
    on_no_answer: Callable[[], None] = lambda: None,
) -> Iterator[dict[str, str]]:
    """`on_no_answer`: se llama si el LLM falla sin que el usuario haya recibido nada de texto.

    Va ANTES del evento `error`: al recibirlo, el cliente puede cerrar y este generador no seguiría.
    """
    yield _event(
        "sources",
        [
            {"id": i, "section": h.section, "url": h.citation_url, "path": h.path}
            for i, h in enumerate(hits, start=1)
        ],
    )

    if not hits:
        # Sin contexto no se llama al LLM: no gasta cuota y no le da la oportunidad de inventar.
        yield _event("delta", {"text": NO_ANSWER})
        yield _event(
            "done", {"retrieval_ms": round(retrieval_ms), "llm_called": False, "not_found": True}
        )
        return

    start = time.perf_counter()
    first_token_ms = None
    usage = None
    cut_reason = None
    parts: list[str] = []
    try:
        for delta in llm.stream(
            SYSTEM_PROMPT, build_user_message(question, hits), deadline=deadline
        ):
            if delta.text:
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - start) * 1000
                parts.append(delta.text)
                yield _event("delta", {"text": delta.text})
            if delta.usage:
                usage = delta.usage
            if delta.cut_reason:
                cut_reason = delta.cut_reason
    except LLMUnavailableError as exc:
        logger.error("ask failed: %s", exc)
        if not "".join(parts).strip():
            on_no_answer()
        yield _event(
            "error", QUOTA_EXHAUSTED if isinstance(exc, QuotaExhaustedError) else UNAVAILABLE
        )
        return

    answer = "".join(parts).strip()
    metrics = {
        "model": llm.model,
        "retrieval_ms": round(retrieval_ms),
        "first_token_ms": round(first_token_ms) if first_token_ms is not None else None,
        "total_ms": round(retrieval_ms + (time.perf_counter() - start) * 1000),
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "llm_called": True,
        # La respuesta es SOLO la frase de "no encontrado". Así el cliente no tiene que compararla.
        "not_found": classify(answer) == "abstained",
    }
    if cut_reason or not answer:
        # Sin esto, una respuesta vacía o a medias terminaba en `done`, como si estuviera completa.
        logger.error("ask incompleta (%s) %s", cut_reason or "sin texto", json.dumps(metrics))
        if not answer:
            on_no_answer()
        yield _event("error", UNAVAILABLE)
        return
    # Una línea por pregunta con latencia y tokens: lo mínimo para saber cuánto cuesta y dónde se va el tiempo.
    logger.info("ask %s", json.dumps(metrics))
    yield _event("done", metrics)
