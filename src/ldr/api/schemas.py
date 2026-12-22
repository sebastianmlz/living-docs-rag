"""Lo que POST /ask documenta en OpenAPI: FastAPI no puede deducirlo de un stream ni de los middlewares."""

from typing import Any, Literal

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: Literal[
        "rerank_disabled",
        "length_required",
        "body_too_large",
        "rate_limited",
        "quota_exhausted",
        "unavailable",
        "not_configured",
    ]
    message: str


class ErrorResponse(BaseModel):
    """Los errores de /ask antes de empezar el stream. `code` es estable; `message` puede cambiar."""

    detail: ErrorDetail


_STREAM_EXAMPLE = """\
event: sources
data: [{"id": 1, "section": "Query Parameters > Optional parameters", \
"url": "https://fastapi.tiangolo.com/tutorial/query-params/#optional-parameters", \
"path": "tutorial/query-params.md"}]

event: delta
data: {"text": "Declare it with a default value of `None` [1]."}

event: done
data: {"model": "gemini-3.6-flash", "retrieval_ms": 480, "first_token_ms": 1900, "total_ms": 3100, \
"input_tokens": 1757, "output_tokens": 382, "llm_called": true, "not_found": false}

"""

_STREAM_DESCRIPTION = """\
Un stream de Server-Sent Events. Cada evento lleva un JSON en `data`:

- `sources`: siempre el primero. Lista de fuentes con `id` (el número de las citas `[n]`), `section`, \
`url` y `path`.
- `delta`: cero o más. `text` es el siguiente pedazo de la respuesta, en Markdown.
- `done`: el último si todo salió bien. `not_found` dice si la documentación no tenía la respuesta, y \
`llm_called` si se llamó al modelo; si no se llamó, solo viene además `retrieval_ms`.
- `error`: el último si algo falló después de empezar, en lugar de `done`. Trae `code` (`unavailable` o \
`quota_exhausted`) y `message`. El texto ya recibido puede estar incompleto.

Las líneas que empiezan con `:` son pings para mantener viva la conexión: se ignoran.
"""

ASK_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "description": _STREAM_DESCRIPTION,
        "content": {
            "text/event-stream": {"schema": {"type": "string"}, "example": _STREAM_EXAMPLE}
        },
    },
    400: {
        "model": ErrorResponse,
        "description": "`rerank_disabled`: este servidor no tiene reranker.",
    },
    411: {"model": ErrorResponse, "description": "`length_required`: falta `Content-Length`."},
    413: {"model": ErrorResponse, "description": "`body_too_large`: el cuerpo pasa de 16 KB."},
    429: {
        "model": ErrorResponse,
        "description": "`rate_limited`: el visitante llegó a su límite diario.",
        "headers": {
            "Retry-After": {
                "description": "Segundos hasta que se renueva el límite.",
                "schema": {"type": "integer"},
            }
        },
    },
    503: {
        "model": ErrorResponse,
        "description": (
            "`unavailable`: la base o la búsqueda no responden. `quota_exhausted`: se acabó la cuota "
            "diaria de la demo. `not_configured`: el servidor no tiene un modelo."
        ),
    },
}
