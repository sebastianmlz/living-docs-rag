import logging
import random
import time
from collections.abc import Callable, Iterator

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from ldr.generate.llm import Delta, LLMUnavailableError, QuotaExhaustedError, Usage

logger = logging.getLogger(__name__)

# Conservamos la API del SDK 2 porque algunos modelos solo están en beta. El paso a v1 se prueba aparte.
GEMINI_API_VERSION = "v1beta"

# 429 = te pasaste del límite de requests (muy común en el free tier); 500/503/504 = el servicio falló,
# está saturado o no alcanzó a responder. Los demás (400 request mal armado, 403 key inválida) no se
# arreglan reintentando.
RETRYABLE = {429, 500, 503, 504}

# Con menos tiempo que esto no se empieza otro intento: el primer texto puede tardar más de 10 s, así
# que casi seguro fallaría igual y solo haría esperar más al usuario.
MIN_ATTEMPT_S = 10.0

# Cómo termina una respuesta completa. Cualquier otro motivo (MAX_TOKENS, SAFETY, RECITATION...) significa
# que Gemini la cortó. None: el stream terminó sin decir el motivo.
NORMAL_FINISH = (None, types.FinishReason.STOP, types.FinishReason.FINISH_REASON_UNSPECIFIED)


def _quota(exc: errors.APIError) -> tuple[str | None, str | None]:
    """(cuota violada, espera sugerida) que Gemini manda en el detalle de un 429.

    Ejemplo: ("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "32023s").
    """
    error = exc.details.get("error", {}) if isinstance(exc.details, dict) else {}
    details = error.get("details") or []
    quota = next(
        (v["quotaId"] for d in details for v in d.get("violations", []) if v.get("quotaId")), None
    )
    delay = next((d["retryDelay"] for d in details if d.get("retryDelay")), None)
    return quota, delay


def _failure(exc: Exception) -> tuple[bool, str]:
    """(¿vale la pena reintentar?, descripción corta) de un error de Gemini."""
    if isinstance(exc, errors.APIError):
        reason = f"{exc.code} {exc.status}"
        quota, delay = _quota(exc) if exc.code == 429 else (None, None)
        if quota:
            reason += f" ({quota})"
        if quota and "PerDay" in quota:
            # La cuota del DÍA no se recupera en segundos: reintentar solo hace esperar al usuario.
            if delay and delay.endswith("s"):
                reason += f": cuota diaria agotada, se renueva en ~{float(delay[:-1]) / 3600:.0f} h"
            return False, reason
        return exc.code in RETRYABLE, reason
    if isinstance(exc, httpx2.TimeoutException):
        return True, "timeout"
    if isinstance(exc, httpx2.TransportError):
        return True, f"network error ({type(exc).__name__})"
    raise exc


def _daily_quota(exc: Exception) -> bool:
    """¿Es un 429 por la cuota del DÍA? (y no por la del minuto, que se recupera sola)."""
    if not isinstance(exc, errors.APIError) or exc.code != 429:
        return False
    quota, _delay = _quota(exc)
    return bool(quota and "PerDay" in quota)


def _unavailable(message: str, exc: Exception) -> LLMUnavailableError:
    """El error que ve la app: QuotaExhaustedError si se acabó la cuota del día, si no el genérico."""
    error = QuotaExhaustedError if _daily_quota(exc) else LLMUnavailableError
    return error(message)


def http_options(timeout_s: float, server_timeout_s: float) -> types.HttpOptions:
    """Dos plazos distintos, que el SDK junta en uno si no se le dice otra cosa.

    - `timeout_s`: lo que httpx2 espera por cada paso (conectar, cada pedazo que llega). Sin él, un
      modelo que no responde deja el request colgado para siempre.
    - `server_timeout_s`: lo que Gemini tiene para la respuesta COMPLETA. El SDK lo manda en el
      header X-Server-Timeout y, si falta, usa `timeout_s`: con 30 s, Gemini cortaba con
      504 DEADLINE_EXCEEDED toda respuesta que tardara más, aunque siguiera llegando texto
      (en los evals, 12 de 60 respuestas pasaron los 30 s; en producción se vio el 2026-12-16).
    """
    return types.HttpOptions(
        api_version=GEMINI_API_VERSION,
        timeout=int(timeout_s * 1000),
        headers={"X-Server-Timeout": str(int(server_timeout_s))},
    )


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout_s: float = 30.0,
        server_timeout_s: float = 120.0,
        max_attempts: int = 3,
        base_delay: float = 1.0,
    ) -> None:
        self.model = model
        self._client = genai.Client(
            api_key=api_key, http_options=http_options(timeout_s, server_timeout_s)
        )
        self._timeout_s = timeout_s
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._config = types.GenerateContentConfig(
            temperature=0.2,  # baja: queremos fidelidad a las fuentes, no creatividad
            # Los modelos 3.x "piensan" antes de responder. Para responder con contexto ya dado basta
            # poco razonamiento, y cada token pensado suma latencia y cuota.
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        )

    def close(self) -> None:
        self._client.close()

    def stream(self, system: str, user: str, *, deadline: float | None = None) -> Iterator[Delta]:
        config = self._config.model_copy(update={"system_instruction": system})
        chunks = self._open_stream(user, config, deadline)
        usage = None
        finish = None
        started = False
        try:
            for chunk in chunks:
                if chunk.usage_metadata:
                    usage = chunk.usage_metadata
                if chunk.candidates and chunk.candidates[0].finish_reason:
                    finish = chunk.candidates[0].finish_reason
                if chunk.text:
                    started = True
                    yield Delta(text=chunk.text)
                elif not started and deadline is not None and time.monotonic() > deadline:
                    raise LLMUnavailableError(f"Gemini ({self.model}): sin texto a tiempo")
        except (errors.APIError, httpx2.TransportError) as exc:
            # A mitad de la respuesta ya no se puede reintentar: el usuario ya vio una parte.
            raise _unavailable(f"Gemini cortó la respuesta: {_failure(exc)[1]}", exc) from exc
        cut_reason = None if finish in NORMAL_FINISH else finish.value
        if usage or cut_reason:
            yield Delta(
                usage=Usage(usage.prompt_token_count or 0, usage.candidates_token_count or 0)
                if usage
                else None,
                cut_reason=cut_reason,
            )

    def generate_json[T: BaseModel](
        self, system: str, user: str, schema: type[T], *, temperature: float = 0.2
    ) -> T:
        """Respuesta completa (sin streaming) obligada a cumplir `schema`: Gemini devuelve JSON válido
        para ese modelo de Pydantic y aquí se valida. Lo usan tareas internas, como generar los evals.
        """
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )

        def call() -> T:
            response = self._client.models.generate_content(
                model=self.model, contents=user, config=config
            )
            return schema.model_validate_json(response.text or "")

        return self._with_retries(call)

    def _open_stream(
        self, user: str, config: types.GenerateContentConfig, deadline: float | None
    ) -> Iterator[types.GenerateContentResponse]:
        """El error, si ocurre, llega al pedir el PRIMER pedazo: por eso se reintenta hasta obtenerlo."""

        def call() -> Iterator[types.GenerateContentResponse]:
            stream = self._client.models.generate_content_stream(
                model=self.model,
                contents=user,
                config=config.model_copy(
                    update={"http_options": attempt_options(self._timeout_s, deadline)}
                ),
            )
            try:
                first = next(stream)
            except StopIteration:
                return iter(())
            return _prepend(first, stream)

        return self._with_retries(call, deadline)

    def _with_retries[T](self, call: Callable[[], T], deadline: float | None = None) -> T:
        return with_retries(
            call,
            model=self.model,
            max_attempts=self._max_attempts,
            base_delay=self._base_delay,
            deadline=deadline,
        )


def attempt_options(timeout_s: float, deadline: float | None) -> types.HttpOptions | None:
    """La espera de UN intento: la normal, o lo que quede hasta `deadline` si es menos.

    Se combina con las opciones del cliente, así que el X-Server-Timeout de `http_options` se conserva.
    """
    if deadline is None:
        return None
    remaining = max(deadline - time.monotonic(), 0.001)  # 0 significaría "sin límite"
    return types.HttpOptions(timeout=max(int(min(timeout_s, remaining) * 1000), 1))


def with_retries[T](
    call: Callable[[], T],
    *,
    model: str,
    max_attempts: int,
    base_delay: float,
    deadline: float | None = None,
) -> T:
    """Reintenta con backoff exponencial con jitter: 1 s, 2 s, ... (± azar).

    El jitter evita que muchos clientes que fallaron a la vez reintenten todos en el mismo instante.
    La usan el cliente del LLM y el de embeddings: los errores de Gemini son los mismos.
    Con `deadline`, no empieza un intento si quedan menos de MIN_ATTEMPT_S.
    """

    def no_time(wait: float = 0) -> bool:
        return deadline is not None and time.monotonic() + wait + MIN_ATTEMPT_S > deadline

    if no_time():
        raise LLMUnavailableError(f"Gemini ({model}): no queda tiempo para preguntarle")
    for attempt in range(1, max_attempts + 1):
        try:
            return call()
        except (errors.APIError, httpx2.TransportError) as exc:
            retryable, reason = _failure(exc)
            delay = base_delay * 2 ** (attempt - 1) * random.uniform(0.75, 1.25)  # noqa: S311
            if not retryable or attempt == max_attempts or no_time(delay):
                raise _unavailable(f"Gemini no respondió ({model}): {reason}", exc) from exc
            logger.warning("gemini %s, reintento %d en %.1fs", reason, attempt, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


def _prepend(first, rest):
    yield first
    yield from rest
