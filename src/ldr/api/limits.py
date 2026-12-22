"""Límite de preguntas por visitante y por día para POST /ask.

Cada pregunta gasta cuota de Gemini (1 embedding + 1 respuesta), y el free tier da ~20 respuestas al
día para TODA la API. El límite reparte esa cuota: nadie puede gastarla entera.
"""

import datetime
import hashlib
import ipaddress
from dataclasses import dataclass

import psycopg
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

# El "día" es el de Gemini: su cuota se renueva a medianoche, hora del Pacífico. Se calcula en Postgres
# para no depender de la base de zonas horarias de Python (en Windows hace falta instalar tzdata).
_RECORD = """
INSERT INTO ask_usage (client, day, count)
VALUES (%s, (now() AT TIME ZONE 'America/Los_Angeles')::date, 1)
ON CONFLICT (client, day) DO UPDATE SET count = ask_usage.count + 1
RETURNING count, day,
    -- segundos hasta la medianoche del Pacífico: el Retry-After de la respuesta 429
    ceil(extract(epoch FROM
        ((now() AT TIME ZONE 'America/Los_Angeles')::date + 1)
        - (now() AT TIME ZONE 'America/Los_Angeles')
    ))::int
"""

# Solo se necesita el día en curso: lo anterior se borra para no guardar más de lo necesario.
_PURGE = """
DELETE FROM ask_usage WHERE day < (now() AT TIME ZONE 'America/Los_Angeles')::date - 1
"""


@dataclass(frozen=True)
class Usage:
    client: str  # quién preguntó (ver `client_key`)
    count: int  # preguntas de este visitante hoy, contando la actual
    day: datetime.date  # el día (de Gemini) en que se contó: la devolución va a ese mismo día
    retry_after_s: int  # segundos hasta que se renueva el límite


def client_ip(request: Request, header: str | None) -> str:
    """La IP del visitante.

    Detrás de un proxy (Render, con Cloudflare delante), `request.client.host` es la IP del proxy, y la
    del visitante viene en un header. Se lee SOLO el header configurado: `X-Forwarded-For` lo puede
    escribir el propio cliente, y Render no lo limpia (solo agrega al final), así que confiar en él
    permitiría saltarse el límite inventando una IP distinta en cada pregunta.
    """
    if header and (value := request.headers.get(header)):
        return value.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def client_key(ip: str, salt: str) -> str:
    """Hash con sal de la IP. En IPv6 cuenta la red /64, no la dirección.

    A un usuario de IPv6 normalmente le asignan una red /64 entera: con la dirección completa, podría
    cambiarla en cada pregunta. Sin sal, el hash de una IPv4 se revierte probando las 4 mil millones.
    """
    try:
        addr = ipaddress.ip_address(ip)
        if addr.version == 6:
            ip = str(ipaddress.ip_network(f"{ip}/64", strict=False))
    except ValueError:
        pass  # no es una IP (p. ej. "testclient" en los tests): se usa tal cual
    return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()


def record_ask(conn: psycopg.Connection, client: str) -> Usage:
    """Suma una pregunta al visitante y devuelve cuántas lleva hoy.

    El INSERT ... ON CONFLICT es atómico: diez preguntas en paralelo del mismo visitante cuentan diez,
    no una. Se cuenta ANTES de buscar, porque la búsqueda ya gasta cuota (el embedding de la pregunta).
    """
    with conn.transaction():
        row = conn.execute(_RECORD, (client,)).fetchone()
        conn.execute(_PURGE)
    if row is None:  # no pasa: INSERT ... RETURNING siempre devuelve la fila
        raise RuntimeError("ask_usage no devolvió la fila")
    return Usage(client=client, count=row[0], day=row[1], retry_after_s=row[2])


def refund_ask(conn: psycopg.Connection, usage: Usage) -> None:
    """Devuelve una pregunta que no pudimos responder: el visitante no paga por nuestras fallas."""
    with conn.transaction():
        conn.execute(
            "UPDATE ask_usage SET count = count - 1 WHERE client = %s AND day = %s AND count > 0",
            (usage.client, usage.day),
        )


class BodySizeLimit:
    """Rechaza los POST con cuerpo de más de `max_bytes` ANTES de leerlo.

    FastAPI lee y parsea el JSON entero antes de validar que la pregunta tenga como máximo 1000
    caracteres: sin esto, un cuerpo de cientos de MB llenaría los 512 MB del plan gratis de Render.
    Middleware ASGI puro (no BaseHTTPMiddleware), para no meterse en el streaming de /ask.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "POST":
            length = dict(scope["headers"]).get(b"content-length")
            # Sin Content-Length (cuerpo "chunked") no se sabe el tamaño sin leerlo: se rechaza. Los
            # navegadores siempre lo mandan cuando el cuerpo es un string.
            if length is None:
                detail = {"code": "length_required", "message": "Falta el header Content-Length."}
                await JSONResponse({"detail": detail}, status_code=411)(scope, receive, send)
                return
            if not length.isdigit() or int(length) > self.max_bytes:
                detail = {"code": "body_too_large", "message": "El request es demasiado grande."}
                await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
                return
        await self.app(scope, receive, send)
