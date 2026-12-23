"""Carga incremental: solo se reprocesa lo que cambió, y se reutilizan los vectores de los chunks idénticos.

Dos pasos:
1. Documentos: los nuevos o cambiados se vuelven a cortar en chunks. Los vectores de TODOS los modelos
   se conservan para los chunks cuyo texto no cambió (por hash), no solo los del modelo de esta corrida.
   Los que faltan se calculan ANTES de tocar la base, y la página se reemplaza en una transacción: la
   búsqueda ve la versión anterior completa o la nueva completa, nunca una página a medias.
2. Backfill: se embeben los chunks de páginas sin cambios a los que les falta el vector de ESTE
   modelo, que es el caso de agregar un modelo o una estrategia.

Si la corrida se corta, las páginas ya procesadas quedan al día y las demás siguen con su versión
anterior; la próxima corrida continúa desde ahí.
"""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import psycopg

from ldr.embed.base import Embedder
from ldr.ingest.chunkers import STRATEGIES, Chunk, TokenCounter
from ldr.ingest.loader import Document, IncompleteCorpusError, check_examples

# Hasta qué parte de las páginas indexadas puede desaparecer en una corrida. En un mes de cambios de
# FastAPI (nov-dic 2026) desaparecieron 2 de 157: más de un 10 % casi seguro es un clon incompleto.
MAX_DELETED_SHARE = 0.10


class EmbedLimitError(Exception):
    """La ingesta necesita embeber más textos de los permitidos: se corta antes de escribir nada."""


@dataclass(frozen=True)
class NewChunk:
    strategy: str
    title: str  # con qué contexto se embebe: la ruta de títulos, o el título de la página
    chunk_hash: str
    chunk: Chunk


# Lo que hay en la base por ruta: (id, hash del contenido, ¿marcada como borrada?)
KnownPages = dict[str, tuple[int, str, bool]]


@dataclass
class IngestPlan:
    """Qué haría una ingesta, sin hacerla."""

    new: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0
    to_embed: int = 0  # textos distintos que se mandarían al modelo


@dataclass
class IngestStats:
    new: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    chunks: int = 0
    embedded: int = 0  # vectores calculados
    reused: int = 0  # vectores copiados de un chunk idéntico anterior


def ingest(
    conn: psycopg.Connection,
    documents: list[Document],
    embedder: Embedder,
    strategies: list[str],
    *,
    count_tokens: TokenCounter,
    source: str = "fastapi-docs",
    prune: bool = True,
    force: bool = False,
    allow_mass_delete: bool = False,
    embed_strategies: list[str] | None = None,
    max_embeds: int | None = None,
    batch_size: int = 64,
) -> IngestStats:
    """`count_tokens`: con qué se miden los chunks (ver ldr.ingest.tokens; no depende del modelo).
    `prune`: marcar como borrados los documentos que ya no están (solo si `documents` es el corpus completo).
    `allow_mass_delete`: aceptar que desaparezca más de MAX_DELETED_SHARE de las páginas; sin esto,
    lanza IncompleteCorpusError antes de tocar la base.
    Si faltan ejemplos de código (ver check_examples), también se corta antes de tocar la base.
    `force`: reprocesar aunque el hash no haya cambiado (p. ej. al agregar una estrategia).
    `embed_strategies`: de qué estrategias embeber los chunks (por defecto, las mismas `strategies`).
    Los documentos siempre se cortan en todas las `strategies`: si un documento cambió y solo se
    cortara una, las otras quedarían desactualizadas para siempre (su hash ya figuraría como al día).
    `max_embeds`: cuántos textos se pueden embeber; si hacen falta más, lanza EmbedLimitError antes
    de tocar la base. Con Gemini, la ingesta y las preguntas de /ask gastan la misma cuota diaria.
    `batch_size`: chunks por lote en el backfill; cada lote queda guardado apenas se embebe."""
    if max_embeds is not None:
        plan = plan_ingest(
            conn,
            documents,
            embedder.model_name,
            strategies,
            count_tokens=count_tokens,
            source=source,
            prune=prune,
            force=force,
            allow_mass_delete=allow_mass_delete,
            embed_strategies=embed_strategies,
        )
        if plan.to_embed > max_embeds:
            raise EmbedLimitError(
                f"Hay que embeber {plan.to_embed} textos y el límite es {max_embeds}."
            )

    stats = IngestStats()
    known = _known_pages(conn, source)
    gone = _check_corpus(known, documents, prune, allow_mass_delete)

    embed_strategies = embed_strategies or strategies
    fresh: dict[str, np.ndarray] = {}  # hash -> vector calculado en esta corrida
    for doc in documents:
        previous = known.get(doc.path)
        if _is_current(previous, doc) and not force:
            stats.unchanged += 1
            continue
        chunks = _cut(doc, strategies, count_tokens)
        reusable = _stored_vectors(conn, previous[0]) if previous else {}
        # Puede tardar (Gemini) o fallar (cuota): por eso va antes de la transacción.
        _embed_missing(chunks, reusable, embedder, embed_strategies, fresh, stats)
        # Un documento por transacción: si la corrida se corta, lo ya procesado queda guardado.
        with conn.transaction():
            doc_id = _upsert_document(conn, source, doc)
            _replace_chunks(conn, doc_id, chunks, reusable, embedder.model_name, fresh, stats)
        if previous:
            stats.updated += 1
        else:
            stats.new += 1
        print(f"  {'upd' if previous else 'new'} {doc.path}")

    if gone:
        ids = [known[path][0] for path in gone]
        with conn.transaction():
            conn.execute("DELETE FROM chunks WHERE document_id = ANY(%s)", (ids,))
            conn.execute("UPDATE documents SET deleted_at = now() WHERE id = ANY(%s)", (ids,))
        stats.deleted = len(gone)

    stats.embedded += backfill(conn, embedder, embed_strategies, batch_size=batch_size)
    return stats


def plan_ingest(
    conn: psycopg.Connection,
    documents: list[Document],
    model_name: str,
    strategies: list[str],
    *,
    count_tokens: TokenCounter,
    source: str = "fastapi-docs",
    prune: bool = True,
    force: bool = False,
    allow_mass_delete: bool = False,
    embed_strategies: list[str] | None = None,
) -> IngestPlan:
    """Lo que haría `ingest` con los mismos parámetros. Solo lee: no escribe ni llama al modelo.

    Aplica los mismos controles, así que también lanza IncompleteCorpusError.
    """
    embed_strategies = embed_strategies or strategies
    known = _known_pages(conn, source)
    plan = IngestPlan(deleted=_check_corpus(known, documents, prune, allow_mass_delete))
    pending: set[str] = set()
    for doc in documents:
        previous = known.get(doc.path)
        if _is_current(previous, doc) and not force:
            plan.unchanged += 1
            continue
        (plan.updated if previous else plan.new).append(doc.path)
        reusable = _stored_vectors(conn, previous[0]) if previous else {}
        chunks = _cut(doc, strategies, count_tokens)
        pending |= _pending(chunks, reusable, model_name, embed_strategies).keys()

    # Más el backfill: los chunks de las demás páginas que no tienen vector de este modelo.
    replaced = {known[path][0] for path in (*plan.updated, *plan.deleted)}
    for _id, chunk_hash, _title, _content, doc_id in _without_vector(
        conn, model_name, embed_strategies
    ):
        if doc_id not in replaced:
            pending.add(chunk_hash)
    plan.to_embed = len(pending)
    return plan


def _known_pages(conn: psycopg.Connection, source: str) -> KnownPages:
    return {
        path: (doc_id, content_hash, deleted)
        for doc_id, path, content_hash, deleted in conn.execute(
            "SELECT id, path, content_hash, deleted_at IS NOT NULL FROM documents WHERE source = %s",
            (source,),
        )
    }


def _is_current(previous: tuple[int, str, bool] | None, doc: Document) -> bool:
    return previous is not None and previous[1] == doc.content_hash and not previous[2]


def _check_corpus(
    known: KnownPages, documents: list[Document], prune: bool, allow_mass_delete: bool
) -> list[str]:
    """Páginas vigentes que ya no están en el corpus. Lanza IncompleteCorpusError si parece incompleto."""
    check_examples(documents)
    if not prune:
        return []
    present = {doc.path for doc in documents}
    active = [path for path, (_id, _hash, deleted) in known.items() if not deleted]
    gone = [path for path in active if path not in present]
    if len(gone) > len(active) * MAX_DELETED_SHARE and not allow_mass_delete:
        raise IncompleteCorpusError(
            f"Faltan {len(gone)} de las {len(active)} páginas indexadas "
            f"(máximo {MAX_DELETED_SHARE:.0%}). "
            "Si FastAPI de verdad las quitó, vuelve a correr con --allow-mass-delete."
        )
    return gone


def _upsert_document(conn: psycopg.Connection, source: str, doc: Document) -> int:
    # En el SET, `documents.x` es el valor viejo: la versión sube solo si el hash cambió.
    row = conn.execute(
        """
        INSERT INTO documents (source, path, title, url, content_hash)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (source, path) DO UPDATE SET
            title        = EXCLUDED.title,
            url          = EXCLUDED.url,
            version      = documents.version
                           + (documents.content_hash IS DISTINCT FROM EXCLUDED.content_hash)::int,
            content_hash = EXCLUDED.content_hash,
            updated_at   = now(),
            deleted_at   = NULL
        RETURNING id
        """,
        (source, doc.path, doc.title, doc.url, doc.content_hash),
    ).fetchone()
    assert row is not None  # noqa: S101 - RETURNING siempre devuelve la fila
    return row[0]


def _cut(doc: Document, strategies: list[str], count_tokens: TokenCounter) -> list[NewChunk]:
    chunks = []
    for name in strategies:
        for chunk in STRATEGIES[name](doc.text, count_tokens):
            title = " > ".join(chunk.heading_path) or doc.title
            chunk_hash = hashlib.sha256(f"{title}\n{chunk.content}".encode()).hexdigest()
            chunks.append(NewChunk(name, title, chunk_hash, chunk))
    return chunks


def _stored_vectors(conn: psycopg.Connection, doc_id: int) -> dict[str, dict[str, np.ndarray]]:
    """Vectores de los chunks actuales, por hash y por modelo: si un párrafo no cambió, sus vectores
    (de cualquier modelo) tampoco.

    Borrar los chunks borra en cascada TODOS sus vectores, así que hay que leerlos antes; si solo se
    guardaran los de este modelo, ingestar con Gemini borraría los de embeddinggemma de cada
    documento cambiado.
    """
    vectors: dict[str, dict[str, np.ndarray]] = {}
    for chunk_hash, model, embedding in conn.execute(
        """
        SELECT c.chunk_hash, e.model, e.embedding
        FROM chunks c JOIN chunk_embeddings e ON e.chunk_id = c.id
        WHERE c.document_id = %s
        """,
        (doc_id,),
    ):
        vectors.setdefault(chunk_hash, {})[model] = embedding
    return vectors


def _pending(
    chunks: Iterable[NewChunk],
    reusable: dict[str, dict[str, np.ndarray]],
    model_name: str,
    embed_strategies: list[str],
) -> dict[str, tuple[str, str]]:
    """hash -> (título, texto) de los chunks sin vector de este modelo, sin repetir textos."""
    return {
        c.chunk_hash: (c.title, c.chunk.content)
        for c in chunks
        if c.strategy in embed_strategies and model_name not in reusable.get(c.chunk_hash, {})
    }


def _embed_missing(
    chunks: Iterable[NewChunk],
    reusable: dict[str, dict[str, np.ndarray]],
    embedder: Embedder,
    embed_strategies: list[str],
    fresh: dict[str, np.ndarray],
    stats: IngestStats,
) -> None:
    """Calcula los vectores que faltan y los deja en `fresh`. El mismo texto se embebe una sola vez."""
    pending = {
        chunk_hash: item
        for chunk_hash, item in _pending(
            chunks, reusable, embedder.model_name, embed_strategies
        ).items()
        if chunk_hash not in fresh
    }
    if pending:
        vectors = embedder.embed_documents(list(pending.values()))
        fresh.update(zip(pending, vectors, strict=True))
        stats.embedded += len(pending)


def _replace_chunks(
    conn: psycopg.Connection,
    doc_id: int,
    chunks: list[NewChunk],
    reusable: dict[str, dict[str, np.ndarray]],
    model_name: str,
    fresh: dict[str, np.ndarray],
    stats: IngestStats,
) -> None:
    conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
    for new in chunks:
        row = conn.execute(
            """
            INSERT INTO chunks (document_id, strategy, ordinal, heading_path, anchor, content,
                                token_count, chunk_hash)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                doc_id,
                new.strategy,
                new.chunk.ordinal,
                list(new.chunk.heading_path),
                new.chunk.anchor,
                new.chunk.content,
                new.chunk.token_count,
                new.chunk_hash,
            ),
        ).fetchone()
        assert row is not None  # noqa: S101
        stats.chunks += 1
        vectors = reusable.get(new.chunk_hash, {})
        for model, vector in vectors.items():
            _store_embeddings(conn, model, [row[0]], vector)
        if model_name in vectors:
            stats.reused += 1
        elif new.chunk_hash in fresh:
            _store_embeddings(conn, model_name, [row[0]], fresh[new.chunk_hash])


def _without_vector(
    conn: psycopg.Connection, model_name: str, strategies: list[str]
) -> list[tuple[int, str, str, str, int]]:
    """Chunks vigentes sin vector de este modelo: (id, hash, título, texto, id del documento)."""
    return conn.execute(
        """
        SELECT c.id, c.chunk_hash,
               COALESCE(NULLIF(array_to_string(c.heading_path, ' > '), ''), d.title), c.content, d.id
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE d.deleted_at IS NULL AND c.strategy = ANY(%s)
          AND NOT EXISTS (
              SELECT 1 FROM chunk_embeddings e WHERE e.chunk_id = c.id AND e.model = %s
          )
        ORDER BY c.id
        """,
        (strategies, model_name),
    ).fetchall()


def backfill(
    conn: psycopg.Connection, embedder: Embedder, strategies: list[str], *, batch_size: int = 64
) -> int:
    """Embebe los chunks vigentes que no tienen vector de este modelo. Devuelve cuántos textos embebió.

    El mismo texto en dos estrategias (o dos chunks idénticos) se embebe una sola vez. Cada lote se
    guarda en su propia transacción: si la corrida se corta, lo ya embebido queda.
    """
    rows = _without_vector(conn, embedder.model_name, strategies)
    # hash -> (título, texto, ids de los chunks con ese texto)
    pending: dict[str, tuple[str, str, list[int]]] = {}
    for chunk_id, chunk_hash, title, content, _doc_id in rows:
        pending.setdefault(chunk_hash, (title, content, []))[2].append(chunk_id)
    items = list(pending.values())
    if items:
        print(f"  backfill: {len(items)} textos sin vector de {embedder.model_name}")

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        vectors = embedder.embed_documents([(title, text) for title, text, _ids in batch])
        with conn.transaction():
            for (_title, _text, ids), vector in zip(batch, vectors, strict=True):
                _store_embeddings(conn, embedder.model_name, ids, vector)
        if len(items) > batch_size:
            print(f"  backfill: {min(start + batch_size, len(items))}/{len(items)}")
    return len(items)


def _store_embeddings(
    conn: psycopg.Connection, model: str, chunk_ids: list[int], vector: np.ndarray
) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunk_embeddings (chunk_id, model, embedding) VALUES (%s, %s, %s)",
            [(chunk_id, model, vector) for chunk_id in chunk_ids],
        )
