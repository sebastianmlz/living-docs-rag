"""Carga incremental: solo se reprocesa lo que cambió, y se reutilizan los vectores de los chunks idénticos.

Dos pasos:
1. Documentos: los nuevos o cambiados se vuelven a cortar en chunks. Los vectores de TODOS los modelos
   se conservan para los chunks cuyo texto no cambió (por hash), no solo los del modelo de esta corrida.
2. Backfill: se embeben los chunks a los que les falta el vector de ESTE modelo. Cubre los chunks
   nuevos y también el caso de agregar un modelo: con los documentos sin cambios, solo corre este paso.

Si la corrida se corta en el paso 2, los chunks quedan sin vector de este modelo hasta la próxima
corrida, que los completa: la búsqueda solo los ignora mientras tanto.
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import psycopg

from ldr.embed.base import Embedder
from ldr.ingest.chunkers import STRATEGIES, TokenCounter
from ldr.ingest.loader import Document, IncompleteCorpusError, check_examples

# Hasta qué parte de las páginas indexadas puede desaparecer en una corrida. En un mes de cambios de
# FastAPI (nov-dic 2026) desaparecieron 2 de 157: más de un 10 % casi seguro es un clon incompleto.
MAX_DELETED_SHARE = 0.10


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
    `batch_size`: chunks por lote en el backfill; cada lote queda guardado apenas se embebe."""
    check_examples(documents)
    stats = IngestStats()
    known = {
        path: (doc_id, content_hash, deleted)
        for doc_id, path, content_hash, deleted in conn.execute(
            "SELECT id, path, content_hash, deleted_at IS NOT NULL FROM documents WHERE source = %s",
            (source,),
        )
    }

    gone = _missing_pages(known, documents) if prune else []
    active = sum(not deleted for _id, _hash, deleted in known.values())
    if len(gone) > active * MAX_DELETED_SHARE and not allow_mass_delete:
        raise IncompleteCorpusError(
            f"Faltan {len(gone)} de las {active} páginas indexadas (máximo {MAX_DELETED_SHARE:.0%}). "
            "Si FastAPI de verdad las quitó, vuelve a correr con --allow-mass-delete."
        )

    for doc in documents:
        previous = known.get(doc.path)
        if previous and previous[1] == doc.content_hash and not previous[2] and not force:
            stats.unchanged += 1
            continue
        # Un documento por transacción: si la corrida se corta, lo ya procesado queda guardado.
        with conn.transaction():
            doc_id = _upsert_document(conn, source, doc)
            _replace_chunks(conn, doc_id, doc, embedder, strategies, count_tokens, stats)
        if previous:
            stats.updated += 1
        else:
            stats.new += 1
        print(f"  {'upd' if previous else 'new'} {doc.path}")

    if gone:
        with conn.transaction():
            conn.execute("DELETE FROM chunks WHERE document_id = ANY(%s)", (gone,))
            conn.execute("UPDATE documents SET deleted_at = now() WHERE id = ANY(%s)", (gone,))
        stats.deleted = len(gone)

    stats.embedded = backfill(conn, embedder, embed_strategies or strategies, batch_size=batch_size)
    return stats


def _missing_pages(known: dict[str, tuple[int, str, bool]], documents: list[Document]) -> list[int]:
    """Ids de las páginas vigentes en la base que ya no están en el corpus."""
    present = {doc.path for doc in documents}
    return [
        doc_id
        for path, (doc_id, _hash, deleted) in known.items()
        if path not in present and not deleted
    ]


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


def _replace_chunks(
    conn: psycopg.Connection,
    doc_id: int,
    doc: Document,
    embedder: Embedder,
    strategies: list[str],
    count_tokens: TokenCounter,
    stats: IngestStats,
) -> None:
    # Vectores de los chunks actuales, por hash y por modelo: si un párrafo no cambió, sus vectores
    # (de cualquier modelo) tampoco. Borrar los chunks borra en cascada TODOS sus vectores, así que
    # hay que guardarlos antes; si solo se guardaran los de este modelo, ingestar con Gemini borraría
    # los de embeddinggemma de cada documento cambiado.
    reusable: dict[str, dict[str, np.ndarray]] = {}
    for chunk_hash, model, embedding in conn.execute(
        """
        SELECT c.chunk_hash, e.model, e.embedding
        FROM chunks c JOIN chunk_embeddings e ON e.chunk_id = c.id
        WHERE c.document_id = %s
        """,
        (doc_id,),
    ):
        reusable.setdefault(chunk_hash, {})[model] = embedding
    conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))

    for name in strategies:
        for chunk in STRATEGIES[name](doc.text, count_tokens):
            title = " > ".join(chunk.heading_path) or doc.title
            chunk_hash = hashlib.sha256(f"{title}\n{chunk.content}".encode()).hexdigest()
            row = conn.execute(
                """
                INSERT INTO chunks (document_id, strategy, ordinal, heading_path, anchor, content,
                                    token_count, chunk_hash)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    doc_id,
                    name,
                    chunk.ordinal,
                    list(chunk.heading_path),
                    chunk.anchor,
                    chunk.content,
                    chunk.token_count,
                    chunk_hash,
                ),
            ).fetchone()
            assert row is not None  # noqa: S101
            stats.chunks += 1
            vectors = reusable.get(chunk_hash, {})
            for model, vector in vectors.items():
                _store_embeddings(conn, model, [row[0]], vector)
            if embedder.model_name in vectors:
                stats.reused += 1
            # Si falta el vector de este modelo, lo calcula el backfill al final.


def backfill(
    conn: psycopg.Connection, embedder: Embedder, strategies: list[str], *, batch_size: int = 64
) -> int:
    """Embebe los chunks vigentes que no tienen vector de este modelo. Devuelve cuántos textos embebió.

    El mismo texto en dos estrategias (o dos chunks idénticos) se embebe una sola vez. Cada lote se
    guarda en su propia transacción: si la corrida se corta, lo ya embebido queda.
    """
    rows = conn.execute(
        """
        SELECT c.id, c.chunk_hash,
               COALESCE(NULLIF(array_to_string(c.heading_path, ' > '), ''), d.title), c.content
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE d.deleted_at IS NULL AND c.strategy = ANY(%s)
          AND NOT EXISTS (
              SELECT 1 FROM chunk_embeddings e WHERE e.chunk_id = c.id AND e.model = %s
          )
        ORDER BY c.id
        """,
        (strategies, embedder.model_name),
    ).fetchall()
    # hash -> (título, texto, ids de los chunks con ese texto)
    pending: dict[str, tuple[str, str, list[int]]] = {}
    for chunk_id, chunk_hash, title, content in rows:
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
