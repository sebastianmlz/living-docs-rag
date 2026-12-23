import pytest
from conftest import FakeEmbedder, make_doc

from ldr.ingest.loader import MAX_MISSING_EXAMPLES, IncompleteCorpusError
from ldr.ingest.pipeline import ingest

QUERY_DOC = make_doc(
    "tutorial/query-params.md",
    "# Query Parameters { #query-parameters }\n\n"
    + "Function parameters that are not path parameters are query parameters. " * 10
    + "\n\n## Optional parameters { #optional-parameters }\n\n"
    + "Set the default to None to make a query parameter optional. " * 10,
)
ERRORS_DOC = make_doc(
    "tutorial/handling-errors.md",
    "# Handling Errors\n\n"
    + "Raise HTTPException to return an HTTP error response to the client. " * 5,
)


def test_second_run_without_changes_does_nothing(conn, embedder) -> None:
    first = ingest(
        conn,
        [QUERY_DOC, ERRORS_DOC],
        embedder,
        ["markdown", "recursive"],
        count_tokens=embedder.count_tokens,
    )
    second = ingest(
        conn,
        [QUERY_DOC, ERRORS_DOC],
        embedder,
        ["markdown", "recursive"],
        count_tokens=embedder.count_tokens,
    )

    assert (first.new, first.embedded) == (2, first.embedded) and first.embedded > 0
    assert (second.unchanged, second.new, second.updated, second.embedded) == (2, 0, 0, 0)


def test_changed_document_reuses_vectors_of_identical_chunks(conn, embedder) -> None:
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)
    changed = make_doc(
        QUERY_DOC.path, QUERY_DOC.text + "\n\n## New section\n\n" + "Brand new text here. " * 30
    )
    stats = ingest(conn, [changed], embedder, ["markdown"], count_tokens=embedder.count_tokens)

    assert stats.updated == 1
    assert stats.reused >= 1  # las secciones que no cambiaron no se vuelven a embeber
    assert stats.embedded >= 1  # la sección nueva sí
    version = conn.execute(
        "SELECT version FROM documents WHERE path = %s", (QUERY_DOC.path,)
    ).fetchone()
    assert version == (2,)


def test_missing_document_is_tombstoned(conn, embedder) -> None:
    ingest(
        conn, [QUERY_DOC, ERRORS_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens
    )
    stats = ingest(
        conn,
        [QUERY_DOC],
        embedder,
        ["markdown"],
        count_tokens=embedder.count_tokens,
        allow_mass_delete=True,  # 1 de 2 páginas: pasa el límite
    )

    assert stats.deleted == 1
    row = conn.execute(
        "SELECT deleted_at IS NOT NULL, (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) "
        "FROM documents d WHERE path = %s",
        (ERRORS_DOC.path,),
    ).fetchone()
    assert row == (True, 0)  # la fila queda (historia), sus chunks no


def test_partial_run_does_not_tombstone(conn, embedder) -> None:
    ingest(
        conn, [QUERY_DOC, ERRORS_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens
    )
    stats = ingest(
        conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens, prune=False
    )

    assert stats.deleted == 0


def snapshot(conn) -> tuple:
    return conn.execute(
        "SELECT (SELECT array_agg((path, content_hash, version, deleted_at) ORDER BY id) FROM documents), "
        "(SELECT array_agg(id ORDER BY id) FROM chunks), (SELECT count(*) FROM chunk_embeddings)"
    ).fetchone()


@pytest.mark.parametrize("kept", [0, 8])
def test_too_many_missing_pages_stop_before_writing(conn, embedder, kept) -> None:
    pages = [
        make_doc(f"p{i}.md", f"# Page {i}\n\n" + f"Text of page {i}. " * 10) for i in range(10)
    ]
    ingest(conn, pages, embedder, ["markdown"], count_tokens=embedder.count_tokens)
    before = snapshot(conn)
    # Una página nueva en el mismo corpus: tampoco se guarda.
    extra = make_doc("new.md", "# New\n\n" + "New page. " * 10) if kept else None
    corpus = pages[:kept] + ([extra] if extra else [])

    with pytest.raises(IncompleteCorpusError, match=f"Faltan {10 - kept} de las 10"):
        ingest(conn, corpus, embedder, ["markdown"], count_tokens=embedder.count_tokens)

    assert snapshot(conn) == before


@pytest.mark.parametrize("extra", [0, 1])
def test_too_many_missing_examples_stop_before_writing(conn, embedder, extra) -> None:
    missing = "<!-- include no disponible: ../../docs_src/app.py -->\n\n"
    doc = make_doc("x.md", "# X\n\nSome text.\n\n" + missing * (MAX_MISSING_EXAMPLES + extra))

    if extra:
        with pytest.raises(IncompleteCorpusError, match="ejemplos de código"):
            ingest(conn, [doc], embedder, ["markdown"], count_tokens=embedder.count_tokens)
    else:
        ingest(conn, [doc], embedder, ["markdown"], count_tokens=embedder.count_tokens)

    saved = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
    assert saved == (0 if extra else 1)


def test_a_few_missing_pages_are_removed(conn, embedder) -> None:
    pages = [
        make_doc(f"p{i}.md", f"# Page {i}\n\n" + f"Text of page {i}. " * 10) for i in range(10)
    ]
    ingest(conn, pages, embedder, ["markdown"], count_tokens=embedder.count_tokens)
    stats = ingest(conn, pages[:9], embedder, ["markdown"], count_tokens=embedder.count_tokens)

    assert stats.deleted == 1  # justo el 10 %


# --- varios modelos de embeddings sobre los mismos chunks ---------------------------------------


class OtherEmbedder(FakeEmbedder):
    """Otro "modelo": mismos chunks, vectores guardados con otro nombre (como Gemini junto a gemma)."""

    model_name = "test/other"


def missing(conn, model: str) -> int:
    """Chunks vigentes sin vector de `model`."""
    row = conn.execute(
        "SELECT count(*) FROM chunks c WHERE NOT EXISTS "
        "(SELECT 1 FROM chunk_embeddings e WHERE e.chunk_id = c.id AND e.model = %s)",
        (model,),
    ).fetchone()
    return row[0]


def test_a_second_model_is_backfilled_without_rechunking(conn, embedder) -> None:
    ingest(
        conn, [QUERY_DOC, ERRORS_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens
    )
    chunk_ids = conn.execute("SELECT array_agg(id ORDER BY id) FROM chunks").fetchone()

    stats = ingest(
        conn,
        [QUERY_DOC, ERRORS_DOC],
        OtherEmbedder(),
        ["markdown"],
        count_tokens=embedder.count_tokens,
    )

    assert stats.unchanged == 2 and stats.embedded > 0  # documentos sin cambios: solo el backfill
    assert conn.execute("SELECT array_agg(id ORDER BY id) FROM chunks").fetchone() == chunk_ids
    assert missing(conn, embedder.model_name) == 0
    assert missing(conn, OtherEmbedder.model_name) == 0


def test_changed_document_keeps_the_vectors_of_every_model(conn, embedder) -> None:
    other = OtherEmbedder()
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)
    ingest(conn, [QUERY_DOC], other, ["markdown"], count_tokens=embedder.count_tokens)
    changed = make_doc(
        QUERY_DOC.path, QUERY_DOC.text + "\n\n## New section\n\n" + "Brand new text here. " * 30
    )

    ingest(conn, [changed], embedder, ["markdown"], count_tokens=embedder.count_tokens)
    # Antes del arreglo, reingestar con un modelo borraba en cascada los vectores de los demás.
    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert 0 < missing(conn, other.model_name) < total  # solo le falta la sección nueva

    stats = ingest(conn, [changed], other, ["markdown"], count_tokens=embedder.count_tokens)
    assert stats.unchanged == 1 and stats.embedded >= 1
    assert missing(conn, other.model_name) == 0


def test_embed_strategies_limits_the_backfill_not_the_chunks(conn, embedder) -> None:
    ingest(
        conn,
        [QUERY_DOC],
        embedder,
        ["markdown", "recursive"],
        embed_strategies=["markdown"],
        count_tokens=embedder.count_tokens,
    )
    rows = dict(
        conn.execute(
            "SELECT c.strategy, count(e.chunk_id) FROM chunks c "
            "LEFT JOIN chunk_embeddings e ON e.chunk_id = c.id GROUP BY c.strategy"
        ).fetchall()
    )
    assert set(rows) == {"markdown", "recursive"}  # se cortó en las dos
    assert rows["markdown"] > 0 and rows["recursive"] == 0  # solo se embebió markdown
