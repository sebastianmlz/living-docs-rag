"""python -m ldr.ingest: corre la ingesta incremental del corpus."""

import argparse
import time

from ldr.config import get_settings
from ldr.db import connect
from ldr.embed.factory import make_embedder
from ldr.generate.llm import LLMUnavailableError
from ldr.ingest.chunkers import STRATEGIES
from ldr.ingest.loader import IncompleteCorpusError, load_documents
from ldr.ingest.pipeline import EmbedLimitError, IngestPlan, ingest, plan_ingest
from ldr.ingest.tokens import chunk_token_counter


def print_plan(plan: IngestPlan) -> None:
    for label, paths in (("new", plan.new), ("upd", plan.updated), ("del", plan.deleted)):
        for path in paths:
            print(f"  {label} {path}")
    print(
        f"Nuevas: {len(plan.new)} · cambiadas: {len(plan.updated)} · borradas: {len(plan.deleted)} · "
        f"sin cambios: {plan.unchanged} · textos por embeber: {plan.to_embed}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingesta incremental de la documentación de FastAPI"
    )
    parser.add_argument(
        "--limit", type=int, help="solo los primeros N archivos (prueba; no marca borrados)"
    )
    parser.add_argument(
        "--force", action="store_true", help="reprocesa aunque el hash no haya cambiado"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="muestra qué cambiaría, sin escribir en la base ni llamar al modelo",
    )
    parser.add_argument(
        "--allow-mass-delete",
        action="store_true",
        help="acepta que desaparezcan muchas páginas a la vez (solo si FastAPI de verdad las quitó)",
    )
    parser.add_argument(
        "--max-embeds",
        type=int,
        metavar="N",
        help="no escribe nada si hay que embeber más de N textos (por defecto, sin límite)",
    )
    parser.add_argument(
        "--model",
        help="modelo de embeddings (por defecto EMBEDDING_MODEL), p. ej. gemini-embedding-2:768",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        choices=list(STRATEGIES),
        help="embeber solo los chunks de esta estrategia (se puede repetir; por defecto todas). "
        "Los documentos se cortan igual en todas.",
    )
    args = parser.parse_args()

    settings = get_settings()
    embed_strategies = args.strategy or list(STRATEGIES)
    embedder = make_embedder(settings, args.model)
    documents = load_documents(settings.corpus_dir)
    if args.limit:
        documents = documents[: args.limit]
    print(
        f"{len(documents)} documentos en {settings.corpus_dir} · modelo {embedder.model_name} · "
        f"embebe {', '.join(embed_strategies)}"
    )

    start = time.perf_counter()
    # autocommit: cada documento se confirma al terminarlo; si la corrida se corta, lo hecho queda.
    with connect(autocommit=True) as conn:
        try:
            if args.dry_run:
                with conn.transaction():
                    # Postgres rechaza cualquier escritura, aunque el código tuviera un error.
                    conn.execute("SET TRANSACTION READ ONLY")
                    plan = plan_ingest(
                        conn,
                        documents,
                        embedder.model_name,
                        list(STRATEGIES),
                        embed_strategies=embed_strategies,
                        count_tokens=chunk_token_counter(settings.models_dir),
                        prune=args.limit is None,
                        force=args.force,
                        allow_mass_delete=args.allow_mass_delete,
                    )
                print_plan(plan)
                return
            stats = ingest(
                conn,
                documents,
                embedder,
                list(STRATEGIES),
                embed_strategies=embed_strategies,
                count_tokens=chunk_token_counter(settings.models_dir),
                prune=args.limit is None,
                force=args.force,
                allow_mass_delete=args.allow_mass_delete,
                max_embeds=args.max_embeds,
            )
        except EmbedLimitError as exc:
            raise SystemExit(
                f"\n{exc}\nNo se escribió nada. Mira los cambios con --dry-run y, si están bien, "
                "vuelve a correr con un límite mayor."
            ) from None
        except IncompleteCorpusError as exc:
            raise SystemExit(
                f"\n{exc}\nNo se escribió nada. Revisa que el clon de FastAPI esté completo."
            ) from None
        except LLMUnavailableError as exc:
            # Cada lote del backfill ya quedó guardado: volver a correrlo sigue desde ahí.
            raise SystemExit(
                f"\n{exc}\nLo embebido hasta aquí quedó guardado: vuelve a correr el mismo comando "
                "cuando se renueve la cuota y sigue desde donde quedó."
            ) from None
    print(f"{stats} en {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
