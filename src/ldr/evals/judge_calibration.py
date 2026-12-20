"""¿El juez detecta errores? Se le pasan respuestas reales con errores plantados a mano.

python -m ldr.evals.judge_calibration   (o: poe judge-calibrate)   requiere poe up y GEMINI_API_KEY

Si el juez aprueba todo (como el 50/50 de fidelidad de la primera corrida), eso puede significar que
las respuestas son buenas... o que el juez es indulgente. La única forma de distinguirlo es darle
casos donde SABEMOS la nota correcta. Cada caso de evals/golden/judge_calibration.jsonl toma una
respuesta real de poe answers (con sus mismas fuentes) y la cambia:

- contradiction: contradice las fuentes en lo central (debería ser no fiel).
- invented_api: agrega una opción o parámetro que no existe (no fiel).
- outside_knowledge: agrega un dato que no está en las fuentes, sea cierto o no (no fiel).
- incomplete: fiel, pero le falta parte de la respuesta de referencia (fiel, corrección no "correct").

Usa el mismo SYSTEM y el mismo `judge_all` que `poe judge`: se mide exactamente ese juez.
"""

import argparse
import json
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ldr.evals.golden import load
from ldr.evals.judge import JudgeCache, judge_all, latest_answers

logger = logging.getLogger(__name__)


def load_cases(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def tampered_records(cases: list[dict], answers: list[dict]) -> list[dict]:
    """Los registros de poe answers con la respuesta cambiada por la del caso (mismas fuentes)."""
    by_id = {r["id"]: r for r in answers}
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("un caso por pregunta: judge_all devuelve un veredicto por id")
    return [{**by_id[c["id"]], "answer": c["answer"], "verdict": "answered"} for c in cases]


def score(case: dict, verdict: dict) -> dict:
    """¿El juez dio una de las notas esperadas en cada eje que el caso evalúa?"""
    checks = {axis: verdict[axis] in allowed for axis, allowed in case["expect"].items()}
    return {
        "id": case["id"],
        "error": case["error"],
        "description": case["description"],
        "expect": case["expect"],
        "faithfulness": verdict["faithfulness"],
        "correctness": verdict["correctness"],
        "unsupported_claims": verdict["unsupported_claims"],
        "reasoning": verdict["reasoning"],
        "checks": checks,
        "ok": all(checks.values()),
    }


def summarize(results: list[dict]) -> dict:
    by_error: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_error[r["error"]].append(r)
    return {
        "ok": sum(r["ok"] for r in results),
        "n": len(results),
        "by_error": {
            e: {"ok": sum(r["ok"] for r in rs), "n": len(rs)} for e, rs in by_error.items()
        },
    }


def print_report(summary: dict, results: list[dict]) -> None:
    for r in results:
        mark = "✓" if r["ok"] else "✗"
        print(
            f"{mark} {r['id']} {r['error']:<18} fidelidad={r['faithfulness']:<13} corrección={r['correctness']}"
        )
        print(f"    plantado: {r['description']}")
        if not r["ok"]:
            print(f"    juez: {' '.join(r['reasoning'].split())}")
    print(f"\nDetectó {summary['ok']}/{summary['n']}")
    for error, c in summary["by_error"].items():
        print(f"  {error:<18} {c['ok']}/{c['n']}")


def main() -> None:
    from ldr.config import get_settings
    from ldr.db import connect
    from ldr.evals.judge import fetch_hits
    from ldr.evals.run import save
    from ldr.generate.gemini_client import GeminiClient

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Calibración del juez con errores plantados")
    parser.add_argument("--cases", type=Path, default=Path("evals/golden/judge_calibration.jsonl"))
    parser.add_argument(
        "--answers", type=Path, help="corrida base (por defecto, la última completa)"
    )
    parser.add_argument("--golden", type=Path, default=Path("evals/golden/golden.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("evals/results"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/evals/judge.jsonl"))
    parser.add_argument("--model", default=settings.gemini_fast_model, help="modelo juez")
    parser.add_argument("--delay", type=float, default=6.0, help="segundos entre llamadas a Gemini")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx2", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if settings.gemini_api_key is None:
        raise SystemExit("Falta GEMINI_API_KEY en .env")
    answers_path = args.answers or latest_answers(args.out_dir)
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    cases = load_cases(args.cases)
    golden = {item.id: item for item in load(args.golden)}
    judge = GeminiClient(
        settings.gemini_api_key.get_secret_value(),
        args.model,
        timeout_s=60,
        max_attempts=5,
        base_delay=5.0,
    )
    print(f"{len(cases)} casos plantados sobre {answers_path.name} · juez {judge.model}")

    with connect() as conn:
        run = judge_all(
            tampered_records(cases, answers["questions"]),
            golden,
            fetch_hits(conn),
            judge,
            JudgeCache(args.cache),
            delay_s=args.delay,
        )
    verdicts = {r["id"]: r for r in run.records}
    results = [score(c, verdicts[c["id"]]) for c in cases if c["id"] in verdicts]
    summary = summarize(results)
    print(f"{run.llm_calls} llamadas nuevas al juez\n")
    print_report(summary, results)

    created = datetime.now()
    out = args.out_dir / f"judge-calibration-{created:%Y%m%d-%H%M%S}.json"
    save(
        {
            "created": created.isoformat(timespec="seconds"),
            "complete": run.complete,
            "answers": answers_path.as_posix(),
            "judge_model": judge.model,
            "summary": summary,
            "cases": results,
        },
        out,
    )
    print(f"\nResultados en {out}")
    if not run.complete:
        print("AVISO: el juez se cayó a la mitad. Vuelve a correrlo: sigue desde la caché.")


if __name__ == "__main__":
    main()
