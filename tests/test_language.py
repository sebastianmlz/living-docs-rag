import json
from pathlib import Path

import pytest

from ldr.generate.language import detect_language
from ldr.generate.prompts import NO_ANSWER, build_user_message

GOLDEN = Path(__file__).parent.parent / "evals" / "golden" / "golden.jsonl"


def golden_questions() -> list[tuple[str, str]]:
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]
    return [(row["question"], row["lang"]) for row in rows]


# --- detect_language ---------------------------------------------------------------------------


@pytest.mark.parametrize(("question", "lang"), golden_questions())
def test_detects_the_language_of_every_golden_question(question: str, lang: str) -> None:
    assert detect_language(question) == lang


@pytest.mark.parametrize(
    ("question", "lang"),
    [
        # La que falló en producción el 2026-12-16: informal, en minúsculas y con un error.
        ("i want to learn the fastAPI fundaments", "en"),
        ("how do i add cors", "en"),
        ("What is response_model for?", "en"),
        # Español sin tildes ni signos de apertura, como se escribe rápido.
        ("como uso depends en fastapi", "es"),
        ("que es un path parameter", "es"),
        ("¿Depends?", "es"),
        ("Qué hace response_model", "es"),
    ],
)
def test_detects_short_and_informal_questions(question: str, lang: str) -> None:
    assert detect_language(question) == lang


@pytest.mark.parametrize(
    "question", ["Depends", "response_model?", "FastAPI APIRouter", "OAuth2 JWT"]
)
def test_returns_none_when_there_is_no_language_signal(question: str) -> None:
    # Solo nombres de código: cualquier idioma sería adivinar.
    assert detect_language(question) is None


# --- build_user_message ------------------------------------------------------------------------


def test_english_question_gets_an_explicit_english_instruction() -> None:
    message = build_user_message("i want to learn the fastAPI fundaments", [])
    instructions = message.rsplit("Pregunta: ", 1)[0].rsplit("</sources>", 1)[1]
    assert "English" in instructions
    # La frase de "no encontrado" no se traduce: el frontend la reconoce tal cual.
    assert NO_ANSWER in instructions


def test_spanish_question_gets_an_explicit_spanish_instruction() -> None:
    message = build_user_message("como uso depends en fastapi", [])
    instructions = message.rsplit("Pregunta: ", 1)[0].rsplit("</sources>", 1)[1]
    assert "español" in instructions


@pytest.mark.parametrize("question", ["i want to learn the fastAPI fundaments", "¿Qué es Depends?"])
def test_the_question_stays_last(question: str) -> None:
    # Los evals y sus tests leen la pregunta como lo que sigue a "Pregunta: ".
    assert build_user_message(question, []).endswith(f"\n\nPregunta: {question}")


def test_no_instruction_without_a_language_signal() -> None:
    assert build_user_message("Depends", []) == "<sources>\n\n</sources>\n\nPregunta: Depends"
