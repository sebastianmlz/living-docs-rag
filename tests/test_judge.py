"""El juez sin BD ni Gemini: los chunks y el modelo juez son falsos."""

import pytest

from ldr.evals.golden import Evidence, GoldenItem
from ldr.evals.judge import (
    JudgeCache,
    Judgement,
    build_judge_message,
    check_citations,
    judge_all,
    summarize,
    to_judge,
)
from ldr.generate.llm import LLMUnavailableError
from ldr.retrieve.hit import Hit


def hit(chunk_id: int, content: str = "Default values make a parameter optional.") -> Hit:
    return Hit(
        chunk_id, "tutorial/query-params.md", "Query Parameters", "https://x", None, (), content, 0
    )


def fetch(ids: list[int]) -> list[Hit]:
    return [hit(i) for i in ids]


def golden(id_: str, kind: str = "single") -> GoldenItem:
    answerable = kind != "unanswerable"
    return GoldenItem(
        id=id_,
        question=f"pregunta {id_}",
        lang="es",
        kind=kind,
        evidence=[Evidence(path="tutorial/query-params.md", section="Defaults", quote="x")]
        if answerable
        else [],
        reference_answer="Con un valor por defecto." if answerable else None,
    )


def record(
    id_: str, *, kind: str = "single", verdict: str = "answered", recall: float = 1.0
) -> dict:
    row = {
        "id": id_,
        "kind": kind,
        "lang": "es",
        "question": f"pregunta {id_}",
        "answer": f"respuesta {id_} [1]",
        "verdict": verdict,
        "hits": [
            {"chunk_id": 10, "path": "p", "score": 0.5},
            {"chunk_id": 11, "path": "p", "score": 0.4},
        ],
    }
    if kind != "unanswerable":
        row["recall@5"] = recall
    return row


VERDICT = Judgement(
    reasoning="ok", unsupported_claims=[], faithfulness="faithful", correctness="correct"
)


class FakeJudge:
    model = "fake-judge"

    def __init__(self, fail_after: int | None = None) -> None:
        self.calls = 0
        self.fail_after = fail_after
        self.users: list[str] = []

    def generate_json(self, system, user, schema, *, temperature=0.2):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise LLMUnavailableError("down")
        self.calls += 1
        self.users.append(user)
        return VERDICT


def test_to_judge_skips_abstentions_and_unanswerable_and_puts_partial_first():
    records = [
        record("q1"),
        record("q2", recall=0.0),
        record("q3", verdict="abstained"),
        record("q4", kind="unanswerable", verdict="abstained"),
        record("q5", recall=0.5),
    ]
    assert [r["id"] for r in to_judge(records)] == ["q2", "q5", "q1"]


def test_check_citations_flags_sources_that_do_not_exist():
    assert check_citations("A [1][3]. B [7] y [1].", 5) == {"cited": [1, 3, 7], "invalid": [7]}
    assert check_citations("Sin citas.", 5) == {"cited": [], "invalid": []}


def test_judge_sees_sources_in_order_reference_and_answer():
    message = build_judge_message("¿P?", [hit(10, "AAA"), hit(11, "BBB")], "REF", "RESP")
    assert message.index('<source id="1"') < message.index("AAA") < message.index("BBB")
    assert "Pregunta: ¿P?" in message
    assert message.index("<reference_answer>\nREF") < message.index("<system_answer>\nRESP")


def test_judge_all_uses_cache_on_second_run(tmp_path):
    items = {i: golden(i) for i in ("q1", "q2")}
    records = [record("q1"), record("q2", recall=0.0)]
    cache = JudgeCache(tmp_path / "judge.jsonl")

    first = judge_all(records, items, fetch, FakeJudge(), cache)
    assert first.complete and first.llm_calls == 2
    assert [r["context"] for r in first.records] == ["partial", "full"]
    assert first.records[0]["citations"] == {"cited": [1], "invalid": []}

    judge = FakeJudge()
    second = judge_all(records, items, fetch, judge, JudgeCache(tmp_path / "judge.jsonl"))
    assert judge.calls == 0 and all(r["cached"] for r in second.records)


def test_judge_all_stops_when_the_judge_is_down_and_keeps_what_it_did(tmp_path):
    items = {i: golden(i) for i in ("q1", "q2")}
    cache = JudgeCache(tmp_path / "judge.jsonl")
    run = judge_all([record("q1"), record("q2")], items, fetch, FakeJudge(fail_after=1), cache)
    assert not run.complete and len(run.records) == 1 and len(cache) == 1


def test_judge_all_requires_reference_answer(tmp_path):
    item = golden("q1").model_copy(update={"reference_answer": None})
    with pytest.raises(ValueError, match="reference_answer"):
        judge_all(
            [record("q1")], {"q1": item}, fetch, FakeJudge(), JudgeCache(tmp_path / "j.jsonl")
        )


def test_summarize_counts_by_context():
    rows = [
        {
            "context": "full",
            "lang": "es",
            "faithfulness": "faithful",
            "correctness": "correct",
            "citations": {"cited": [1], "invalid": []},
        },
        {
            "context": "partial",
            "lang": "en",
            "faithfulness": "unfaithful",
            "correctness": "partial",
            "citations": {"cited": [], "invalid": []},
        },
    ]
    s = summarize(rows)
    assert s["all"]["faithfulness"] == {"faithful": 1, "minor_issues": 0, "unfaithful": 1}
    assert s["by_context"]["partial"]["correctness"]["partial"] == 1
    assert s["all"]["no_citations"] == 1


# --- calibración ------------------------------------------------------------------------------


def test_calibration_swaps_only_the_answer_and_scores_each_axis():
    from ldr.evals.judge_calibration import score, tampered_records

    case = {
        "id": "q1",
        "error": "incomplete",
        "description": "d",
        "expect": {"faithfulness": ["faithful"], "correctness": ["partial", "incorrect"]},
        "answer": "plantada [1]",
    }
    [tampered] = tampered_records([case], [record("q1", verdict="abstained")])
    assert tampered["answer"] == "plantada [1]" and tampered["verdict"] == "answered"
    assert tampered["hits"] == record("q1")["hits"]

    verdict = {**VERDICT.model_dump(), "correctness": "partial"}
    assert score(case, verdict)["ok"]
    assert not score(case, {**verdict, "correctness": "correct"})["ok"]
