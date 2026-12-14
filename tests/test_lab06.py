"""Тесты лабораторной 6: читают lab06/artifacts/ и пересчитывают из журнала запросов все, что можно пересчитать.

Скрипт студента тесты не запускают и не импортируют. Вопросы с эталонными ответами берутся
из tests/data/lab06/, это копия файла из assignments/05/data/. Скорость и память тесты не оценивают.
"""
import json
import math
import re
from pathlib import Path

import pytest

ROOT_PATH = Path(__file__).resolve().parents[1]
LAB_PATH = ROOT_PATH / "lab06"
ARTIFACTS_PATH = LAB_PATH / "artifacts"
DATA_PATH = Path(__file__).resolve().parent / "data" / "lab06"

VARIANTS = ["bf16", "q8_0", "q4_k_m"]
SHARES = ["correct", "fabricated", "refusal_correct", "refusal_wrong"]
ROW_KEYS = [
    "variant", "id", "warmup", "started", "top", "scores", "prompt_tokens", "output_tokens",
    "ttft_sec", "total_sec", "raw", "answer", "source",
]
REFUSAL = "нет данных"
TOP_K = 5
PERCENTILE = 0.95
MAX_FILE_RATIO = 0.5
TOLERANCE = 2e-3
SPEED_TOLERANCE = 0.02
JSON_PATTERN = re.compile(r"\{.*?\}", re.DOTALL)

pytestmark = pytest.mark.skipif(
    "NotImplementedError" in (LAB_PATH / "run.py").read_text(encoding="utf-8"),
    reason="lab06/run.py это заглушка, работа не начата",
)


def load_json(path: Path):
    assert path.exists(), f"нет файла {path.relative_to(ROOT_PATH)}"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def metrics():
    return load_json(ARTIFACTS_PATH / "metrics.json")


@pytest.fixture(scope="module")
def thresholds():
    return load_json(DATA_PATH / "thresholds.json")


@pytest.fixture(scope="module")
def questions():
    return {question["id"]: question for question in load_json(DATA_PATH / "questions.json")}


@pytest.fixture(scope="module")
def journal():
    path = ARTIFACTS_PATH / "requests.jsonl"
    assert path.exists(), "нет lab06/artifacts/requests.jsonl: журнал пишет полный прогон python lab06/run.py"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines, "requests.jsonl пуст"
    return [json.loads(line) for line in lines]


def normalize(text: str) -> str:
    lowered = text.lower().replace("ё", "е")
    return "".join(symbol for symbol in lowered if symbol.isalnum())


def is_refusal(answer) -> bool:
    return answer is not None and normalize(REFUSAL) in normalize(answer)


def is_correct(answer: str, reference_answers: list[str]) -> bool:
    normalized = normalize(answer)
    return any(normalize(reference) in normalized for reference in reference_answers)


def outcome(question: dict, answer) -> str:
    if is_refusal(answer):
        return "refusal_correct" if not question["answerable"] else "refusal_wrong"
    if answer is not None and question["answerable"] and is_correct(answer, question["answers"]):
        return "correct"
    return "fabricated"


def parse_answer(raw: str):
    """Тот же разбор, что в задании лабораторной 5: первая JSON-строка ответа, поля answer и source."""
    match = JSON_PATTERN.search(raw)
    if match is None:
        return None, None
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return None, None
    answer = parsed.get("answer")
    source = parsed.get("source")
    if not isinstance(answer, (str, int, float)) or isinstance(answer, bool):
        return None, None
    if not str(answer).strip():
        return None, None
    if not isinstance(source, int) or isinstance(source, bool):
        source = None
    return str(answer).strip(), source


def working_rows(journal: list[dict], variant: str) -> list[dict]:
    return [row for row in journal if row["variant"] == variant and not row["warmup"]]


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(share * len(ordered)) - 1]


def test_journal_rows_have_all_fields(journal):
    for row in journal:
        missing = [key for key in ROW_KEYS if key not in row]
        place = f"вариант {row.get('variant')}, вопрос {row.get('id')}"
        assert not missing, f"в строке журнала нет полей {missing}: {place}"
        assert row["variant"] in VARIANTS, f"неизвестный вариант весов {row['variant']}"
        assert len(row["top"]) == TOP_K and len(row["scores"]) == TOP_K, "у запроса должно быть пять фрагментов"


def test_each_variant_answers_every_question_once(journal, questions):
    for variant in VARIANTS:
        ids = [row["id"] for row in working_rows(journal, variant)]
        assert sorted(ids) == sorted(questions), (
            f"вариант {variant}: в журнале должны быть все {len(questions)} вопросов набора по одному разу, "
            f"строк без прогревочных {len(ids)}"
        )


def test_each_variant_has_warmup_request(journal):
    for variant in VARIANTS:
        warmups = [row for row in journal if row["variant"] == variant and row["warmup"]]
        assert warmups, f"вариант {variant}: нет прогревочного запроса с пометкой warmup"


def test_times_and_tokens_are_sane(journal):
    for row in journal:
        place = f"вариант {row['variant']}, вопрос {row['id']}"
        assert 0 < row["ttft_sec"] <= row["total_sec"], f"{place}: время до первого токена вне (0, total_sec]"
        assert row["prompt_tokens"] > 0 and row["output_tokens"] > 0, f"{place}: токенов должно быть больше нуля"


def test_answer_is_parsed_from_raw(journal):
    for row in journal:
        answer, source = parse_answer(row["raw"])
        place = f"вариант {row['variant']}, вопрос {row['id']}"
        assert row["answer"] == answer, f"{place}: answer не совпадает с разбором поля raw"
        assert row["source"] == source, f"{place}: source не совпадает с разбором поля raw"


def test_metrics_cover_three_variants(metrics):
    for variant in VARIANTS:
        assert variant in metrics["variants"], f"в metrics.json нет варианта {variant}"
        for key in ("file", "file_bytes", "rss_bytes"):
            assert key in metrics["variants"][variant], f"у варианта {variant} нет поля {key}"


def test_time_metrics_recomputed(journal, metrics):
    for variant in VARIANTS:
        rows = working_rows(journal, variant)
        values = metrics["variants"][variant]
        total_times = [row["total_sec"] for row in rows]
        assert values["n_requests"] == len(rows)
        assert values["ttft_mean"] == pytest.approx(sum(row["ttft_sec"] for row in rows) / len(rows), abs=TOLERANCE)
        assert values["total_mean"] == pytest.approx(sum(total_times) / len(rows), abs=TOLERANCE)
        assert values["total_p95"] == pytest.approx(percentile(total_times, PERCENTILE), abs=TOLERANCE), (
            f"вариант {variant}: 95-й перцентиль это значение с номером ceil(0.95 * n) в отсортированном списке"
        )


def test_token_metrics_recomputed(journal, metrics):
    for variant in VARIANTS:
        rows = working_rows(journal, variant)
        values = metrics["variants"][variant]
        output_tokens = sum(row["output_tokens"] for row in rows)
        generation_time = sum(row["total_sec"] - row["ttft_sec"] for row in rows)
        assert values["output_tokens_total"] == output_tokens
        assert values["prompt_tokens_mean"] == pytest.approx(
            sum(row["prompt_tokens"] for row in rows) / len(rows),
            abs=0.1,
        )
        assert values["tokens_per_second"] == pytest.approx(output_tokens / generation_time, rel=SPEED_TOLERANCE), (
            f"вариант {variant}: токены в секунду это сумма токенов ответа, деленная на сумму времени генерации"
        )


def test_shares_recomputed(journal, metrics, questions):
    for variant in VARIANTS:
        rows = working_rows(journal, variant)
        values = metrics["variants"][variant]
        outcomes = [outcome(questions[row["id"]], row["answer"]) for row in rows]
        answerable = sum(1 for row in rows if questions[row["id"]]["answerable"])
        unanswerable = len(rows) - answerable
        expected = {
            "correct": outcomes.count("correct") / answerable,
            "fabricated": outcomes.count("fabricated") / len(rows),
            "refusal_correct": outcomes.count("refusal_correct") / unanswerable,
            "refusal_wrong": outcomes.count("refusal_wrong") / answerable,
        }
        for share in SHARES:
            assert values[share] == pytest.approx(expected[share], abs=TOLERANCE), (
                f"вариант {variant}: {share} в metrics.json не совпадает с пересчетом по журналу и эталонам"
            )
        refusals = sum(1 for row in rows if is_refusal(row["answer"]))
        assert values["refusal_rate"] == pytest.approx(refusals / len(rows), abs=TOLERANCE)
        assert values["invalid"] == sum(1 for row in rows if row["answer"] is None)


def test_files_shrink_with_fewer_bits(metrics):
    sizes = [metrics["variants"][variant]["file_bytes"] for variant in VARIANTS]
    assert sizes[0] > sizes[1] > sizes[2] > 0, f"размер файла должен убывать от bf16 к q8_0 и q4_k_m: {sizes}"
    assert sizes[2] < MAX_FILE_RATIO * sizes[0], "файл q4_k_m должен быть меньше половины файла bf16"


def test_server_memory_recorded(metrics):
    for variant in VARIANTS:
        assert metrics["variants"][variant]["rss_bytes"] > 0, f"вариант {variant}: память сервера не записана"


def test_full_precision_quality(metrics, thresholds):
    correct = metrics["variants"]["bf16"]["correct"]
    assert correct >= thresholds["correct_bf16"], (
        f"доля верных ответов у bf16 {correct}, порог {thresholds['correct_bf16']}: "
        "промпт должен совпадать с прогоном с поиском из лабораторной 5"
    )
