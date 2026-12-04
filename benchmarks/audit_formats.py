"""Audit format failures in the original benchmark without changing its primary scores."""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter

from run import ARMS, DIRECTORY, MODELS, TASK_FILE, Task, evidence_path, verify_model

INTEGER = re.compile(r"[+-]?[0-9]+")
ANSWER_FIELDS = {"answer", "final_answer"}


def unique_keys(items: list[tuple]) -> dict:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON field")
    return result


def read_object(text: str) -> dict | None:
    try:
        value = json.loads(text, object_pairs_hook=unique_keys)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def recover(row: dict) -> tuple[str, int | None]:
    expected = "answer" if row["arm"] == "baseline" else "final_answer"
    answer = row["outcome"]["answer"]
    response = row["calls"][-1].get("response", {})
    text = response.get("message", {}).get("content", "").strip()
    # The emitted answer can itself be a serialized object. Prefer it over the raw reply.
    for candidate in (answer, text):
        data = read_object(candidate)
        if data is None or len(data.keys() & ANSWER_FIELDS) != 1:
            continue
        field = next(iter(data.keys() & ANSWER_FIELDS))
        value = data[field]
        if type(value) is int or (isinstance(value, str) and INTEGER.fullmatch(value.strip())):
            if field != expected:
                return "alternate_field", int(value)
            return ("number_type" if type(value) is int else "wrapped_integer"), int(value)
    # A length stop may leave the first field intact while cutting off the rationale.
    # This is reported separately because the remainder of an incomplete object is unknown.
    if text == answer and response.get("done_reason") == "length":
        first_field = re.match(
            rf'^\s*\{{\s*"{expected}"\s*:\s*(?:"([+-]?[0-9]+)"|(-?[0-9]+))\s*,', text
        )
        if first_field:
            return "truncated_prefix", int(first_field[1] or first_field[2])
    return "unrecoverable", None


async def main() -> None:
    directory = DIRECTORY / "evidence"
    tasks = [Task(**row) for row in json.loads(TASK_FILE.read_text(encoding="utf-8"))]
    keys = {task.id: task.answer for task in tasks}
    report = {}
    for model in MODELS:
        await verify_model(tasks, model, directory)
        with evidence_path(directory, model).open(encoding="utf-8") as source:
            next(source)
            rows = [json.loads(line) for line in source]
        report[model] = {}
        for arm in ARMS:
            group = [row for row in rows if row["arm"] == arm]
            original = Counter(row["outcome"]["score"] for row in group)
            diagnoses: Counter[str] = Counter()
            gains: Counter[str] = Counter()
            for row in group:
                if row["outcome"]["score"] == "invalid_format":
                    cause, value = recover(row)
                    diagnoses[cause] += 1
                    if value == keys[row["task"]]:
                        gains[cause] += 1
            report[model][arm] = {
                "trials": len(group),
                "original_correct": original["correct"],
                "original_invalid": original["invalid_format"],
                "diagnoses": dict(sorted(diagnoses.items())),
                "complete_json_correct": original["correct"]
                + gains.total()
                - gains["truncated_prefix"],
                "complete_json_invalid": diagnoses["unrecoverable"] + diagnoses["truncated_prefix"],
                "truncated_prefix_correct": gains["truncated_prefix"],
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
