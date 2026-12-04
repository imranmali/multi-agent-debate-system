"""Run or replay the paired local-model benchmark."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import OpenerDirector, ProxyHandler, Request, build_opener

from debate_system import DebateConfig, DebateOrchestrator, LLMRequest
from debate_system.llm.base import BackendError, LLMBackend
from debate_system.parsing import extract_json

DIRECTORY = Path(__file__).resolve().parent
TASK_FILE = DIRECTORY / "tasks.json"
MODELS = ("qwen2.5:3b", "llama3.2:3b")
ARMS = ("baseline", "debate")
CONFIG = DebateConfig(num_agents=3, max_rounds=2, timeout_seconds=130)
HTTP_TIMEOUT = 120
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 192}
INSTRUCTIONS = (
    "Put only the final integer, as a JSON string, in the answer field "
    "(final_answer for the moderator). "
    "If asked for rationale, use at most two short sentences in the separate rationale field."
)
BASELINE_SYSTEM = (
    "You are answering a question. Give a direct, self-contained answer and a brief "
    "rationale explaining why it is right. Reply with ONLY a single JSON object, "
    "no Markdown fences and no text before or after it. Use exactly this shape:\n"
    '{"answer": "<your answer>", "rationale": "<why this answer is right>"}'
)


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    question: str
    answer: int
    solution: str

    @property
    def prompt(self) -> str:
        return f"{self.question}\n\n{INSTRUCTIONS}"


def api(opener: OpenerDirector, path: str, payload: dict | None = None) -> dict:
    request = Request(
        f"http://127.0.0.1:11434/api/{path}",
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=HTTP_TIMEOUT) as response:
        return json.load(response)


def sent_messages(request: LLMRequest) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": request.system},
        {"role": "user", "content": request.prompt},
    ]


def chat_payload(model: str, request: LLMRequest) -> dict:
    return {
        "model": model,
        "messages": sent_messages(request),
        "stream": False,
        "format": "json",
        "think": False,
        "keep_alive": "10m",
        "options": OPTIONS,
    }


def completion(call: dict) -> str:
    if "error" in call:
        raise BackendError(call["error"])
    response = call["response"]
    message = response.get("message") if isinstance(response, dict) else None
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str):
        raise BackendError("invalid Ollama completion payload")
    if not text.strip():
        raise BackendError("empty Ollama completion")
    return text


class OllamaBackend:
    def __init__(self, opener: OpenerDirector, model: str) -> None:
        self.opener = opener
        self.model = model
        self.calls: list[dict] = []

    async def complete(self, request: LLMRequest) -> str:
        payload = chat_payload(self.model, request)
        call = {"role": request.role, "request": payload}
        self.calls.append(call)
        start = perf_counter()
        try:
            response = await asyncio.to_thread(api, self.opener, "chat", payload)
            call["response"] = response
        except HTTPError as exc:
            call["error"] = f"Ollama HTTP {exc.code}"
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            call["error"] = f"Ollama transport/decoding error ({type(exc).__name__})"
        except asyncio.CancelledError:
            call["error"] = "Ollama call cancelled by orchestrator timeout"
            raise
        finally:
            call["wall_seconds"] = perf_counter() - start
        return completion(call)


class ReplayBackend:
    def __init__(self, calls: list[dict], model: str) -> None:
        self.calls = deque(calls)
        self.model = model

    async def complete(self, request: LLMRequest) -> str:
        call = self.calls.popleft()
        if call["role"] != request.role or call["request"] != chat_payload(self.model, request):
            raise AssertionError("recorded call does not match replayed request")
        if call.get("error") == "Ollama call cancelled by orchestrator timeout":
            raise asyncio.TimeoutError
        return completion(call)


async def solve(backend: LLMBackend, task: Task, arm: str) -> tuple[str, dict | None]:
    if arm == "debate":
        result = await DebateOrchestrator(backend, CONFIG).run(task.prompt)
        return result.final_answer, result.to_dict()
    request = LLMRequest(
        "proposer", BASELINE_SYSTEM, f"Question:\n{task.prompt}\n\nGive your answer as JSON."
    )
    raw = await backend.complete(request)
    answer = (extract_json(raw) or {}).get("answer")
    return (answer.strip() if isinstance(answer, str) and answer.strip() else raw.strip()), None


async def evaluate(backend: LLMBackend, task: Task, arm: str) -> dict:
    try:
        answer, debate = await solve(backend, task, arm)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "score": "arm_error"}
    integer = re.fullmatch(r"[+-]?[0-9]+", answer.strip())
    score = "invalid_format"
    if integer:
        score = "correct" if int(integer[0]) == task.answer else "wrong"
    return {"answer": answer, "debate": debate, "score": score}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_record(output, record: dict) -> None:
    output.write(json.dumps(record, ensure_ascii=False) + "\n")
    output.flush()


def evidence_path(directory: Path, model: str) -> Path:
    return directory / f"{model.replace(':', '-')}.jsonl"


async def run(tasks: list[Task], model: str, directory: Path) -> None:
    opener = build_opener(ProxyHandler({}))
    version = api(opener, "version")["version"]
    models = {entry["name"]: entry for entry in api(opener, "tags")["models"]}
    selected = models[model]
    directory.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=DIRECTORY, text=True
    ).strip()
    hardware = platform.machine()
    if platform.system() == "Darwin":
        hardware = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    warmup_request = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply READY."}],
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {**OPTIONS, "num_predict": 8},
    }
    warmup_response = api(opener, "chat", warmup_request)
    with evidence_path(directory, model).open("x", encoding="utf-8") as output:
        write_record(
            output,
            {
                "kind": "manifest",
                "revision": revision,
                "runner_sha256": file_hash(Path(__file__)),
                "tasks_sha256": file_hash(TASK_FILE),
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "runtime": {
                    "ollama": version,
                    "python": platform.python_version(),
                    "os": platform.system(),
                    "os_version": platform.release(),
                    "hardware": hardware,
                    "arch": platform.machine(),
                },
                "model": {
                    "id": model,
                    "digest": selected["digest"],
                    "details": selected["details"],
                },
                "config": CONFIG.to_dict(),
                "options": OPTIONS,
                "provider_cost_usd": 0,
                "warmup": {"request": warmup_request, "response": warmup_response},
            },
        )
        for index, task in enumerate(tasks):
            for arm in ARMS[:: 1 if index % 2 == 0 else -1]:
                backend = OllamaBackend(opener, model)
                start = perf_counter()
                outcome = await evaluate(backend, task, arm)
                write_record(
                    output,
                    {
                        "kind": "trial",
                        "task": task.id,
                        "arm": arm,
                        "outcome": outcome,
                        "wall_seconds": perf_counter() - start,
                        "calls": backend.calls,
                    },
                )
                print(f"{model} {task.id} {arm}: {outcome['score']}", flush=True)


def summarize_arm(rows: list[dict]) -> dict:
    outcomes = Counter(row["outcome"]["score"] for row in rows)
    calls = [call for row in rows for call in row["calls"]]
    responses = [call["response"] for call in calls if "response" in call]
    successful = [
        response
        for response in responses
        if isinstance(response, dict)
        and isinstance(response.get("message"), dict)
        and isinstance(response["message"].get("content"), str)
    ]
    times = [row["wall_seconds"] for row in rows]
    debates = [row["outcome"].get("debate") for row in rows]
    rounds = [round_ for debate in debates if debate for round_ in debate["rounds"]]
    by_category = {}
    for category in sorted({row["category"] for row in rows}):
        group = [row for row in rows if row["category"] == category]
        by_category[category] = {
            "correct": sum(row["outcome"]["score"] == "correct" for row in group),
            "n": len(group),
        }
    return {
        "n": len(rows),
        "correct": outcomes["correct"],
        "accuracy": outcomes["correct"] / len(rows),
        "wrong": outcomes["wrong"],
        "invalid_format": outcomes["invalid_format"],
        "arm_errors": outcomes["arm_error"],
        "requests": len(calls),
        "responses": len(responses),
        "transport_errors": len(calls) - len(responses),
        "malformed_responses": len(responses) - len(successful),
        "empty_contents": sum(
            not response["message"]["content"].strip() for response in successful
        ),
        "length_stops": sum(response.get("done_reason") == "length" for response in successful),
        "usage_reported_responses": sum(
            "prompt_eval_count" in response and "eval_count" in response for response in successful
        ),
        "prompt_tokens": sum(response.get("prompt_eval_count", 0) for response in successful),
        "output_tokens": sum(response.get("eval_count", 0) for response in successful),
        "wall_total_seconds": math.fsum(times),
        "wall_median_seconds": statistics.median(times),
        "completed_debate_rounds": len(rounds),
        "two_round_debates": sum(bool(debate and debate["rounds_run"] == 2) for debate in debates),
        "consensus_reached": sum(
            bool(debate and debate["consensus_reached"]) for debate in debates
        ),
        "agent_errors": sum(len(round_["errors"]) for round_ in rounds),
        "unparsed_critiques": sum(
            not critique["parsed"] for round_ in rounds for critique in round_["critiques"]
        ),
        "by_category": by_category,
    }


async def verify_model(tasks: list[Task], model: str, directory: Path) -> dict:
    with evidence_path(directory, model).open(encoding="utf-8") as source:
        manifest, *rows = [json.loads(line) for line in source]
    if (
        manifest["kind"] != "manifest"
        or manifest["model"]["id"] != model
        or manifest["tasks_sha256"] != file_hash(TASK_FILE)
        or manifest["runner_sha256"] != file_hash(Path(__file__))
        or manifest["options"] != OPTIONS
        or manifest["config"] != CONFIG.to_dict()
    ):
        raise ValueError(f"{model}: manifest does not describe this runner and task file")
    expected_order = [
        (task.id, arm)
        for index, task in enumerate(tasks)
        for arm in ARMS[:: 1 if index % 2 == 0 else -1]
    ]
    if [(row["task"], row["arm"]) for row in rows] != expected_order:
        raise ValueError(f"{model}: missing, duplicate, or out-of-order attempts")
    pairs: dict[str, dict[str, bool]] = {}
    tasks_by_id = {task.id: task for task in tasks}
    for row in rows:
        task = tasks_by_id[row["task"]]
        backend = ReplayBackend(row["calls"], model)
        reproduced = await evaluate(backend, task, row["arm"])
        if backend.calls or reproduced != row["outcome"]:
            raise ValueError(f"{model}: replay differs for {task.id} {row['arm']}")
        pairs.setdefault(task.id, {})[row["arm"]] = reproduced["score"] == "correct"
        row["category"] = task.category
    paired = Counter((pair["baseline"], pair["debate"]) for pair in pairs.values())
    return {
        "manifest": manifest,
        "arms": {arm: summarize_arm([row for row in rows if row["arm"] == arm]) for arm in ARMS},
        "paired": {
            "both_correct": paired[True, True],
            "baseline_only": paired[True, False],
            "debate_only": paired[False, True],
            "neither_correct": paired[False, False],
        },
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    live = subcommands.add_parser("run", help="run one locally installed model")
    live.add_argument("model", choices=MODELS)
    live.add_argument("directory", type=Path)
    verify = subcommands.add_parser("verify", help="replay both model logs and print statistics")
    verify.add_argument("directory", type=Path)
    args = parser.parse_args()
    tasks = [Task(**row) for row in json.loads(TASK_FILE.read_text(encoding="utf-8"))]
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("duplicate task IDs")
    if args.command == "run":
        await run(tasks, args.model, args.directory)
    else:
        summary = {model: await verify_model(tasks, model, args.directory) for model in MODELS}
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
