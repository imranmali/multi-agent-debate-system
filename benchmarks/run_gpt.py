"""Run and verify the structured GPT benchmark using the fixed integer task fixture."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import statistics
import subprocess
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from run import (
    ARMS,
    CONFIG,
    DIRECTORY,
    HTTP_TIMEOUT,
    TASK_FILE,
    Task,
    api,
    evaluate,
    file_hash,
    write_record,
)

from debate_system import LLMRequest
from debate_system.llm.base import BackendError
from debate_system.models import CRITERIA

MODEL = "gpt-5.4-mini-2026-03-17"
ENDPOINT = "https://api.openai.com/v1/responses"
OUTPUT_LIMIT = 1024
REASONING_EFFORT = "low"
OLLAMA_MODEL = "gpt-oss:20b"
OLLAMA_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": OUTPUT_LIMIT}
CANCELLED = "Model call cancelled by orchestrator timeout"
INTEGER = {"type": "integer"}
STRING = {"type": "string"}


def object_schema(properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


SCHEMAS = {
    "proposer": object_schema({"answer": INTEGER, "rationale": STRING}),
    "reviser": object_schema({"answer": INTEGER, "rationale": STRING}),
    "critic": object_schema(
        {
            "scores": object_schema({name: {"type": "number"} for name in CRITERIA}),
            "feedback": STRING,
        }
    ),
    "voter": object_schema({"ranking": {"type": "array", "items": STRING}}),
    "aggregator": object_schema({"final_answer": INTEGER, "summary": STRING}),
}
ANSWER_FIELDS = {"proposer": "answer", "reviser": "answer", "aggregator": "final_answer"}
# Task.prompt in the original runner specifies a string. Override that instruction
# consistently before sending the request to the schema-constrained provider.
OLD_FORMAT = "Put only the final integer, as a JSON string, in the answer field"
NEW_FORMAT = "Put only the final integer, as a JSON number, in the answer field"


def payload(request: LLMRequest, provider: str = "openai") -> dict:
    instructions = (
        request.system
        + "\nUse the supplied schema for the response. "
        + "For answer fields the schema specifies a JSON integer."
    )
    prompt = request.prompt.replace(OLD_FORMAT, NEW_FORMAT)
    if provider == "ollama":
        return {
            "model": OLLAMA_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        instructions + "\nJSON schema: " + json.dumps(SCHEMAS[request.role])
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": SCHEMAS[request.role],
            "think": REASONING_EFFORT,
            "keep_alive": "10m",
            "options": OLLAMA_OPTIONS,
        }
    return {
        "model": MODEL,
        "instructions": instructions,
        "input": prompt,
        "text": {
            "format": {
                "type": "json_schema",
                "name": f"benchmark_{request.role}",
                "strict": True,
                "schema": SCHEMAS[request.role],
            }
        },
        "reasoning": {"effort": REASONING_EFFORT},
        "max_output_tokens": OUTPUT_LIMIT,
        "store": False,
    }


def openai_text(response: dict) -> str:
    if not isinstance(response, dict) or response.get("status") != "completed":
        raise BackendError("OpenAI response did not complete")
    if response.get("model") != MODEL:
        raise BackendError("OpenAI response used a different model snapshot")
    parts = [
        part
        for item in response.get("output", [])
        if item.get("type") == "message" and item.get("role") == "assistant"
        for part in item.get("content", [])
    ]
    if any(part.get("type") == "refusal" for part in parts):
        raise BackendError("OpenAI response was a refusal")
    texts = [part.get("text") for part in parts if part.get("type") == "output_text"]
    if len(texts) != 1 or not isinstance(texts[0], str):
        raise BackendError("OpenAI response did not contain exactly one text output")
    return texts[0]


def ollama_text(response: dict) -> str:
    if not isinstance(response, dict) or response.get("done") is not True:
        raise BackendError("Ollama response did not complete")
    if response.get("done_reason") == "length":
        raise BackendError("Ollama output reached the token limit")
    message = response.get("message", {})
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise BackendError("Ollama response had no final text")
    return text


def completion(call: dict) -> str:
    if "error" in call:
        raise BackendError(call["error"])
    response = call["response"]
    text = (
        ollama_text(response) if call["request"]["model"] == OLLAMA_MODEL else openai_text(response)
    )
    try:
        result = json.loads(text)
    except ValueError as exc:
        raise BackendError("Model output was not valid JSON") from exc
    schema = SCHEMAS[call["role"]]
    if not isinstance(result, dict) or set(result) != set(schema["required"]):
        raise BackendError("Model output did not contain the required fields")
    if field := ANSWER_FIELDS.get(call["role"]):
        if type(result[field]) is not int:
            raise BackendError("Model answer field was not an integer")
        # Existing debate agents consume text answers. Convert the typed field only.
        result[field] = str(result[field])
    return json.dumps(result, ensure_ascii=False)


SAFE_API_ERROR_CODES = frozenset(
    {
        "billing_hard_limit_reached",
        "credit_balance_exhausted",
        "insufficient_quota",
        "rate_limit_exceeded",
        "slow_down",
        "server_is_overloaded",
        "invalid_api_key",
        "model_not_found",
        "unsupported_value",
    }
)


def describe_http_error(exc: HTTPError) -> str:
    """Keep the HTTP status and known error code, excluding provider messages and headers."""
    status = f"OpenAI HTTP {exc.code}"
    try:
        with exc:
            body = json.loads(exc.read(16_384))
    except (OSError, ValueError):
        return status
    details = body.get("error") if isinstance(body, dict) else None
    code = details.get("code") if isinstance(details, dict) else None
    if isinstance(code, str) and code in SAFE_API_ERROR_CODES:
        return f"{status} ({code})"
    return status


class NoRedirect(HTTPRedirectHandler):
    """Keep the request and its Authorization header on the configured endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class GPTBackend:
    def __init__(self, key: str, provider: str) -> None:
        self.key = key
        self.provider = provider
        self.opener = (
            build_opener(NoRedirect(), ProxyHandler({}))
            if provider == "ollama"
            else build_opener(NoRedirect())
        )
        self.calls: list[dict] = []

    def send(self, body: dict) -> dict:
        if self.provider == "ollama":
            response = api(self.opener, "chat", body)
            if isinstance(response.get("message"), dict):
                response["message"].pop("thinking", None)
            return response
        request = Request(
            ENDPOINT,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=HTTP_TIMEOUT) as response:
            return json.load(response)

    async def complete(self, request: LLMRequest) -> str:
        call = {"role": request.role, "request": payload(request, self.provider)}
        self.calls.append(call)
        start = perf_counter()
        try:
            call["response"] = await asyncio.to_thread(self.send, call["request"])
        except HTTPError as exc:
            call["error"] = (
                f"Ollama HTTP {exc.code}" if self.provider == "ollama" else describe_http_error(exc)
            )
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            call["error"] = f"{self.provider} transport/decoding error ({type(exc).__name__})"
        except asyncio.CancelledError:
            call["error"] = CANCELLED
            raise
        finally:
            call["wall_seconds"] = perf_counter() - start
        return completion(call)


class ReplayBackend:
    def __init__(self, calls: list[dict], provider: str) -> None:
        self.calls = deque(calls)
        self.provider = provider
        self.mismatch = False

    async def complete(self, request: LLMRequest) -> str:
        if not self.calls:
            self.mismatch = True
            raise AssertionError("request missing from evidence")
        call = self.calls.popleft()
        if call["role"] != request.role or call["request"] != payload(request, self.provider):
            self.mismatch = True
            raise AssertionError("recorded call does not match replayed request")
        if call.get("error") == CANCELLED:
            raise asyncio.TimeoutError
        return completion(call)


def protocol(provider: str) -> dict:
    return {
        "provider": provider,
        "model": OLLAMA_MODEL if provider == "ollama" else MODEL,
        "endpoint": "http://127.0.0.1:11434/api/chat" if provider == "ollama" else ENDPOINT,
        "runner_sha256": file_hash(Path(__file__)),
        "shared_runner_sha256": file_hash(DIRECTORY / "run.py"),
        "tasks_sha256": file_hash(TASK_FILE),
        "config": CONFIG.to_dict(),
        "max_output_tokens": OUTPUT_LIMIT,
        "reasoning_effort": REASONING_EFFORT,
    }


def trials(tasks: list[Task]):
    for index, task in enumerate(tasks):
        for arm in ARMS[:: 1 if index % 2 == 0 else -1]:
            yield task, arm


def selected_tasks(tasks: list[Task], category: str | None) -> list[Task]:
    return [task for task in tasks if category is None or task.category == category]


async def run(tasks: list[Task], path: Path, key: str, provider: str, category: str | None) -> None:
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=DIRECTORY, text=True
    ).strip()
    if path.exists():
        raise FileExistsError(path)
    preflight = GPTBackend(key, provider)
    runtime = {"python": platform.python_version(), "os": platform.platform()}
    if provider == "ollama":
        runtime["ollama"] = api(preflight.opener, "version")["version"]
        models = api(preflight.opener, "tags")["models"]
        model = next((entry for entry in models if entry["name"] == OLLAMA_MODEL), None)
        if model is None:
            raise SystemExit(f"Run ollama pull {OLLAMA_MODEL} before benchmarking")
        runtime["model_digest"] = model["digest"]
        runtime["model_details"] = model["details"]
    try:
        await preflight.complete(
            LLMRequest(
                "proposer",
                "Return the supplied integer in the answer field with a short rationale.",
                "Return the integer zero.",
            )
        )
    except BackendError as exc:
        if provider == "ollama" and (response := preflight.calls[0].get("response")):
            print("Ollama synthetic preflight response:", json.dumps(response)[:1000], flush=True)
        raise SystemExit(f"GPT preflight failed: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        write_record(
            output,
            {
                "kind": "manifest",
                "revision": revision,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "runtime": runtime,
                "protocol": protocol(provider),
                "category": category,
                "preflight": preflight.calls[0],
            },
        )
        for task, arm in trials(selected_tasks(tasks, category)):
            backend = GPTBackend(key, provider)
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
            print(f"{task.id} {arm}: {outcome['score']}", flush=True)


def summarize(rows: list[dict]) -> dict:
    outcomes = Counter(row["outcome"]["score"] for row in rows)
    calls = [call for row in rows for call in row["calls"]]
    call_errors: Counter[str] = Counter()
    for call in calls:
        try:
            completion(call)
        except BackendError as exc:
            call_errors[str(exc)] += 1
    usages = [
        call["response"]["usage"]
        for call in calls
        if isinstance(call.get("response"), dict)
        and isinstance(call["response"].get("usage"), dict)
    ]
    ollama_mode = any(call["request"]["model"] == OLLAMA_MODEL for call in calls)
    if ollama_mode:
        usages = [
            {"input_tokens": response["prompt_eval_count"], "output_tokens": response["eval_count"]}
            for call in calls
            if isinstance(response := call.get("response"), dict)
            and "prompt_eval_count" in response
            and "eval_count" in response
        ]
    durations = [row["wall_seconds"] for row in rows]
    return {
        "n": len(rows),
        "correct": outcomes["correct"],
        "accuracy": outcomes["correct"] / len(rows),
        "wrong": outcomes["wrong"],
        "invalid_format": outcomes["invalid_format"],
        "arm_errors": outcomes["arm_error"],
        "requests": len(calls),
        "call_errors": dict(sorted(call_errors.items())),
        "usage_reported_responses": len(usages),
        "input_tokens": sum(usage.get("input_tokens", 0) for usage in usages),
        "output_tokens": sum(usage.get("output_tokens", 0) for usage in usages),
        "reasoning_tokens": None
        if ollama_mode
        else sum(
            (usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
            for usage in usages
        ),
        "total_wall_seconds": math.fsum(durations),
        "median_wall_seconds": statistics.median(durations),
    }


async def replay(tasks: list[Task], path: Path, provider: str) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as source:
        manifest, *rows = [json.loads(line) for line in source]
    if manifest["kind"] != "manifest" or manifest["protocol"] != protocol(provider):
        raise ValueError("manifest does not match this GPT runner and fixture")
    expected = list(trials(selected_tasks(tasks, manifest["category"])))
    if [(row["task"], row["arm"]) for row in rows] != [(t.id, a) for t, a in expected]:
        raise ValueError("missing, duplicate, or out-of-order attempts")
    for (task, arm), row in zip(expected, rows, strict=True):
        backend = ReplayBackend(row["calls"], provider)
        outcome = await evaluate(backend, task, arm)
        if backend.mismatch or backend.calls or outcome != row["outcome"]:
            raise ValueError(f"replay differs for {task.id} {arm}")
    return manifest, rows


async def verify(tasks: list[Task], paths: list[Path], provider: str) -> dict:
    manifests = []
    rows = []
    for path in paths:
        manifest, shard = await replay(tasks, path, provider)
        manifests.append(manifest)
        rows.extend(shard)
    if provider == "ollama":
        model_digests = {manifest["runtime"]["model_digest"] for manifest in manifests}
        runtime_versions = {manifest["runtime"]["ollama"] for manifest in manifests}
        if len(model_digests) != 1 or len(runtime_versions) != 1:
            raise ValueError("the Ollama shards used different model digests or runtime versions")
    pairs: dict[str, dict[str, bool]] = {}
    for row in rows:
        scores = pairs.setdefault(row["task"], {})
        if row["arm"] in scores:
            raise ValueError(f"duplicate trial for {row['task']} {row['arm']}")
        scores[row["arm"]] = row["outcome"]["score"] == "correct"
    if len(paths) > 1 and set(pairs) != {task.id for task in tasks}:
        raise ValueError("the combined shards do not cover the full fixture")
    paired = Counter((pair["baseline"], pair["debate"]) for pair in pairs.values())
    return {
        "manifests": manifests,
        "arms": {arm: summarize([row for row in rows if row["arm"] == arm]) for arm in ARMS},
        "paired": {
            "both_correct": paired[True, True],
            "baseline_only": paired[True, False],
            "debate_only": paired[False, True],
            "neither_correct": paired[False, False],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("evidence", type=Path, nargs="+")
    parser.add_argument("--provider", choices=("openai", "ollama"), default="openai")
    tasks = [Task(**row) for row in json.loads(TASK_FILE.read_text(encoding="utf-8"))]
    parser.add_argument("--category", choices=sorted({task.category for task in tasks}))
    args = parser.parse_args()
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("duplicate task IDs")
    if args.command == "run":
        key = os.environ.get("OPENAI_API_KEY", "")
        if args.provider == "openai" and not key:
            parser.error("set OPENAI_API_KEY in the process environment")
        if len(args.evidence) != 1:
            parser.error("run takes one output path")
        asyncio.run(run(tasks, args.evidence[0], key, args.provider, args.category))
    else:
        if args.category is not None:
            parser.error("verify reads the category from the run manifest")
        print(json.dumps(asyncio.run(verify(tasks, args.evidence, args.provider)), indent=2))


if __name__ == "__main__":
    main()
