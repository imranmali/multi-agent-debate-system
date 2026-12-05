# Multi-agent debate benchmarks

## Output-format audit

The original local-model run recorded **25 invalid answers in 96 trials (26.0%)**.
An offline audit recovered an explicit integer from a complete JSON object in 11
of those trials. The other 14 stayed invalid under this audit. One recovered
answer was correct, so the aggregate exact-answer count moved from 2/96 to 3/96.
These are post-hoc scoring results on the original responses.

| Model | Arm | Original invalid | Invalid after complete-JSON audit | Original correct | Correct after audit |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen2.5:3b` | Baseline | 5/24 | 2/24 | 1/24 | 1/24 |
| `qwen2.5:3b` | Debate | 5/24 | 3/24 | 0/24 | 1/24 |
| `llama3.2:3b` | Baseline | 11/24 | 5/24 | 0/24 | 0/24 |
| `llama3.2:3b` | Debate | 4/24 | 4/24 | 1/24 | 1/24 |

The 11 recoveries came from six JSON numbers where the parser expected a string,
three replies using the other arm's field name, and two serialized answer objects.
Nine more replies hit the token limit after emitting a complete candidate integer
but before closing the JSON. All nine candidates were wrong. Five replies contained
no recoverable integer under these rules. The audit checks only explicit answer
fields, and the historical primary scores below retain the original rules.

See the [machine-readable audit](evidence/format-audit.json) or reproduce it after installing the project.

```bash
python benchmarks/audit_formats.py
```

## Structured GPT benchmark

The [GPT runner](run_gpt.py) evaluates the same 24 tasks and alternates the order
of the baseline and debate arms. Both use the pinned GPT-5.4 mini snapshot
`gpt-5.4-mini-2026-03-17`, low reasoning effort and a 1,024-token output budget
per request. The OpenAI Responses API enforces a role-specific JSON schema and an
integer answer field. The runner converts that field to text for the existing
orchestrator and scores exact equality against the key. It sends task questions
and debate context to the API. Answer keys stay local to the scorer.

The GPT run reports correct, wrong, invalid-format and failed trials out of all
attempts, plus paired outcomes, latency, request counts and reported token usage.
Call failures are recorded even when the debate orchestrator produces a fallback
answer. A preflight request checks provider access and schema compatibility before
measured trials. There are no automatic retries. Calls incur API usage charges.

**Live GPT results are pending a credentialed run.** The model and response
contract both differ from the historical run. A cross-model comparison cannot
isolate the effect of structured output on its own.

On GitHub, configure the `OPENAI_API_KEY` repository Actions secret and run the
[GPT benchmark workflow](https://github.com/imranmali/multi-agent-debate-system/actions/workflows/gpt-benchmark.yml) on `main`.
Download the evidence artifact, which contains the measured JSONL and its replayed
summary. To run locally with the key already in the process environment:

```bash
python benchmarks/run_gpt.py run /tmp/debate-gpt/gpt-5.4-mini.jsonl
python benchmarks/run_gpt.py verify /tmp/debate-gpt/gpt-5.4-mini.jsonl > /tmp/debate-gpt/summary.json
```

## GPT-OSS on Ollama

The same structured runner supports OpenAI's open-weight `gpt-oss:20b` through
a local Ollama server. Both arms use named low reasoning effort, seed 42, temperature
0, and a role-specific JSON schema. The same 24-task fixture and exact scorer apply.
This run uses no OpenAI API key. Ollama lists the model download at about 14 GB.

```bash
ollama pull gpt-oss:20b
python benchmarks/run_gpt.py run /tmp/debate-gpt-oss/results.jsonl --provider ollama
python benchmarks/run_gpt.py verify /tmp/debate-gpt-oss/results.jsonl --provider ollama
```

The [Ollama GitHub Actions workflow](https://github.com/imranmali/multi-agent-debate-system/actions/workflows/ollama-benchmark.yml)
runs one fixture category per CPU runner and verifies all four shards together.
Artifacts retain final model replies, Ollama usage and the model digest for each shard.
The optional reasoning trace is excluded from evidence. Timings across parallel
shards report per-trial elapsed time and summed arm time.

### GPT-OSS results

The 5 December 2026 run evaluated all 24 questions with both arms. It used `gpt-oss:20b` (MXFP4) on CPU with Ollama 0.40.3. Provider API fees were USD 0.

| Arm | Correct | Accuracy | Wrong integers | Invalid format | Arm errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 22/24 | 91.67% | 2 | 0 | 0 |
| Debate | 24/24 | 100.00% | 0 | 0 | 0 |

| Both correct | Baseline only | Debate only | Neither correct | Debate minus baseline |
| ---: | ---: | ---: | ---: | ---: |
| 22 | 0 | 2 | 0 | +8.33 pp |

| Arm | Requests | Calls with errors | Responses with token counts | Prompt tokens | Output tokens | Median seconds per trial | Summed trial seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 24 | 0 | 24 | 7,431 | 6,308 | 51.38 | 1228.69 |
| Debate | 231 | 63 | 168 | 70,787 | 31,253 | 377.18 | 9211.49 |

Debate answered two additional questions correctly, `mod-05` and `mod-06`, for an
8.33 percentage point gain on this fixture. Its median trial took 7.34 times as
long and it made 231 requests versus 24 for the baseline.

Ollama timed out on 63 debate requests. The orchestrator still returned a scored
answer for every trial. Token totals cover responses that reported usage.

The fixture has four templates with six questions each and the debate arm uses additional inference requests. The comparison measures these end-to-end workflows on this fixture. Timing sums exclude model setup and add per-trial elapsed times across the four parallel runners.

- [GitHub Actions run and verifier](https://github.com/imranmali/multi-agent-debate-system/actions/runs/47454146441)
- [Pinned runner revision](https://github.com/imranmali/multi-agent-debate-system/commit/56823e0da3a86d41cc7af45131a7800e431f6be8)
- [Verified JSON summary](evidence/gpt-oss-20b-ollama-summary.json)
- [Evidence archive with all four JSONL shards](evidence/gpt-oss-20b-ollama-evidence.zip)

Replay the published archive from the repository root.

```bash
unzip benchmarks/evidence/gpt-oss-20b-ollama-evidence.zip -d /tmp/debate-gpt-oss-evidence
PYTHONPATH=src python benchmarks/run_gpt.py verify /tmp/debate-gpt-oss-evidence/*.jsonl --provider ollama
```

## Original paired local-model benchmark

The study measures whether this repository's debate workflow changes exact-answer
accuracy, latency and token use on the same questions within each model.

## Results

Qwen scored one fewer correct answer with debate and Llama scored one more.
Debate took longer and consumed more tokens for both models. Each run used Q4_K_M
weights on the same Apple M4 with Ollama 0.40.3 and Python 3.12.14.
[Benchmark source revision](https://github.com/imranmali/multi-agent-debate-system/commit/7abe9cec65b0fcf9e940b183ef6c2268686c6737)

| Model | Arm | Correct | Accuracy | Wrong integers | Invalid format | Arm errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:3b` | Baseline | 1/24 | 4.17% | 18 | 5 | 0 |
| `qwen2.5:3b` | Debate | 0/24 | 0.00% | 19 | 5 | 0 |
| `llama3.2:3b` | Baseline | 0/24 | 0.00% | 13 | 11 | 0 |
| `llama3.2:3b` | Debate | 1/24 | 4.17% | 19 | 4 | 0 |

| Model | Both correct | Baseline only | Debate only | Neither correct | Debate minus baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:3b` | 0 | 1 | 0 | 23 | −4.17 pp |
| `llama3.2:3b` | 0 | 0 | 1 | 23 | +4.17 pp |

| Model | Arm | Requests | Prompt tokens | Output tokens | Total wall seconds | Median wall seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:3b` | Baseline | 24 | 4,404 | 1,983 | 71.82 | 2.47 |
| `qwen2.5:3b` | Debate | 240 | 70,677 | 14,680 | 610.60 | 25.74 |
| `llama3.2:3b` | Baseline | 24 | 4,647 | 3,109 | 153.40 | 6.00 |
| `llama3.2:3b` | Debate | 249 | 80,499 | 19,199 | 1,035.99 | 42.68 |

All 96 trials and 537 measured requests completed, with zero transport or agent
errors. The token cap stopped 2 Qwen baseline and 2 Qwen debate calls, and 6 Llama
baseline and 10 Llama debate calls. All 48 debates reached consensus. Qwen stopped
after one round on all 24 tasks. Llama used a second round on one task.
Ollama reported token counts for every measured request. Provider fees were USD 0.

Both correct answers came from queue simulation. On `queue-01`, the Qwen baseline
was correct and its debate answer failed the format check. On `queue-04`, the
Llama debate was correct and its baseline failed the format check. A single
question changes an arm's accuracy by 4.17 percentage points, and the low scores
leave little room to measure deterioration. These results provide little evidence
about the direction of an accuracy effect beyond this fixture.

## Protocol

- **Sample.** [24 authored questions and worked keys](tasks.json), six each in modular
  arithmetic, finite counting, queue simulation and shortest paths. The fixture is fixed
  before inference. Every task has one integer answer and appears exactly once per arm
  and model. The six per category are variations of the same task template.
- **Baseline.** One local chat completion with a direct answer and a brief rationale.
  The question and answer-format instructions are shared across arms. The baseline uses
  a neutral system prompt; the debate uses the repository's role-specific prompts.
- **Debate.** The normal `DebateOrchestrator` runs each model in every role. It uses
  three personas, up to two rounds, weighted Borda voting, consensus threshold 0.6,
  self-vote disabled and the default confidence weights. The primary outcome is the
  orchestrator's emitted final answer, including its normal fallback behavior.
- **Inference.** Ollama on loopback with two quantized 3B model IDs, JSON mode,
  temperature 0, seed 42, context 4096 and 192 generated tokens maximum per call.
  One warmup request per model precedes timing. Trials run serially within each
  model, with the arm order alternating by fixture index. Agents within a phase submit
  concurrent requests. HTTP timeout is 120 seconds and the orchestration timeout
  is 130 seconds. The client makes no retries.
- **Scoring.** After the arm's normal answer extraction, strip surrounding whitespace
  and require a single signed or unsigned ASCII decimal integer. Credit requires exact
  equality with the key. Prose, malformed results, and arm errors score zero and remain
  in the denominator. The verifier replays the logged responses through the existing
  parsers and orchestrator, matches every request payload and checks each stored outcome.
- **Resources.** Wall time covers the complete arm from request setup through final
  scoring and excludes warmup. Token totals sum Ollama's reported prompt and evaluation
  counts across all completed responses, including any undesired completions. The local
  run incurs USD 0 in provider fees. Hardware and electricity costs are unmeasured.

## Reproduce

With Python 3.10+ and a running [Ollama server](https://ollama.com/) listening on
`127.0.0.1:11434`, use a fresh output directory from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
python benchmarks/run.py run qwen2.5:3b /tmp/debate-reproduction
python benchmarks/run.py run llama3.2:3b /tmp/debate-reproduction
python benchmarks/run.py verify /tmp/debate-reproduction > /tmp/debate-reproduction/summary.json
```

Match the full model digests and Ollama version in the evidence manifests. Model tags
can change. Every measured request contains its exact system prompt, user prompt and
generation options. Live output and timing can vary with hardware, runtime and caching.
Offline verification replays responses and requires no model installation or network.

This study is exploratory. The 24 task instances share four templates, there is one
generation per task and arm, and both models are small local checkpoints. The debate
receives a larger inference budget through its additional calls, so the comparison
measures the end-to-end workflows under their respective budgets. Accuracy is an
exact-output measure and does not grade the rationale or calibrate debate confidence.

## Evidence and offline verification

- [Qwen2.5 3B raw JSONL](evidence/qwen2.5-3b.jsonl)
- [Llama 3.2 3B raw JSONL](evidence/llama3.2-3b.jsonl)
- [Machine-readable results and run manifests](evidence/summary.json)

```bash
python benchmarks/run.py verify benchmarks/evidence > /tmp/verified-debate-summary.json
diff -u benchmarks/evidence/summary.json /tmp/verified-debate-summary.json
```

Each JSONL starts with a manifest containing the benchmarked Git revision, source and
fixture hashes, model digest, quantization, runtime, warmup and configuration. It then
keeps every measured trial with its call payloads, unedited model responses, timings and
errors. Debate records also include the parsed proposals, critiques, votes and final outcome.
