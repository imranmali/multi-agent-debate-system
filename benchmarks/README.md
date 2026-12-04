# Paired local model benchmark

The study measures whether this repository's debate workflow changes exact-answer
accuracy, latency and token use on the same questions within each model.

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
