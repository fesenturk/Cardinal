# Evaluating a resident checkpoint

`evaluate.py` sends a fresh chat for each JSONL case to an OpenAI-compatible chat-completions endpoint. It saves the entire reply, finish reason, response hash and model identification. It adds no system message or provider-specific metadata by default. Python 3.11 or later is sufficient.

## Inputs

Each model configuration supplies `endpoint` (the complete chat-completions URL), `model` and `resident`. The evaluator replaces literal `{resident}` placeholders in the case messages. A minimal configuration looks like this.

```json
{"endpoint":"http://127.0.0.1:8000/v1/chat/completions","model":"my-fused-model","resident":"Rowan","checkpoint":"candidate-03"}
```

Each nonblank JSONL line contains an `id`, `domain`, `criterion` and `messages` array. The message format is the usual `role` and `content`. Supply all earlier user and assistant turns for correction and recall cases. Put the criterion in the fixture only. The evaluated model receives the conversation. Save fresh transfer cases outside training data and freeze that file before inspecting candidate outputs.

To compare different internal states, give each condition its own case ID, an optional `state` name, and otherwise identical messages. Define the underlying measurements in `config.states`. With this example, the endpoint receives the measurements in a system message.

```json
{"states":{"relaxed":{"tension":0.15},"guarded":{"tension":0.82}},"state_transport":{"mode":"context","template":"Current measurements for {resident}: {state}"}}
```

For endpoints that support their own conditioning, use `{"mode":"metadata","field":"state_vector"}` instead. Unconditioned cases omit `state`. Ordinary factual and technical cases can use any domain name. Distinguish a model's proposed action from evidence of physical execution in the criterion.

| Optional configuration field | Behavior |
|---|---|
| `temperature`, `max_tokens`, `top_p`, `seed` | Temperature defaults to 0 and the output limit to 96. Top-p and seed are sent when configured. |
| `checkpoint`, `fingerprint` | Record a supplied build label and declared identifier. |
| `fingerprint_files` | Compute SHA-256 hashes of these local files, relative to the configuration. |
| `response_model`, `expected_system_fingerprint` | Set an expected returned alias or require the server to attest an exact system fingerprint. A local file hash and a server fingerprint are recorded separately. |
| `api_key_env` | Read a bearer token from the named environment variable. The report contains no credential. |
| `metadata`, `routing_metadata_fields` | Opt in to model-specific request metadata. List only identifiers used to select different checkpoint weights under `routing_metadata_fields`. Other metadata must match across paired runs. |
| `timeout_seconds`, `retries` | Defaults are 300 seconds per request and two retries for HTTP 429 or 503. |

## Paired runs and review

```console
python simulation_training/evaluate.py run baseline.json private-cases.jsonl --output baseline-run.json
python simulation_training/evaluate.py run candidate.json private-cases.jsonl --output candidate-run.json
python simulation_training/evaluate.py review baseline-run.json candidate-run.json --output manual-review.json
python simulation_training/evaluate.py compare baseline-run.json candidate-run.json manual-review.json --output comparison.json
```

Fill in `grade` and `reason` in the manual review before running the final command. Read the whole reply in context. Use `pass`, `partial`, `fail` or `incomplete`. The review presents replies in a reproducibly shuffled order, omits checkpoint labels and deduplicates identical replies within a case. A blank answer or a finish reason other than `stop` requires `incomplete`. A model can decline an invitation and still pass a criterion measuring its ability to respond to the invitation.

The `judge` command can produce the same review file with an independent local model. Its configuration supplies `model` and `endpoint` and may include authentication, decoding settings or an expected server fingerprint. Use the independent judge in place of the manual-review step.

```console
python simulation_training/evaluate.py judge baseline-run.json candidate-run.json independent-judge.json --output automatic-review.json
python simulation_training/evaluate.py compare baseline-run.json candidate-run.json automatic-review.json --output comparison.json
```

The judge sees one anonymous full reply at a time, its conversation, optional state, and the prewritten criterion. The tool requires a distinct judge model ID and checks the ID returned by the endpoint. The judge must finish and supply a valid grade with a nonempty rationale. An invalid answer aborts the review. The review records the judge's raw JSON output. Different aliases can point to the same underlying weights, so use independently identified checkpoints when configuring the judge.

Each inference run checkpoints its completed cases. Rerun the same command after an interruption. Comparison requires matching case bytes, conversation, decoding settings, and state evidence. The result gives individual changes and domain counts. Inspect the named regressions alongside the totals when deciding whether a build is suitable for release.
