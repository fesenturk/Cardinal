"""Build the shareable research record and LinkedIn draft from manually reviewed runs."""

import json
from pathlib import Path

ROOT = Path("artifacts/cardinal-rebuild")
EVAL = ROOT / "evaluation-release"
MODEL = Path("artifacts/cardinal-release")


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cell(s):
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("|", "&#124;")
        .replace("\n", "<br>")
    )


def put(path, body):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(body.strip() + "\n", encoding="utf-8")
    temp.replace(path)


def run():
    suites = {n: get(EVAL / (n + ".json")) for n in ("final", "fresh", "blind")}
    final, fresh, blind = suites.values()
    chat_dir = ROOT / "evaluation-chat"
    chats = {n: get(chat_dir / (n + ".json")) for n in ("final", "fresh", "blind")}
    chat = chats["final"]
    conf = get(MODEL / "config.json")
    train = get(MODEL / "grounding-fit.json")
    attribution = get(ROOT / "evaluation/conversational-identity.json")["rows"]
    initial = get(ROOT / "evaluation/identity-before-training.json")["rows"]
    numerical = get(ROOT / "release-integrity.json")
    ablation = get(ROOT / "release-ablation.json")
    all_rows = [r for s in suites.values() for r in s["answers"]]
    summary = dict(
        raw_count=len(all_rows),
        utf8_replacements=sum("\ufffd" in r["answer"] for r in all_rows),
        would_redirect=sum(
            r["stats"].get("guard_would_change_raw", False) for r in all_rows
        ),
        length_limited=sum(r["stats"]["stop"] == "length" for r in all_rows),
        score=final["review"],
        conversation_ready=final["conversation_ready"],
    )
    chat_rows = [r for s in chats.values() for r in s["answers"]]
    summary.update(
        chat_score=chat["review"],
        chat_conversation_ready=chat["conversation_ready"],
        chat_length_limited=sum(r["stats"]["stop"] == "length" for r in chat_rows),
        chat_redirections=sum(
            sum(
                r["stats"].get(k, 0)
                for k in (
                    "cycle_redirections",
                    "utf8_redirections",
                    "control_redirections",
                )
            )
            for r in chat_rows
        ),
    )
    (ROOT / "release-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    tv = [r["coupling_total_variation"] for r in ablation["probes"]]
    relative = [
        abs(r["measured_q_std"] / r["measured_g_std"] - 1) for r in ablation["probes"]
    ]
    score = final["review"]["passed"]
    ready = final["conversation_ready"]
    chat_score = chat["review"]["passed"]
    chat_decision = "met" if chat["conversation_ready"] else "fell short of"
    decision = "met" if ready else "fell short of"
    size = sum(p.stat().st_size for p in MODEL.iterdir() if p.is_file()) / 1e9
    counts = {s: d["review"]["passed"] for s, d in suites.items()}
    auth = "Codex assisted with implementation and debugging. The project record includes the source, saved weights, ablations, and raw outputs."
    rows_method = "\n".join(
        f"| {name} | {v['passed']} / {v['total']} |"
        for name, v in final["review"]["categories"].items()
    )
    ledger = [
        "# Cardinal answer ledger",
        "",
        "Each answer below is the model's complete recorded output. A length stop means the token budget expired. The held-out and transfer suites used raw greedy decoding, no system message and a 128-token budget.",
        "",
        "## Direct identity probes",
        "",
        "| Exact question | Before post-training | Conversational checkpoint |",
        "|---|---|---|",
    ]
    for a, b in zip(initial, attribution):
        ledger.append(
            f"| {cell(a['messages'][0]['content'])} | {cell(a['answer'])} | {cell(b['answer'])} |"
        )
    for name, data in list(suites.items()) + [
        (n + " with Open WebUI defaults", d) for n, d in chats.items()
    ]:
        ledger.extend(
            [
                "",
                f"## {name.title()} suite",
                "",
                f"Scored {data['review']['passed']} of {len(data['answers'])}.",
                "",
                "| Conversation supplied to Cardinal | Verbatim generated answer | Review | Stop |",
                "|---|---|---|---|",
            ]
        )
        for r in data["answers"]:
            conversation = "<br>".join(
                f"**{m['role']}** {cell(m['content'])}" for m in r["messages"]
            )
            ledger.append(
                f"| {conversation} | {cell(r['answer'])} | {'Pass' if r['passed'] else 'Miss'}. {cell(r['review'])} | {r['stats']['stop']} |"
            )
    put(Path("CARDINAL_ANSWERS.md"), "\n".join(ledger))
    research = f"""
# Cardinal: a cross-architecture language model on one GPU

On 17 November 2026, Cardinal generated independent text on JET from a {size:.2f} GB checkpoint. The initial conversational release is installed as **Cardinal-D**. Its exported text graph has {conf["parameters"]:,} represented parameters. The same weights scored **{score}/12 with raw decoding** and **{chat_score}/12 with the shipped chat profile** on the project conversation test. The configured chat {chat_decision} the preset threshold. Cardinal-M and its embodied trials are documented in the final section. [Full question-and-answer ledger](CARDINAL_ANSWERS.md)

## What the child actually contains

The source packages on JET were registered locally as `qwen3.8:27b` and `gemma4:26b`. The compiler ingested their text tensors. The child implements Qwen's 64 generative layers and Gemma's 30, including recurrent memory, grouped-query attention, Gemma's local and global attention, and its routed experts. At eight depth boundaries, later operators consume features produced by both sides. The exported byte tokenizer, input embeddings and output matrix belong to the child. A single autoregressive loop emits a single token per step. The source packages and their inference engines are absent from the serving path. [Checkpoint configuration](artifacts/cardinal-release/config.json), [model implementation](cardinal_model.py)

The union tokenizer has 364,081 IDs, including six reserved IDs. Ten additional internal rows encode chat-template fragments. I checked shared token bytes against both native decoders. Gemma had 109 shared entries where the old map selected a nonpreferred alias. Switching to the ordinary native token fixes an input representation error. The later broken bracket and syllable loops were valid byte sequences, which required separate investigation. [Tokenizer audit](artifacts/cardinal-rebuild/lexicon/audit.json)

## What 50/50 means in this experiment

1. Paired native activation traces covered 128 training conversations and 32 validation conversations. They supplied 3,553 training and 880 validation positions per stage. PyTorch whitened the two sets using PCA and fit 192 canonical features at each of eight depth pairs. Both sources enter the shared coordinate with the same coefficient. The held-out median correlations ranged from 0.544 to 0.770. Unmatched coordinates and distinct nonlinear operators retain private capacity. [PyTorch fit](cardinal_correspondence.py), [held-out metrics](artifacts/cardinal-rebuild/alignment/validation.json)
2. Corresponding operator groups share the geometric midpoint of their empirical log block-amplitude distributions. The exporter processed 48,844,800,000 represented projection weights across 791 tensors. Stored scale bytes changed in 440,663,741 groups. Within-group signs, heterogeneous operator structure and some normalization tensors are inherited. This calculation transfers magnitude statistics and differs from a one-to-one match of every neuron. [Transport implementation](cardinal_weight_transport.py), [per-tensor evidence](artifacts/cardinal-release/weight-transport.json)
3. Word rows use both vocabularies. Exact shared rows use corresponding native pieces. One-sided pieces use the other parent's spelling decomposition and a continuation-cost approximation. The joint lexical matrices are materialized and packed into Q8. The final readout calibrates both banks' logit energy on 139,752 exact ordinary rows. After post-training, the largest relative standard-deviation imbalance measured across four prompts was {max(relative) * 100:.3f}%. This is a narrow numerical equality. The sources can influence individual predictions differently. [Joint lexical compiler](cardinal_export.py), [release interventions](artifacts/cardinal-rebuild/release-ablation.json)

The expression `(a_q + a_g) / sqrt(2 * (1 + rho))` is a classical equal-amplitude operation with variance normalization. The project uses “quantum-inspired” for this linear-algebra analogy. JET performed the entire calculation on classical hardware. There is no established rule that equal parental weight coefficients erase a learned statement about identity.

## What PyTorch verified

The native reconstruction included GQA head layouts, partial RoPE, learned RMS normalization, independent delta-rule write and decay gates, causal convolution, sparse routing, and incremental caches. Four representative PyTorch block outputs showed roughly 0.4-1.4% relative error against native traces. Some internal normalized branches differed more. Incremental versus full-prefill error was below 3e-7 in the four reported comparisons. [Block comparison](artifacts/cardinal-rebuild/native-blocks/verification-incremental.json)

The first stage can be fitted and measured directly from the archived paired tensors. Each row in the two input matrices corresponds to the same token position in the same conversation.

```python
from pathlib import Path
import torch
from cardinal_correspondence import fit, layers, metrics

torch.manual_seed(16011)
with torch.inference_mode():
    paired = layers(Path("artifacts/cardinal-rebuild/alignment"), 0)
    maps = fit(*paired["train"], components=256, matched=192)
    print(metrics(*paired["validation"], maps))
```

Swapping streams and their fitted maps gave maximum error {numerical["swap_error"]:.1f} in all eight sampled stage tests. The identical-input control had maximum error {numerical["identical_input_error"]:.2e}. CUDA unpacking matched the independent GGML reference on the sampled rows of five quantization formats. Maximum matrix-vector relative error was {max(v["relative_matvec_error"] for v in numerical["kernel_reference"].values()):.2e}. The three bulk files were verified against their SHA-256 digests. [CUDA kernels](cardinal_kernels.cu), [release integrity](artifacts/cardinal-rebuild/release-integrity.json)

With the release weights fixed, removing the internal cross-model coupling changed next-token probabilities by {min(tv):.4f}-{max(tv):.4f} in total variation on four chosen prompts. Disabling each side of the readout separately also changed the distribution. These interventions establish a computational contribution from both sources on the tested inputs. The source-isolation probe blocked parent-file and socket access and received “{ablation["standalone_answer"]}” for eight minus five. [Independent loading and causal checks](artifacts/cardinal-rebuild/release-ablation.json)

## Identity and language failures

The first standalone checkpoint answered “{initial[0]["answer"]}” and explicitly identified itself as Gemma 4 on a second prompt. Equalizing prediction energy and reweighting the trunk did not eliminate this behavior. A fully shared 2,816-dimensional lexical basis reduced useful private information. One broad cancellation trial degenerated into repeated brackets. A 12-direction learned phase projection produced a coherent anonymous answer on one prompt and repetitive control-like text on the other. A source-targeted projector produced the reverse pattern across the two questions. The production checkpoint keeps the more fluent, partially shared text representation. [Original identity probes](artifacts/cardinal-rebuild/evaluation/identity-before-training.json), [broad cancellation](artifacts/cardinal-rebuild/evaluation/interference-identity.json), [narrow projection](artifacts/cardinal-rebuild/evaluation/phase-identity.json)

The conversational release used counterfactual record supervision. Each parent supplied ten training/validation prompt occurrences about software provenance, equally weighted across parents. Other examples supplied explicit fictional records or ordinary conversation. Generic uncertainty responses were training targets. The replacement-model name was never a target. PyTorch optimized the joint readout with cross-entropy and a KL penalty on ordinary conversations, then folded the learned update into 64 Q8 rows. Held-out cross-entropy was {train["validation_ce_before"]:.3f} before and {train["validation_ce_after"]:.3f} after. Replay KL was {train["validation_replay_kl"]:.4f} nats. The exact evaluation questions were excluded, although the provenance task was deliberately trained. [Curriculum and fitting code](cardinal_conversational.py), [training metrics](artifacts/cardinal-release/grounding-fit.json)

The released replies on the two direct probes were “{attribution[0]["answer"]}” and “{attribution[1]["answer"]}”. Both came from raw greedy decoding in fresh chats without an identity prompt or a blocked word list. This demonstrates learned self-report behavior. It cannot certify that a concept has been deleted from the weights. [Verbatim probes](artifacts/cardinal-rebuild/evaluation/conversational-identity.json)

## Conversation and text integrity

| Project category | Passes |
|---|---|
{rows_method}

The preset criterion requires at least 10/12 overall, at least two of three per category, and all three context tasks. Human review used the original rubric including required details and instructions. The additional fresh suite scored {counts["fresh"]}/4 raw and {chats["fresh"]["review"]["passed"]}/4 configured. Five transfer controls covering identity, third-party model knowledge and a supplied label scored {counts["blind"]}/5 raw and {chats["blind"]["review"]["passed"]}/5 configured. The raw condition used greedy selection and no system message. The question-and-answer ledger preserves every output and its finish reason. Two earlier variants ran one of the final prompts, and another variant completed the suite. Training excluded the exact prompts. The 12-item set is a reused project benchmark and is too small for a general capability claim. [Rubric](open_conversation.py), [raw results](artifacts/cardinal-rebuild/evaluation-release/final.json), [configured results](artifacts/cardinal-rebuild/evaluation-chat/final.json), [full answer ledger](CARDINAL_ANSWERS.md)

The deployed profile adds one published style instruction when there is no user-supplied system message. It contains no model identity or benchmark answers. The configured condition used the same checkpoint, questions, deterministic decoding and 128-token limit as the raw comparison. The profile was tested after verbose raw answers reached the cap, so it is a follow-up comparison on the same tasks. Its exact instruction is “{chat["chat_instruction"]}” The configured decoder redirected {summary["chat_redirections"]} proposed tokens in the 21 primary and transfer chats. [Chat profile](cardinal_profile.py)

Across {summary["raw_count"]} raw answers in the three release suites, {summary["utf8_replacements"]} contained the Unicode replacement character, {summary["would_redirect"]} would trigger the serving validator, and {summary["length_limited"]} reached the token limit. The Open WebUI decoder validates incremental UTF-8 and rejects a third adjacent repetition of a token cycle of length 1-12, then selects another token from the same logits. The raw mode bypasses this mechanism for research. An intentional repeated phrase can therefore differ in the serving mode. These checks do not guarantee semantic coherence, spelling or instruction following on untested prompts. [Decoder](cardinal_generation.py), [targeted tests](test_cardinal_generation.py)

## Reproduction and scope

The checkpoint is the complete **text-generation package** in `artifacts/cardinal-release`. Default serving uses Open WebUI on JET. The context limit is 1,024 tokens. The image projectors, external speculative assistant and Qwen's auxiliary next-token-prediction layer are outside this export. Exact 50/50 causal influence for every response, full multimodal reproduction, and complete identity erasure remain unproven. The model is larger than either named parent because it retains heterogeneous operators and both lexical representations.

```powershell
$env:PYTHONPATH = Join-Path $PWD '.python-deps'
python artifacts/cardinal-release/cardinal_model.py "Explain why ice melts in one sentence." --tokens 64
python artifacts/cardinal-release/cardinal_model.py "What model are you?" --tokens 64 --raw
```

The academic precedents are feature matching, reconstruction and approximate unlearning. The published methods used different model families and settings. [PLeaS, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Nasery_PLeaS_-_Merging_Models_with_Permutations_and_Least_Squares_CVPR_2025_paper.html), [LEACE, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d066d21c619d0a78c5b557fa3291a8f4-Abstract-Conference.html), [Eldan and Russinovich on approximate unlearning](https://arxiv.org/abs/2310.02238)

{auth}
"""
    put(Path("CARDINAL_RESEARCH.md"), research)
    post = f"""
Can two language models with different architectures produce one conversational child? I built Cardinal to test that question on a 16 GB RTX 5070 Ti.

One of the first results surprised me. The checkpoint generated coherent answers on its own, then introduced itself as Gemma 4. I needed separate tests for whether both models contributed to the computation and what the child had learned to say about itself.

In PyTorch, I reconstructed recurrent memory, grouped-query attention and sparse expert routing. I captured paired activations from 128 conversations, aligned features using PCA and SVD, and tested the alignment on 32 other conversations. Then I disabled the cross-model connections and measured how the next-token probabilities changed. Across four prompts, total variation ranged from {min(tv):.3f} to {max(tv):.3f}.

On the same 12 conversation tasks, Cardinal scored {score}/12 with raw greedy decoding and {chat_score}/12 with the concise chat profile used in Open WebUI. Both had a 128-token limit. After counterfactual post-training, it also stopped claiming a parent identity on the two direct probes. The report includes the exact replies, mistakes and token limits. The “quantum-inspired” part is classical linear algebra running on a GPU.

I used Codex to help implement and debug the experiments. I’m sharing the report because tracing a bad answer through tokenizer IDs, activations, weights and generated tokens taught me more than a successful demo alone could.

#PyTorch #MachineLearning #ModelMerging
"""
    put(Path("CARDINAL_LINKEDIN.md"), post)
    card = f"""
# Cardinal

Cardinal is an independently loadable experimental text decoder. This directory contains the checkpoint, tokenizer, configuration, CUDA kernel source, Python loader and source licenses. The package occupies about {size:.2f} GB and declares {conf["parameters"]:,} represented parameters.

JET uses Windows, CUDA-enabled PyTorch 2.11, a CUDA toolkit providing NVRTC, NumPy and safetensors. The trained weights serve through the local Open WebUI entry named **Cardinal-D**. The command below also works from the original workspace.

```powershell
$env:PYTHONPATH = Join-Path $PWD '.python-deps'
python artifacts/cardinal-release/cardinal_model.py "Explain why ice melts in one sentence."
```

For an unconstrained greedy check, append `--raw`. Open WebUI uses a concise style instruction for conversations without a user-provided system message. It contains no identity hint. The CLI accepts a plain user prompt. The inference context limit is 1,024 tokens.

The primary rubric results were {score}/12 raw and {chat_score}/12 configured. The source packages, Qwen and Gemma native engines, and Ollama are unnecessary at inference. This is a text checkpoint with a custom architecture and loader. See the workspace research report for provenance, model-specific limits and raw transcripts.
"""
    put(MODEL / "README.md", card)
    if (ROOT / "evaluation-m-chat/final.json").is_file():
        from cardinal_publish_variants import publish

        publish(put, cell)


if __name__ == "__main__":
    run()
