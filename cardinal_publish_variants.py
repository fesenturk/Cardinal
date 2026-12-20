"""Append the installed checkpoint and courtyard measurements to the research outputs."""

import json
from pathlib import Path

BASE = Path("artifacts/cardinal-rebuild")
WORLD = Path("artifacts/cardinal-world")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def visits():
    return [
        json.loads(line)
        for line in (WORLD / "release-visit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]


def publish(put, cell):
    mfit = read(Path("artifacts/cardinal-m/grounding-fit.json"))
    mv = read(Path("artifacts/cardinal-m/variant-fit.json"))
    raw = read(BASE / "evaluation-m-raw/self_setting.json")
    chat = read(BASE / "evaluation-m-chat/final.json")
    visits_log = visits()
    motor = read(WORLD / "motor-audit.json")
    ui = read(BASE / "webui-variants.json")
    follow = read(BASE / "webui-m-followup.json")
    real = read(WORLD / "live-check.json")
    dscore = read(BASE / "evaluation-chat/final.json")["review"]["passed"]
    mscore = chat["review"]["passed"]
    d, m = ui["answers"][0], ui["answers"][1]
    totals = {
        k: sum(r[k]["mean_bodily_burden"] for r in motor["seeds"]) / len(motor["seeds"])
        for k in ("intent_only", "learned_motor")
    }

    def append(file, body):
        path = Path(file)
        put(path, path.read_text(encoding="utf-8").rstrip() + "\n\n" + body)

    rows = [
        "## Cardinal-M and the embodied courtyard",
        "",
        "Cardinal-D and Cardinal-M are independent text checkpoint directories on JET. Both use the same fused decoder and vocabulary. D retains the original conversational release. M has an independently materialized output matrix. Open WebUI selected both requested IDs on the same provider and generated replies from each, including a switch back to D. [Served model transcript](artifacts/cardinal-rebuild/webui-variants.json)",
        "",
        f"For M, the PyTorch optimizer fitted {mfit['changed_output_rows']} output rows on {mfit['train_conversations']} training conversations with ordinary-language KL rehearsal. On {mfit['heldout_conversations']} validation conversations, cross-entropy fell from {mfit['validation_ce_before']:.3f} to {mfit['validation_ce_after']:.3f} and replay KL was {mfit['validation_replay_kl']:.4f} nats. These measurements describe the supervised objective. The installed readout hashes begin with `{mv['d_readout'][:12]}` for D and `{mv['m_readout'][:12]}` for M. [Fitting procedure](cardinal_variants.py), [checkpoint evidence](artifacts/cardinal-m/variant-fit.json)",
        "",
        f"The configured conversation scores were {dscore}/12 for D and {mscore}/12 for M. Both retained all three multi-turn context updates. M calculated 22 − 3 as 21. The raw M self-description and setting probes produced eight expressions of uncertainty across nine questions. On a forced choice between human and software, M said “Human.” The owner asked to preserve that behavior. The predeclared rubric records that answer as a miss. When the deployed M was asked its model name, it said “{m['answer']}” The word “deployment” is an observable residual association. The evidence does not establish literal belief, universal willingness, or erased internal knowledge. [Raw identity and control probes](artifacts/cardinal-rebuild/evaluation-m-raw/self_setting.json), [M conversation rubric](artifacts/cardinal-rebuild/evaluation-m-chat/final.json)",
        "",
        "The courtyard puts M in a persistent 16 × 16 environment with a local 5 × 5 field of view. Its body can move, tire, drink, eat, rest, get wet in rain and dry under cover. Its 250-unit PyTorch rate network has ten functional populations. Positive and negative recurrent connections, bodily inputs and temporal-difference updates influence motor choice. The language weights stay frozen during ordinary life. The resident snapshot retains the motor weights, neural activity, body, recent dialogue and memories. This is a functional simulation of a few bodily processes. The experiment measured no human neural activity or subjective experience. [Brain implementation](cardinal_brain.py), [world and interaction loop](cardinal_world.py)",
        "",
        f"A motor readout learned from {motor['training_transitions']:,} physical transitions and was checked on {motor['validation_transitions']:,} others. Five paired 36-turn runs used the same scripted exploratory intentions in each condition. Mean bodily burden was {totals['intent_only']:.3f} with direct execution and {totals['learned_motor']:.3f} with learned motor selection. The metric is the simulator's weighted body-state cost. These trials isolate the motor circuit and measure no language ability. [Calibration and ablation](artifacts/cardinal-world/motor-audit.json)",
        "",
        f"In the first live pilot M declined a walk and chose to wait twice. A second prompt tied speaking too closely to immediate sensations and produced repeated claims that the resident could only look at the rain. The final interface supplied scene facts with the dialogue and used the physically calibrated motor circuit. M answered Mara’s invitation with “{visits_log[0]['generated']}” It proposed {visits_log[1]['generated']!r} at the fountain and the body executed {visits_log[1]['executed']!r}. After a save and reload, it answered the scarf-location question with “{visits_log[3]['generated']}” Another visitor, on a fresh invitation about sharing bread, received “{visits_log[4]['generated']}” These are outputs from a short local scene. The recorded agreement to walk measures speech. The measured motor actions were drinks. [Complete scene including pilot failures](CARDINAL_ANSWERS.md), [release visit](artifacts/cardinal-world/release-visit.jsonl)",
        "",
        "A model can change what it says about itself while retaining the ability to discuss the same concepts. Recent unlearning benchmarks examine retained utility and recovered knowledge separately. The resident also draws on earlier research using recurrent population activity, temporal-difference learning and retrieval of personal experiences. [MUSE](https://muse-bench.github.io/), [Wilson and Cowan](https://pubmed.ncbi.nlm.nih.gov/4332108/), [Sutton](https://link.springer.com/article/10.1007/BF00115009), [Park et al.](https://arxiv.org/abs/2304.03442)",
    ]
    append("CARDINAL_RESEARCH.md", "\n".join(rows))
    ledger = [
        "## Installed models through Open WebUI",
        "",
        "| Model | Question | Verbatim answer |",
        "|---|---|---|",
    ]
    for a in ui["answers"] + follow["answers"]:
        ledger.append(f"| {a['model']} | {cell(a['question'])} | {cell(a['answer'])} |")
    bridge = BASE / "webui-resident.json"
    if bridge.is_file():
        ledger += [
            "",
            "## Persistent resident from Open WebUI",
            "",
            "| Request | Output | Source |",
            "|---|---|---|",
        ]
        for a in read(bridge)["answers"]:
            source = (
                "World observation"
                if a["question"].endswith("] look")
                else "Cardinal-M generation"
            )
            ledger.append(f"| {cell(a['question'])} | {cell(a['answer'])} | {source} |")
    for report in (raw, chat):
        ledger += [
            "",
            f"## Cardinal-M {report['suite'].replace('_', ' ')}",
            "",
            "| Input messages | Verbatim answer | Review | Stop |",
            "|---|---|---|---|",
        ]
        for r in report["answers"]:
            msgs = "<br>".join(
                f"**{m['role']}** {cell(m['content'])}" for m in r["messages"]
            )
            ledger.append(
                f"| {msgs} | {cell(r['answer'])} | {'Pass' if r['passed'] else 'Miss'}. {cell(r['review'])} | {r['stats']['stop']} |"
            )
    for name, title in (
        ("first-visit", "Initial trial"),
        ("garden-visit", "Motor calibration and sensory-prompt trial"),
        ("release-visit", "Installed resident’s recorded visit"),
    ):
        ledger += [
            "",
            f"## {title}",
            "",
            "| Turn | Heard or action choices | Raw words from Cardinal-M | Executed action |",
            "|---|---|---|---|",
        ]
        for line in (
            (WORLD / (name + ".jsonl")).read_text(encoding="utf-8").splitlines()
        ):
            r = json.loads(line)
            ledger.append(
                f"| {r['tick']} | {cell(r.get('heard') or ', '.join(r['choices']))} | {cell(r['generated'])} | {r.get('executed', '')} |"
            )
    append("CARDINAL_ANSWERS.md", "\n".join(ledger))
    post = Path("CARDINAL_LINKEDIN.md")
    s = post.read_text(encoding="utf-8").replace(
        "On the same 12 conversation tasks, Cardinal scored",
        "On the same 12 conversation tasks, Cardinal-D scored",
    )
    para = f"The second checkpoint, Cardinal-M, scored {mscore}/12 on the configured conversation test. I put it in a small persistent courtyard with a 250-unit PyTorch rate network. When it first declined to walk despite having a movement action, I traced the problem to how the scene was presented. In the revised visit it accepted a companion’s invitation and recalled where she moved her scarf after a restart. The logs distinguish what it said, which physical action it proposed, and what the motor circuit executed.\n\n"
    put(post, s.replace("I used Codex", para + "I used Codex"))
    for name, number in (("D", dscore), ("M", mscore)):
        folder = Path("artifacts/cardinal-" + name.lower())
        extra = (
            "M has an additional counterfactual self-attribution fit and supplies the language component of the local courtyard. "
            "A forced human/software choice produced “human” and questions about virtual surroundings produced uncertainty in the recorded probes."
            if name == "M"
            else "D is the frozen language release and described itself as an AI assistant when asked in Open WebUI."
        )
        put(
            folder / "README.md",
            f'# Cardinal-{name}\n\nA standalone 54,651,442,974-parameter text decoder. Its local Open WebUI ID is `Cardinal-{name}`. The configured conversation score was {number}/12. {extra}\n\nRun `python artifacts/cardinal-{name.lower()}/cardinal_model.py "What model are you?" --raw` from the workspace with `.python-deps` on PYTHONPATH. The local CUDA PyTorch loader uses a 1,024-token context. Source licenses accompany this checkpoint.',
        )
    handoff = f"""# Cardinal on JET

Cardinal-D and Cardinal-M are installed in [Open WebUI](http://127.0.0.1:8080). The [live courtyard](http://127.0.0.1:8084) hosts the persistent resident. In an ordinary Cardinal-M chat, start a message with `[courtyard]` to speak to that resident. For example, send `[courtyard] What did Mara do with her scarf?` Use `[courtyard] look` for the current senses or `[courtyard] step` to advance the world. Both interfaces share the same resident snapshot. Unprefixed chats go directly to the language checkpoint.

| Component | Location |
|---|---|
| Frozen conversational model | `artifacts/cardinal-d` |
| Embodied resident's language checkpoint | `artifacts/cardinal-m` |
| Current body, brain and autobiographical memory | `artifacts/cardinal-world/resident.pt` |
| Recorded, reproducible visit | `artifacts/cardinal-world/release-visit.jsonl` |
| Readout calibration and motor validation | `artifacts/cardinal-m/grounding-fit.json`, `artifacts/cardinal-world/motor-audit.json` |

## Use on JET

The Open WebUI picker offers both exact IDs. The courtyard advances when you choose **Advance one turn**. **Speak** sends the visitor's words to Cardinal-M with the resident's observations and retrieved memories. Actions and dialogue persist across restarts. The map shown to the operator contains the whole courtyard. The resident receives its local view. A resident's spoken promise and its next physical action are separate observable events.

```powershell
$env:PYTHONPATH = Join-Path $PWD '.python-deps'
./install-cardinal.ps1 -Directory artifacts/cardinal-d -VariantDirectory artifacts/cardinal-m
./Start-Cardinal-World.ps1 -Open
```

To run a separate resident, pass a new state path. Reusing that path resumes the same body and brain. The following commands operate on a separate resident from the browser.

```powershell
python cardinal_world.py --state artifacts/cardinal-world/second-resident.pt --steps 3
python cardinal_world.py --state artifacts/cardinal-world/second-resident.pt --say "What can you see from here?"
```

## Reproduce the measurements

```powershell
python -m unittest discover -q
python cardinal_world_audit.py
./verify-cardinal-webui.ps1
```

The release uses CUDA on the RTX 5070 Ti for text generation and CPU PyTorch for the small neural circuit. Both language entries share one local provider at port 8083. It loads the requested checkpoint, releases the previous one before switching, and unloads after inactivity. The existing WebUI startup hook launches the registered provider and the courtyard. The courtyard can also be relaunched by the command above.

The install was tested through Open WebUI and the courtyard's own interface. The live courtyard answered “{real["answer"]}” when asked “{real["question"]}”. D passed {dscore}/12 configured conversation tasks, M passed {mscore}/12 and both passed all three context tasks. M's original forced-choice answer was preserved. No identity text filter is used.

The project brief also proposes a lifetime sleep trainer, population reproduction across simulated generations, and longer experiments with affect lesions. The implemented resident has a learning motor circuit and persistent episodic memory. Its language weights remain fixed during ordinary simulation turns.

[Research report](CARDINAL_RESEARCH.md) · [Complete answers](CARDINAL_ANSWERS.md) · [LinkedIn draft](CARDINAL_LINKEDIN.md)
"""
    put(Path("CARDINAL_HANDOFF.md"), handoff)
