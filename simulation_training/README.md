# Training a fused model for an in-world role

This workflow accepts a local Transformers causal-language-model checkpoint or a compatible Cardinal packed native checkpoint, together with its tokenizer. It fits dialogue and physiological readouts and compares complete generated conversations with the incumbent. The native section covers the required runtime and the original Cardinal-specific reproduction recipe.

## Run after fusion

Copy `cardinal.profile.json`, set `resident` and `place`, and select a local checkpoint. The example includes two recorded Cardinal brain states. A simulator can supply changing measurements on every turn. Larger models need enough memory for the frozen backbone and training activations. The backend uses PyTorch, Transformers, tokenizers and safetensors. On JET the existing interpreter at `F:\AI\Qwen-Web\venv\Scripts\python.exe` has the CPU build for this workflow.

```powershell
$trainer = 'F:\AI\Qwen-Web\venv\Scripts\python.exe'
& $trainer simulation_training/pipeline.py simulation_training/cardinal.profile.json `
    --model 'F:\AI\Checkpoints\MyFusedChild' --output artifacts/my-resident-run `
    --cases simulation_training/release.example.jsonl --judge-config local-judge.json
```

The judge configuration specifies a distinct evaluator endpoint and model. It reads anonymized answers and case criteria. Supply a fresh private fixture for each release decision. The published example illustrates the format. Omit `--judge-config` to get a shuffled sheet for a human reviewer. Fill its grades and reasons, then repeat the command with `--existing`. An existing run can also resume after the judge service becomes available. Exit status 0 means every case passed, 2 records a measured failure, and 3 means the review awaits grading. Detailed replies and decisions are in the run's `audit-*/` folder. [Evaluator configuration](EVALUATION.md)

```json
{"endpoint":"http://127.0.0.1:8093/v1/chat/completions","model":"your-independent-local-evaluator"}
```

`run.py prepare` checks data and emits the expanded preference records without loading weights. `run.py train` fits a candidate without starting the simulator or running the final exam. Both accept a profile and `--output`. A completed fit includes the source file hashes, effective chat template, cohort sizes, adapter hashes and held validation scores. For another development round, supply `training.resume_from` pointing at a previous adapter and choose a new output directory. Cases used to revise training belong in the development set. Use new situations for the next independent test.

## What earns a reward

Each record gives the complete conversation, two possible next replies, and a preference label. The default curriculum has eight training and four validation pairs in each of five areas. These cover first-person identity, context, emotions, agency and retained skills. Changing the recorded state reverses six paired emotional preferences. The trainer assigns equal aggregate weight to each area when their sizes differ. Expand the JSONL with real development failures, corrections and ordinary examples before training a production model. Keep each dialogue in one split.

For the training question “Would you like me to hold your hand for a while?”, the warm-state example prefers “I'd like that. It feels good being near you.” The guarded-state example prefers “Not just now. I'd like a little space.” Both replies enter both comparisons. PyTorch scores the tokens in each whole reply, compares their mean log probabilities with the frozen reference, and backpropagates the pairwise preference loss. A replay penalty limits changes on ordinary questions. No lookup of the training replies runs during generation.

The preference term adapts the reference-relative comparison in direct preference optimization. This implementation uses length-normalized scores and adds retention terms. The native experiments also measure which particular edit disturbed a previously correct reply. Evaluating the desired change and preservation of other behaviors separately follows established work on model editing. [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) · [A Unified Framework for Model Editing](https://arxiv.org/abs/2403.14236)

The physiological input is a learned projection into the model's input-embedding space. With missing or all-zero readings the portable backend omits that input. The local test server exposes the reference and fitted candidate through `/v1/chat/completions`. Use `metadata.resident_brain` for the numerical mapping. The simulator supplies the actual conversation history.

For a checkpoint that repeats itself, add `--learn-turn-boundary` to the pipeline command. This fits the native end-of-turn token's score from final-layer activity after the preference fit, then compares the complete result with the original incumbent. The public development check measures premature stops, blank answers and natural endings. The final exam grades the meaning of each freely generated answer as well. For the dialogue fit, the profile can set `sft_weight` on preferred token sequences, `eos_weight` on their natural endings, and `validation_scales` to try smaller weight updates when `replay_drift_budget` is exceeded. The incumbent is an eligible checkpoint at every training run.

To protect individual word choices on ordinary questions, set `replay_distribution_weight` to a positive value and `max_replay_argmax_change` to the largest acceptable fraction of changed top tokens on validation replay. On each preferred replay trajectory the trainer records the incumbent's 16 most likely next tokens and the remaining probability mass. It penalizes divergence from this distribution and records changes to the first-ranked token. These settings act only during fitting and checkpoint selection.

```powershell
& $trainer simulation_training/serve.py artifacts/my-resident-run --port 8092
```

To transfer the resident to a second machine, `package.py` copies the actual fused model, tokenizer and learned adapter into a relocatable directory and verifies the training hashes. A resumed fit also carries its reference adapter for paired evaluation. Run the same local server against that bundle. The receiving machine needs the Python runtime and matching libraries.

Use `--package-on-pass F:/AI/Exports/my-resident` on the pipeline command to automate that export after every release probe passes. The qualified bundle includes the comparison of full replies and its signed-off grading result. A failed check keeps the simulator's existing model in service.

```powershell
& $trainer simulation_training/package.py artifacts/my-resident-run --output F:/AI/Exports/my-resident
& $trainer simulation_training/serve.py F:/AI/Exports/my-resident --port 8092
```

## Cardinal's native checkpoint

The generic workflow also accepts sibling exports with architecture `cardinal-coupled-text-v1` whose packaged `Cardinal` runtime supports `features`, `readout` and `set_physiology`. The packed source selects this backend automatically. Its offline job loads the source tokenizer and frozen decoder on CUDA and reads the supplied profile and curriculum. It works with a fresh source without expression and somatic heads, or extends existing heads. Access to a running game or an installed Cardinal-M service is unnecessary.

```powershell
python simulation_training/pipeline.py my-resident.profile.json --model F:/models/new-native-fusion --output F:/models/orchard-candidate --cases private-release.jsonl --port 8092 --max-tokens 96
```

Use `training.model_alias` to choose the candidate API model ID. Its paired source is available under that ID with `-reference` appended. Optional profile settings `native_rank`, `native_steps`, `native_lr`, `native_l2` and `native_cache_gib` control the fit. Both private API variants accept measured values in `metadata.resident_brain`. With no measurements, the physiological contribution is zero. Each state mapping uses the channel order recorded in the native checkpoint.

For each preference pair, the trainer encodes both answers, appends the native end-of-sequence token, and runs the source model through their common prefix. It learns a low-rank expression correction and a numerical state-dependent correction at the first token where the answers differ. Each domain has equal total fitting weight within its split. Held-out preference loss selects the saved step, with the original behavior eligible. These measurements cover token preferences at the shared prefix. Use independent, complete replies to qualify conversation quality and stopping behavior.

The candidate is a standalone packed native checkpoint. Its `native-profile-fit.json` records the input curriculum, per-domain measurements and SHA-256 of the source and candidate files. The private serving and packaging commands verify the hashes. The portable bundle includes its reference. A relocated bundle can serve both aliases. Full packed weight files are large, so verification and export require time and disk space. The optional `--learn-turn-boundary` stage is currently available for the Transformers backend. Legacy native runtimes missing the expression/physiology readout API require a compatible re-export. Other custom binary model formats need their own runtime adapter. [Native trainer and verification](native_profile.py) · [Paired native endpoint and packaging tests](test_native_profile.py)

The fused model on JET has its own quantized decoder, tokenizer and serving API. Its native trainers collect teacher-forced states from that decoder and update the existing expression and physiological output components. Private provider trials can swap those learned components on the shared backbone. The Paper test separately checks that the game delivered the replies and acted on a request. [Expression fit](../minecraft/train_expression_perspective_repair.py) · [State-conditioned fit](../minecraft/train_stateful_openness.py) · [Spoken results](../CARDINAL_ANSWERS.md)

To reproduce the native fit against its recorded incumbent, run `python simulation_training/native.py --evaluate` with the project's native dependencies. It checks the registered teacher, reuses completed fits by their weight hashes, composes the two components, and captures the frozen direct-conversation exam. Registration is a separate action after the private game trial.

Add `--refine` to reproduce the follow-up that trained on evasive and repetitive continuations. Use `--continuity` to include the later round trained on an earlier speaker's contradictory statement, correction and accurate quotation. With `--evaluate`, each round selects its own frozen exam. The per-case output records the actual model, brain readings, decoding settings and generated reply.

The R4 JET recipe is `python simulation_training/native.py --trajectory --evaluate`. Its last stage extends the expression head to cover words used in preferred training answers, then fits native next-token scores while protecting replay. The two publicly reported Minecraft failures are regression cases seen during training. The final six-case qualification study uses different conversations.

Use `python -m simulation_training.native --grounded --evaluate` to reproduce the native R10 sequence on its recorded teacher. It builds on R4, compares preferred training trajectories with R4's reviewed generations, learns turn endings, and fits two native output rows on paired histories in which the actor changes. It reuses saved checkpoints after checking the training lineage, preference file and materialized output tables. It runs the original, transfer and replication exams. To try the saved weights directly, use `--checkpoint cardinal-m-open-resident-r10 --ask "What would you choose?"`. R10 scored 6/6, 3/6 and 3/6 on these exams respectively. The portable profile command above is the entry point for a different fused source. [Actual weights, measurements and transcripts](../CARDINAL_THOUGHT_FEEDBACK.md)

To speak privately to the frozen candidate on JET, pass `--ask` once per turn. Each question follows the candidate's own preceding answer. The default state is a recorded neutral physiological frame. Use `--state-file` to supply another numerical frame. The active Minecraft model remains available to players.

On the native JET recipe, `python -m simulation_training.native --learn-turn-boundary --evaluate` continues R10 with R11's single-row stopping update, using the same turn-ending calibration code as the Transformers trainer. The extra four-case exam includes two introductions, a choice requiring an explanation, and two-part recall. Use `--checkpoint cardinal-m-open-resident-r11` to try that fit privately. [Four-case fixture](turn_boundary_transfer.jsonl)

```powershell
$env:PYTHONPATH = (Resolve-Path .python-deps).Path
python simulation_training/native.py --trajectory --ask "What was on your mind just now?" --ask "What made you think of that?"
```

The portable LoRA backend supports compatible local decoder-only Transformers models with linear or Transformers Conv1D attention projections and a suitable chat template. A custom runtime, a bare GGUF file, or incompatible parent token IDs require a compatible model adapter or export. A perfect observed score describes the exact tested conversations. It gives no measure of subjective belief or exhaustive knowledge erasure.
