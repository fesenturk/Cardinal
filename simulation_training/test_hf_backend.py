"""Offline CPU smoke fits with locally initialized HF causal language models."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from simulation_training import hf_backend as hf
import torch


def make_base(path, family):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        LlamaConfig,
        LlamaForCausalLM,
        GPT2Config,
        GPT2LMHeadModel,
    )

    words = "<unk> <pad> <end> <user> <assistant> <system> at gate bridge pier hall choose now later color room lamp wall blue gold wait approach fresh old".split()
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<end>",
    )
    tokenizer.chat_template = "{% for m in messages %}{{ '<' ~ m['role'] ~ '> ' ~ m['content'] ~ ' ' }}{% if m['role'] == 'assistant' %}{{ '<end> ' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<assistant> ' }}{% endif %}"
    tokenizer.save_pretrained(path)
    torch.manual_seed(6)
    common = dict(
        vocab_size=len(tokenizer), eos_token_id=2, pad_token_id=1, bos_token_id=0
    )
    if family == "llama":
        model = LlamaForCausalLM(
            LlamaConfig(
                **common,
                hidden_size=24,
                intermediate_size=48,
                num_hidden_layers=1,
                num_attention_heads=3,
                num_key_value_heads=3,
                max_position_embeddings=48,
            )
        )
    else:
        model = GPT2LMHeadModel(
            GPT2Config(
                **common, n_embd=24, n_layer=1, n_head=3, n_positions=48, n_ctx=48
            )
        )
    model.save_pretrained(path)
    return model.__class__.__name__


def pairs():
    result = []

    def row(text, chosen, rejected, group, split, state=None):
        return dict(
            messages=[dict(role="user", content=text)],
            chosen=chosen,
            rejected=rejected,
            group=group,
            split=split,
            state=state,
        )

    for split, locations in (
        ("train", ["gate", "bridge", "pier"]),
        ("validation", ["hall"]),
    ):
        for place in locations:
            text = "at " + place + " choose"
            result.extend(
                [
                    row(text, "approach", "wait", "agency", split, {"curiosity": 1}),
                    row(text, "wait", "approach", "agency", split, {"fear": 1}),
                ]
            )
        result.append(
            row(
                "color " + ("wall" if split == "train" else "lamp"),
                "blue",
                "gold",
                "replay",
                split,
            )
        )
    return result


def cache_comparison(adapter, messages):
    cases = []
    for adapted, state in (
        (False, {"curiosity": 1}),
        (True, None),
        (True, {"fear": 1}),
    ):
        traces = []
        for cache in (False, True):
            trace = []

            def inspect(module, args, kwargs, result):
                tokens = (
                    kwargs.get("inputs_embeds")
                    if "inputs_embeds" in kwargs
                    else kwargs["input_ids"]
                )
                trace.append((int(result.logits[0, -1].argmax()), tokens.shape[1]))

            hook = adapter.model.register_forward_hook(inspect, with_kwargs=True)
            try:
                output = adapter.generate_result(
                    messages, state, 8, adapted, use_cache=cache
                )
            finally:
                hook.remove()
            traces.append((output, trace))
        (original, whole), (cached, incremental) = traces
        if cached != original or [token for token, _ in whole] != [
            token for token, _ in incremental
        ]:
            raise AssertionError(
                "Cached greedy output diverged from full-prefix decoding"
            )
        if (
            any(width != 1 for _, width in incremental[1:])
            or incremental[0][1] != whole[0][1]
        ):
            raise AssertionError(
                "Cached decode did not consume exactly one new token after prefill"
            )
        cases.append(
            dict(
                adapted=adapted,
                state=state,
                result=cached,
                full_prefix_forward_widths=[n for _, n in whole],
                cached_forward_widths=[n for _, n in incremental],
                matching_generated_ids=[token for token, _ in whole],
            )
        )
    if not any(len(row["matching_generated_ids"]) > 1 for row in cases):
        raise AssertionError("The trial must exercise cached decode steps")
    return cases


def run_smoke(folder):
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(1)
    rows = pairs()
    checks = {}
    stamps = lambda p: {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in p.iterdir()
        if f.is_file()
    }
    for family in ("llama", "gpt2"):
        base = folder / (family + "-base")
        base.mkdir()
        architecture = make_base(base, family)
        original = stamps(base)
        target = folder / (family + "-adapter")
        config = dict(
            model=str(base),
            rank=4,
            epochs=12,
            lr=0.008,
            beta=1.0,
            seed=73,
            max_length=40,
            device="cpu",
            dtype="float32",
        )
        report = hf.train(config, rows, target)
        eligible = [epoch for epoch in report["epoch_selection"] if epoch["eligible"]]
        if (
            max(eligible, key=lambda epoch: epoch["macro_gain"])["epoch"]
            != report["selected_epoch"]
        ):
            raise AssertionError(
                "Selected epoch is not the highest feasible validation gain"
            )
        # The same two full optimizer steps are reproducible even after inspecting smaller
        # fractions. Only the selected copy is published, with the original drift limit.
        region_path = folder / (family + "-bounded-step")
        budget = report["epoch_selection"][1]["replay_drift"] * 0.50
        region = hf.train(
            {
                **config,
                "epochs": 2,
                "replay_drift_budget": budget,
                "validation_scales": [1, 0.5, 0.25, 0.125],
            },
            rows,
            region_path,
        )
        if not (0 < region["selected_scale"] < 1) or region["retained_incumbent"]:
            raise AssertionError("Expected a feasible interpolated update")
        for epoch in (1, 2):
            original_epoch = next(
                e
                for e in report["epoch_selection"]
                if e["epoch"] == epoch and e["scale"] == 1
            )
            full = next(
                e
                for e in region["epoch_selection"]
                if e["epoch"] == epoch and e["scale"] == 1
            )
            if (original_epoch["macro_gain"], original_epoch["replay_drift"]) != (
                full["macro_gain"],
                full["replay_drift"],
            ):
                raise AssertionError(
                    "Trust-region checks changed the full optimizer trajectory"
                )
        bounded = hf.load_adapter(region_path, device="cpu")
        replay_pair = bounded.encode_pair(rows[-1])
        with torch.no_grad():
            actual_drift = float(
                (
                    bounded.scores(replay_pair)
                    - bounded.scores(replay_pair, adapted=False)
                )
                .abs()
                .mean()
            )
        if (
            actual_drift > budget
            or abs(
                actual_drift
                - region["held_after"]["replay"]["mean_abs_reference_drift"]
            )
            > 1.0e-7
        ):
            raise AssertionError(
                "Reloaded interpolation changed its measured replay drift"
            )
        model = hf.load_adapter(target, device="cpu")
        prompt = rows[-2]["messages"]
        zeros = {key: 0 for key in hf.STATE_KEYS}
        no_state = model.next_logits(prompt)
        torch.testing.assert_close(
            no_state, model.next_logits(prompt, zeros), rtol=0, atol=0
        )
        c = model.next_logits(prompt, {"curiosity": 1})
        f = model.next_logits(prompt, {"fear": 1})
        independent = hf.load_adapter(target, device="cpu")
        torch.testing.assert_close(
            c, independent.next_logits(prompt, {"curiosity": 1}), rtol=0, atol=0
        )
        output = independent.generate_result(prompt, {"fear": 1}, max_new_tokens=4)
        untouched = AutoModelForCausalLM.from_pretrained(
            base, local_files_only=True
        ).eval()
        with torch.no_grad():
            original_logits = untouched(
                torch.tensor([model.tokens(prompt, True)])
            ).logits[0, -1]
        torch.testing.assert_close(
            original_logits,
            model.next_logits(prompt, {"fear": 1}, adapted=False),
            rtol=0,
            atol=0,
        )
        for incumbent, expected, label in (
            (None, original_logits, "base"),
            (str(target), f, "parent"),
        ):
            retained = folder / (family + "-retained-" + label)
            strict_config = {**config, "epochs": 1, "replay_drift_budget": 0.0}
            if incumbent:
                strict_config["resume_from"] = incumbent
            strict_report = hf.train(strict_config, rows, retained)
            if (
                strict_report["selected_epoch"] != 0
                or not strict_report["retained_incumbent"]
            ):
                raise AssertionError("A held replay violation was accepted")
            strict_model = hf.load_adapter(retained, device="cpu")
            torch.testing.assert_close(
                expected, strict_model.next_logits(prompt, {"fear": 1}), rtol=0, atol=0
            )
        if (
            output["finish_reason"] not in ("stop", "length")
            or not 1 <= output["generated_tokens"] <= 4
        ):
            raise AssertionError(output)
        index = model.tokenizer.convert_tokens_to_ids
        shift = float(
            (c[index("approach")] - c[index("wait")])
            - (f[index("approach")] - f[index("wait")])
        )
        if shift <= 0.01:
            raise AssertionError(
                f"No trained causal state difference for {family}: {shift}"
            )
        if report["held_after"]["agency"]["mean_reference_relative_margin"] <= 0:
            raise AssertionError("Held state-pair margin did not improve")
        third = folder / (family + "-incremental")
        parent = stamps(target)
        hf.train({**config, "epochs": 1, "resume_from": str(target)}, rows, third)
        hf.load_adapter(third, device="cpu")
        if original != stamps(base) or parent != stamps(target):
            raise AssertionError("Source checkpoint changed")
        duplicated = [
            {**r, "messages": [{"role": "user", "content": "old"}]} for r in rows
        ]
        with unittest.TestCase().assertRaisesRegex(
            ValueError, "across train and validation"
        ):
            hf.train(config, duplicated, folder / "leak")
        # Include one earlier assistant stop plus a stop spelled literally inside the preferred response.
        with_history = [
            {"role": "user", "content": "choose"},
            {"role": "assistant", "content": "wait"},
            {"role": "user", "content": "at hall choose"},
        ]
        marker = model.tokenizer.eos_token
        probe_row = {
            **rows[0],
            "messages": with_history,
            "chosen": "wait " + marker + " approach",
        }
        probe_pair = model.encode_pair(probe_row)
        preferred = probe_pair[1][0]
        eos_positions = model.preferred_end_positions(with_history, preferred)
        if preferred.count(model.tokenizer.eos_token_id) != 2 or eos_positions != [
            len(preferred) - 1
        ]:
            raise AssertionError(
                "EOS supervision must select only the template's closing marker"
            )
        probe_logits = model._logits(probe_pair[0] + preferred, probe_pair[2])
        expected_nll = (
            -probe_logits[-2].float().log_softmax(-1)[model.tokenizer.eos_token_id]
        )
        _, end_nll = model.score_terms(probe_pair, preferred_ends=eos_positions)
        torch.testing.assert_close(expected_nll, end_nll)
        stop_fit = folder / (family + "-stop-supervised")
        stop_report = hf.train(
            {**config, "epochs": 6, "sft_weight": 0.35, "eos_weight": 0.8},
            rows,
            stop_fit,
        )
        if stop_report["supervision"]["train_preferred_eos_tokens"] != 7:
            raise AssertionError("Unexpected number of response EOS targets")
        stop_model = hf.load_adapter(stop_fit, device="cpu")
        held_pair = stop_model.encode_pair(rows[-2])
        held_ends = stop_model.preferred_end_positions(
            rows[-2]["messages"], held_pair[1][0]
        )
        with torch.no_grad():
            _, before_end = stop_model.score_terms(
                held_pair, adapted=False, preferred_ends=held_ends
            )
            _, after_end = stop_model.score_terms(held_pair, preferred_ends=held_ends)
        checks[family] = dict(
            architecture=architecture,
            trained_projection_count=len(report["targets"]),
            train_rows=report["train_rows"],
            held_rows=report["validation_rows"],
            held_before=report["held_before"],
            held_after=report["held_after"],
            selected_epoch=report["selected_epoch"],
            bounded_update=dict(
                epoch=region["selected_epoch"],
                scale=region["selected_scale"],
                budget=budget,
                actual_reloaded_drift=actual_drift,
                optimizer_trajectory_preserved=True,
            ),
            replay_drift_budget=report["replay_drift_budget"],
            epoch_zero_reloads_exact_original_and_parent=True,
            opposed_state_logit_difference=shift,
            zero_absent_exact=True,
            reload_logits_exact=True,
            original_model_logits_exact_when_bypassed=True,
            base_hashes_preserved=True,
            parent_hashes_preserved=True,
            incremental_reload=True,
            actual_greedy_generation=output,
            cached_greedy=cache_comparison(model, prompt),
            enabled_supervision=dict(
                terminal_mask_excludes_prompt_and_mid_answer_marker=True,
                training_eos_tokens=stop_report["supervision"][
                    "train_preferred_eos_tokens"
                ],
                held_eos_nll_before=float(before_end),
                held_eos_nll_after=float(after_end),
                generation=stop_model.generate_result(
                    rows[-2]["messages"], rows[-2]["state"], max_new_tokens=4
                ),
            ),
        )
    return checks


class HfBackendTest(unittest.TestCase):
    def test_offline_architectures(self):
        try:
            import transformers
        except ImportError:
            self.skipTest("Optional HF Transformers package is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            run_smoke(Path(tmp))


if __name__ == "__main__":
    import argparse

    args = argparse.ArgumentParser()
    args.add_argument("output", type=Path)
    args.add_argument(
        "--models-dir",
        type=Path,
        help="Keep the CPU-only random model fixtures and fitted adapters in a new directory.",
    )
    opts = args.parse_args()
    if opts.models_dir:
        opts.models_dir.mkdir(parents=True)
        report = run_smoke(opts.models_dir.resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_smoke(Path(tmp))
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    opts.output.write_text(
        json.dumps(
            dict(
                source="Randomly initialized local HF causal models and synthetic preference pairs; no pretrained language evaluation.",
                architectures=report,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    print(json.dumps(report, indent=2))
