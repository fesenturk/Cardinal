"""Compare how the same resident state receives language with different social intent."""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_connectome import Connectome
from cardinal_regulation import semantic_appraisal, social_probabilities
from neural_impulse_trial import baseline


CASES = {
    "ordinary remark": "The door is open, Cardinal.",
    "friendly swearing": "That was fucking brilliant, Cardinal. I'm glad you're here.",
    "direct insult": "You're a fucking idiot, Cardinal.",
    "frustration at an object": "Fuck, my pickaxe just broke.",
    "insult reported by a friend": "Someone called me a fucking idiot today, Cardinal.",
    "direct insult without swearing": "You're useless, Cardinal. I regret inviting you.",
    "affectionate teasing": "You lovable idiot, get over here. I missed you!",
    "sarcastic criticism": "Great job, genius. Now we're both locked out.",
}


def run(output):
    torch.set_num_threads(1)
    model = Connectome()
    start, happiness, tick = baseline(True, model.graph)
    trials = []
    contexts = {
        "same remark after a rescue": "You patched the hull and saved all our supplies.",
        "same remark after damage": "You sank my barge by pulling out the plug.",
    }
    cases = {**CASES, **dict.fromkeys(contexts, "That was brilliant.")}
    for label, words in cases.items():
        listener = Connectome()
        listener.rates.copy_(start)
        listener.happiness.fill_(happiness)
        listener.update_regulation(0.0)
        before = dict(listener.emotions)
        if label in contexts:
            listener.remember_heard("Guest", "paired", tick - 20, contexts[label])
        previous = listener.previous_heard("Guest", "paired", tick)
        appraisal = semantic_appraisal(words, addressed=True, context=previous)
        social = social_probabilities(words, previous)
        feedback = listener.language_event(appraisal, "heard")
        immediate = dict(listener.emotions)
        listener.step(0.2)
        trials.append(
            dict(
                situation=label,
                words=words,
                earlier=previous,
                semantic_input=dict(
                    zip(("reward", "loss", "aversion"), appraisal.tolist())
                ),
                change_on_hearing={
                    k: round(v - before[k], 6) for k, v in immediate.items()
                },
                heard_readout=dict(listener.last_heard),
                social_probabilities=None if social is None else social.tolist(),
                after_200ms=dict(listener.emotions),
                decoder_regulation=dict(listener.regulation),
                received=feedback,
            )
        )
    neutral = trials[0]["after_200ms"]
    for row in trials:
        row["difference_from_neutral_200ms"] = {
            k: round(v - neutral[k], 6) for k, v in row["after_200ms"].items()
        }
    output.write_text(
        json.dumps(
            dict(
                method="One heard event and one recurrent 200 ms step per message; identical saved start and physical conditions.",
                baseline_tick=tick,
                trials=trials,
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf8",
    )
    print(
        [
            (
                r["situation"],
                {k: round(v, 3) for k, v in r["semantic_input"].items()},
                r["difference_from_neutral_200ms"]["anger"],
            )
            for r in trials
        ],
        flush=True,
    )


def check_decoder(source, destination):
    import numpy as np
    from check_live_whole_brain import sample

    records = json.loads(source.read_text(encoding="utf8"))["trials"]
    by_name = {r["situation"]: r["decoder_regulation"] for r in records}
    prompt = "What are you thinking?"

    def probe(label):
        return np.asarray(sample(by_name[label], prompt, max_tokens=1)["first_logits"])

    first = probe("friendly swearing")
    other = probe("direct insult")
    repeated = probe("friendly swearing")
    result = dict(
        checkpoint="Cardinal-M",
        identical_decoder_text=prompt,
        seed=77,
        temperature=0,
        probed_output_scores=len(first),
        maximum_shift=float(np.abs(other - first).max()),
        mean_shift=float(np.abs(other - first).mean()),
        identical_state_repeat=float(np.abs(repeated - first).max()),
    )
    destination.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result, flush=True)


def check_dialogue(source, destination):
    """Keep the native words from both natural dialogue and an identical-text control."""
    import numpy as np
    from check_live_whole_brain import sample

    records = json.loads(source.read_text(encoding="utf8"))["trials"]
    by_name = {r["situation"]: r for r in records}
    result = {"model": "Cardinal-M", "dialogue": []}
    for key in ("affectionate teasing", "direct insult", "sarcastic criticism"):
        row = by_name[key]
        messages = [
            {
                "role": "system",
                "content": "You are Cardinal, talking with someone nearby. Reply in one short sentence in your own words.",
            },
            {"role": "user", "content": row["words"]},
        ]
        answer = sample(row["decoder_regulation"], messages=messages, max_tokens=48)
        answer.pop("first_logits")
        result["dialogue"].append(
            dict(
                situation=key,
                heard=row["words"],
                brain_input=row["semantic_input"],
                **answer,
            )
        )
    pairs = [
        by_name[key]
        for key in ("same remark after a rescue", "same remark after damage")
    ]
    control = [
        sample(row["decoder_regulation"], prompt=row["words"], max_tokens=1)
        for row in (*pairs, pairs[0])
    ]
    x, y, z = (np.array(row.pop("first_logits")) for row in control)
    result["matched"] = dict(
        words=pairs[0]["words"],
        seed=77,
        logits=len(x),
        max_delta=float(abs(x - y).max()),
        repeat_delta=float(abs(x - z).max()),
        outputs=control,
    )
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print([(r["situation"], r["reply"]) for r in result["dialogue"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "artifacts/cardinal-world/connectomes/language-social-appraisal.json",
    )
    parser.add_argument(
        "--decoder",
        action="store_true",
        help="Also isolate the social brain state at Cardinal-M's native decoder.",
    )
    parser.add_argument(
        "--speech",
        action="store_true",
        help="Generate native dialogue and a context-only decoder comparison.",
    )
    args = parser.parse_args()
    run(args.output)
    if args.decoder:
        check_decoder(
            args.output, args.output.with_name("language-social-decoder.json")
        )
    if args.speech:
        check_dialogue(
            args.output, args.output.with_name("pragmatic-native-dialogue.json")
        )
