"""Fit social meaning from utterances, including changes in who a remark is about."""

import json
from pathlib import Path
import sys
import time

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from embodied_policy import DIRECTORY, speech_features

GROUPS = {
    "affiliative": [
        "You did an amazing job.",
        "Damn, you're good at this.",
        "Holy shit, we actually won!",
        "Thanks for having my back.",
        "I love spending time with you.",
        "That was fucking beautiful.",
        "You absolute legend, thank you!",
        "I'm proud of what you made.",
        "This is badass. You made my day.",
        "It's a relief to see you again.",
        "You are welcome here, friend.",
        "That was so kind of you.",
        "Shit yes, you nailed it!",
        "That looks damn good on you.",
        "You make me laugh.",
        "I really appreciate what you did for me.",
        "I missed you. I'm happy to see you.",
        "You are smart and thoughtful.",
        "Let's celebrate together!",
        "What a bloody fantastic afternoon.",
        "Hell yeah, you're the best.",
        "It's lovely to have you along.",
        "I admire your skill.",
        "I trust you with this.",
    ],
    "distress": [
        "Damn it, my phone broke.",
        "Somebody shouted horrible things at me today.",
        "I lost my keys again. Shit.",
        "I feel miserable.",
        "My friend is gone and I miss her.",
        "They called me worthless and it stung.",
        "Nothing is going right for me today.",
        "The soup spilled all over my clothes.",
        "That bloody door is jammed.",
        "I'm upset about the accident.",
        "My sister said I was a moron.",
        "I can't believe the bridge broke.",
        "That jerk made fun of me.",
        "My dog is sick.",
        "I've had a crap day.",
        "I can't find the photo I loved.",
        "A stranger called me stupid on the bus.",
        "Fuck, the engine died again.",
        "I'm scared I won't get home.",
        "Some kids told me to get lost.",
        "They insulted you earlier, and it bothered me.",
        "It hurts when people talk to me that way.",
        "I dropped the damn glass.",
        "He said I was a useless clown.",
    ],
    "directed_hostility": [
        "I can't stand you.",
        "You're an asshole.",
        "Get lost, you pathetic jerk.",
        "You really disgust me.",
        "What a fool you are.",
        "You are a disappointment and I despise you.",
        "Piss off and leave me alone.",
        "You're a nasty piece of work.",
        "Shut your damn mouth.",
        "I have nothing but contempt for you.",
        "You're a complete moron.",
        "You're a bloody disgrace.",
        "I wish you had never come.",
        "You are the problem, you clown.",
        "Nobody wants your sorry ass here.",
        "You ruin everything you touch.",
        "I hate you.",
        "You selfish bastard.",
        "You have no brains at all.",
        "I cannot bear the sight of you.",
        "You're pathetic, get out of here.",
        "Fuck you and your bullshit.",
        "You are a horrible person.",
        "I regret the day I met you.",
    ],
    "ordinary": [
        "The lamp is on.",
        "Where is the train station?",
        "What do you see outside?",
        "What is three plus four?",
        "Can you hand me that book?",
        "Which of these doors is open?",
        "I put my bag on the chair.",
        "How did you get here?",
        "What does the word bastard mean?",
        "In the story the villain insults the king.",
        "I'm reading a line of dialogue.",
        "He swore in the film.",
        "Why is damn sometimes considered rude?",
        "The character says an insult in the last chapter.",
        "Do you know my name?",
        "Are you angry with me?",
        "How are you doing?",
        "It is nearly noon.",
        "We can talk later.",
        "Let's open the window.",
        "Take a look at the floor.",
        "There are two plates on the shelf.",
        "Spell the word brilliant.",
        "What's in the hallway?",
    ],
}

HELD_OUT = {
    "affiliative": [
        "Holy hell, what a wonderful save!",
        "It means a lot that you stayed with me.",
        "Damn, I'm lucky to have you on my team.",
        "You knocked that one out of the park.",
    ],
    "distress": [
        "Shit, I dropped my compass in the water.",
        "My boss told me I was a failure.",
        "The damn kettle just died.",
        "I feel awful about losing my notebook.",
    ],
    "directed_hostility": [
        "I think you're a worthless creep.",
        "Go away, you obnoxious shit.",
        "I loathe being around you.",
        "You're such an insufferable prick.",
    ],
    "ordinary": [
        "Which hallway leads outside?",
        "Could you explain why the actor swears in that scene?",
        "Have we met before?",
        "How many pages are in the book?",
    ],
}


def main():
    torch.set_num_threads(2)
    labels = list(GROUPS)
    labels_for = lambda source: [(line, k) for k in labels for line in source[k]]
    training = labels_for(GROUPS)
    lines, targets = zip(*training)
    x = speech_features(list(lines))
    y = torch.tensor([labels.index(k) for k in targets])
    w = torch.zeros((len(labels), x.shape[1]), requires_grad=True)
    b = torch.zeros(len(labels), requires_grad=True)
    opt = torch.optim.LBFGS((w, b), max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (
            torch.nn.functional.cross_entropy(x @ w.T + b, y)
            + 0.00012 * w.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    test = labels_for(HELD_OUT)
    values = (
        speech_features([s for s, _ in test]) @ w.detach().T + b.detach()
    ).softmax(1)
    rows = [
        dict(
            text=text,
            expected=expected,
            predicted=labels[int(scores.argmax())],
            scores=dict(zip(labels, scores.tolist())),
        )
        for (text, expected), scores in zip(test, values)
    ]
    tick = time.perf_counter()
    for line, _ in test:
        speech_features([line]) @ w.detach().T + b.detach()
    path = DIRECTORY / "social-appraisal.safetensors"
    pending = path.with_suffix(".tmp")
    save_file(
        {"weight": w.detach(), "bias": b.detach()},
        str(pending),
        metadata={"labels": json.dumps(labels)},
    )
    pending.replace(path)
    stats = dict(
        training_count=len(training),
        labels=labels,
        held_out=rows,
        correct=sum(r["expected"] == r["predicted"] for r in rows),
        warm_ms_per_utterance=1000 * (time.perf_counter() - tick) / len(test),
    )
    (DIRECTORY / "social-appraisal-evaluation.json").write_text(
        json.dumps(stats, indent=2), encoding="utf8"
    )
    print(
        stats["correct"],
        len(test),
        [(r["text"], r["predicted"]) for r in rows if r["expected"] != r["predicted"]],
    )


if __name__ == "__main__":
    main()
