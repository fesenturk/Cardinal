"""Fit a small pre-generation attention head on varied resident conversations."""

import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_conversation_memory import TURN_WEIGHTS, TURN_SOURCES
from embodied_policy import features

SOURCES = TURN_SOURCES
# Only the first spoken word is fitted. The checkpoint generates the rest of
# the answer for the present situation; these responses never enter its prompt.
ADVICE = (
    (
        "How can I label the drawers in my workshop?",
        "Use wooden tags that you can move.",
    ),
    (
        "What could protect my plants from an early frost?",
        "Cover them with an old sheet.",
    ),
    ("Where could we hang a lantern?", "Above the doorway would light both steps."),
    ("What would you pack for a muddy hike?", "Bring spare socks in a dry bag."),
    ("What could I serve the guests?", "Some roasted apples would travel well."),
    ("Where would you set up our tents?", "On level ground above the river."),
    ("Can you recommend a trail for a beginner?", "Try the shorter loop by the lake."),
    ("What should we take on a long voyage?", "Pack dry provisions and fresh water."),
    ("What would you suggest wearing in a storm?", "A waxed coat will shed the rain."),
    ("I need a gift idea for my brother.", "Make a little box for his tools."),
    ("Give me one idea for restoring the attic.", "Start with the loose floorboards."),
    ("What's a good place to put my piano?", "Against an inside wall, away from damp."),
    ("How should I decorate my balcony?", "Hang planters along the rail."),
    ("What could we make with these berries?", "Jam would keep through winter."),
    ("How can I keep the bucket from tipping?", "Put a ring of stones around it."),
    ("Where should I park the cart?", "Beside the stable, on the level patch."),
    ("What could we carry the eggs in?", "A padded basket would keep them safe."),
    (
        "How do I protect the rope from a rough edge?",
        "Wrap a scrap of cloth around the bend.",
    ),
)
EXTRA = (
    (
        "conversation",
        (
            "Where could we hang a lantern?",
            "What would you pack for a muddy hike?",
            "Which part of this building do you like best?",
            "How do rain barrels work?",
            "Is there anything we could cook together?",
            "What did I call the pony yesterday?",
            "Which of those two paths would you take?",
            "Tell me about the room.",
            "Do you think the soup needs herbs?",
            "Where did we put that red banner?",
            "How do you keep the roof from leaking?",
            "I mended the sail. Do you think it will hold?",
            "Why did you choose that one?",
            "Hello there!",
            "What makes a good campfire story?",
        ),
    ),
    (
        "self",
        (
            "What should I call you?",
            "What's your name?",
            "Who are you?",
            "Have we met before?",
            "Where do you live?",
            "Are you one of the people who lives here?",
            "Which name do your friends use for you?",
            "Do you have a nickname?",
        ),
    ),
    (
        "feeling",
        (
            "Are you upset with me?",
            "How do you feel tonight?",
            "Did you enjoy the surprise?",
            "What made you smile?",
            "Are you lonely here?",
            "Does your arm still hurt?",
            "How are you holding up?",
            "Is something worrying you?",
        ),
    ),
    (
        "suggestion",
        (
            "Where could we hang a lantern?",
            "What would you pack for a muddy hike?",
            "What could I serve the guests?",
            "Where would you set up our tents?",
            "Can you recommend a trail for a beginner?",
            "What should we take on a long voyage?",
            "What would you suggest wearing in a storm?",
            "I need a gift idea for my brother.",
            "Give me one idea for restoring the attic.",
            "What's a good place to put my piano?",
            "Which supplies should I put in my bag?",
            "How should I decorate my balcony?",
            "What could we make with these berries?",
        ),
    ),
    (
        "intention",
        (
            "What do you want to do after breakfast?",
            "Any plans for tomorrow?",
            "Are you looking forward to anything?",
            "Is there something you'd like to try one day?",
            "How would you spend a free afternoon?",
            "What are your plans for later?",
            "What would you most enjoy doing next?",
            "Got an activity in mind for tonight?",
            "Tell me what you hope to do this weekend.",
            "What are you hoping to get up to after lunch?",
            "What would you like to spend time on?",
            "Any plans once the sun goes down?",
        ),
    ),
)
# No evaluation question or answer is used for fitting.
CHECK = (
    ("suggestion", "What could we use to fix a leaky bucket?"),
    ("suggestion", "Where would you put a sundial?"),
    ("conversation", "Which part of the courtyard catches your eye?"),
    ("conversation", "What was the mule's name again?"),
    ("suggestion", "If the weather turns, what would you bring?"),
    ("conversation", "Who painted that window?"),
    ("self", "Who have I just bumped into?"),
    ("self", "How should I introduce you to the neighbors?"),
    ("self", "What do folks around here call you?"),
    ("feeling", "Is anything getting you down today?"),
    ("feeling", "What has you so excited?"),
    ("feeling", "Are you comfortable around me?"),
    ("intention", "When you get a free morning, how would you like to spend it?"),
    ("intention", "Is there anything you'd like to do once the work is done?"),
    ("suggestion", "Any suggestions for a present I can make my sister?"),
    ("conversation", "Who lives in the village across the river?"),
)


def fit():
    torch.set_num_threads(2)
    rows = {}
    for text in (
        (ROOT / "simulation_training" / "curriculum.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ):
        row = json.loads(text)
        if row["split"] != "train":
            continue
        topic = {"identity": "self", "emotion": "feeling"}.get(
            row["group"], "conversation"
        )
        rows[row["messages"][-1]["content"].replace("{{resident}}", "the resident")] = (
            topic
        )
    for topic, questions in EXTRA:
        rows.update(dict.fromkeys(questions, topic))
    inputs = torch.nn.functional.normalize(features(list(rows)), dim=1)
    target = torch.tensor([SOURCES.index(topic) for topic in rows.values()])
    weight = torch.zeros(inputs.size(1), len(SOURCES), requires_grad=True)
    bias = torch.zeros(len(SOURCES), requires_grad=True)
    opt = torch.optim.LBFGS([weight, bias], max_iter=75, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = inputs @ weight + bias
        # A relevant source earns a higher logit than each unrelated alternative.
        loss = (
            torch.nn.functional.cross_entropy(
                logits, target, weight=1 / target.bincount().float()
            )
            + 0.00045 * weight.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        test = torch.nn.functional.normalize(
            features([question for _, question in CHECK]), dim=1
        )
        predicted = (test @ weight + bias).argmax(1).tolist()
    outcomes = [
        dict(question=q, expected=topic, selected=SOURCES[p])
        for (topic, q), p in zip(CHECK, predicted)
    ]
    correct = sum(row["expected"] == row["selected"] for row in outcomes)
    report = dict(
        training_turns=len(rows),
        correct=correct,
        held_out=len(CHECK),
        outcomes=outcomes,
        advice_first_words=[answer.split()[0] for _, answer in ADVICE],
    )
    if correct / len(CHECK) < 0.8 or any(
        not any(row["expected"] == row["selected"] == source for row in outcomes)
        for source in SOURCES
    ):
        raise ValueError(report)
    pending = TURN_WEIGHTS.with_suffix(".partial")
    anchors = torch.nn.functional.normalize(
        features([question for question, _ in ADVICE]), dim=1
    )
    save_file(
        {
            "weight": weight.detach(),
            "bias": bias.detach(),
            "advice_anchors": anchors.contiguous(),
        },
        str(pending),
        metadata={"advice_openings": json.dumps(report["advice_first_words"])},
    )
    pending.replace(TURN_WEIGHTS)
    TURN_WEIGHTS.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(f"{correct}/{len(CHECK)} unseen questions selected their expected source")


if __name__ == "__main__":
    fit()
