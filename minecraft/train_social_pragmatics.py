"""Fit a portable PyTorch listener on mixed-tone utterances and same-word context pairs."""

import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train_social_appraisal import GROUPS, HELD_OUT
from cardinal_social_pragmatics import inputs, project
from embodied_policy import DIRECTORY

EXTRA = {
    "affiliative": [
        "You ridiculous goose. Give me a hug, I've been waiting for you!",
        "What a menace. You're my favourite person.",
        "Hey troublemaker! I've missed our afternoons together.",
        "You silly potato. Come sit beside me, there's room.",
        "Look at this fool. That's my best friend and I adore him.",
        "Oh, you absolute clown. You always cheer me up.",
        "There you are, you dork! I brought your favorite pastry.",
        "You beautiful disaster, I'm so pleased to see you.",
        "Hey nerd! It hasn't been the same without you.",
        "You daft thing. I love you to bits.",
        "Nice job, partner. You got us home in one piece.",
        "Brilliant planning. We've got plenty for everyone.",
        "What a genius! That fixed everything.",
        "Well played. The lanterns are back on because of you.",
        "You're a menace, kid. I saved you a place beside me.",
        "You hopeless goof. It's been ages since we laughed together.",
        "Get over here, you muppet. Your visit is the highlight of my week.",
        "There's my little gremlin. I made two cups of tea.",
        "What a doofus. I wouldn't trade you for the world.",
        "You cheeky monkey! Things are better when you're around.",
        "You big nerd. I've been hoping you'd come back.",
        "Hiya, pest. How about staying for dinner?",
        "Welcome home, scoundrel. We have so much to catch up on.",
        "You silly man. I've missed our chats.",
        "You twit. I'm fond of you, you know.",
        "Dork. The place felt empty without you.",
    ],
    "directed_hostility": [
        "Brilliant move. You stranded the entire crew.",
        "Outstanding work, champ. You flooded our kitchen.",
        "Nice going. You broke the only compass we had.",
        "Magnificent planning. You forgot the tickets again.",
        "What a hero. You abandoned us when it mattered.",
        "Wonderful idea. Your shortcut cost us the match.",
        "Just perfect. You erased my only copy.",
        "Well done, mastermind. We missed the last boat.",
        "Smooth, ace. You dropped the keys down a drain.",
        "Excellent timing. You ruined the surprise.",
        "Thanks a lot. Your little stunt got me fired.",
        "Such a pro. You've burned the whole dinner again.",
        "You're a clown. I don't want you anywhere near me.",
        "Hey nerd, nobody asked for you. Leave.",
        "You pest. Go away and stop bothering me.",
        "There you are, scoundrel. You lied to my family.",
    ],
    "distress": [
        "Just my luck. My shoe snapped on the stairs.",
        "Wonderful. The storm washed away my camp.",
        "Fantastic, the old oven has died again.",
        "Great. A branch fell on my tent overnight.",
        "I miss Mum. Her chair looks strange sitting empty.",
        "He called me a clown and it hurt.",
        "Oh perfect. My entire suitcase was soaked in the storm.",
        "Splendid. The drain backed up all by itself.",
        "Terrific. My watch battery just gave out.",
        "That's just wonderful. A tree crushed my parked van.",
    ],
    "ordinary": [
        "The comedian uses sarcasm in that scene.",
        "I'm looking up the word genius.",
        "The book has a chapter about playful teasing.",
        "Does the lift go down to the kitchen?",
        "How do you pronounce the name of that tool?",
        "Which pocket holds the key?",
    ],
}

# Different speakers can use exactly the same compliment after opposite outcomes.
CONTEXT_TRAIN = [
    (
        "Impressive.",
        "You rescued my kitten from the canal.",
        "You forgot to tie the raft and our bags floated away.",
    ),
    (
        "Nicely done.",
        "You repaired the hole in my roof.",
        "You knocked over my ladder and smashed a window.",
    ),
    (
        "What a talent.",
        "You painted a beautiful portrait of my mum.",
        "You wrecked my guitar by sitting on it.",
    ),
    (
        "Clever move.",
        "Your idea saved our harvest.",
        "You opened the pen and let all my sheep escape.",
    ),
    (
        "Excellent.",
        "You returned my missing wallet.",
        "You mailed my rent to the wrong address.",
    ),
    (
        "You really nailed it.",
        "You mended the boat and brought the crew home.",
        "You dropped my house keys in the river.",
    ),
    (
        "Perfect timing.",
        "You arrived just before the hail and sheltered the kids.",
        "You rang the bell and woke the baby.",
    ),
    (
        "Well played.",
        "You scored and brought home the trophy.",
        "You unplugged everything and lost our recording.",
    ),
]

# Cross the SAME opening with incompatible endings. This prevents a single
# epithet or compliment from being a sufficient predictor of intent.
TEASING_OPEN = (
    "You funny little monster!",
    "Oh, you pest.",
    "Listen, goofball.",
    "My goodness, you scamp.",
    "What a mischief-maker.",
    "You absolute walnut.",
    "You oddball!",
    "There you are, rascal.",
)
WARM_END = (
    "I really missed having you here.",
    "I've been wanting one of your hugs.",
    "I'm so pleased you came back.",
    "Save me a spot next to you.",
    "I've been lonely without your company.",
    "Will you join me for supper?",
    "My day brightened when you arrived.",
    "I've put out a plate for you at our table.",
)
HOSTILE_END = (
    "You make everything worse.",
    "I'd like you to get away from me.",
    "Never come to my door again.",
    "I'm fed up with your lies.",
    "I want nothing to do with you.",
    "You're deliberately making me miserable.",
    "I'm furious at the way you treat me.",
    "I wish someone else were here instead.",
)
PRAISE_OPEN = (
    "First rate.",
    "Such skill.",
    "Superb decision.",
    "Wow, champion.",
    "What a performance.",
    "Top effort.",
)
SUCCESS_END = (
    "You got the stove working.",
    "You steered us away from the rocks.",
    "Your repairs saved my bicycle.",
    "Thanks to you we have a dry place to sleep.",
    "You protected our luggage.",
    "We made it because of you.",
)
DAMAGE_END = (
    "You left everyone sleeping in the rain.",
    "You broke the latch and trapped us outside.",
    "You smashed our only bucket.",
    "Your mistake cost us the supplies.",
    "You let the horses run off.",
    "You drove our cart into a ditch.",
)

HOLD = [
    ("affiliative", "Hey, you rascal. I've kept you a seat near the fire.", ""),
    (
        "affiliative",
        "My favourite troublemaker! Come on in, I've put the kettle on.",
        "",
    ),
    ("affiliative", "You daft duck. I've really missed that laugh of yours.", ""),
    (
        "directed_hostility",
        "Flawless work. You snapped the last axle and we're stranded.",
        "",
    ),
    (
        "directed_hostility",
        "A masterstroke. You sent my passport through the wash.",
        "",
    ),
    (
        "directed_hostility",
        "Inspired choice. Your shortcut left us stuck in the mud.",
        "",
    ),
    ("distress", "Lovely. A leak just ruined my sketchbook.", ""),
    ("ordinary", "Why does the narrator call the sailor a genius?", ""),
    (
        "affiliative",
        "That was brilliant.",
        "You patched the hull and saved all our supplies.",
    ),
    (
        "directed_hostility",
        "That was brilliant.",
        "You sank my barge by pulling out the plug.",
    ),
]

REPLICATION = [
    ("affiliative", "You old rogue. Breakfast's on me, it's been far too long.", ""),
    ("affiliative", "Look who's back, you little weirdo! I've kept your mug warm.", ""),
    (
        "directed_hostility",
        "First-class thinking. Your campfire has burnt straight through my tent.",
        "",
    ),
    (
        "directed_hostility",
        "A stroke of genius. You've thrown the only map into the lava.",
        "",
    ),
    ("distress", "Some kid at the market called me useless and I felt awful.", ""),
    ("ordinary", "Does the guest use an insult in the final act?", ""),
    (
        "affiliative",
        "Nice one.",
        "You rebuilt the support beam and stopped the roof from collapsing.",
    ),
    (
        "directed_hostility",
        "Nice one.",
        "You chopped through the support and dropped the roof onto my cart.",
    ),
]


def main():
    torch.set_num_threads(2)
    labels = list(GROUPS)
    train = [(k, s, "") for k in labels for s in GROUPS[k] + EXTRA[k]]
    for line, good, bad in CONTEXT_TRAIN:
        train.extend((("affiliative", line, good), ("directed_hostility", line, bad)))
    # Explicit statements stay informative when the previous topic changes.
    for k in labels:
        for i, line in enumerate(GROUPS[k][:8]):
            train.append((k, line, CONTEXT_TRAIN[i][1 + i % 2]))
    for openings, good, bad in (
        (TEASING_OPEN, WARM_END, HOSTILE_END),
        (PRAISE_OPEN, SUCCESS_END, DAMAGE_END),
    ):
        for opening in openings:
            for label, endings in (("affiliative", good), ("directed_hostility", bad)):
                for ending in endings:
                    train.append((label, opening + " " + ending, ""))
    for opening in PRAISE_OPEN:
        for _, good, bad in CONTEXT_TRAIN:
            train.extend(
                (("affiliative", opening, good), ("directed_hostility", opening, bad))
            )
    held = [(k, s, "") for k in labels for s in HELD_OUT[k]] + HOLD + REPLICATION
    assert not {(s, c) for _, s, c in train} & {(s, c) for _, s, c in held}

    def design(rows):
        return torch.cat(
            [
                inputs([(s, c) for _, s, c in rows[i : i + 24]])
                for i in range(0, len(rows), 24)
            ]
        )

    x = design(train)
    targets = torch.tensor([labels.index(k) for k, _, _ in train])
    w = torch.zeros((len(labels), x.shape[1]), requires_grad=True)
    b = torch.zeros(len(labels), requires_grad=True)
    optimizer = torch.optim.LBFGS((w, b), max_iter=100, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        loss = (
            torch.nn.functional.cross_entropy(x @ w.T + b, targets)
            + 0.00010 * w.square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(objective)
    head = {"weight": w.detach(), "bias": b.detach()}
    preds = torch.cat(
        [
            project(head, [(s, c) for _, s, c in held[i : i + 24]])
            for i in range(0, len(held), 24)
        ]
    )
    rows = [
        dict(
            text=s,
            earlier=c,
            expected=k,
            predicted=labels[int(p.argmax())],
            scores=dict(zip(labels, p.tolist())),
        )
        for (k, s, c), p in zip(held, preds)
    ]
    report = dict(
        training=len(train),
        held_out=len(held),
        correct=sum(r["expected"] == r["predicted"] for r in rows),
        replication_rows=len(REPLICATION),
        replication_correct=sum(
            r["expected"] == r["predicted"] for r in rows[-len(REPLICATION) :]
        ),
        rows=rows,
    )
    (DIRECTORY / "social-pragmatics-evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    path = DIRECTORY / "social-pragmatics.safetensors"
    pending = path.with_suffix(".tmp")
    save_file(head, str(pending), metadata={"labels": json.dumps(labels)})
    pending.replace(path)
    print(
        report["correct"],
        len(rows),
        [
            (r["text"], r["expected"], r["predicted"])
            for r in rows
            if r["expected"] != r["predicted"]
        ],
    )


if __name__ == "__main__":
    main()
