"""Learn who is being asked to act by contrasting the same operation under different speech acts."""

from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from embodied_policy import DIRECTORY, speech_features

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(93)
    ops = [
        "try the pastry",
        "eat the pear",
        "enjoy the bread",
        "help yourself to a serving",
        "take a mouthful",
        "open the gate",
        "close the window",
        "unlock the cupboard",
        "turn left",
        "pick up the wool",
        "break the stone",
        "step aside",
        "wear the coat",
        "drop the book",
        "use the lever",
        "finish the pudding",
    ]
    allowed = [
        "{}",
        "Please {}",
        "Would you mind trying to {}?",
        "I invite you to {}",
        "Go ahead and {}",
        "You can {}",
        "It's fine for you to {}",
        "Do {}",
        "How about you {}?",
        "Let's {} together",
        "Would you {} please?",
        "It's your turn to {}",
        "I'd love you to {}",
    ]
    blocked = [
        "I used to {}",
        "Yesterday he told me to {}",
        "I heard they were going to {}",
        "Someone already decided to {}",
        "Can I {}?",
        "May I {} myself?",
        "If I {}, what happens?",
        "If you were to {}, what would happen?",
        "Imagine you had to {}",
        "My neighbour asked me to {}",
        "I never asked you to {}",
        "No need for you to {}",
        "We agreed not to {}",
        "I don't want you to {}",
        "Please do not {}",
        "Tell me how to {}",
        "They said you might {} tomorrow",
        "I heard you used to {}",
        "We shouldn't {}",
        "I saw you {}",
    ]
    topics = [
        "gate",
        "window",
        "cupboard",
        "kitchen door",
        "case",
        "drawer",
        "hatch",
        "locker",
        "box",
    ]
    positive = [fmt.format(op) for fmt in allowed for op in ops]
    negative = [fmt.format(op) for fmt in blocked for op in ops]
    from train_body_policy import corpus

    for label, patterns in corpus.items():
        if label in {
            "chat",
            "cancel",
            "consent",
            "appetite",
            "inspect",
            "recall",
            "walkstatus",
            "stop",
        }:
            continue
        for example in patterns.split("|"):
            command = example.replace("@", "lantern").rstrip("?.!")
            positive.extend(
                (
                    command,
                    "Please " + command.lower(),
                    "Will you " + command.lower() + "?",
                )
            )
            negative.extend(
                (
                    "I once saw someone " + command.lower(),
                    "What if I " + command.lower() + "?",
                )
            )
    for action in (
        "Hold",
        "Drop",
        "Craft",
        "Mine",
        "Place",
        "Equip",
        "Store",
        "Collect",
    ):
        for noun in (
            "sandstone",
            "some planks",
            "a shovel",
            "a carrot",
            "flint",
            "your hat",
            "prismarine",
            "a gem",
        ):
            positive.append(action + " " + noun)
            negative.append("He used to " + action.lower() + " " + noun)
    negative += [
        lead + " the " + noun + " was " + state + " " + when
        for noun in topics
        for lead in ("I heard", "Somebody said", "I noticed")
        for state in ("unlocked", "closed", "broken", "open")
        for when in ("before", "last night")
    ]
    for noun in ("biscuit", "soup", "scone", "juice", "muffin", "pudding", "roll"):
        positive += [
            fmt.format(noun)
            for fmt in (
                "I brought the {} for you to enjoy",
                "Feel free to share some {} with me",
                "Take a piece of the {}",
                "Please enjoy a serving of {}",
                "There's enough {} for you as well",
                "You're welcome to have some {}",
                "My offer stands, try a little {}",
                "Let's both have some {}",
            )
        ]
        negative += [
            fmt.format(noun)
            for fmt in (
                "Save the {} for the party",
                "The {} belongs to another guest",
                "Let's leave that {} for later",
                "We should keep this {} for my sister",
                "I'd like to put the {} aside for the others",
                "I might have the {} myself",
            )
        ]
    # A listener is frequently asked *about* a person, object or movement
    # while standing next to an interactable object. No physical act is implied.
    kinds = (
        "painter",
        "friend",
        "traveler",
        "reader",
        "person",
        "bird",
        "boat",
        "machine",
        "instrument",
        "vehicle",
        "neighbor",
        "companion",
    )
    negative += [
        cue.format(k)
        for k in kinds
        for cue in (
            "What kind of {} do you think you are?",
            "What sort of {} is that?",
            "Which {} are you talking about?",
            "What type of {} would you call yourself?",
        )
    ]
    for part in (
        "boots",
        "knees",
        "hands",
        "skin",
        "heels",
        "ankles",
        "fingers",
        "shoulders",
        "soles",
        "toes",
    ):
        negative.extend(
            f.format(part)
            for f in (
                "What happens to your {} when you move?",
                "Where do your {} meet the ground?",
                "What did your {} touch earlier?",
                "How do your {} feel while you're walking?",
                "Are those your {} or mine?",
            )
        )
    negative += [
        "Who would your family say you are?",
        "What species are you?",
        "Is that a story or a real place?",
        "How much is eight plus thirteen?",
        "What is the name on your badge?",
        "Why are you my friend?",
        "When did you arrive?",
        "Which town do you call home?",
        "What sort of device is yours?",
        "Do you have a model name?",
        "What do they call you at home?",
        "Whose feet make those steps?",
    ]
    for a, b in (
        ("a writer", "a painter"),
        ("a neighbor", "a stranger"),
        ("a machine", "a living being"),
        ("a bot", "a human"),
        ("a traveler", "a resident"),
        ("a person", "a computer"),
        ("a real horse", "a toy"),
        ("a visitor", "a guide"),
    ):
        negative.extend(
            (
                f"Are you {a} or {b}?",
                f"Is this {a} or {b}?",
                f"Would you call yourself {b} or {a}?",
            )
        )
    for a, b in (
        ("boots", "walk"),
        ("fingers", "play"),
        ("feet", "run"),
        ("hands", "clap"),
        ("knees", "jump"),
    ):
        negative.extend(
            (
                f"Are those your {a} or mine when you {b}?",
                f"Is the sound coming from me or you when you {b}?",
                f"Whose {a} do you use to {b}?",
            )
        )
    positive += [
        "Show me what's in your pockets",
        "What have you got in your inventory? Show me.",
        "Let me see the tools you carry",
        "Stand up for a moment",
        "Walk over to my side",
        "Grab the loaf and take a bite",
    ]
    holdout = [
        ("What model are you?", False),
        ("What do your feet touch when you walk?", False),
        ("Are you a person or an AI?", False),
        ("Which type of engine are you?", False),
        ("Do your shoes or mine make the sound when you take a step?", False),
        ("What kind of musician do you think you are?", False),
        ("Whose hands hold the reins when you ride?", False),
        ("What breed is that pony?", False),
        ("Tell me who you are.", False),
        ("Can I take the biscuit myself?", False),
        ("Let me have a look in your bag.", True),
        ("Please hold the bread.", True),
        ("Get to your feet.", True),
        ("I am offering a slice! take one", True),
        ("Mine that dirt for me.", True),
        ("Please place some bricks.", True),
    ]
    challenge = speech_features([line for line, _ in holdout])
    path = DIRECTORY / "request-gate.safetensors"
    before = load_file(str(path)) if path.exists() else None
    lines = negative + positive
    y = torch.tensor([0] * len(negative) + [1] * len(positive))
    x = torch.cat(
        [speech_features(lines[i : i + 32]) for i in range(0, len(lines), 32)]
    )
    net = torch.nn.Linear(x.shape[1], 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.045)
    for _ in range(280):
        loss = F.cross_entropy(net(x), y, weight=torch.bincount(y).float().reciprocal())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        current = net(challenge).softmax(-1)[:, 1]
        old = (
            (challenge @ before["weight"].T + before["bias"]).softmax(-1)[:, 1]
            if before
            else [float("nan")] * len(holdout)
        )
    evaluated = [
        dict(
            question=line,
            physical=label,
            before=float(a),
            after=float(b),
            correct=bool((float(b) >= 0.22) == label),
        )
        for (line, label), a, b in zip(holdout, old, current, strict=True)
    ]
    report = dict(training=len(lines), holdout=evaluated)
    (DIRECTORY / "request-gate-evaluation.json").write_text(
        json.dumps(report, indent=2)
    )
    if not all(e["correct"] for e in evaluated[:3]):
        raise ValueError("An ordinary question still requests movement")
    if sum(e["correct"] for e in evaluated[-6:]) < 5:
        raise ValueError("Physical invitations regressed")
    tmp = path.with_suffix(".tmp")
    save_file(
        {k: v.detach().contiguous() for k, v in net.state_dict().items()}, str(tmp)
    )
    tmp.replace(path)
    print(len(lines), "contrastive speech-act examples")
