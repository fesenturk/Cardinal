"""Fit and evaluate a separate motor-language head without rewriting the fused checkpoint."""

import json
from pathlib import Path
import sys
import hashlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from cardinal_resident_intent import LABELS, WEIGHTS, ROOT, features, MIN_CONFIDENCE


TRAIN = {
    "talk": """I see them|I can see your boots too|I see what you mean|I see you|It's nice to see you|I can see a balcony|I saw you yesterday|I can see the entrance|See you soon|I came here yesterday|I used to walk to school|I like this room|I love the upstairs view|I will stop by later|I was following the river|Why did you stop?|What are you thinking?|Can you see why I am upset?|Are you a person?|I see you as a friend|Should I go inside?|I want to stay here with you|I am standing in the doorway|The stairs are beautiful|I am coming downstairs|I can't see them|You stopped talking|I can hear footsteps|Please tell me a story about a walk|Did you enjoy walking here?|How do you feel?|Would you like to talk?|I see that now|What happened when we came here?|We could go upstairs tomorrow|There are people inside|I see a table over there|I want to know who you are|I want to stay with you|I am sorry I did that|Why did you follow me before?""",
    "approach": """Come over here|Walk to me|Follow me|Come into this house with me|Come inside with me|Come down the stairs to me|Catch up with me|Please step closer|Come join me in this room|Head over this way|Come up the steps|Walk over to where I'm standing|Walk this way please|Let's go inside together|Come on in|Come down here|Come through this entrance|Come and meet me at the door|Head upstairs with me|Climb the stairs to me|Move toward me|Come join us|Follow me up to the balcony|Please come in with us|Take a few steps closer|Walk through the door with me|Over here, come on|Come closer to me|Get over here please|Follow us into the kitchen|Come enter the house|Come to the stairs|Come here|Walk next to me|Please approach me|Walk with me to the hall|Come up to me|Join me inside""",
    "stop": """Stop following me|Stay where you are|Please stay put|Wait here for me|Stand still|Stop walking|Don't follow me|Stop moving|Hold on right there|Please give me some space|Stay there a moment|Wait at this spot|Wait up here|Stay behind|Please don't come any closer|Stop coming toward me|Wait for me here|Stay exactly there|No more walking for now|Don't move yet|Quit following me|Stay in this room for a minute|Please hold your position|Wait there|Don't come in yet|Stand where you are|Let me go on alone|Please stop right here|Hold still""",
    "look": """What do you see?|What's around you?|Describe your surroundings|What can you see from there?|Who can you see nearby?|Look around and tell me what is there|What's in front of you?|Tell me what you can see|What does this place look like from there?|Who else is in view?|Describe the view from where you are|What can you make out around us?|Look around the room|Tell me about the sights around you|What do you notice nearby?|Which objects can you see?|Describe the scene around us|Who do you see with us?|What are you looking at?|Tell me what the room looks like|What do your eyes pick up?|What is around you at the moment?|Can you describe the area?|What's visible over there?|Look around this place for me|What can you see in the hall?""",
}

# Review examples are separate from fitting and include first-person reports as hard negatives.
REVIEW = {
    "talk": """I see them now|I see your legs standing there|See what I mean?|I can see you by the door|I was walking up those steps|I think the view is amazing|See you tomorrow|I don't understand what you meant|I wonder why we stopped here|We're standing in a nice place""",
    "approach": """Come inside this way|Follow me through the doorway|Can you join me up here?|Walk down to where I am|Come up these steps with me|Come meet me in the entryway|Can you come in here with me?|Come on over to my side""",
    "stop": """Would you wait right here?|Don't take another step toward me|Please quit moving|Stay put for a second|Stand still for me|Wait at the door for me""",
    "look": """What can you see around here?|Can you describe what is in view?|What's there in front of you?|Look around and describe this place|Who do you see around us?|Tell me what you notice in this room""",
}


def matrix(data):
    examples = [(line, name) for name, rows in data.items() for line in rows.split("|")]
    return (
        torch.stack([features(line) for line, _ in examples]),
        torch.tensor([LABELS.index(n) for _, n in examples]),
        examples,
    )


def fit():
    torch.manual_seed(707)
    torch.set_num_threads(4)
    x, y, training = matrix(TRAIN)
    test, truth, examples = matrix(REVIEW)
    if {s.casefold() for s, _ in training} & {s.casefold() for s, _ in examples}:
        raise ValueError("Evaluation overlap")
    head = torch.nn.Linear(x.shape[1], len(LABELS))
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.018, weight_decay=0.12)
    for _ in range(85):
        optimizer.zero_grad()
        loss = F.cross_entropy(head(x), y, label_smoothing=0.035)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        probabilities = head(test).softmax(1)
        conf, pred = probabilities.max(1)
        rows = [
            dict(
                question=line,
                expected=name,
                predicted=LABELS[int(p)],
                confidence=round(float(v), 4),
            )
            for (line, name), p, v in zip(examples, pred, conf)
        ]
        accepted = conf >= MIN_CONFIDENCE
        false_movement = sum(
            name == "talk"
            and LABELS[int(p)] in ("approach", "stop", "look")
            and c >= MIN_CONFIDENCE
            for (_, name), p, c in zip(examples, pred, conf.tolist())
        )
    report = dict(
        training=len(training),
        held_out=len(examples),
        correct=int((pred == truth).sum()),
        accepted=int(accepted.sum()),
        correct_accepted=int((accepted & (pred == truth)).sum()),
        false_dispatches_on_conversation=false_movement,
        threshold=MIN_CONFIDENCE,
        input_width=x.shape[1],
        trained_parameters=sum(p.numel() for p in head.parameters()),
        loss=float(loss.detach()),
        embedding="Frozen Q8 Cardinal-M input embedding, 7936 coordinates per token",
        results=rows,
    )
    output = ROOT / "artifacts/cardinal-minecraft/intent-evaluation.json"
    if report["correct"] < len(rows) * 0.8 or false_movement:
        raise RuntimeError(json.dumps(report))
    temp = WEIGHTS.with_suffix(".tmp")
    save_file(
        {k: v.detach().contiguous() for k, v in head.state_dict().items()},
        str(temp),
        metadata={"labels": ",".join(LABELS), "model": "Cardinal-M"},
    )
    temp.replace(WEIGHTS)
    report["weights_sha256"] = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print({k: v for k, v in report.items() if k != "results"})


if __name__ == "__main__":
    fit()
