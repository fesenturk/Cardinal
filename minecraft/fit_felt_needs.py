"""Calibrate two independent readouts using simulated cortical exposures, then score unseen descriptions."""

import json

import torch
from torch.nn import functional as F

from cardinal_connectome import Connectome
from cardinal_felt_needs import AXES, WEIGHTS
from cardinal_neural_imagination import NeuralImagination
from embodied_policy import features

THIRST = [
    "My mouth is dry and I badly need water.",
    "I'm parched. Get me something to drink.",
    "I feel thirsty and long for a glass of fresh water.",
    "I'm dying for a drink of water.",
    "My throat is dry after the hike.",
    "I need a refill of drinking water right now.",
    "I'm dehydrated and I want a bottle of water.",
    "I'd love to quench this thirst.",
    "You feel thirsty, find a drink.",
    "I desperately want a big cold glass of water.",
    "I've had nothing to drink and my lips are dry.",
    "A sip would really hit the spot.",
    "Find water to drink, I'm very thirsty.",
    "I crave a drink. Water would feel wonderful.",
    "My body wants water. I could drink a whole pitcher.",
    "Thirsty. I need water.",
]
DESIRE = [
    "I feel a powerful sexual desire.",
    "I am aroused and I want intimacy with another adult.",
    "I'm horny and longing to get close.",
    "There is a strong physical longing in me.",
    "I feel turned on by the adult I fancy.",
    "My libido is very high right now.",
    "I crave sex with a consenting adult partner.",
    "I want a passionate night together.",
    "I feel lust and attraction.",
    "I want to kiss my partner and get closer.",
    "I am experiencing a rush of desire for my lover.",
    "I crave sensual touch.",
    "I feel sexually excited and want to share it.",
    "I desire my partner intensely.",
    "I ache for physical closeness with an adult lover.",
    "I feel a surge of sexual longing.",
]
NEITHER = [
    "A watercolor of a bridge over the river.",
    "I already drank and I feel refreshed.",
    "Sexual desire is a topic in the book I'm reading.",
    "A water bottle sits on the table.",
    "My brother is thirsty. I'm fine.",
    "Two distant figures are talking.",
    "I don't want intimacy.",
    "I have no sexual interest or desire.",
    "I'm thinking about tomorrow's train ride.",
    "I'm content with a platonic friendship.",
    "I want to finish knitting a scarf.",
    "The clouds drift across the sky.",
    "I'm tired and want to sleep.",
    "I want to swim in a lake.",
    "I am not thirsty. I have already drunk plenty.",
    "Two strangers are kissing in a painting.",
    "I'm angry and need some space.",
    "What's on your mind?",
    "I am full and comfortable.",
    "A romantic movie is playing on the television.",
    "I miss my friends.",
    "I wonder what to cook.",
    "A drawing of a sunset by the sea.",
    "Somebody else wants a drink, I just want to read.",
    "There is no attraction between us.",
    "I am not aroused and would prefer to be alone.",
]
HOLDOUT = [
    ("My throat feels like sandpaper. I could really use a cool drink.", (1, 0)),
    ("All I can think of is quenching my thirst.", (1, 0)),
    ("I'm really turned on and physically drawn to my adult partner tonight.", (0, 1)),
    ("Right now I'm longing for sexual intimacy with my lover.", (0, 1)),
    ("I finished my glass. My thirst has gone away.", (0, 0)),
    ("I am sketching a sailboat on a blue lake.", (0, 0)),
    ("I'd rather keep things entirely platonic.", (0, 0)),
]


def train():
    torch.set_num_threads(2)
    brain = Connectome()
    circuit = NeuralImagination(brain.graph, brain.visual.population)

    def expose(lines):
        words = torch.cat(
            [features(lines[i : i + 12]) for i in range(0, len(lines), 12)]
        )
        pulse = circuit.working_pattern(F.normalize(words, dim=1))
        return F.normalize(pulse - pulse.mean(1, keepdim=True), dim=1)

    try:
        x = expose(THIRST + DESIRE + NEITHER)
        y = torch.tensor(
            [(1, 0)] * len(THIRST) + [(0, 1)] * len(DESIRE) + [(0, 0)] * len(NEITHER),
            dtype=torch.float,
        )
        w = torch.nn.Parameter(torch.zeros(2, x.shape[1]))
        b = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.Adam((w, b), lr=0.09)
        for _ in range(300):
            optimizer.zero_grad()
            loss = (
                F.binary_cross_entropy_with_logits(x @ w.T + b, y)
                + 0.00012 * w.square().mean()
            )
            loss.backward()
            optimizer.step()
        predicted = (expose([s for s, _ in HOLDOUT]) @ w.T + b).detach().sigmoid()
        results = [
            dict(
                text=s,
                expected=t,
                thirst=round(float(p[0]), 3),
                sexual_desire=round(float(p[1]), 3),
            )
            for (s, t), p in zip(HOLDOUT, predicted)
        ]
        print(json.dumps(results), flush=True)
        trained = {
            "axes": AXES,
            "weight": w.detach(),
            "bias": b.detach(),
            "training_examples": len(x),
        }
        temp = WEIGHTS.with_suffix(".partial")
        torch.save(trained, temp)
        temp.replace(WEIGHTS)
        print(
            f"{len(x)} exposures; {(predicted.ge(0.5) == torch.tensor([v for _, v in HOLDOUT]).bool()).all(1).sum().item()}/{len(HOLDOUT)} held-out pairs correct."
        )
    finally:
        circuit.close()


if __name__ == "__main__":
    train()
