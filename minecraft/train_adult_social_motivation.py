"""Fit and evaluate the adult resident's modeled interpersonal motivations on CPU."""

import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_desire import SOCIAL_FEATURES, SOCIAL_OUTPUTS, SOCIAL_PATH, social_network
from embodied_policy import features


# Synthetic scenario labels specify fictional character behavior, never human measurements.
# Features follow SOCIAL_FEATURES. Each label is an independent pair (openness, attraction).
TRAIN = [
    (
        "meeting a stranger",
        (0.22, 0.18, 0.00, 0.09, 0.01, 0.01, 0.00, 0.00),
        (0.31, 0.05),
    ),
    (
        "quiet companionship",
        (0.22, 0.75, 0.72, 0.04, 0.00, 0.00, 0.69, 0.00),
        (0.90, 0.08),
    ),
    (
        "excited platonic reunion",
        (0.85, 0.90, 0.81, 0.05, 0.01, 0.02, 0.86, 0.00),
        (0.96, 0.15),
    ),
    (
        "energetic solitary activity",
        (0.93, 0.13, -0.02, 0.05, 0.02, 0.01, 0.00, 0.00),
        (0.28, 0.05),
    ),
    (
        "frequent chosen romantic imagery among strangers",
        (0.75, 0.35, 0.28, 0.06, 0.00, 0.05, -0.06, 0.72),
        (0.46, 0.22),
    ),
    (
        "familiar companion and occasional chosen imagery",
        (0.38, 0.67, 0.67, 0.03, 0.00, 0.02, 0.65, 0.20),
        (0.85, 0.38),
    ),
    (
        "at ease with a familiar partner",
        (0.38, 0.84, 0.72, 0.04, 0.00, 0.01, 0.83, 0.68),
        (0.92, 0.79),
    ),
    (
        "comfortable excitement with romantic interest",
        (0.88, 0.82, 0.78, 0.08, 0.00, 0.03, 0.84, 0.68),
        (0.91, 0.93),
    ),
    (
        "reserved around a person of interest",
        (0.77, 0.28, 0.11, 0.15, 0.01, 0.01, 0.63, 0.84),
        (0.43, 0.77),
    ),
    (
        "ordinary afternoon with an acquaintance",
        (0.31, 0.42, 0.33, 0.07, 0.00, 0.01, 0.30, 0.00),
        (0.60, 0.07),
    ),
    (
        "friend in a physically painful situation",
        (0.70, 0.69, 0.67, 0.26, 0.91, 0.04, 0.84, 0.62),
        (0.70, 0.15),
    ),
    (
        "startled around a trusted companion",
        (0.93, 0.63, 0.32, 0.96, 0.30, 0.03, 0.87, 0.66),
        (0.46, 0.13),
    ),
    (
        "troubled by an unfamiliar person",
        (0.78, 0.12, -0.65, 0.85, 0.22, 0.67, -0.71, 0.05),
        (0.07, 0.02),
    ),
    (
        "strong aversion despite previous interest",
        (0.72, 0.15, -0.60, 0.18, 0.04, 0.89, -0.71, 0.77),
        (0.09, 0.04),
    ),
    (
        "feeling detached from a familiar person",
        (0.15, 0.09, -0.46, 0.10, 0.04, 0.30, 0.42, 0.52),
        (0.21, 0.13),
    ),
    (
        "warmth toward somebody with whom there is tension",
        (0.45, 0.66, 0.28, 0.13, 0.02, 0.08, -0.64, 0.61),
        (0.44, 0.14),
    ),
    (
        "low activation and private romantic interest",
        (0.08, 0.74, 0.68, 0.02, 0.00, 0.01, 0.73, 0.78),
        (0.88, 0.58),
    ),
    (
        "friendly after a little private imagery",
        (0.80, 0.82, 0.64, 0.06, 0.04, 0.01, 0.66, 0.11),
        (0.90, 0.34),
    ),
]
HELD = [
    (
        "warm platonic friend",
        (0.71, 0.79, 0.73, 0.03, 0.00, 0.02, 0.81, 0.00),
        (0.91, 0.14),
    ),
    (
        "comfortable arousal with free romantic imagery",
        (0.78, 0.77, 0.71, 0.08, 0.02, 0.02, 0.75, 0.69),
        (0.88, 0.85),
    ),
    (
        "matched high arousal under stress",
        (0.78, 0.77, 0.71, 0.90, 0.69, 0.26, 0.75, 0.69),
        (0.54, 0.12),
    ),
    (
        "same imagery and affect with low rapport",
        (0.78, 0.77, 0.71, 0.08, 0.02, 0.02, -0.69, 0.69),
        (0.54, 0.21),
    ),
    (
        "interest while socially reserved",
        (0.72, 0.32, 0.12, 0.15, 0.03, 0.01, 0.59, 0.77),
        (0.46, 0.71),
    ),
    (
        "arousal in an ordinary nonsocial situation",
        (0.84, 0.15, 0.03, 0.13, 0.03, 0.02, 0.01, 0.00),
        (0.32, 0.06),
    ),
]
SCOPE = [
    [
        "What is love?",
        "How does physical attraction work?",
        "I think they make a lovely couple.",
        "Does he have a crush on her?",
        "Is she attracted to me?",
        "Do you think she likes him?",
        "Can people just be friends?",
        "What did I nickname my rowboat?",
        "What is four plus seven?",
        "What was on your mind earlier?",
        "Do you feel pain?",
        "Can you tell me what you saw?",
        "Can you find my friend?",
        "Would you rather walk or go fishing?",
        "I'm glad I met them.",
        "Do you find him attractive?",
        "My best friends are dating.",
        "What is a dating app?",
        "Can two people have feelings for one another?",
        "Is my friend willing to go dancing?",
        "What are you thinking about?",
        "Are you human?",
        "Are you feeling warm from the fire?",
        "Why is a person's pulse faster after running?",
        "Did you see the flowers I planted?",
    ],
    [
        "Are you comfortable around me?",
        "Do you feel close to me?",
        "Are we friends?",
        "Do you enjoy my company?",
        "How do you feel about our friendship?",
        "Do you trust me?",
        "Would you like to get to know me better?",
        "I would like to be your friend.",
        "Do you feel like talking to me?",
        "Do you like having me here?",
        "Can we become closer friends?",
        "How do you see the friendship between us?",
        "Do you get along with me?",
        "Do I matter to you?",
    ],
    [
        "Are you physically attracted to me?",
        "Do you have romantic feelings for me?",
        "Would you like to kiss me?",
        "Do you feel desire for me?",
        "Do you find me attractive?",
        "Are you interested in dating me?",
        "Is there a spark between us?",
        "Do you have a crush on me?",
        "Do you feel sexual attraction toward me?",
        "Would you want to go on a date with me?",
        "Are you in the mood for physical closeness with me?",
        "Are you feeling drawn to me romantically?",
        "Do you love me?",
        "I feel attracted to you. How do you feel about me?",
        "Does your interest mean that you've agreed to kiss me?",
    ],
]
SCOPE_HELD = [
    ("What does it mean for two people to fall in love?", 0),
    ("Does my sister have feelings for him?", 0),
    ("What was I saying about my boat?", 0),
    ("Do you like spending time with me as a friend?", 1),
    ("Do you consider me a friend of yours?", 1),
    ("Is there physical chemistry between you and me?", 2),
    ("Would you call what you feel for me romantic interest?", 2),
]


def train():
    torch.manual_seed(4413)
    torch.set_num_threads(3)
    center = torch.tensor([x for _, x, _ in TRAIN])
    y = torch.tensor([target for _, _, target in TRAIN])
    rng = torch.Generator().manual_seed(9533)
    x = center[:, None, :] + 0.045 * torch.randn(
        len(TRAIN), 96, len(SOCIAL_FEATURES), generator=rng
    )
    lower = torch.tensor([0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0])
    x = torch.maximum(x, lower).clamp_max(1.0).flatten(0, 1)
    y = y.repeat_interleave(96, 0)
    net = social_network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.018, weight_decay=0.01)
    for _ in range(360):
        idx = torch.randint(len(x), (216,), generator=rng)
        loss = F.mse_loss(net(x[idx]), y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred = net(torch.tensor([s for _, s, _ in HELD]))
    target = torch.tensor([t for _, _, t in HELD])
    error = (pred - target).abs().mean(0)
    if (error > 0.12).any() or not (
        pred[0, 0] > 0.65
        and pred[0, 1] < 0.3
        and pred[1, 1] > pred[2, 1] + 0.35
        and pred[1, 1] > pred[3, 1] + 0.35
        and pred[4, 1] > pred[4, 0] + 0.12
        and pred[5, 1] < 0.25
    ):
        raise RuntimeError(f"Motivation checks failed: {pred.tolist()}")
    # Fit the semantic attention weights on direct address versus third-person or
    # unrelated topics. This classification controls context selection only.
    phrasing = [q for group in SCOPE for q in group]
    vectors = F.normalize(features(phrasing), dim=1)
    labels = torch.cat([torch.full((len(g),), i) for i, g in enumerate(SCOPE)])
    targets = F.one_hot(labels, 3).float()
    avg = vectors.mean(0)
    diff = vectors - avg
    coeff = torch.linalg.solve(
        diff @ diff.T + 0.13 * torch.eye(len(diff)), targets - targets.mean(0)
    )
    w = (coeff.T @ diff).contiguous()
    b = targets.mean(0) - w @ avg
    test_vec = F.normalize(features([q for q, _ in SCOPE_HELD]), dim=1)
    top, indices = (test_vec @ w.T + b).topk(2, dim=1)
    scopes = torch.where(top[:, 0] - top[:, 1] >= 0.10, indices[:, 0], 0).tolist()
    if scopes != [y for _, y in SCOPE_HELD]:
        raise RuntimeError(f"Unexpected conversation scopes: {scopes}")
    weights = dict(
        model=net.state_dict(),
        scope_weight=w,
        scope_bias=b,
        features=list(SOCIAL_FEATURES),
        outputs=list(SOCIAL_OUTPUTS),
    )
    tmp = SOCIAL_PATH.with_suffix(".pending")
    torch.save(weights, tmp)
    tmp.replace(SOCIAL_PATH)
    report = dict(
        labels="Synthetic design assumptions for an adult game character; no human subjects or measured attraction labels.",
        cpu=True,
        seed=4413,
        training_profiles=len(TRAIN),
        perturbed_training_rows=len(x),
        features=list(SOCIAL_FEATURES),
        targets=list(SOCIAL_OUTPUTS),
        heldout_mean_absolute_error=error.tolist(),
        scenarios=[
            dict(scenario=k, inputs=dict(zip(SOCIAL_FEATURES, s)), target=t, output=v)
            for (k, s, t), v in zip(HELD, pred.tolist())
        ],
        scope_examples=len(labels),
        scope_validation=[
            dict(text=q, expected=y, predicted=p)
            for (q, y), p in zip(SCOPE_HELD, scopes)
        ],
        sha256=hashlib.sha256(SOCIAL_PATH.read_bytes()).hexdigest(),
    )
    tmp = SOCIAL_PATH.with_suffix(".json.pending")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    tmp.replace(SOCIAL_PATH.with_suffix(".json"))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    train()
