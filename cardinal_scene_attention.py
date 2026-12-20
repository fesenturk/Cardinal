"""Separate working-thought and optic feedback, read through the resident's semantic space."""

from functools import lru_cache

import torch
from torch.nn import functional as F


@lru_cache(maxsize=1)
def movement_probes():
    from embodied_policy import features

    return F.normalize(
        features(
            [
                "I shift to my left.",
                "I shift to my right.",
                "I crouch down low.",
                "I spring upward.",
                "I step backward.",
                "I stride forward.",
            ]
        ),
        dim=1,
    )


class SceneAttention:
    def __init__(self, association):
        self.association = association
        self.words = {}
        self.clear()

    def clear(self):
        self.episode = None
        self.cortex = self.optic = None
        self.cortical_reliability = self.optic_reliability = 0.0
        self.associations = []
        self.shift = []
        self.receipts = {}
        self.pending = []
        self.phase = None
        self.motor_bias = {}

    def embeddings(self, names):
        from embodied_policy import features

        missing = list(dict.fromkeys(name for name in names if name not in self.words))
        if len(self.words) + len(missing) > 512:
            self.words.clear()
            missing = list(dict.fromkeys(names))
        for index in range(0, len(missing), 24):
            group = missing[index : index + 24]
            self.words.update(zip(group, F.normalize(features(group), dim=1).unbind()))
        return torch.stack([self.words[name] for name in names])

    @torch.inference_mode()
    def thought(self, episode, cortical, candidates):
        if self.episode != episode:
            self.motor_bias = {}
        self.episode = episode
        # A common-mode shift across parcels supplies no evidence for one meaning over another.
        centered = cortical.detach().float() - cortical.mean()
        self.cortical_reliability = float(centered.std().div(0.22).clamp(0, 1))
        self.cortex = F.normalize(centered, dim=0)
        self.phase = "thought"
        self.read_meaning("thought", candidates, self.cortical_reliability)

    @torch.inference_mode()
    def image(self, episode, posterior, labels, candidates):
        if self.episode != episode:
            self.motor_bias = {}
        self.episode = episode
        self.phase = "image"
        if posterior is None:
            self.motor_bias.pop("image", None)
            return
        mass = posterior.detach().float()
        centered = mass - mass.mean()
        self.optic = F.normalize(centered @ self.embeddings(labels), dim=0)
        entropy = -(mass * mass.clamp_min(1.0e-12).log()).sum()
        self.optic_reliability = float(
            (1 - entropy / mass.new_tensor(len(mass)).log()).clamp(0, 1).sqrt()
        )
        self.read_meaning("image", candidates, self.optic_reliability)

    def read_meaning(self, route, candidates, confidence):
        from cardinal_regulation import appraisal_templates

        # Decode signed movement alternatives from the same projected tissue
        # and visual posterior used for activity selection. Evaluate once per cue.
        opposed = self.project(movement_probes(), route).reshape(3, 2)
        self.motor_bias[route] = (opposed[:, 1] - opposed[:, 0]).tolist()
        probes = appraisal_templates()
        activation = self.project(probes, route)
        appraisal = ((activation[:3] - activation[3] - 0.06) * 1.6).clamp(0, 0.65)
        if confidence > 0:
            self.pending.append((route, appraisal, confidence))
        names = list(dict.fromkeys(candidates))
        self.receipts[route] = dict(associations=[], confidence=round(confidence, 4))
        if names:
            scores = self.project(self.embeddings(names), route)
            ideas = [
                names[i]
                for i in scores.argsort(descending=True)[:3]
                if scores[i] > 0.15
            ]
            self.receipts[route]["associations"] = ideas
            self.associations = list(dict.fromkeys([*ideas, *self.associations]))[:6]

    @torch.inference_mode()
    def project(self, words, route):
        if route == "thought" and self.cortex is not None:
            patterns = self.association(words)
            patterns = F.normalize(patterns - patterns.mean(1, keepdim=True), dim=1)
            return self.cortical_reliability * (patterns @ self.cortex)
        if route == "image" and self.optic is not None:
            return self.optic_reliability * (words @ self.optic)
        return words.new_zeros(len(words))

    @torch.inference_mode()
    def rank(self, rows):
        if self.episode is None or not rows:
            return rows
        names = [row["activity"] for row in rows]
        baseline = torch.tensor([row["share"] for row in rows])
        if baseline.sum() <= 0:
            return rows
        baseline = baseline / baseline.sum()
        words = self.embeddings(names)

        def modulate(prior, route):
            affinity = self.project(words, route)
            # A thought can bring a low-prior activity to mind. Uniform evidence changes nothing.
            cap = 0.4 if route == "thought" else 0.22
            attention = (affinity.max() - affinity.mean()).clamp(0, cap)
            return torch.lerp(prior, (7 * affinity).softmax(0), attention)

        thought = modulate(baseline, "thought")
        shares = modulate(thought, "image")
        delta = shares - baseline
        shift = lambda i: dict(
            thought_delta=round(float(thought[i] - baseline[i]), 5),
            image_delta=round(float(shares[i] - thought[i]), 5),
        )
        self.shift = [
            dict(activity=names[i], delta=round(float(delta[i]), 5), **shift(i))
            for i in delta.abs().argsort(descending=True)[:3]
            if delta[i].abs() >= 0.0005
        ]
        return [
            dict(
                activity=names[i],
                share=round(float(shares[i]), 5),
                baseline_share=round(float(baseline[i]), 5),
                scene_delta=round(float(delta[i]), 5),
                **shift(i),
            )
            for i in shares.argsort(descending=True)
        ]

    def report(self):
        if self.episode is None:
            return {}
        return dict(
            episode=self.episode,
            phase=self.phase,
            paths={k: dict(v) for k, v in self.receipts.items()},
            associations=list(self.associations),
            shifts=list(self.shift),
            cortical_reliability=round(self.cortical_reliability, 4),
            optic_reliability=round(self.optic_reliability, 4),
        )
