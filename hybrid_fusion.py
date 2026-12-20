"""Learn and apply bidirectional residual connections between the two models."""

from dataclasses import dataclass
import math

import numpy as np


def whiten(examples, rank):
    centered = examples.astype(np.float64) - examples.mean(axis=0, dtype=np.float64)
    count = centered.shape[0] - 1
    eigenvalues, eigenvectors = np.linalg.eigh(centered @ centered.T / count)
    keep = np.flatnonzero(eigenvalues > max(1e-9, eigenvalues[-1] * 1e-7))[-rank:]
    if len(keep) < 2:
        raise ValueError("Calibration needs more independent examples")
    variance = eigenvalues[keep]
    basis = (centered.T @ eigenvectors[:, keep]) / np.sqrt(count * variance)
    scale = np.sqrt(variance + np.median(variance) * 0.02)
    encoder = basis / scale
    decoder = (basis * scale).T
    return centered @ encoder, encoder, decoder


@dataclass
class Bridge:
    qwen_center: np.ndarray
    gemma_center: np.ndarray
    qwen_encoder: np.ndarray
    gemma_encoder: np.ndarray
    qwen_decoder: np.ndarray
    gemma_decoder: np.ndarray
    correlation: np.ndarray

    @classmethod
    def fit(cls, qwen, gemma, rank):
        if (
            qwen.ndim != 2
            or gemma.ndim != 2
            or len(qwen) != len(gemma)
            or len(qwen) <= rank
        ):
            raise ValueError(
                "Bridge calibration requires paired rows and more examples than rank"
            )
        q, q_encoder, q_decoder = whiten(qwen, rank)
        g, g_encoder, g_decoder = whiten(gemma, rank)
        q_rotation, correlation, g_rotation_t = np.linalg.svd(
            q.T @ g / (len(qwen) - 1), full_matrices=False
        )
        arrays = (
            qwen.mean(axis=0),
            gemma.mean(axis=0),
            q_encoder @ q_rotation,
            g_encoder @ g_rotation_t.T,
            q_rotation.T @ q_decoder,
            g_rotation_t @ g_decoder,
            correlation.clip(0.0, 1.0),
        )
        return cls(*(np.ascontiguousarray(array, dtype=np.float32) for array in arrays))

    def project(self, qwen, gemma):
        return (qwen - self.qwen_center) @ self.qwen_encoder, (
            gemma - self.gemma_center
        ) @ self.gemma_encoder

    def for_qwen(self, qwen, gemma, setting):
        q, g = self.project(qwen, gemma)
        return self.mix(qwen, q, g, self.qwen_decoder, setting)

    def for_gemma(self, qwen, gemma, setting):
        q, g = self.project(qwen, gemma)
        return self.mix(gemma, g, q, self.gemma_decoder, setting)

    def mix(self, activation, own, peer, decoder, setting):
        if setting.strength == 0:
            return activation
        mixed = (peer - own) * self.correlation
        if setting.method == "quantum":
            mixed *= 1.0 + 0.5 * interference(own, peer, setting.phase)
        delta = setting.strength * (mixed @ decoder)
        limit = setting.strength * float(np.linalg.norm(activation))
        norm = float(np.linalg.norm(delta))
        if norm > limit:
            delta *= limit / norm
        return activation + delta


def branch_probabilities(own, peer, phase):
    """Evaluate a normalized path state after a phase gate and a Hadamard gate."""
    state = np.stack((own, peer)).astype(np.complex128)
    norm = np.linalg.norm(state)
    if norm == 0:
        return np.zeros_like(state.real)
    state /= norm
    state[1] *= np.exp(1j * phase)
    hadamard = np.array(((1, 1), (1, -1)), dtype=np.float64) / math.sqrt(2)
    return np.abs(hadamard @ state) ** 2


def interference(own, peer, phase):
    positive, negative = branch_probabilities(own, peer, phase)
    total = positive + negative
    ratio = np.divide(
        positive - negative, total, out=np.zeros_like(total), where=total > 1e-18
    )
    return ratio.clip(-1.0, 1.0).astype(np.float32)


@dataclass(frozen=True)
class Setting:
    method: str
    strength: float
    phase: float = 0.0

    def __post_init__(self):
        if self.method not in ("classical", "quantum") or not 0 <= self.strength <= 1:
            raise ValueError("Invalid fusion method or strength")
        if not math.isfinite(self.phase):
            raise ValueError("The circuit phase must be finite")


def depth_pairs(qwen_layers, gemma_layers):
    if qwen_layers < gemma_layers or gemma_layers < 2:
        raise ValueError(
            "Expected Qwen to have at least as many decoder blocks as Gemma"
        )
    return [
        (index, round(index * (gemma_layers - 1) / (qwen_layers - 1)))
        for index in range(qwen_layers)
    ]
