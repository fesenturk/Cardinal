"""Time-resolved spiking transmission for one resident's entire anatomical graph."""

import math

import snntorch as snn
import torch
from torch import nn


class PopulationSpikes(nn.Module):
    """One independent LIF state per fly neuron or human atlas parcel.

    The normalized current encodes the existing population rates. Filtered spikes
    drive the same signed sparse connections and readouts as graded transmission.
    The time constants are simulator parameters, not fitted human or fly physiology.
    """

    microstep = 0.05
    leak_seconds = 4.0
    trace_seconds = 0.65
    feedback = 0.30

    def __init__(self, size, fly_count):
        super().__init__()
        self.fly_count = fly_count
        self.projection_enabled = True
        self.cell = snn.Leaky(
            beta=math.exp(-self.microstep / self.leak_seconds),
            threshold=1.0,
            reset_mechanism="subtract",
            reset_delay=False,
            surrogate_disable=True,
        )
        # The resident explicitly owns and restores its membrane. snnTorch's
        # global training reset registry would retain discarded residents.
        self.cell.instances.remove(self.cell)
        self.register_buffer("membrane", self.initial_phase(size))
        self.register_buffer("trace", torch.zeros(size))
        self.register_buffer("events", torch.zeros(size, dtype=torch.uint8))
        self.register_buffer("totals", torch.zeros(2, dtype=torch.int64))
        self.register_buffer("ticks", torch.zeros((), dtype=torch.int64))
        self.register_buffer("last_seconds", torch.zeros(()))

    @staticmethod
    def initial_phase(size):
        # Distribute initial phases without noise or dependence on a global RNG.
        return (
            ((torch.arange(size, dtype=torch.int64) * 2654435761) % 2**32)
            .float()
            .div_(2**32)
            .clamp_max_(1.0 - 1e-6)
        )

    @torch.no_grad()
    def advance(self, rates, seconds):
        if seconds <= 0:
            return
        count = max(1, math.ceil(seconds / self.microstep - 1e-7))
        dt = seconds / count
        leak = -math.expm1(-dt / self.leak_seconds)
        smoothing = -math.expm1(-dt / self.trace_seconds)
        self.cell.beta.fill_(1 - leak)
        # Square-root rate coding gives brief, weak inputs a chance to fire.
        # The inverse transform recovers the amplitude for synaptic transmission.
        current = rates.sqrt() * (leak * self.leak_seconds / self.microstep)
        self.events.zero_()
        # Normalize by dt so the same input gives comparable release under uneven game ticks.
        spike_scale = self.microstep / dt
        for _ in range(count):
            spikes, residual = self.cell(current, self.membrane)
            self.membrane.copy_(residual)
            self.trace.lerp_(spikes * spike_scale, smoothing)
            self.events.add_(spikes.to(torch.uint8))
        self.totals[0] += self.events[: self.fly_count].sum()
        self.totals[1] += self.events[self.fly_count :].sum()
        self.ticks += count
        self.last_seconds.fill_(seconds)

    def transmission(self, rates):
        if not self.projection_enabled:
            # Isolate spike causation: retain exactly the same graded gain.
            return rates * (1 - self.feedback)
        return torch.lerp(rates, self.trace.clamp(0, 1).square(), self.feedback)

    def report(self):
        fly, human = self.events[: self.fly_count], self.events[self.fly_count :]
        return dict(
            engine="snntorch.Leaky",
            nodes=self.membrane.numel(),
            fly_nodes=len(fly),
            human_nodes=len(human),
            feedback=self.feedback,
            projection_enabled=self.projection_enabled,
            microsteps=int(self.ticks),
            window_ms=round(float(self.last_seconds) * 1000, 1),
            fly_events=int(fly.sum()),
            human_events=int(human.sum()),
            fly_firing=int(torch.count_nonzero(fly)),
            human_firing=int(torch.count_nonzero(human)),
            total_fly=int(self.totals[0]),
            total_human=int(self.totals[1]),
        )

    def inspect(self, index):
        return dict(
            membrane=float(self.membrane[index]),
            filtered_firing=float(self.trace[index]),
            spikes=int(self.events[index]),
            window_ms=round(float(self.last_seconds) * 1000, 1),
        )
