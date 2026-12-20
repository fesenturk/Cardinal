"""Causal, action-conditioned visual forecasts on the same optic populations as imagination."""

import math
from collections import deque
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from cardinal_denoising import CHANNELS, GROUPS, SIDE


def patch_eye(x):
    return (
        x.reshape(-1, 3, SIDE, 2, SIDE, 3)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(-1, 18, SIDE, SIDE)
    )


def unpatch_eye(x):
    return (
        x.reshape(-1, 3, 2, 3, SIDE, SIDE)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(-1, 3, 16, 24)
    )


class RoomNeurons(nn.Module):
    def __init__(self, contacts):
        super().__init__()
        self.register_buffer("contacts", contacts)
        self.inward = nn.Conv2d(18, CHANNELS, 1)
        self.local = nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1)
        self.action = nn.Linear(3, CHANNELS)
        self.gain = nn.Parameter(torch.zeros(CHANNELS, SIDE, SIDE))
        self.graph_gain = nn.Parameter(torch.ones(CHANNELS, 1, 1))
        self.outward = nn.Conv2d(CHANNELS, 18, 1)

    def forward(self, eye, turn):
        turn = turn.reshape(-1) / 30
        current = self.inward(patch_eye(eye))
        command = self.action(torch.stack((turn, turn.abs(), turn.square()), 1))[
            :, :, None, None
        ]
        h = current
        for _ in range(3):
            pooled = (
                h.reshape(-1, GROUPS, CHANNELS // GROUPS, SIDE, SIDE).mean(2).flatten(1)
            )
            graph = (
                (pooled @ self.contacts.T)
                .reshape(-1, GROUPS, SIDE, SIDE)
                .repeat_interleave(CHANNELS // GROUPS, 1)
            )
            h = F.silu(
                self.local(h) + graph * self.graph_gain + current + command + self.gain
            )
        return unpatch_eye(self.outward(h)).clamp(0, 1)


def camera_baseline(eye, turn):
    """Pinhole rotation with border replication. Geometry knows the issued turn, never the next image."""
    x = (torch.arange(24, device=eye.device) + 0.5) / 12 - 1
    y = (torch.arange(16, device=eye.device) + 0.5) / 8 - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    lens = math.tan(math.radians(38))
    a = torch.deg2rad(turn).reshape(-1, 1, 1)
    depth = a.cos() - xx * lens * a.sin()
    gx = (xx * lens * a.cos() + a.sin()) / depth / lens
    gy = yy / depth
    grid = torch.stack((gx, gy), -1)
    return F.grid_sample(eye, grid, padding_mode="border", align_corners=False), (
        (gx.abs() > 1) | (gy.abs() > 1)
    )


MOTION_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "artifacts/cardinal-world/visual-circuit/next-motion.pt"
)
FOREGROUND_CHECKPOINT = MOTION_CHECKPOINT.with_name("next-foreground.pt")


class TransportRoomNeurons(nn.Module):
    """Use registered recurrent populations to transport observed colors into the next view."""

    offsets = (-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6)

    def __init__(self, contacts):
        super().__init__()
        self.register_buffer("contacts", contacts)
        self.encode = nn.Linear(18 * 3 + 2, 48)
        self.recur = nn.Linear(24, 24, bias=False)
        self.inhibitory = nn.Linear(24, 24, bias=False)
        self.read = nn.Linear(48, 6 * (len(self.offsets) + 1))
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        with torch.no_grad():
            self.read.bias.view(6, -1)[:, self.offsets.index(0)].fill_(3.0)

    def forward(self, previous, eye, turn, push):
        batch = eye.shape[0]
        change = eye - previous
        retinal = (
            torch.cat((patch_eye(eye), patch_eye(previous), patch_eye(change)), 1)
            .flatten(2)
            .transpose(1, 2)
        )
        motor = torch.stack((turn / 30.0, push), 1)[:, None, :].expand(-1, 64, -1)
        drive = (
            self.encode(torch.cat((retinal, motor), 2))
            .reshape(batch, 64, 2, 24)
            .transpose(1, 2)
            .reshape(batch, 128, 24)
        )
        h = F.silu(drive)
        positive = self.contacts.clamp_min(0)
        negative = (-self.contacts).clamp_min(0)
        for _ in range(3):
            h = F.silu(drive + self.recur(positive @ h) - self.inhibitory(negative @ h))
        state = h.reshape(batch, 2, 64, 24).transpose(1, 2).reshape(batch, 64, 48)
        weights = (
            self.read(state)
            .reshape(batch, 8, 8, 2, 3, -1)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(batch, -1, 16, 24)
            .softmax(1)
        )
        col = torch.arange(24, device=eye.device)
        indices = (col[None, :] + col.new_tensor(self.offsets)[:, None]).clamp(0, 23)
        candidates = eye[:, :, :, indices].permute(0, 3, 1, 2, 4)
        candidates = torch.cat((candidates, previous[:, None]), 1)
        future = (weights[:, :, None] * candidates).sum(1)
        # Static surfaces use the same calibrated camera transformation under every control.
        support = F.max_pool2d(
            (change.abs().amax(1, keepdim=True) * 12).clamp(0, 1), 9, 1, 4
        )
        return camera_baseline(eye + support * (future - eye), turn)[0]


class TemporalRoomNeurons(nn.Module):
    """Predict an optical change from two exposures and the prospective motor command."""

    def __init__(self, contacts):
        super().__init__()
        self.register_buffer("contacts", contacts)
        self.input = nn.Conv2d(3 + 3 + 2, 24, 3, padding=1)
        self.local = nn.Conv2d(24, 24, 3, padding=1)
        self.decode = nn.Conv2d(24, 18, 3, padding=1)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    def forward(self, previous, eye, turn, push):
        mapped = camera_baseline(eye, turn)[0]
        old = camera_baseline(previous, turn)[0]
        commands = torch.stack((turn / 30.0, push), 1)[:, :, None, None].expand(
            -1, -1, 16, 24
        )
        encoded = self.input(torch.cat((mapped, mapped - old, commands), 1))
        h = F.avg_pool2d(encoded, (2, 3))
        for _ in range(2):
            # Both tissue populations exchange activity before predicting the next exposure.
            populations = h.reshape(-1, 2, 12, 64).transpose(2, 3).reshape(-1, 128, 12)
            routed = (
                (self.contacts @ populations)
                .reshape(-1, 2, 64, 12)
                .transpose(2, 3)
                .reshape_as(h)
            )
            h = F.silu(self.local(h) + routed + h)
        # Correct the area the moving foreground can reach within one tick. Known
        # camera motion is already removed from both observations before this step.
        changes = (mapped - old).abs().amax(1, keepdim=True)
        support = F.max_pool2d((changes * 12).clamp(0, 1), 7, stride=1, padding=3)
        return (mapped + support * unpatch_eye(self.decode(h))).clamp(0, 1)


class ProspectiveEye:
    """Commit a prediction at t, score it once a later camera exposure is available."""

    def __init__(self, checkpoint):
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.model = RoomNeurons(saved["model"]["contacts"]).eval()
        self.model.load_state_dict(saved["model"])
        self.previous = None
        self.last = None
        self.next_image = None
        self.observed = None
        self.scored_image = None
        self.pairs = deque(maxlen=8)
        self.motion = None
        self.foreground = None
        self.pending_foreground = None
        self.foreground_pairs = deque(maxlen=self.pairs.maxlen)
        if MOTION_CHECKPOINT.is_file():
            motion = torch.load(
                MOTION_CHECKPOINT, map_location="cpu", weights_only=True
            )
            architectures = {1: TemporalRoomNeurons, 2: TransportRoomNeurons}
            if motion.get("version") in architectures and motion.get("validation_pass"):
                self.motion = architectures[motion["version"]](
                    motion["model"]["contacts"]
                ).eval()
                self.motion.load_state_dict(motion["model"])
        if FOREGROUND_CHECKPOINT.is_file():
            motion = torch.load(
                FOREGROUND_CHECKPOINT, map_location="cpu", weights_only=True
            )
            if (
                motion.get("version") == 2
                and motion.get("scope") == "changed_pixels"
                and motion.get("validation_pass")
            ):
                self.foreground = TransportRoomNeurons(
                    motion["model"]["contacts"]
                ).eval()
                self.foreground.load_state_dict(motion["model"])

    @staticmethod
    @torch.inference_mode()
    def search_scores(eye, cue, model):
        angles = eye.new_tensor([-30.0, -15.0, 15.0, 30.0])
        eyes = eye.repeat_interleave(4, dim=0)
        turns = angles.repeat(len(eye))
        mapped, outside = camera_baseline(eyes, turns)
        hypotheses = (
            torch.where(outside[:, None], model(eyes, turns), mapped)
            if model is not None
            else mapped
        )
        scores = (
            (hypotheses[:, :, 6:10, 9:15] - cue.repeat_interleave(4, dim=0))
            .abs()
            .mean((1, 2, 3))
        )
        return scores.reshape(len(eye), 4)

    def search_headings(self, reference):
        if self.previous is None or reference is None:
            return []
        eye = self.previous[3]
        cue = (
            torch.as_tensor(reference, dtype=eye.dtype)
            .reshape(4, 6, 3)
            .permute(2, 0, 1)[None]
            / 255
        )
        ranks = (
            self.search_scores(eye, cue, self.model)[0].argsort(stable=True).tolist()
        )
        return [(-30.0, -15.0, 15.0, 30.0)[i] for i in ranks]

    @torch.inference_mode()
    def receive(self, session, scan):
        if not scan:
            return
        tick = scan["tick"]
        past = self.previous
        if past and past[0] == session and tick <= past[1]:
            return
        rgb = torch.frombuffer(bytearray(scan["rgb"]), dtype=torch.uint8).reshape(
            16, 24, 3
        )
        eye = rgb.permute(2, 0, 1)[None].float() / 255
        yaw = float(scan.get("yaw", 0))
        contiguous = past and past[0] == session and 0 < tick - past[1] <= 40
        turn = 0.0
        if contiguous:
            _, prior_tick, prior_yaw, prior_eye, prior_prediction, expected = past
            actual = (yaw - prior_yaw + 180) % 360 - 180
            turn = max(-30.0, min(30.0, actual * 20 / (tick - prior_tick)))
            self.last = dict(
                issued_tick=prior_tick,
                observed_tick=tick,
                expected_turn_deg=round(expected, 2),
                actual_turn_deg=round(actual, 2),
                prediction_mae=float((prior_prediction - eye).abs().mean()),
                persistence_mae=float((prior_eye - eye).abs().mean()),
            )
            self.scored_image = prior_prediction[0].permute(1, 2, 0).numpy().copy()
            self.observed = eye[0].permute(1, 2, 0).numpy().copy()
            self.pairs.append((tick, self.scored_image, self.observed))
            if self.pending_foreground is not None:
                # Actual head rotation is available for scoring only after the next scan arrives.
                aligned, unseen = camera_baseline(prior_eye, eye.new_tensor([actual]))
                changed = ((aligned - eye).abs().amax(1) > 0.025) & ~unseen
                self.last["changed_pixels"] = int(changed.sum())
                if changed.any():
                    for key, estimate in (
                        ("foreground_mae", self.pending_foreground),
                        ("scene_changed_mae", prior_prediction),
                    ):
                        self.last[key] = float(
                            (estimate - eye).abs().mean(1)[changed].mean()
                        )
                view = self.pending_foreground[0].permute(1, 2, 0).numpy().copy()
                self.foreground_pairs.append((tick, view, self.observed))
        else:
            self.last = self.scored_image = self.observed = None
            self.pairs.clear()
            self.foreground_pairs.clear()
        self.pending_foreground = None
        angle = eye.new_tensor([turn])
        mapped, outside = camera_baseline(eye, angle)
        prediction = torch.where(outside[:, None], self.model(eye, angle), mapped)
        if contiguous and (self.motion is not None or self.foreground is not None):
            aligned = camera_baseline(prior_eye, eye.new_tensor([actual]))[0]
            push = torch.zeros_like(angle)
            if self.motion is not None:
                moving = self.motion(aligned, eye, angle, push)
                prediction = torch.where(outside[:, None], prediction, moving)
            if self.foreground is not None:
                self.pending_foreground = self.foreground(aligned, eye, angle, push)
        self.previous = (session, tick, yaw, eye, prediction, turn)
        self.next_image = prediction[0].permute(1, 2, 0).numpy().copy()
