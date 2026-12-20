"""Give one game connection at a time the existing resident's senses and actions."""

import base64
import io
import math
import re
import threading
import time
import uuid
from functools import lru_cache


@lru_cache(maxsize=1)
def profile_questions():
    from embodied_policy import features

    groups = (
        (
            "Tell me your Minecraft account name.",
            "Which username appears above you in the game?",
            "What is my Minecraft username?",
            "What is your in-game username?",
        ),
        (
            "How should I call you?",
            "Please introduce yourself.",
            "What is your personal name?",
            "Who are you?",
        ),
        (
            "How are you feeling?",
            "Can you follow me?",
            "How do I join another Minecraft server?",
            "What are we doing in this world?",
        ),
    )
    return features([s for group in groups for s in group]).reshape(len(groups), 4, -1)


def account_subject(line):
    """Identify a request for a profile field, then resolve whose record the speaker refers to."""
    from embodied_policy import vector

    scores = (profile_questions() @ vector(line)).amax(dim=1)
    words = set(re.findall(r"\w+", line.casefold()))
    if "/tell" not in line.casefold() and (
        float(scores[0]) < 0.54 or float(scores[0] - scores[1:].max()) < 0.045
    ):
        return None
    possessors = re.findall(
        r"\b(my|your)\s+(?:(?:in[ -]game|game|java|minecraft|player|account|server|profile)\s+){0,3}(?:username|name|handle|id|profile|account|tag)\b",
        line,
        re.I,
    )
    if possessors:
        owners = {v.lower() for v in possessors}
        return (
            ("resident" if "your" in owners else "speaker")
            if len(owners) == 1
            else None
        )
    if words & {"you", "your", "yours"}:
        return "resident"
    if words & {"i", "me", "my", "mine"}:
        return "speaker"
    return None


class BodyConflict(ValueError):
    pass


def client_eye(picture, position, pose):
    """Only accept a bounded first-person exposure that still matches the player's pose."""
    from PIL import Image
    import numpy as np

    if not isinstance(picture, dict):
        return None
    yaw, pitch = picture["yaw"], picture["pitch"]
    eye = picture["eye"]
    if (
        len(eye) != 3
        or not all(math.isfinite(v) for v in (*eye, yaw, pitch))
        or abs((pose["head_yaw"] - yaw + 180) % 360 - 180) > 15
        or abs(pose["pitch"] - pitch) > 12
        or math.hypot(eye[0] - position[0], eye[2] - position[2]) > 1
        or not -0.15 <= eye[1] - position[1] <= 2.5
    ):
        return None
    if len(picture["data"]) > 9_786_712:
        raise ValueError("Remote camera frame exceeds its size limit.")
    pixels = base64.b64decode(picture["data"], validate=True)
    try:
        with Image.open(io.BytesIO(pixels), formats=["JPEG", "PNG"]) as im:
            if max(im.size) > 1920 or im.width * im.height > 2_073_600:
                raise ValueError("Invalid remote camera dimensions.")
            transport = im.format
            rgb = np.array(im.convert("RGB"))
    except OSError as exc:
        raise ValueError("Invalid remote camera frame.") from exc
    rendered = picture.get("source") == "multiplayer chunk renderer"
    metadata = dict(
        source="multiplayer chunk renderer" if rendered else "remote Java framebuffer",
        transport=transport,
        yaw=yaw,
        pitch=pitch,
        eye=eye,
        vertical_fov=75 if rendered else 70,
    )
    if rendered and re.fullmatch(r"\d+(?:\.\d+){1,2}", str(picture.get("assets", ""))):
        metadata["asset_version"] = picture["assets"]
    return rgb, metadata


class GameBodies:
    def __init__(self, brain, clock=time.monotonic):
        self.brain = brain
        self.clock = clock
        self.lock = threading.RLock()
        self.remote = None
        self.last_seen = 0.0

    def dispatch(self, path, data, *, remote=False):
        if remote and path in ("attention", "speech-ready"):
            # A slow service or a wait for words must never block the next world frame.
            with self.lock:
                binding = self.remote
                if (
                    not binding
                    or data.get("session") != binding["session"]
                    or self.clock() - self.last_seen > 25
                ):
                    raise BodyConflict("The remote body session has ended.")
            if path == "attention":
                if binding.get("chat_mode") != "social":
                    return {"choice": None}
                line, nearby, channel = (
                    data.get("text"),
                    data.get("nearby"),
                    data.get("channel"),
                )
                if (
                    not isinstance(line, str)
                    or not 1 <= len(line.strip()) <= 512
                    or type(nearby) is not int
                    or not 2 <= nearby <= 64
                    or channel not in ("public", "looc")
                ):
                    raise ValueError("Expected one nearby group utterance.")
                result = {"choice": self.brain.jev.audience(line, nearby, channel)}
            else:
                after = data.get("after")
                if type(after) is not int or not 0 <= after < 2**53:
                    raise ValueError("Invalid speech sequence.")
                result = {
                    "command": self.brain.wait_for_speech(binding["session"], after)
                }
            with self.lock:
                if self.remote is not binding or self.clock() - self.last_seen > 25:
                    raise BodyConflict("The remote body session has ended.")
                return result
        with self.lock:
            if self.remote and self.clock() - self.last_seen > 25:
                try:
                    self.brain.checkpoint()
                finally:
                    self.brain.release_body_frame(self.remote["session"])
                    self.remote = None
            if remote and path == "claim":
                session = str(uuid.UUID(data["session"]))
                account = str(data.get("account", ""))
                if not re.fullmatch(r"[A-Za-z0-9_]{1,16}", account):
                    raise ValueError("Invalid Minecraft profile name")
                identity = dict(
                    session=session,
                    account=account,
                    profile_id=str(uuid.UUID(data["profile_id"])),
                )
                if "companion" in data or "chat_mode" in data:
                    companion = data.get("companion", "")
                    mode = data.get("chat_mode", "social")
                    if (
                        not isinstance(companion, str)
                        or not re.fullmatch(r"[A-Za-z0-9_]{0,16}", companion)
                        or companion.casefold() == account.casefold()
                        or mode not in ("social", "replies", "companion")
                        or (not companion and mode == "companion")
                    ):
                        raise ValueError("Invalid multiplayer conversation settings")
                    identity.update(companion=companion, chat_mode=mode)
                if self.remote and self.remote != identity:
                    raise BodyConflict("Another remote player body is active.")
                if self.remote is None:
                    self.brain.checkpoint()
                self.remote = identity
                self.last_seen = self.clock()
                return {
                    "resident": self.brain.endpoint.name
                    if self.brain.endpoint
                    else "Cardinal",
                    "jev_attention": self.brain.jev.enabled is True,
                    "speech_ready": True,
                    **identity,
                }
            if remote:
                if not self.remote or data.get("session") != self.remote["session"]:
                    raise BodyConflict(
                        "This remote connection no longer controls the resident."
                    )
                if path == "release":
                    try:
                        self.brain.checkpoint()
                    finally:
                        self.brain.release_body_frame(self.remote["session"])
                        self.remote = None
                    return {"released": True}
                if path == "frame":
                    # The game profile is transport metadata. Only the local controller names the resident.
                    data = dict(
                        data,
                        body=self.brain.endpoint.name
                        if self.brain.endpoint
                        else "Cardinal",
                        remote_account=self.remote["account"],
                        remote_profile_id=self.remote["profile_id"],
                        chat_mode=self.remote.get("chat_mode", "companion"),
                        companion=self.remote.get("companion", ""),
                    )
            elif self.remote:
                if path == "frame":
                    return {
                        "commands": [],
                        "motor": {
                            "action": "rest",
                            "source": "resident away",
                            "pace": 0.08,
                            "space": 2.0,
                            "look": 0.0,
                            "tension": 0.0,
                            "speaking": False,
                            "turn": 0.0,
                            "target": "",
                        },
                    }
                raise BodyConflict("Cardinal is visiting another server.")
            elif path == "frame" and (
                "remote_account" in data or "remote_profile_id" in data
            ):
                raise ValueError("The account binding belongs to a remote connection.")
            if path == "frame":
                result = self.brain.accept_frame(data)
            elif path == "hear":
                result = self.brain.hear(data)
            elif path == "undelivered":
                result = self.brain.undelivered(data)
            elif path == "sound":
                result = self.brain.sound(data)
            elif path == "vision-probe":
                result = self.brain.vision_probe(data)
            elif path in ("damage", "probe"):
                result = self.brain.event(data, probe=path == "probe")
            else:
                raise ValueError("Unknown game input")
            if remote:
                self.last_seen = self.clock()
            return result
