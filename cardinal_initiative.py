"""Track opportunities to speak during an actual encounter in the game."""

from dataclasses import dataclass
from math import dist


@dataclass
class Encounter:
    first_seen: float
    last_seen: float
    name: str
    offered: bool = False
    visible: bool = True
    present_at_attach: bool = False
    last_considered: float = float("-inf")
    last_offer: float = float("-inf")
    offered_scene: tuple = ()
    last_avatar: dict | None = None


class ConversationOpportunities:
    settle_seconds = 4
    reconsider_seconds = 45
    cooldown_seconds = 120
    absence_seconds = 16
    quiet_seconds = 40
    self_settle_seconds = 20
    self_reconsider_seconds = 90
    self_repeat_seconds = 240

    def __init__(self, outgoing=0.0):
        self.set_sociability(outgoing)
        self.people = {}
        self.next_attempt = 0.0
        self.after_contact = 0.0
        self.last_audience = None
        self.first_frame = True
        self.next_self = None
        self.last_self_scene = None
        self.last_self_time = float("-inf")
        self.scan_began = None
        self.scanned_audience = frozenset()
        self.scan_origin = None
        self.next_scan = 0.0

    def set_sociability(self, value):
        self.outgoing = max(0.0, min(1.0, float(value)))
        self.settle_seconds = 4 - 2 * self.outgoing
        self.reconsider_seconds = 45 - 30 * self.outgoing
        self.cooldown_seconds = 120 - 90 * self.outgoing
        self.quiet_seconds = 40 - 26 * self.outgoing
        self.self_settle_seconds = 20 - 10 * self.outgoing
        self.self_reconsider_seconds = 90 - 55 * self.outgoing
        self.self_repeat_seconds = 240 - 100 * self.outgoing

    def self_opportunity(self, frame, now, *, shared=False):
        if self.next_self is None or (
            frame.get("within_earshot", frame.get("players", 0)) and not shared
        ):
            self.next_self = now + self.self_settle_seconds
            return False
        if now < max(self.next_self, self.after_contact, self.next_attempt):
            return False
        scene = self.scene(frame)
        if (
            scene == self.last_self_scene
            and now - self.last_self_time < self.self_repeat_seconds
        ):
            return False
        self.next_self = now + self.self_reconsider_seconds
        return True

    @staticmethod
    def scene(frame):
        task = frame.get("fieldwork") or {}
        return (
            frame.get("place"),
            frame.get("day"),
            frame.get("rain"),
            frame.get("underfoot"),
            frame.get("ahead"),
            task.get("observed"),
            task.get("choice"),
        )

    def spoke_aloud(self, frame, now):
        self.last_self_scene, self.last_self_time = self.scene(frame), now

    def noticing(self, avatars, now):
        """Keep a newly seen player in view through the short encounter-settling interval."""
        if now < max(self.after_contact, self.next_attempt):
            return None
        for avatar in avatars:
            if (
                avatar.get("detail") != "clear"
                or not avatar.get("id")
                or not avatar.get("name")
                or avatar["distance"] > 10
            ):
                continue
            encounter = self.people.get(avatar["id"])
            if encounter is None or (
                encounter.last_considered == float("-inf")
                and now - encounter.first_seen < self.settle_seconds + 3
            ):
                return avatar["name"]
        return None

    def observe(self, avatars, now):
        self.people = {
            key: encounter
            for key, encounter in self.people.items()
            if now - encounter.last_seen < self.absence_seconds
        }
        present = sorted(
            (
                a
                for a in avatars
                if a.get("detail") == "clear"
                and a.get("id")
                and a.get("name")
                and a.get("distance", 99) <= 10
            ),
            key=lambda a: a["distance"],
        )
        visible_ids = {a["id"] for a in present}
        for key, encounter in self.people.items():
            if key not in visible_ids:
                encounter.visible = False
        for avatar in present:
            encounter = self.people.get(avatar["id"])
            if encounter is None:
                encounter = Encounter(
                    now, now, avatar["name"], present_at_attach=self.first_frame
                )
                self.people[avatar["id"]] = encounter
            if (
                not encounter.visible
                and encounter.last_seen - encounter.first_seen < self.settle_seconds
            ):
                encounter.first_seen = now
            encounter.visible = True
            encounter.last_seen = now
            encounter.name = avatar["name"]
            encounter.last_avatar = avatar
        self.first_frame = False
        return present

    def within_reach(self, visible, audible_ids, now):
        """A glance away need not erase someone we just recognized and can still address."""
        seen = {a["id"] for a in visible}
        return [
            *visible,
            *(
                person.last_avatar
                for key, person in self.people.items()
                if key not in seen
                and key in audible_ids
                and person.last_avatar
                and now - person.last_seen <= 10
            ),
        ]

    def scan_bearing(self, frame, now):
        """Check either side once when an unseen listener comes within earshot."""
        audience = frozenset(frame.get("audible_ids", ()))
        if not audience:
            self.scanned_audience = frozenset()
        if (
            not self.outgoing
            or not audience
            or frame.get("avatars")
            or "head_yaw" not in frame.get("pose", {})
        ):
            self.scan_began = None
            return None
        if self.scan_began is None:
            if now < self.next_scan:
                return None
            origin = frame.get("position")
            moved = origin and self.scan_origin and dist(origin, self.scan_origin) >= 4
            if audience <= self.scanned_audience and not moved:
                return None
            self.scanned_audience = audience
            self.scan_origin = tuple(origin) if origin else None
            self.scan_began = (now, frame["pose"]["head_yaw"])
            self.next_scan = now + 28
        elapsed = now - self.scan_began[0]
        if elapsed >= 3.5:
            self.scan_began = None
            return None
        return self.scan_began[1] + (-65 if elapsed < 1.75 else 65)

    def choose(self, present, now, scene=()):
        if now < max(self.after_contact, self.next_attempt):
            return None
        eligible = []
        for avatar in present:
            person = self.people[avatar["id"]]
            if now - person.first_seen < self.settle_seconds:
                continue
            if person.offered:
                # A fresh shared situation can start a later conversation. The same
                # unanswered question has no reason to be offered again.
                if (
                    not self.outgoing
                    or not scene
                    or scene == person.offered_scene
                    or now - person.last_offer < max(75.0, 2 * self.cooldown_seconds)
                ):
                    continue
            eligible.append(avatar)
        if not eligible:
            return None
        # Nearest breaks ties; a model choosing silence for one person leaves room for others.
        return min(eligible, key=lambda a: self.people[a["id"]].last_considered)

    def changed_audience(self, present, audible_ids, now):
        """Give a newly arrived listener their own chance once the previous audience has left."""
        if self.outgoing < 0.5 or not audible_ids or not self.last_audience:
            return
        recipient, offered_at = self.last_audience
        if recipient in audible_ids:
            return
        if any(
            a["id"] in audible_ids and self.people[a["id"]].first_seen >= offered_at
            for a in present
        ):
            self.next_attempt = min(
                self.next_attempt,
                max(offered_at + self.quiet_seconds, now + self.settle_seconds),
            )
            self.last_audience = None

    def heard(self, name, now):
        self.after_contact = now + self.quiet_seconds
        for encounter in self.people.values():
            if encounter.name.casefold() == name.casefold():
                encounter.offered = False

    def offered(self, recipient, now, scene=()):
        person = self.people[recipient]
        person.offered, person.last_offer, person.offered_scene = True, now, scene
        self.last_audience = (recipient, now)
        self.next_attempt = now + self.cooldown_seconds
        self.next_self = self.next_attempt + self.quiet_seconds
