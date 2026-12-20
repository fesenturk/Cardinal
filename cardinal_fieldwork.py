"""Resident-specific memories, object searches and lessons learned from visible placements."""

import json
import math
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path


MATERIAL = re.compile(r"[a-z0-9_]{1,64}")
CARDINALS = ("north", "east", "south", "west")
NUMBERS = dict(one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8)


def position(value):
    if (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(type(v) is int and abs(v) <= 30_000_000 for v in value)
    ):
        return tuple(value)
    return None


def family(name):
    return name.rsplit("_", 1)[-1] if "_" in name else name


def turn_offset(delta, quarters):
    x, y, z = delta
    for _ in range(quarters % 4):
        x, z = -z, x
    return x, y, z


def clean_sight(rows):
    """A missing sample means unknown. Only an explicit optical sample can show an empty site."""
    visible = {}
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict):
            continue
        pos = position(row.get("position"))
        kind = row.get("kind")
        if pos is None or not isinstance(kind, str) or not MATERIAL.fullmatch(kind):
            continue
        facing = row.get("facing", "north")
        visible[pos] = (kind, CARDINALS.index(facing) if facing in CARDINALS else 0)
        if len(visible) >= 96:
            break
    return visible


def label(text):
    return " ".join(str(text).casefold().split()).strip(" .?!")[:80]


def portable_lesson(data):
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Choose a version 1 placement lesson.")
    name = label(data.get("name", ""))
    anchor = data.get("anchor", "")
    steps = data.get("steps")
    if (
        not name
        or not isinstance(anchor, str)
        or not MATERIAL.fullmatch(anchor)
        or not isinstance(steps, list)
        or not 1 <= len(steps) <= 32
    ):
        raise ValueError(
            "The lesson needs a name, a witnessed anchor and 1–32 placement steps."
        )
    clean = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Invalid placement step.")
        delta = position(step.get("offset"))
        item = step.get("item")
        if (
            delta is None
            or max(map(abs, delta)) > 8
            or not isinstance(item, str)
            or not MATERIAL.fullmatch(item)
        ):
            raise ValueError("A placement step is outside the demonstrated workspace.")
        clean.append(dict(offset=list(delta), item=item))
    return dict(
        version=1,
        name=name,
        anchor=anchor,
        steps=clean,
        teacher=str(data.get("teacher", ""))[:64],
    )


class Fieldwork:
    def __init__(self, path):
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS places (world TEXT, x INTEGER, y INTEGER, z INTEGER, kind TEXT, facing INTEGER, cue TEXT, seen REAL, PRIMARY KEY(world,x,y,z))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS lessons (name TEXT PRIMARY KEY, lesson TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS social_profile (id INTEGER PRIMARY KEY, outgoing REAL NOT NULL)"
            )
        self.world = None
        self.places = {}
        self.dirty = set()
        self.last_flush = 0.0
        self.reset()

    def reset(self):
        self.visible = {}
        self.search = None
        self.lesson = None
        self.practice = None
        self.pending = None
        self.last_event = {}
        self.card = {}
        self.history = []
        self.last_demo = 0

    def enter(self, world):
        if world == self.world:
            return
        self.flush()
        self.reset()
        self.world = world
        with closing(sqlite3.connect(self.path)) as db, db:
            rows = db.execute(
                "SELECT x,y,z,kind,facing,cue,seen FROM places WHERE world=? ORDER BY seen DESC LIMIT 2048",
                (world,),
            )
            self.places = {
                (x, y, z): (kind, facing, json.loads(cue) if cue else None, seen)
                for x, y, z, kind, facing, cue, seen in rows
            }

    def flush(self):
        if self.dirty and self.world:
            with closing(sqlite3.connect(self.path)) as db, db:
                for pos in self.dirty:
                    if pos in self.places:
                        kind, facing, cue, seen = self.places[pos]
                        db.execute(
                            "INSERT OR REPLACE INTO places VALUES (?,?,?,?,?,?,?,?)",
                            (
                                self.world,
                                *pos,
                                kind,
                                facing,
                                json.dumps(cue) if cue else None,
                                seen,
                            ),
                        )
                    else:
                        db.execute(
                            "DELETE FROM places WHERE world=? AND x=? AND y=? AND z=?",
                            (self.world, *pos),
                        )
            self.dirty.clear()
        self.last_flush = time.monotonic()

    def save_lesson(self, data):
        lesson = portable_lesson(data)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO lessons VALUES (?,?)",
                (lesson["name"], json.dumps(lesson)),
            )
        return lesson

    def get_lesson(self, name):
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute(
                "SELECT lesson FROM lessons WHERE name=?", (label(name),)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def lessons(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            return [r[0] for r in db.execute("SELECT name FROM lessons ORDER BY name")]

    def sociability(self, new_value=None):
        with closing(sqlite3.connect(self.path)) as db, db:
            if new_value is not None:
                if type(new_value) not in (int, float) or not 0 <= new_value <= 1:
                    raise ValueError("Choose a sociability between 0 and 1.")
                db.execute(
                    "INSERT OR REPLACE INTO social_profile VALUES (1,?)",
                    (float(new_value),),
                )
            row = db.execute(
                "SELECT outgoing FROM social_profile WHERE id=1"
            ).fetchone()
            return row[0] if row else 0.85

    def publish(self, expected, observed, choice, tick):
        self.card = dict(expected=expected, observed=observed, choice=choice, tick=tick)
        self.history = (self.history + [self.card])[-8:]

    def watch(self):
        targets = []
        if self.search and self.search.get("site"):
            targets.append(self.search["site"])
        if self.practice and self.practice["queue"]:
            p = self.practice["queue"][0]["position"]
            targets.extend((p, (p[0], p[1] - 1, p[2])))
        return [list(p) for p in dict.fromkeys(targets)]

    def session_changed(self):
        self.flush()
        self.reset()

    def observe(self, frame, witnessed, demonstrations, scan=None):
        tick, now = frame["tick"], time.time()
        self.visible = clean_sight(witnessed)
        goal = self.search
        if goal and goal["state"] == "checking" and goal["site"] in self.visible:
            pos = goal["site"]
            observed = self.visible[pos][0]
            if observed == goal["item"]:
                goal["state"] = "found"
                self.publish(
                    goal["item"], observed, "Found at the remembered site", tick
                )
            else:
                goal.update(state="searching", site=None)
                self.publish(goal["item"], observed, "Inspect another location", tick)
        for pos, (kind, facing) in self.visible.items():
            previous = self.places.get(pos)
            if kind == "air":
                if previous:
                    self.places.pop(pos)
                    self.dirty.add(pos)
                continue
            cue = previous[2] if previous and previous[0] == kind else None
            if (
                pos == position(frame.get("fixation"))
                and scan
                and len(scan.get("rgb", ())) == 1152
            ):
                rgb = scan["rgb"]
                cue = [
                    int(v)
                    for y in range(6, 10)
                    for v in rgb[(y * 24 + 9) * 3 : (y * 24 + 15) * 3]
                ]
            if (
                not previous
                or previous[:2] != (kind, facing)
                or (cue and not previous[2])
                or now - previous[3] > 30
            ):
                self.places[pos] = (kind, facing, cue, now)
                self.dirty.add(pos)
        if goal and goal["state"] == "searching":
            found = next(
                (
                    pos
                    for pos, (kind, _) in self.visible.items()
                    if kind == goal["item"]
                ),
                None,
            )
            if found:
                goal.update(state="found", site=found)
                self.publish(
                    goal["item"],
                    goal["item"],
                    "Remember the newly observed location",
                    tick,
                )
        if len(self.places) > 2048:
            for pos in sorted(self.places, key=lambda p: self.places[p][3])[
                : len(self.places) - 1900
            ]:
                self.places.pop(pos)
                self.dirty.add(pos)
        for row in demonstrations if isinstance(demonstrations, list) else ():
            if (
                not isinstance(row, dict)
                or type(row.get("sequence")) is not int
                or row["sequence"] <= self.last_demo
            ):
                continue
            self.last_demo = row["sequence"]
            self.demonstration(row, tick)
        self.reconcile_practice(frame)
        if time.monotonic() - self.last_flush > 5:
            self.flush()

    def start_search(self, item, tick):
        sites = sorted(
            (p for p, v in self.places.items() if v[0] == item),
            key=lambda p: self.places[p][3],
            reverse=True,
        )
        pos = sites[0] if sites else None
        self.search = dict(
            item=item,
            site=pos,
            state="checking" if pos else "searching",
            start=tick,
            cue=self.places[pos][2] if pos else None,
            turns=0,
            last_turn=-10000,
            look_point=None,
        )
        self.publish(
            item,
            "Awaiting a new sighting",
            "Check the last observed location" if pos else "Look for the object",
            tick,
        )

    def demonstration(self, row, tick):
        lesson = self.lesson
        observed_tick = row.get("tick")
        if (
            not lesson
            or row.get("teacher") != lesson["teacher_id"]
            or type(observed_tick) is not int
            or not max(tick - 80, lesson["start"]) <= observed_tick <= tick
        ):
            return
        pos = position(row.get("position"))
        support = position(row.get("support"))
        kind = row.get("kind")
        base = row.get("support_kind")
        if (
            pos is None
            or support is None
            or not isinstance(kind, str)
            or not MATERIAL.fullmatch(kind)
            or not isinstance(base, str)
            or not MATERIAL.fullmatch(base)
        ):
            return
        anchor = lesson["anchor"] or (
            support,
            base,
            self.visible.get(support, (base, 0))[1],
        )
        delta = turn_offset(tuple(p - a for p, a in zip(pos, anchor[0])), -anchor[2])
        if max(map(abs, delta)) > 8 or len(lesson["examples"]) >= 128:
            return
        lesson["examples"].append((anchor[1], delta, kind))
        self.publish(lesson["name"], kind, "Watch the next placement", tick)

    def finish_lesson(self):
        examples = self.lesson["examples"]
        if not examples:
            raise ValueError("I need a placement witnessed during this lesson.")
        anchor = Counter(row[0] for row in examples).most_common(1)[0][0]
        slots = {}
        for material, delta, item in examples:
            if family(material) == family(anchor):
                slots.setdefault(delta, Counter())[item] += 1
        data = dict(
            version=1,
            name=self.lesson["name"],
            anchor=anchor,
            teacher=self.lesson["teacher"],
            steps=[
                dict(offset=list(delta), item=v.most_common(1)[0][0])
                for delta, v in slots.items()
            ],
        )
        result = self.save_lesson(data)
        self.lesson = None
        return result

    def start_practice(self, lesson, count, frame, point, replacements):
        if not 1 <= count <= 16:
            raise ValueError("Choose between 1 and 16 settings.")
        if self.pending:
            raise ValueError("A placement is still awaiting a game receipt.")
        if frame.get("account_name"):
            raise ValueError("Placement lessons run on the private building server.")
        if not point or point not in self.visible:
            raise ValueError("Point at a visible example of the new anchor.")
        anchor = self.visible[point][0]
        sites = [
            p for p, (kind, _) in self.visible.items() if family(kind) == family(anchor)
        ]
        sites.sort(key=lambda p: (math.dist(p, point), p))
        if len(sites) < count:
            raise ValueError(
                f"I can currently see {len(sites)} matching anchors for {count} settings."
            )
        inventory = {
            i.get("material")
            for i in frame.get("player_action", {}).get("items", [])
            if i.get("placeable", True)
        }
        queue = []
        for p in sites[:count]:
            for step in lesson["steps"]:
                item = replacements.get(step["item"], step["item"])
                if not MATERIAL.fullmatch(item):
                    raise ValueError("Use a Minecraft material for each replacement.")
                if item not in inventory:
                    options = [i for i in inventory if i and family(i) == family(item)]
                    if len(options) != 1:
                        raise ValueError(
                            "Supply " + item + " or name a replacement with old=new."
                        )
                    item = options[0]
                delta = turn_offset(step["offset"], self.visible[p][1])
                target = tuple(a + b for a, b in zip(p, delta))
                if any(x["position"] == target for x in queue):
                    raise ValueError("The settings overlap at this spacing.")
                queue.append(dict(position=target, item=item))
        self.search = None
        self.practice = dict(
            name=lesson["name"],
            queue=queue,
            confirmed=0,
            total=len(queue),
            state="working",
            since=frame["tick"],
        )
        self.publish(
            lesson["name"],
            "Demonstration recalled",
            "Inspect the first placement site",
            frame["tick"],
        )

    def reconcile_practice(self, frame):
        job = self.practice
        if not job or job["state"] != "working" or not job["queue"]:
            return
        step = job["queue"][0]
        seen = self.visible.get(step["position"])
        report = frame.get("player_action", {})
        if (
            self.pending
            and report.get("request") == self.pending["id"]
            and report.get("state") not in ("idle", "busy")
        ):
            if report["state"] != "done":
                job["state"] = "stopped"
                self.pending = None
                self.publish(
                    step["item"], report["state"], "Placement stopped", frame["tick"]
                )
                return
            self.pending["ack"] = True
        if (
            seen
            and seen[0] == step["item"]
            and self.pending
            and self.pending.get("ack")
        ):
            job["queue"].pop(0)
            job["confirmed"] += 1
            self.pending = None
            job["since"] = frame["tick"]
            if not job["queue"]:
                job["state"] = "complete"
            self.publish(
                step["item"],
                seen[0],
                "Placement verified" if job["queue"] else "Lesson completed",
                frame["tick"],
            )
        elif frame["tick"] - job["since"] > 600 or (
            seen and seen[0] != "air" and (not self.pending or seen[0] != step["item"])
        ):
            job["state"] = "stopped"
            self.pending = None
            self.publish(
                step["item"],
                seen[0] if seen else "No optical confirmation",
                "Placement stopped",
                frame["tick"],
            )

    def motor(self, frame, forecast=None, hands_free=True):
        tick = frame["tick"]
        pos = frame["position"]
        job = self.practice
        if job and job["state"] == "working" and job["queue"]:
            step = job["queue"][0]
            target = step["position"]
            site = self.visible.get(target)
            distance = math.dist(
                (pos[0], pos[1] + 1.62, pos[2]), [v + 0.5 for v in target]
            )
            if (
                site
                and site[0] == "air"
                and distance <= 4.3
                and not self.pending
                and hands_free
            ):
                self.pending = dict(
                    id=time.time_ns() // 1000,
                    verb="place",
                    arg=step["item"],
                    placement=list(target),
                    source="lesson",
                )
            return self.point_motor(
                target, distance > 4.0, "replaying a witnessed lesson"
            ), self.pending
        goal = self.search
        if not goal:
            return None, None
        if goal["state"] == "checking":
            site = goal["site"]
            if tick - goal["start"] > 500:
                goal.update(state="searching", site=None)
                self.publish(
                    goal["item"],
                    "Could not inspect the remembered site",
                    "Try another viewpoint",
                    tick,
                )
            else:
                return self.point_motor(
                    site, math.dist(pos, site) > 3.4, "checking a remembered location"
                ), None
        if goal["state"] == "searching":
            if tick - goal["last_turn"] >= 32:
                if goal["turns"] >= 5:
                    goal["state"] = "asking"
                    self.publish(
                        goal["item"],
                        "Still out of sight",
                        "Ask someone who may have seen it",
                        tick,
                    )
                    return None, None
                if not goal["turns"]:
                    ranked = forecast.search_headings(goal["cue"]) if forecast else []
                    goal.update(
                        headings=(ranked + [165])
                        if ranked
                        else [45, -85, 125, -160, 170],
                        origin_yaw=frame.get("pose", {}).get("head_yaw", 0),
                    )
                yaw = math.radians(goal["origin_yaw"] + goal["headings"][goal["turns"]])
                goal.update(
                    last_turn=tick,
                    turns=goal["turns"] + 1,
                    look_point=[
                        pos[0] - 5 * math.sin(yaw),
                        pos[1] + 1.2,
                        pos[2] + 5 * math.cos(yaw),
                    ],
                )
            return dict(
                action="notice",
                source="searching another viewpoint",
                look_point=goal["look_point"],
                target="",
            ), None
        return None, None

    @staticmethod
    def point_motor(site, walk, source):
        center = [v + 0.5 for v in site]
        return dict(
            action="approach" if walk else "notice",
            source=source,
            target="remembered:site",
            look_point=center,
            site=list(site),
            space=2.0,
            walk_request=1 + (hash(tuple(site)) & 0x7FFFFFFF),
        )

    def instruction(self, line, teacher, teacher_id, frame, point):
        """Playback and teaching controls. Status is controller metadata, never character dialogue."""
        verb, _, arg = line.strip().partition(" ")
        verb = verb.casefold()
        if verb not in {
            "!find",
            "!teach",
            "!anchor",
            "!done",
            "!practice",
            "!cancel",
            "!skills",
        }:
            return None
        tick = frame["tick"]
        if verb == "!skills":
            return ", ".join(self.lessons()) or "No lessons saved."
        if verb == "!find":
            kind = label(arg).replace(" ", "_").removeprefix("minecraft:")
            if not MATERIAL.fullmatch(kind):
                raise ValueError("Use !find followed by a block name.")
            self.start_search(kind, tick)
            return self.card["choice"]
        if verb == "!cancel":
            self.lesson = self.search = self.practice = self.pending = None
            self.publish("", "", "Stopped by the player", tick)
            return self.card["choice"]
        if verb == "!teach":
            if not label(arg):
                raise ValueError("Give the lesson a name.")
            if self.practice and self.practice["state"] == "working":
                raise ValueError("Finish or cancel the current practice.")
            if self.lesson and self.lesson["teacher_id"] != teacher_id:
                raise ValueError("Another player is teaching.")
            self.lesson = dict(
                name=label(arg),
                teacher=teacher,
                teacher_id=teacher_id,
                anchor=None,
                examples=[],
                start=tick,
            )
            self.search = None
            self.publish(
                self.lesson["name"],
                "Awaiting the demonstration",
                "Watch the teacher place blocks",
                tick,
            )
            return self.card["choice"]
        if verb in {"!anchor", "!done"}:
            if not self.lesson or self.lesson["teacher_id"] != teacher_id:
                raise ValueError("Start your own lesson with !teach first.")
            if verb == "!done":
                lesson = self.finish_lesson()
                self.publish(
                    lesson["name"],
                    str(len(lesson["steps"])) + " placement steps",
                    "Saved in the resident's skill library",
                    tick,
                )
                return self.card["choice"]
            if point not in self.visible or self.visible[point][0] == "air":
                raise ValueError("Both of you need a view of the anchor block.")
            self.lesson["anchor"] = (point, *self.visible[point])
            return "Anchor recorded."
        parts = arg.split()
        if len(parts) < 2:
            raise ValueError(
                "Use !practice 3 lesson name. Aim at one of the new anchors."
            )
        count = NUMBERS.get(
            parts[0].lower(), int(parts[0]) if parts[0].isdigit() else 0
        )
        substitutions = {
            a: b for s in parts[1:] if "=" in s for a, b in [s.partition("=")[::2]]
        }
        lesson = self.get_lesson(" ".join(s for s in parts[1:] if "=" not in s))
        if not lesson:
            raise ValueError("Unknown lesson. Use !skills to list learned skills.")
        self.start_practice(lesson, count, frame, point, substitutions)
        return self.card["choice"]

    def snapshot(self):
        job = self.practice
        return {
            **self.card,
            "history": self.history[:],
            "search": self.search["state"] if self.search else None,
            "lesson": self.lesson["name"] if self.lesson else None,
            "demonstrations": len(self.lesson["examples"]) if self.lesson else 0,
            "practice": {k: job[k] for k in ("name", "confirmed", "total", "state")}
            if job
            else None,
        }

    def spoken_instruction(self, line):
        words = label(line)
        begin = re.fullmatch(
            r"(?:let me|i(?:'ll| will| want to)) (?:show|teach) you (?:how to )?(.{2,70})",
            words,
        )
        if begin:
            return "!teach " + begin[1]
        if self.lesson:
            if words in {
                "that's the whole lesson",
                "that's the whole demonstration",
                "that was the last step",
                "that's how it's done",
            }:
                return "!done"
            if re.search(
                r"\b(?:use|choose|take) (?:this|that) .+ (?:as|for) (?:the |an? )?anchor$",
                words,
            ):
                return "!anchor"
        practice = re.fullmatch(
            r"(?:please |can you |could you )?(?:practice |try |repeat |do |make |set )?(.*?) (?:for|at) (\d{1,2}|one|two|three|four|five|six|seven|eight)(?: (?:people|guests|places|stations))?",
            words,
        )
        if practice:
            for name in self.lessons():
                if name in practice[1] or (
                    len(name) > 3 and name.rstrip("s") in practice[1]
                ):
                    return "!practice " + practice[2] + " " + name
        return None
