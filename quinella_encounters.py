"""Scoped, bilateral decisions for adult simulated residents and game participants."""

import json
import re
import time
from functools import lru_cache
from uuid import uuid4


# These are affordances and scope identifiers, never dialogue templates. An invitation
# may also specify its own activity. Gender and body configuration do not grant consent.
ACTIVITIES = {
    "flirting": r"flirt(?:ing)?",
    "kissing": r"kiss(?:es|ing)?|make out|making out",
    "embracing": r"embrac(?:e|ing)|hug(?:ging)?|cuddl(?:e|ing)",
    "mutual touch": r"mutual (?:touch|stimulation)|caress(?:es|ing)?|sensual massage",
    "manual stimulation": r"manual (?:sex|stimulation)|hand ?job|mutual masturbation",
    "digital penetration": r"digital penetration|fingering",
    "oral sex": r"oral sex|oral stimulation",
    "fellatio": r"fellatio|blow ?job",
    "cunnilingus": r"cunnilingus",
    "oral–anal contact": r"oral[-– ]anal(?: contact| sex)?|anilingus|rimming",
    "anal intercourse": r"anal (?:sex|intercourse|penetration)",
    "vaginal intercourse": r"vaginal (?:sex|intercourse|penetration)",
    "penile penetration": r"pen(?:ile|is) penetration|penetration (?:with|by) (?:a |the )?penis",
    "penetrative intimacy": r"penetrative (?:sex|intimacy)",
    "intimacy with an accessory": r"(?:use|using|share|sharing) (?:a |an )?(?:sex toy|dildo|vibrator)|toy penetration",
    "private intimacy": r"private intimacy|sexual intimacy|be intimate|make love|making love|have sex|having sex",
}

# Sites describe the agreed interaction across the pair. A name or gender does not assign either role.
CONTACT_SITES = {
    "kissing": ("mouth",),
    "embracing": ("arms", "torso"),
    "mutual touch": ("hands", "skin"),
    "manual stimulation": ("hands", "genital region"),
    "digital penetration": ("fingers", "receiving site"),
    "oral sex": ("mouth", "genital region"),
    "fellatio": ("mouth", "penis"),
    "cunnilingus": ("mouth", "vulva"),
    "oral–anal contact": ("mouth", "anal region"),
    "anal intercourse": ("penetrating surface", "anal region"),
    "vaginal intercourse": ("penetrating surface", "vagina"),
    "penile penetration": ("penis", "receiving site"),
    "penetrative intimacy": ("penetrating surface", "receiving site"),
    "intimacy with an accessory": ("accessory", "contact site"),
}


def activity_scopes(text):
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    return [
        name
        for name, pattern in ACTIVITIES.items()
        if re.search(r"\b(?:" + pattern + r")\b", text, re.I)
    ]


def declared_contact(activity):
    """A pair can define the contact for an unlisted activity in the exact text both accept."""
    if not activity.casefold().startswith("[contact:"):
        return []
    prefix = re.fullmatch(r"\[contact:\s*([^\[\]]+)\]\s+(.+)", activity, re.I)
    if not prefix:
        raise ValueError(
            "Use [contact: hands, shoulders] followed by the shared activity"
        )
    sites = [" ".join(part.casefold().split()) for part in prefix[1].split(",")]
    if len(sites) > 6 or any(
        len(site) > 32 or not re.fullmatch(r"[^\W\d_]+(?:[ -][^\W\d_]+)*", site)
        for site in sites
    ):
        raise ValueError(
            "Name one to six contact sites using words separated by commas"
        )
    return list(dict.fromkeys(sites))


def shared_proximity(scene, avatars, now):
    """Measure what the two visible player bodies can do for this exact agreement."""
    if scene.get("state") != "agreed" or scene.get("expires", 0) <= now:
        return None
    companion = next(
        (
            a
            for a in avatars
            if a.get("id") == scene.get("recipient")
            and a.get("detail") == "clear"
            and a.get("distance", 99) <= 10
        ),
        None,
    )
    if not companion:
        return None
    scopes = activity_scopes(scene["activity"])
    try:
        custom = declared_contact(scene["activity"])
    except ValueError:
        # Legacy free-text invitations could already contain square-bracketed notes.
        custom = []
    sites = custom or list(
        dict.fromkeys(site for scope in scopes for site in CONTACT_SITES.get(scope, ()))
    )
    allow_approach = bool(custom) or (
        bool(sites) and partner_intention(scene["activity"])
    )
    if custom and not scopes:
        scopes = ["participant-defined contact"]
    distance = companion["distance"]
    radius = 0.85
    approaching = allow_approach and distance > radius + 0.25
    contact = (
        round(0.6 * max(0.0, min(1.0, (1.25 - distance) / 0.5)), 3)
        if allow_approach and not approaching
        else 0.0
    )
    return dict(
        id=scene["id"],
        recipient=companion["id"],
        listener=companion["name"],
        action="approach" if approaching else "listen",
        space=radius if allow_approach else None,
        phase="approaching partner"
        if approaching
        else "within reach"
        if allow_approach
        else "facing partner",
        distance=round(distance, 2),
        simulated_contact=contact,
        scope=scopes,
        sites=sites,
    )


@lru_cache(maxsize=128)
def suggested_scopes(thought):
    """Rank private choices by topic. Choosing one still requires a separate decision."""
    from embodied_policy import vector
    from torch.nn.functional import cosine_similarity

    observed = activity_scopes(thought)
    scores = {
        k: float(cosine_similarity(vector(thought), vector(k), dim=0))
        for k in ACTIVITIES
    }
    return tuple(
        dict.fromkeys([*observed, *sorted(scores, key=scores.get, reverse=True)])
    )[:3]


def partner_intention(activity):
    words = activity.casefold().replace("’", "'").strip()
    if not activity_scopes(words) or re.search(
        r"\b(?:not|never|avoid|decline|refuse|don't|stop)\b", words
    ):
        return False
    if re.search(
        r"\b(?:fantas\w*|imag\w*|daydream\w*|watch\w*|read\w*|think\w*|remember\w*)\b",
        words.split(",")[0],
    ):
        return False
    if re.search(r"\b(?:ring|painting|book|photo|pillow|statue|story)\b", words) or (
        "toy" in words and "intimacy with an accessory" not in activity_scopes(words)
    ):
        return False
    return True


def communicated_invitation(activity, words):
    """Only the scope actually offered in the outgoing utterance can be accepted."""
    proposed, spoken = set(activity_scopes(activity)), set(activity_scopes(words))
    if not proposed or spoken != proposed or not partner_intention(words):
        return False
    if re.search(
        r"\b(?:talk(?:ing)?|chat(?:ting)?|discuss(?:ing)?|ask(?:ing)?)\b.{0,28}\b(?:about|whether|your thoughts|your views)\b|"
        r"\b(?:thoughts?|opinions?|views?|feelings?|experiences?|perspectives?) (?:on|about|of|with|regarding)\b|"
        r"\b(?:discuss(?:ing)?|what (?:do|would) you think (?:of|about)|how (?:do|would) you feel about)\b",
        words,
        re.I,
    ):
        return False
    return bool(
        "?" in words
        and re.search(
            r"\b(?:would|could|can|may|shall|want|like to|up for|interested|okay|ok)\b",
            words,
            re.I,
        )
    )


class Encounters:
    def __init__(self, connection):
        self.connection = connection
        with connection() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS scene_adult (
                       world TEXT, actor TEXT, checkpoint TEXT, PRIMARY KEY(world,actor))""")
            db.execute("""CREATE TABLE IF NOT EXISTS scene (
                id TEXT PRIMARY KEY, world TEXT NOT NULL, actor TEXT NOT NULL, partner TEXT NOT NULL,
                activity TEXT NOT NULL, state TEXT NOT NULL, expires REAL NOT NULL, outbound INTEGER,
                finished TEXT DEFAULT '[]', parents TEXT DEFAULT '[]', lineage TEXT, parenthood TEXT DEFAULT 'open')""")
            if "parenthood" not in {
                row[1] for row in db.execute("PRAGMA table_info(scene)")
            }:
                db.execute(
                    "ALTER TABLE scene ADD COLUMN parenthood TEXT DEFAULT 'open'"
                )
                db.execute(
                    "UPDATE scene SET parenthood='approved' WHERE lineage IS NOT NULL"
                )
            db.execute(
                "CREATE INDEX IF NOT EXISTS scene_pair ON scene(world,actor,partner,state)"
            )
            db.execute("""CREATE TABLE IF NOT EXISTS scene_receipt (
                       world TEXT, event TEXT, result TEXT, PRIMARY KEY(world,event))""")

    @staticmethod
    def adults(db, world):
        return dict(
            db.execute(
                "SELECT actor,checkpoint FROM scene_adult WHERE world=?", (world,)
            )
        )

    @staticmethod
    def current(db, world, actor, partner):
        db.execute(
            """UPDATE scene SET state='expired' WHERE world=? AND expires<=?
                      AND state IN ('sending','proposed','agreed','paused')""",
            (world, time.time()),
        )
        row = db.execute(
            """SELECT id,actor,partner,activity,state,finished,parents,lineage,parenthood,expires FROM scene
                         WHERE world=? AND ((actor=? AND partner=?) OR (actor=? AND partner=?))
                         ORDER BY rowid DESC LIMIT 1""",
            (world, actor, partner, partner, actor),
        ).fetchone()
        if row:
            return dict(
                id=row[0],
                actor=row[1],
                partner=row[2],
                activity=row[3],
                state=row[4],
                finished=json.loads(row[5]),
                parents=json.loads(row[6]),
                lineage=json.loads(row[7]) if row[7] else None,
                parenthood=row[8],
                expires=row[9],
            )

    def eligible(self, world, actors):
        with self.connection() as db:
            enrolled = self.adults(db, world)
        return [actor for actor in actors if actor in enrolled]

    def latest(self, world, resident):
        """Recover the last scoped scene for the local manager, including across a reload."""
        with self.connection() as db:
            db.execute(
                """UPDATE scene SET state='expired' WHERE world=? AND expires<=?
                          AND state IN ('sending','proposed','agreed','paused')""",
                (world, time.time()),
            )
            pair = db.execute(
                """SELECT actor,partner FROM scene WHERE world=? AND (actor=? OR partner=?)
                               ORDER BY CASE state WHEN 'agreed' THEN 0 WHEN 'paused' THEN 1
                               WHEN 'proposed' THEN 2 WHEN 'sending' THEN 2 ELSE 3 END, rowid DESC LIMIT 1""",
                (world, resident, resident),
            ).fetchone()
            if not pair:
                return {}
            other = pair[1] if pair[0] == resident else pair[0]
            current = self.current(db, world, resident, other)
            name = db.execute(
                "SELECT speaker FROM turn WHERE session=? AND recipient=? ORDER BY rowid DESC LIMIT 1",
                (world, other),
            ).fetchone()
            return dict(
                id=current["id"],
                state=current["state"],
                activity=current["activity"],
                expires=current["expires"],
                recipient=other,
                listener=name[0] if name else other,
            )

    def enroll_resident(self, world, actor, model_id):
        """Trusted host binding. Game chat has no field for choosing a checkpoint."""
        if not actor.startswith("resident:") or not model_id:
            raise ValueError(
                "A model resident requires a stable identity and checkpoint reference"
            )
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            old = self.adults(db, world)
            if actor in old and old[actor] != model_id:
                raise ValueError(
                    "This resident already has a different checkpoint in this session"
                )
            db.execute(
                "INSERT OR IGNORE INTO scene_adult VALUES(?,?,?)",
                (world, actor, model_id),
            )

    def apply(self, world, event, actor, partner, verb, value=""):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            return self.transition(db, world, event, actor, partner, verb, value)

    def transition(self, db, world, event, actor, partner, verb, value="", *, seq=None):
        key = (world, event)
        old = db.execute(
            "SELECT result FROM scene_receipt WHERE world=? AND event=?", key
        ).fetchone()
        request = [actor, partner, verb, value]
        if old:
            previous = json.loads(old[0])
            if previous["request"] != request:
                raise ValueError("Event belongs to a different decision")
            return previous["result"]
        if not actor or not partner or actor == partner:
            raise ValueError("Two distinct participants are required")
        enrolled = self.adults(db, world)
        current = self.current(db, world, actor, partner)
        if verb == "join":
            db.execute(
                "INSERT OR IGNORE INTO scene_adult VALUES(?,?,NULL)", (world, actor)
            )
            result = {"state": "enrolled"}
        elif verb == "leave":
            db.execute(
                "DELETE FROM scene_adult WHERE world=? AND actor=?", (world, actor)
            )
            db.execute(
                """UPDATE scene SET state='stopped' WHERE world=? AND (actor=? OR partner=?)
                          AND state IN ('sending','proposed','agreed','paused')""",
                (world, actor, actor),
            )
            result = {"state": "left"}
        elif verb == "status":
            result = current or {
                "state": "available" if actor in enrolled else "not enrolled"
            }
        elif actor not in enrolled or partner not in enrolled:
            raise ValueError("Both participants must opt into adult scenes first")
        elif verb == "offer":
            activity = " ".join(value.split())
            if not activity or len(activity) > 180:
                raise ValueError("Describe one activity in 1 to 180 characters")
            declared_contact(activity)
            if current and current["state"] in {
                "agreed",
                "proposed",
                "sending",
                "paused",
            }:
                raise ValueError(
                    "Finish or stop the current invitation before changing its scope"
                )
            db.execute(
                """INSERT INTO scene(id,world,actor,partner,activity,state,expires,outbound)
                          VALUES(?,?,?,?,?,?,?,?)""",
                (
                    uuid4().hex[:16],
                    world,
                    actor,
                    partner,
                    activity,
                    "sending" if seq is not None else "proposed",
                    time.time() + 600,
                    seq,
                ),
            )
            result = self.current(db, world, actor, partner)
        else:
            if not current or current["id"] != value:
                raise ValueError("Specify the current invitation ID from !scene status")
            state, scene_id = current["state"], current["id"]
            if (
                verb in {"yes", "no"}
                and state == "proposed"
                and actor == current["partner"]
            ):
                if (
                    verb == "yes"
                    and db.execute(
                        """SELECT 1 FROM scene WHERE world=? AND id<>?
                           AND state='agreed' AND (actor IN (?,?) OR partner IN (?,?)) LIMIT 1""",
                        (world, scene_id, actor, partner, actor, partner),
                    ).fetchone()
                ):
                    raise ValueError(
                        "A participant is already in an active shared scene"
                    )
                db.execute(
                    "UPDATE scene SET state=?,expires=? WHERE id=?",
                    (
                        "agreed" if verb == "yes" else "declined",
                        time.time() + 3600,
                        scene_id,
                    ),
                )
            elif verb == "pause" and state == "agreed":
                db.execute(
                    "UPDATE scene SET state='paused',finished='[]' WHERE id=?",
                    (scene_id,),
                )
            elif verb == "resume" and state == "paused":
                # On resumption both people review precisely the same activity again.
                db.execute(
                    "UPDATE scene SET state='proposed',actor=?,partner=?,expires=? WHERE id=?",
                    (actor, partner, time.time() + 600, scene_id),
                )
            elif verb == "stop" and state in {
                "sending",
                "proposed",
                "agreed",
                "paused",
            }:
                db.execute("UPDATE scene SET state='stopped' WHERE id=?", (scene_id,))
            elif verb == "finish" and state == "agreed":
                finished = sorted({*current["finished"], actor})
                db.execute(
                    "UPDATE scene SET finished=?,state=? WHERE id=?",
                    (
                        json.dumps(finished),
                        "completed" if len(finished) == 2 else state,
                        scene_id,
                    ),
                )
            elif (
                verb in {"child", "nochild"}
                and state == "completed"
                and current["parenthood"] == "open"
            ):
                if (
                    not enrolled[actor]
                    or not enrolled[partner]
                    or enrolled[actor] == enrolled[partner]
                ):
                    raise ValueError(
                        "Creating a child requires two distinct registered model checkpoints"
                    )
                if verb == "nochild":
                    db.execute(
                        "UPDATE scene SET parenthood='declined' WHERE id=?", (scene_id,)
                    )
                else:
                    parents = sorted({*current["parents"], actor})
                    lineage = (
                        {p: enrolled[p] for p in parents} if len(parents) == 2 else None
                    )
                    db.execute(
                        "UPDATE scene SET parents=?,lineage=?,parenthood=? WHERE id=?",
                        (
                            json.dumps(parents),
                            json.dumps(lineage) if lineage else None,
                            "approved" if lineage else "open",
                            scene_id,
                        ),
                    )
            else:
                raise ValueError(
                    "That decision is unavailable for this participant and invitation state"
                )
            result = self.current(db, world, actor, partner)
        db.execute(
            "INSERT INTO scene_receipt VALUES(?,?,?)",
            (*key, json.dumps({"request": request, "result": result})),
        )
        return result

    def lineage(self, world, scene_id):
        with self.connection() as db:
            row = db.execute(
                "SELECT lineage FROM scene WHERE world=? AND id=? AND state='completed'",
                (world, scene_id),
            ).fetchone()
        if not row or not row[0]:
            raise ValueError(
                "Both model parents must separately choose to create this child"
            )
        return json.loads(row[0])

    @staticmethod
    def delivered(db, world, seq):
        db.execute(
            """UPDATE scene SET state=CASE WHEN expires>? THEN 'proposed' ELSE 'expired' END
                      WHERE world=? AND state='sending' AND outbound<=?""",
            (time.time(), world, seq),
        )
