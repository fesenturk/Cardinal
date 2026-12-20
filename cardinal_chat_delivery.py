"""The local game's chat inbox and acknowledged outbox survive a controller restart."""

from contextlib import closing, contextmanager
import json
import sqlite3
import time


class ChatDelivery:
    def __init__(self, path):
        self.path = path
        self.speech_worlds = {}
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS turn(
                session TEXT, event TEXT, speaker TEXT, recipient TEXT, question TEXT,
                received REAL, context TEXT, status TEXT, seq INTEGER, command TEXT,
                opening TEXT, answered_by TEXT, PRIMARY KEY(session,event))""")
            columns = {row[1] for row in db.execute("PRAGMA table_info(turn)")}
            if "opening" not in columns:
                db.execute("ALTER TABLE turn ADD COLUMN opening TEXT")
            if "answered_by" not in columns:
                db.execute("ALTER TABLE turn ADD COLUMN answered_by TEXT")
            if "channel" not in columns:
                db.execute("ALTER TABLE turn ADD COLUMN channel TEXT")
            db.execute("""CREATE INDEX IF NOT EXISTS initiative_time ON turn(session,received)
                          WHERE opening IS NOT NULL""")
            db.execute("""CREATE TABLE IF NOT EXISTS delivery_ack(
                          session TEXT PRIMARY KEY, seq INTEGER NOT NULL, received REAL NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS spoken_history(
                session TEXT,event TEXT,world TEXT,speaker TEXT,recipient TEXT,channel TEXT,
                opening TEXT,question TEXT,seq INTEGER,received REAL,words TEXT,
                PRIMARY KEY(session,event))""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS spoken_world_time ON spoken_history(world,received)"
            )
        from quinella_encounters import Encounters

        self.scenes = Encounters(self.connection)

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.create_function(
                "speaker_key",
                1,
                lambda name: (name or "").strip().casefold(),
                deterministic=True,
            )
            yield db

    def contains(self, session, event):
        with self.connection() as db:
            return bool(
                db.execute(
                    "SELECT 1 FROM turn WHERE session=? AND event=?", (session, event)
                ).fetchone()
            )

    def heard_statements(
        self,
        session,
        recipient,
        speaker,
        channel,
        limit=64,
        *,
        before_seq=None,
        openings_only=False,
    ):
        """Read acknowledged speech in sequence, within the audience for this conversation."""
        with self.connection() as db:
            rows = db.execute(
                """WITH audible AS (
                SELECT session,event,speaker,recipient,channel,opening,question,seq,received,words FROM spoken_history
                WHERE (world=? OR (? IS NULL AND session=?)) AND (? IS NULL OR session=?)
                UNION ALL
                SELECT session,event,speaker,recipient,channel,opening,question,seq,received,NULL FROM turn t
                WHERE session=? AND status='delivered' AND NOT EXISTS
                    (SELECT 1 FROM spoken_history h WHERE h.session=t.session AND h.event=t.event))
                SELECT event,opening,question,seq,received,words FROM audible
                WHERE channel IS ? AND (?=0 OR opening IS NOT NULL) AND (? IS NULL OR seq<?) AND
                    (channel='public' OR (? IS NOT NULL AND recipient=?) OR
                     (? IS NULL AND recipient IS NULL AND speaker_key(speaker)=speaker_key(?)) OR
                     (channel IS NULL AND recipient IS NULL AND speaker='@self' AND opening IS NOT NULL))
                ORDER BY received DESC,seq DESC LIMIT ?""",
                (
                    self.speech_worlds.get(session),
                    self.speech_worlds.get(session),
                    session,
                    before_seq,
                    session,
                    session,
                    channel,
                    int(openings_only),
                    before_seq,
                    before_seq,
                    recipient,
                    recipient,
                    recipient,
                    speaker,
                    limit,
                ),
            ).fetchall()
        return [
            dict(event=e, opening=o, question=q, seq=n, received=t, words=w)
            for e, o, q, n, t, w in reversed(rows)
        ]

    @staticmethod
    def _archive_speech(db, session, world, status, upto):
        db.execute(
            """INSERT OR IGNORE INTO spoken_history
            SELECT session,event,?,speaker,recipient,channel,opening,question,seq,received,
                   COALESCE(opening,json_extract(command,'$.text')) FROM turn
            WHERE session=? AND status=? AND seq<=? AND (opening IS NOT NULL OR question IS NOT NULL)
              AND COALESCE(json_extract(command,'$.notice'),0)=0""",
            (world, session, status, upto),
        )

    def enter_world(self, session, world):
        if not world or self.speech_worlds.get(session) == world:
            return
        with self.connection() as db:
            self._archive_speech(db, session, world, "delivered", 2**63 - 1)
        self.speech_worlds[session] = world

    def scene_command(
        self,
        session,
        event,
        speaker,
        recipient,
        text,
        resident,
        verb,
        value,
        near,
        minimum_seq,
        participant_model=None,
    ):
        """Record a game participant's decision and its notice or pending model turn together."""
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM turn WHERE session=? AND event=?", (session, event)
            ).fetchone():
                return None, None
            context = {"turn_id": event}
            result = None
            try:
                if verb in {"offer", "yes", "resume", "finish"} and not near:
                    raise ValueError("Come within speaking distance first")
                if verb not in {
                    "join",
                    "leave",
                    "status",
                    "offer",
                    "yes",
                    "no",
                    "stop",
                    "pause",
                    "resume",
                    "finish",
                    "child",
                    "nochild",
                }:
                    raise ValueError(
                        "Use !scene adult on, status, offer <activity>, yes/no/pause/resume/finish/stop <ID>, or adult off"
                    )
                if verb == "stop" and not value:
                    current = self.scenes.current(db, session, recipient, resident)
                    if current:
                        value = current["id"]
                result = self.scenes.transition(
                    db, session, event, recipient, resident, verb, value
                )
                if verb == "join" and participant_model:
                    db.execute(
                        "UPDATE scene_adult SET checkpoint=? WHERE world=? AND actor=? AND checkpoint IS NULL",
                        (participant_model, session, recipient),
                    )
                needs_choice = (
                    verb in {"offer", "resume"}
                    or (verb == "finish" and result["state"] == "agreed")
                    or (verb == "child" and result["parenthood"] == "open")
                )
                if needs_choice:
                    context["scene_decision"] = {
                        "id": result["id"],
                        "activity": result["activity"],
                        "verb": "offer" if verb == "resume" else verb,
                    }
                notice = self.scene_notice(result)
            except ValueError as error:
                needs_choice = False
                notice = str(error)
            db.execute(
                """INSERT INTO turn(session,event,speaker,recipient,question,received,context,status)
                          VALUES(?,?,?,?,?,?,?,'queued')""",
                (
                    session,
                    event,
                    speaker,
                    recipient,
                    text,
                    time.time(),
                    json.dumps(context),
                ),
            )
            if needs_choice:
                return context, None
            return None, self._scene_notice(
                db, session, event, recipient, notice, minimum_seq, result
            )

    @staticmethod
    def scene_notice(result):
        if "id" not in result:
            return "Adult scenes: " + result["state"] + "."
        parenthood = result.get("parenthood", "open")
        suffix = " · parenthood " + parenthood if parenthood != "open" else ""
        return (
            f"Scene {result['id']} · {result['state']} · {result['activity']}" + suffix
        )

    @staticmethod
    def _scene_notice(db, session, event, recipient, text, minimum_seq, result=None):
        high, ack = db.execute(
            """SELECT (SELECT MAX(seq) FROM turn WHERE session=?),
                               (SELECT seq FROM delivery_ack WHERE session=?)""",
            (session, session),
        ).fetchone()
        seq = max(minimum_seq, 1 + max(high or 0, ack or 0))
        cmd = dict(seq=seq, notice=True, text=text, recipient=recipient, id=event)
        if result:
            cmd["shared_scene"] = {
                key: result[key]
                for key in ("id", "activity", "state", "expires")
                if key in result
            }
        db.execute(
            "UPDATE turn SET status='ready',seq=?,command=?,context=NULL WHERE session=? AND event=?",
            (seq, json.dumps(cmd), session, event),
        )
        return cmd

    def finish_scene_decision(
        self, session, event, resident, recipient, decision, scene_id, minimum_seq
    ):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT status FROM turn WHERE session=? AND event=?", (session, event)
            ).fetchone()
            if not row or row[0] != "queued":
                return None
            current = self.scenes.current(db, session, resident, recipient)
            if not current or current["id"] != scene_id:
                notice = "This invitation has been replaced."
            else:
                if decision and (
                    current["state"] in {"proposed", "agreed"}
                    or (
                        decision in {"child", "nochild"}
                        and current["state"] == "completed"
                        and current["parenthood"] == "open"
                    )
                ):
                    try:
                        current = self.scenes.transition(
                            db,
                            session,
                            event + "/decision",
                            resident,
                            recipient,
                            decision,
                            scene_id,
                        )
                    except ValueError as error:
                        return self._scene_notice(
                            db,
                            session,
                            event,
                            recipient,
                            str(error),
                            minimum_seq,
                            current,
                        )
                notice = self.scene_notice(current)
                if not decision and current["state"] == "proposed":
                    notice += " · No decision yet."
            return self._scene_notice(
                db,
                session,
                event,
                recipient,
                notice,
                minimum_seq,
                current if current and current["id"] == scene_id else None,
            )

    def accept(self, session, event, who, recipient, text, context):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            channel = context.get("channel")
            db.execute(
                """INSERT INTO turn(session,event,speaker,recipient,question,received,context,status,channel)
                          VALUES(?,?,?,?,?,?,?,'queued',?)""",
                (
                    session,
                    event,
                    who,
                    recipient,
                    text,
                    now,
                    json.dumps(context, separators=(",", ":")),
                    channel,
                ),
            )
            self._take_opening(db, session, who, recipient, event, now, channel)

    def offer_initiative(
        self, session, event, speaker, recipient, command, *, scene=None
    ):
        """Commit a spoken opening and its retryable outgoing command atomically."""
        opening = command.get("text")
        if not isinstance(opening, str) or not opening.strip() or command.get("notice"):
            raise ValueError("An initiative must contain spoken text")
        if "recipient" in command and command["recipient"] != recipient:
            raise ValueError("Command recipient differs from the initiative recipient")
        if not speaker or not speaker.strip():
            raise ValueError("An initiative requires a listener name")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT opening,seq,speaker,recipient FROM turn WHERE session=? AND event=?",
                (session, event),
            ).fetchone()
            if existing:
                if (existing[0], existing[2], existing[3]) != (
                    opening,
                    speaker,
                    recipient,
                ):
                    raise ValueError("Event already belongs to another utterance")
                return existing[1]
            high, ack = db.execute(
                """SELECT (SELECT MAX(seq) FROM turn WHERE session=?),
                                   (SELECT seq FROM delivery_ack WHERE session=?)""",
                (session, session),
            ).fetchone()
            seq = max(int(command.get("seq", 0)), 1 + max(high or 0, ack or 0))
            if scene:
                self.scenes.transition(
                    db,
                    session,
                    event,
                    scene["actor"],
                    recipient,
                    "offer",
                    opening,
                    seq=seq,
                )
            outbound = dict(command, seq=seq)
            if recipient is not None:
                outbound["recipient"] = recipient
            db.execute(
                """INSERT INTO turn(session,event,speaker,recipient,opening,received,status,seq,command,channel)
                          VALUES(?,?,?,?,?,?,'ready',?,?,?)""",
                (
                    session,
                    event,
                    speaker,
                    recipient,
                    opening,
                    time.time(),
                    seq,
                    json.dumps(outbound),
                    command.get("channel"),
                ),
            )
            return seq

    @staticmethod
    def _initiatives(db, session, recipient, speaker, limit, since, channel=None):
        # A UUID follows the player through a rename. Name-only /talk clients use their speaker name.
        return db.execute(
            """SELECT rowid,opening,received,answered_by FROM turn
                             WHERE session=? AND opening IS NOT NULL AND received>=? AND status<>'undelivered'
                               AND (? IS NULL OR (channel=? AND status='delivered'))
                               AND ((? IS NOT NULL AND recipient=?)
                                    OR ((? IS NULL OR recipient IS NULL) AND speaker_key(speaker)=?))
                             ORDER BY received DESC,rowid DESC LIMIT ?""",
            (
                session,
                since,
                channel,
                channel,
                recipient,
                recipient,
                recipient,
                (speaker or "").strip().casefold(),
                limit,
            ),
        ).fetchall()

    def recent_initiatives(self, session, recipient, speaker, limit=5, channel=None):
        with self.connection() as db:
            rows = self._initiatives(
                db, session, recipient, speaker, max(0, int(limit)), 0, channel
            )
            return [
                dict(text=text, received=stamp, answered=reply is not None)
                for _, text, stamp, reply in reversed(rows)
            ]

    def recent_public_openings(self, session, limit=5):
        return [
            row["opening"]
            for row in self.heard_statements(
                session, None, None, "public", max(0, int(limit)), openings_only=True
            )
        ]

    def last_delivered_opening(self, session, recipient):
        with self.connection() as db:
            return db.execute(
                """SELECT event,opening FROM turn WHERE session=? AND recipient=?
                                 AND opening IS NOT NULL AND status='delivered'
                                 ORDER BY received DESC,rowid DESC LIMIT 1""",
                (session, recipient),
            ).fetchone()

    def opening_for_reply(self, session, speaker, recipient=None, channel=None):
        with self.connection() as db:
            latest = self._initiatives(
                db, session, recipient, speaker, 1, time.time() - 30 * 60, channel
            )
            return latest[0][1] if latest and latest[0][3] is None else ""

    def _take_opening(
        self, db, session, speaker, recipient, reply_id, now, channel=None
    ):
        latest = self._initiatives(
            db, session, recipient, speaker, 1, now - 30 * 60, channel
        )
        if not latest or latest[0][3] is not None:
            return ""
        row, opening, _, _ = latest[0]
        db.execute("UPDATE turn SET answered_by=? WHERE rowid=?", (reply_id, row))
        return opening

    def take_opening_for_direct_reply(self, session, speaker, reply_id):
        """Claim the addressed player's current opener for a direct HMI turn."""
        if not isinstance(reply_id, str) or not reply_id.strip():
            raise ValueError("A direct reply requires a nonempty reply ID")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            claimed = db.execute(
                """SELECT 1 FROM turn WHERE session=? AND opening IS NOT NULL
                                  AND answered_by=? AND speaker_key(speaker)=speaker_key(?) LIMIT 1""",
                (session, reply_id, speaker),
            ).fetchone()
            if claimed:
                return ""
            return self._take_opening(db, session, speaker, None, reply_id, time.time())

    def mark_physical(self, session, event):
        with self.connection() as db:
            return bool(
                db.execute(
                    "UPDATE turn SET status='physical' WHERE session=? AND event=? AND status='queued'",
                    (session, event),
                ).rowcount
            )

    def record_physical_steps(self, session, event, steps):
        with self.connection() as db:
            db.execute(
                """UPDATE turn SET context=json_set(COALESCE(context,'{}'),'$.physical_steps',json(?))
                          WHERE session=? AND event=? AND status='physical'""",
                (json.dumps(steps), session, event),
            )

    def retry_speech(self, session, event):
        """Claim a single text retry atomically, including across controller restarts."""
        with self.connection() as db:
            row = db.execute(
                "SELECT context FROM turn WHERE session=? AND event=? AND status='queued'",
                (session, event),
            ).fetchone()
            if not row:
                return False
            context = json.loads(row[0])
            if context.get("speech_retry"):
                return False
            context["speech_retry"] = True
            return bool(
                db.execute(
                    "UPDATE turn SET context=? WHERE session=? AND event=? AND status='queued' AND context=?",
                    (
                        json.dumps(context, separators=(",", ":")),
                        session,
                        event,
                        row[0],
                    ),
                ).rowcount
            )

    def finish(self, session, event, command):
        with self.connection() as db:
            db.execute(
                "UPDATE turn SET status='ready',seq=?,command=?,context=NULL WHERE session=? AND event=? AND opening IS NULL",
                (command["seq"], json.dumps(command), session, event),
            )

    def undelivered(self, session, seq):
        with self.connection() as db:
            db.execute(
                "UPDATE turn SET status='undelivered' WHERE session=? AND seq=? AND status='ready'",
                (session, seq),
            )

    def acknowledge(self, session, seq):
        with self.connection() as db:
            if world := self.speech_worlds.get(session):
                self._archive_speech(db, session, world, "ready", seq)
            db.execute(
                """INSERT INTO delivery_ack VALUES(?,?,?) ON CONFLICT(session) DO UPDATE
                          SET seq=MAX(seq,excluded.seq),received=excluded.received""",
                (session, seq, time.time()),
            )
            db.execute(
                "UPDATE turn SET status='delivered',command=NULL WHERE session=? AND status='ready' AND seq<=?",
                (session, seq),
            )
            self.scenes.delivered(db, session, seq)

    def recover(self, session, ack):
        self.acknowledge(session, ack)
        with self.connection() as db:
            waiting = db.execute(
                "SELECT event,speaker,recipient,question,received,context,status FROM turn WHERE session=? AND status IN ('queued','physical') ORDER BY rowid",
                (session,),
            ).fetchall()
            ready = db.execute(
                "SELECT command FROM turn WHERE session=? AND status='ready' ORDER BY seq",
                (session,),
            ).fetchall()
            # An old server session can never receive or run a command in the new world.
            cutoff = time.time() - 7 * 86400
            db.execute(
                "DELETE FROM turn WHERE session<>? AND received<?", (session, cutoff)
            )
            db.execute(
                "DELETE FROM delivery_ack WHERE session<>? AND received<?",
                (session, cutoff),
            )
        return waiting, [json.loads(row[0]) for row in ready]
