"""TypeSafe Jev decisions for Minecraft speech. The resident's model writes the words."""

import http.client
import json
import math
import os
import threading
import time
from concurrent.futures import Future, TimeoutError


SPEECH_ACTS = {
    "CHAT": "Conversation, a hypothetical, or the speaker asking permission for their own action",
    "REQUEST": "Asks the listener to perform an action now",
    "SHOW": "Points something out or asks whether the listener can see it",
    "ASSENT": "Gives permission to proceed with a previously proposed action",
    "WITHDRAW": "Withdraws permission or asks the listener to stop",
    "PAST": "Asks whether an action happened or what its result was like",
    "APPETITE": "Asks about the listener's hunger",
}
AUDIENCES = {
    "reply": "A nearby listener can reasonably answer a question or invitation open to the group",
    "listen": "A remark to overhear, or too little evidence that a response is wanted",
    "yield": "Another participant is being addressed or already has the floor",
}


def _user_setting(name):
    value = os.environ.get(name)
    if value is None and os.name == "nt":
        # A manager opened before a Windows user environment change has an old environment.
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value = winreg.QueryValueEx(key, name)[0]
        except OSError:
            pass
    return value if isinstance(value, str) else ""


class JevRouter:
    def __init__(self, key=None, *, timeout=0.45, transport=None):
        self._key = _user_setting("TYPESAFE_API_KEY").strip() if key is None else key
        self.enabled = bool(self._key)
        self._timeout = timeout
        self._transport = transport or self._post
        self._connection = None
        self._lock = threading.Lock()
        self._in_flight = False
        self._retry_at = 0.0
        self._calls = self._decisions = 0
        self._status = {"state": "ready" if self.enabled else "no key"}

    def snapshot(self):
        with self._lock:
            return dict(
                enabled=self.enabled,
                calls=self._calls,
                decisions=self._decisions,
                deadline_ms=round(self._timeout * 1000),
                **self._status,
            )

    def close(self):
        with self._lock:
            self.enabled = False
            if not self._in_flight and self._connection:
                self._connection.close()
                self._connection = None

    def _post(self, body):
        if self._connection is None:
            self._connection = http.client.HTTPSConnection(
                "api.typesafe.ai", timeout=3.0
            )
        try:
            self._connection.request(
                "POST",
                "/v1/systemone",
                body=json.dumps(body).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + self._key,
                },
            )
            response = self._connection.getresponse()
            if response.status != 200:
                raise _ServiceError(response.status)
            wire = response.read(65537)
            if len(wire) > 65536:
                raise ValueError("oversized answer")
            return json.loads(wire)
        except Exception:
            self._connection.close()
            self._connection = None
            raise

    def _choose(self, task, instructions, criteria, state, *, budget=None):
        budget = self._timeout if budget is None else budget
        started = time.monotonic()
        with self._lock:
            if not self.enabled or self._in_flight or started < self._retry_at:
                return None
            self._in_flight = True
            self._calls += 1
        done = Future()
        payload = dict(
            model="jev-latest",
            state=state,
            questions={
                task: dict(type="choice", instructions=instructions, criteria=criteria)
            },
        )

        def run():
            choice = None
            status = "unavailable"
            cooldown = 5.0
            try:
                result = self._transport(payload)
                answer = result["answers"][task]
                option = answer["choice"]
                probabilities = answer["probabilities"]
                confidence = answer["confidence"]
                if (
                    answer["type"] != "choice"
                    or option not in criteria
                    or set(probabilities) != set(criteria)
                    or not all(
                        type(v) in (int, float) and 0 <= v <= 1
                        for v in (*probabilities.values(), confidence)
                    )
                    or not math.isclose(sum(probabilities.values()), 1, abs_tol=0.02)
                    or probabilities[option] != max(probabilities.values())
                ):
                    raise ValueError("invalid decision")
                if min(confidence, probabilities[option]) >= 0.80:
                    choice, status = option, "decided"
                else:
                    status = "uncertain"
                cooldown = 0.0
            except _ServiceError as exc:
                status, cooldown = {
                    401: ("key rejected", 300.0),
                    403: ("key rejected", 300.0),
                    402: ("prepaid credits required", 300.0),
                    429: ("rate limited", 60.0),
                }.get(exc.status, ("unavailable", 5.0))
            except (
                TimeoutError,
                OSError,
                http.client.HTTPException,
                KeyError,
                TypeError,
                ValueError,
                AttributeError,
            ):
                pass
            finally:
                now = time.monotonic()
                if now - started >= budget:
                    choice, status = None, "timeout"
                    cooldown = max(cooldown, 5.0)
                with self._lock:
                    self._in_flight = False
                    if not self.enabled:
                        choice = None
                        if self._connection:
                            self._connection.close()
                            self._connection = None
                    self._retry_at = now + cooldown
                    self._decisions += int(choice is not None)
                    self._status = dict(
                        state=status, task=task, last_ms=round((now - started) * 1000)
                    )
                    done.set_result(choice)

        threading.Thread(target=run, name="cardinal-jev-choice", daemon=True).start()
        try:
            return done.result(timeout=max(0.0, budget - (time.monotonic() - started)))
        except TimeoutError:
            with self._lock:
                if not done.done():
                    self._status = dict(
                        state="timeout", task=task, last_ms=round(budget * 1000)
                    )
            return None

    def speech_act(self, line, has_referent):
        return self._choose(
            "speech_act",
            "What is the speaker doing with this utterance?",
            SPEECH_ACTS,
            {"utterance": line, "prior_object_in_focus": bool(has_referent)},
        )

    def audience(self, line, nearby, channel):
        return self._choose(
            "audience",
            "Should an unaddressed listener take the next turn in this nearby group?",
            AUDIENCES,
            {"utterance": line, "nearby_other_players": nearby, "channel": channel},
        )

    def verify(self):
        # Warm the TLS connection with a synthetic example when the operator tests a key.
        result = self._choose(
            "connection_test",
            "Is the example a question or a statement?",
            {"question": "Asks for information", "statement": "Gives information"},
            "Which path leads to the bridge?",
            budget=3.0,
        )
        snapshot = self.snapshot()
        status = (
            snapshot["state"]
            if snapshot.get("task") == "connection_test"
            else "busy or cooling down"
        )
        if result != "question" and status == "decided":
            status = "unexpected answer"
        return {
            "verified": result == "question",
            "state": status,
            "last_ms": snapshot.get("last_ms"),
        }


class _ServiceError(Exception):
    def __init__(self, status):
        self.status = status
