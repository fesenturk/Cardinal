"""Channel-scoped Discord decisions and private drafts from the local resident."""

import http.client
import ipaddress
import json
import math
import random
import re
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from cardinal_identity_context import with_identity
from cardinal_motor_output import checked_output, direction, speech_only
from cardinal_speech_text import allows_repetition, repeated_answer


DEFAULT_BASE = "http://127.0.0.1:8083/v1"
CONTROL_BASE = "http://127.0.0.1:8084"
PUBLIC_AXES = (
    "valence",
    "arousal",
    "affiliation",
    "exploration",
    "nociception",
    "irritability",
    "joy",
    "happiness",
    "sadness",
    "fear",
    "disgust",
    "surprise",
    "warmth",
    "curiosity",
    "cortical_salience",
)
PATHWAYS = (
    "fast_injury",
    "soreness",
    "warmth",
    "unease",
    "curiosity",
    "startle",
    "reward",
    "loss",
    "aversion",
)
MOTOR_ACTIONS = {
    "observe",
    "explore",
    "rest",
    "approach",
    "notice",
    "listen",
    "retreat",
    "follow",
    "stop",
}
BODY_POSTURES = {
    "walking",
    "standing",
    "falling",
    "airborne",
    "sitting",
    "lying",
    "sleeping",
    "crawling",
    "crouching",
}


def _clip(value, size):
    return (
        str(value or "")
        .strip()
        .encode("utf-8")[:size]
        .decode("utf-8", "ignore")
        .strip()
    )


def _empty_opening(text, identity):
    """Skip a bare announcement about chatting or a recitation of the bio."""
    statement = text.strip().casefold().replace("’", "'").rstrip(".!")
    if re.fullmatch(
        r"(?:i'm |i am |i'll |i will )?(?:just |here (?:and |to )?|ready to )?(?:listen(?:ing)?|all ears)(?: now)?",
        statement,
    ):
        return True
    if re.fullmatch(
        r"(?:i'm looking to|i want to|i'd like to|let's) (?:start|open|have) "
        r"(?:a |another )?(?:new )?(?:thread|discussion|conversation|chat)(?: here)?",
        statement,
    ):
        return True
    bio = identity.get("bio", "") if isinstance(identity, dict) else ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    passages = (
        re.split(r"(?<=[.!?])\s+|\n+", bio) if isinstance(bio, str) and bio else []
    )
    return bool(
        passages and sentences and all(repeated_answer(s, passages) for s in sentences)
    )


def _visible_reply(answer, finish_reason):
    answer = answer.strip()
    if finish_reason != "length" or not answer:
        return answer
    # Keep complete model-written sentences when the token limit cuts a final
    # clause short. Preserve a single unfinished passage with a visible ellipsis.
    endings = list(re.finditer(r"[.!?。！？]+[\"'”’)]*(?=\s|$)", answer))
    for point in reversed(endings):
        prefix = answer[: point.end()]
        last_word = prefix.split()[-1]
        if not re.fullmatch(r"(?:\w\.)+|\d+\.", last_word):
            return prefix
    return answer.rstrip(" ,;:") + "…"


def _mood_note(profile):
    vector = {axis: round(value, 3) for axis, value in profile["regulation"].items()}
    return " Current mood: " + json.dumps(vector, separators=(",", ":"))


@lru_cache(maxsize=1)
def _load_prompt_format(directory, tokenizer_mtime):
    # The decoder and Manager read the very same installed vocabulary. No weights
    # or conversation content are stored in this cache.
    from balanced_tokenizer import Tokenizer

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if (
        config.get("model_id") != "Cardinal-M"
        or config.get("architecture") != "cardinal-coupled-text-v1"
    ):
        raise ValueError("Unknown native checkpoint")
    roles = json.loads((directory / "lexical.json").read_text(encoding="utf-8"))[
        "roles"
    ]
    return Tokenizer.load(directory / "tokenizer.json"), {
        k: len(roles[k]) for k in ("system", "user", "assistant", "end", "gen")
    }


def _fit_dialogue(rows, latest, referenced, remaining, count, *, mark_source=False):
    """Prioritize the addressed message and its exchange, then fill in nearby turns."""
    if not rows:
        return []
    latest_author = _speaker(latest)
    sequence = list(rows)
    if referenced and referenced not in sequence:
        sequence.insert(0, referenced)
    ref = sequence.index(referenced) if referenced in sequence else None
    newest = len(sequence) - 1
    priority = [newest]
    if ref is not None:
        priority.append(ref)
        priority.extend(
            i for i in range(ref - 1, -1, -1) if sequence[i].get("is_self") is not True
        )
        priority = priority[:3]
    # In busy channels preserve a speaker's earlier turn and the resident's
    # answer to it together. Intervening messages then compete for free space.
    own_prior = next(
        (
            i
            for i in range(newest - 1, -1, -1)
            if sequence[i].get("is_self") is not True
            and _speaker(sequence[i]) == latest_author
        ),
        None,
    )
    if own_prior is not None:
        priority.append(own_prior)
        own_answer = next(
            (
                i
                for i in range(own_prior + 1, newest)
                if sequence[i].get("is_self") is True
            ),
            None,
        )
        if own_answer is not None:
            priority.append(own_answer)
    priority.extend(reversed(range(newest)))
    chosen = {}
    for i in dict.fromkeys(priority):
        item = sequence[i]
        role = "assistant" if item.get("is_self") is True else "user"
        body = item["text"]
        if mark_source and i == ref and i != newest:
            # Keep the author and source together in the decoder's own token budget.
            # The latest message remains the invoker's actual instruction.
            body = "Selected post by " + _clip(item.get("author"), 32) + ": " + body
            role = "user"
        elif role == "user" and i != newest and _speaker(item) != latest_author:
            body = _clip(item.get("author"), 32) + ": " + body
        allowance = remaining
        if i == newest and ref is not None:
            reserve = referenced["text"]
            if mark_source:
                reserve = (
                    "Selected post by "
                    + _clip(referenced.get("author"), 32)
                    + ": "
                    + reserve
                )
            allowance -= min(remaining // 3, count("user", reserve))
        size = count(role, body)
        if size > allowance:
            if i not in (newest, ref) or allowance < 20:
                continue
            # Retain the end as well as the beginning of a long post. A follow-up
            # often puts the actual question after an extended quotation.
            lo, hi = 0, len(body)
            full = body
            while lo + 1 < hi:
                n = (lo + hi) // 2
                half = (n + 1) // 2
                candidate = (
                    full[:half] + " … " + (full[-(n - half) :] if n > half else "")
                )
                if count(role, candidate) <= allowance:
                    lo = n
                    body = candidate
                else:
                    hi = n
            size = count(role, body)
            if size > allowance:
                continue
        chosen[i] = {"role": role, "content": body}
        remaining -= size
    return [chosen[i] for i in sorted(chosen)]


def _speaker(item):
    return item.get("author_id") or item.get("author")


def _finish_reading(answer, symbols):
    """Keep every card visible if the decoder used its allowance before the last one."""
    from cardinal_tarot import tarot_symbols

    words = " ".join(answer.casefold().split())
    named = {name for name, _ in tarot_symbols("Tarot: " + answer)}
    missing = [
        (name, themes)
        for name, themes in symbols
        if name not in named and name.casefold() not in words
    ]
    if not missing:
        return answer
    # Report only missing source-backed meanings, distinct from generated prose.
    notes = "Card reference\n" + "\n".join(
        f"**{name}** — {themes}" for name, themes in missing
    )
    if len(missing) == len(symbols):
        themes = {
            word
            for _, text in symbols
            for word in re.findall(r"\w{4,}", text.casefold())
        }
        if not themes.intersection(re.findall(r"\w{4,}", words)):
            return notes
    return answer.rstrip() + "\n\n" + notes


def _local_address(url, *, control_view=False):
    address = urlsplit(url)
    host = address.hostname or ""
    if host == "localhost":
        host = "127.0.0.1"
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = False
    if (
        not local
        or address.scheme != "http"
        or address.username is not None
        or address.password is not None
        or (address.query and not control_view)
        or address.fragment
    ):
        raise ValueError("Discord inference requires a local loopback HTTP endpoint.")
    return (
        host,
        address.port or 80,
        address.path + ("?" + address.query if address.query else ""),
    )


def _local_json(url, payload=None, *, timeout):
    host, port, path = _local_address(
        url, control_view=urlsplit(url).query == "view=discord"
    )
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        wire = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers = {"Content-Type": "application/json"} if wire else {}
        if (host, port) == ("127.0.0.1", 8084) and path in (
            "/brain/discord/turn",
            "/brain/discord/presence",
            "/brain/control?view=discord",
        ):
            key_file = (
                Path(__file__).resolve().parent
                / "artifacts"
                / "cardinal-minecraft"
                / "bridge.key"
            )
            headers["X-Cardinal-Bridge"] = key_file.read_text(encoding="ascii").strip()
        connection.request("POST" if wire else "GET", path, body=wire, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(
                f"Local resident service returned HTTP {response.status}."
            )
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError("Local resident response exceeded its expected size.")
        return json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise RuntimeError(
            "Local resident service is unavailable or returned an invalid response."
        ) from exc
    finally:
        connection.close()


def _public_state(vector):
    if not isinstance(vector, dict):
        raise ValueError("No live resident regulation state.")
    state = {
        axis: vector[axis]
        for axis in PUBLIC_AXES
        if type(vector.get(axis)) in (int, float)
        and math.isfinite(vector[axis])
        and (-1 if axis in PUBLIC_AXES[:4] else 0) <= vector[axis] <= 1
    }
    if not all(axis in state for axis in PUBLIC_AXES[:4]):
        raise ValueError("No valid live resident regulation state.")
    return state


def _number(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def _counter(value):
    return type(value) is int and 0 <= value < 2**53


def _resident_plan(raw):
    if (
        not isinstance(raw, dict)
        or raw.get("first_step")
        not in ("reflect", "imagine", "listen", "converse", "rehearse")
        or not _counter(raw.get("revision"))
        or not _counter(raw.get("step"))
    ):
        return {}
    return {k: raw[k] for k in ("first_step", "revision", "step")}


def _point(value):
    if (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(_number(n, -1e6, 1e6) for n in value)
    ):
        return list(value)
    return None


def clean_fired_synapses(raw, *, expected_step=None):
    """Accept only a complete sample of measured presynaptic releases for this step."""
    empty = {"available": False, "stale": True, "edges": [], "sampled_count": 0}
    if _counter(expected_step):
        empty["step"] = expected_step
    if (
        not isinstance(raw, dict)
        or raw.get("available") is not True
        or raw.get("stale") is not False
    ):
        return empty
    required = (
        "step",
        "node_count",
        "fly_nodes",
        "sample_limit",
        "sampled_count",
        "candidate_count",
        "eligible_in_sample",
    )
    if not all(_counter(raw.get(k)) for k in required):
        return empty
    if (
        expected_step is not None
        and raw["step"] != expected_step
        or not 0 < raw["fly_nodes"] <= raw["node_count"]
        or not 0 < raw["sample_limit"] <= 32
        or not raw["sampled_count"] <= raw["sample_limit"]
        or not raw["sampled_count"]
        <= raw["eligible_in_sample"]
        <= raw["candidate_count"]
        or not _number(raw.get("captured_at"), 1, 1e12)
        or not _number(raw.get("window_ms"), 0.000001, 1e6)
        or (raw.get("scope"), raw.get("sampling"), raw.get("source"))
        != ("sampled recurrent graph", "stratified CSR", "snntorch.Leaky")
    ):
        return empty
    edges = raw.get("edges")
    if not isinstance(edges, list) or len(edges) != raw["sampled_count"]:
        return empty
    result = {
        k: raw[k]
        for k in (*required, "captured_at", "window_ms", "scope", "sampling", "source")
    }
    result.update(available=True, stale=False, edges=[])
    for row in edges:
        if (
            not isinstance(row, dict)
            or not all(
                _counter(row.get(k)) and row[k] < raw["node_count"]
                for k in ("source", "target")
            )
            or not _counter(row.get("source_spikes"))
            or not row["source_spikes"]
            or not all(
                _number(row.get(k), -1e12, 1e12) and row[k] != 0
                for k in ("weight", "current")
            )
            or not _number(row.get("release"), 1e-38, 1e12)
        ):
            return empty
        edge = {
            k: row[k]
            for k in (
                "source",
                "target",
                "weight",
                "source_spikes",
                "release",
                "current",
            )
        }
        for field in ("source_xyz", "target_xyz"):
            if point := _point(row.get(field)):
                edge[field] = point
        result["edges"].append(edge)
    bounds = raw.get("coordinate_bounds")
    if isinstance(bounds, dict):
        checked = {}
        for species in ("fly", "human"):
            pair = bounds.get(species)
            if (
                isinstance(pair, dict)
                and (lo := _point(pair.get("min")))
                and (hi := _point(pair.get("max")))
            ):
                if all(a <= b for a, b in zip(lo, hi)):
                    checked[species] = {"min": lo, "max": hi}
        if checked:
            result["coordinate_bounds"] = checked
    return result


def _motion(data):
    if not isinstance(data, dict):
        return {}
    out = {}
    if (
        isinstance(data.get("action"), str)
        and data["action"] in MOTOR_ACTIONS
        and _counter(data.get("tick"))
    ):
        out.update(
            action=data["action"],
            tick=data["tick"],
            source="hybrid executive"
            if data.get("source") == "hybrid executive"
            else "movement controller",
        )
    if isinstance(data.get("posture"), str) and data["posture"] in BODY_POSTURES:
        out["posture"] = data["posture"]
        out.setdefault("source", "body feedback")
        if _number(data.get("effort"), 0, 1):
            out["effort"] = data["effort"]
    measured = data.get("movement")
    if (
        isinstance(measured, dict)
        and measured.get("unit") == "blocks/tick"
        and all(_counter(measured.get(k)) for k in ("from_tick", "to_tick"))
        and 1 <= measured["to_tick"] - measured["from_tick"] <= 20
        and all(_number(measured.get(k), -4.1, 4.1) for k in ("x", "y", "z"))
    ):
        out["movement"] = {
            k: measured[k] for k in ("x", "y", "z", "unit", "from_tick", "to_tick")
        }
    return out


def _pathways(data):
    samples = {}
    if not isinstance(data, dict):
        return samples
    for name in PATHWAYS:
        row = data.get(name, {})
        if isinstance(row, dict) and all(
            _number(row.get(key), 0, 1) for key in ("fly", "human")
        ):
            samples[name] = {
                key: row[key]
                for key in ("fly", "human", "h01")
                if _number(row.get(key), 0, 1)
            }
    return samples


def _region_measurement(row):
    if (
        isinstance(row, dict)
        and _counter(row.get("units"))
        and row["units"] > 0
        and _counter(row.get("firing"))
        and row["firing"] <= row["units"]
        and _number(row.get("mean_rate"), 0, 1)
    ):
        return {key: row[key] for key in ("units", "firing", "mean_rate")}


def _reply_readings(trace, result):
    step = result.get("neuro_step")
    if step is None:
        return
    face = trace.get("face_state")
    if (
        isinstance(face, dict)
        and face.get("step") == step
        and isinstance(face.get("emotions"), dict)
    ):
        known = (
            "joy",
            "happiness",
            "sadness",
            "fear",
            "anger",
            "disgust",
            "surprise",
            "warmth",
            "curiosity",
        )
        emotions = {
            k: face["emotions"][k]
            for k in known
            if _number(face["emotions"].get(k), 0, 1)
        }
        if emotions:
            result["face_state"] = {
                "step": step,
                "emotions": emotions,
                "regulation": result["regulation"],
            }
    activity = trace.get("region_activity")
    if (
        isinstance(activity, dict)
        and activity.get("step") == step
        and _number(activity.get("window_ms"), 0.001, 1e6)
    ):
        groups = {}
        for side in ("fly", "human", "h01"):
            group = activity.get(side)
            summary = _region_measurement(group)
            if not summary or not isinstance(group.get("regions"), list):
                continue
            rows = []
            for region in group["regions"][:12]:
                measured = _region_measurement(region)
                if (
                    measured
                    and isinstance(region.get("name"), str)
                    and region["name"].strip()
                ):
                    rows.append({**measured, "name": _clip(region["name"], 120)})
            groups[side] = {**summary, "regions": rows}
        if groups:
            result["region_activity"] = {
                "step": step,
                "window_ms": activity["window_ms"],
                **groups,
            }
    effect = trace.get("reply_effect")
    if (
        result["conditioning"] == "numeric"
        and isinstance(effect, dict)
        and effect.get("method") == "readout_ablation_tv_v1"
    ):
        positions = effect.get("positions")
        if (
            isinstance(positions, list)
            and 0 < len(positions) <= 3
            and all(type(p) is int and p in (1, 4, 12) for p in positions)
            and positions == sorted(set(positions))
            and all(
                _number(effect.get(side), 0, 1)
                for side in ("without_fly", "without_human")
            )
        ):
            result["reply_effect"] = {
                k: effect[k]
                for k in ("method", "positions", "without_fly", "without_human")
            }


def _imagery_feedback(attention, step):
    """Retain measured effects from this episode without exporting what anyone imagined."""
    if (
        not isinstance(attention, dict)
        or not _counter(attention.get("episode"))
        or not _counter(step)
    ):
        return {}
    paths = attention.get("paths")
    if not isinstance(paths, dict):
        return {}
    measured = {}
    for route in ("thought", "image"):
        row = paths.get(route)
        if (
            isinstance(row, dict)
            and _counter(row.get("step"))
            and row["step"] <= step
            and _number(row.get("confidence"), 0.0, 1.0)
            and _number(row.get("peak_rate_change"), 0.0, 1.0)
            and _number(row.get("peak_regulation_change"), 0.0, 2.0)
        ):
            measured[route] = {
                k: row[k]
                for k in (
                    "step",
                    "confidence",
                    "peak_rate_change",
                    "peak_regulation_change",
                )
            }
    return {"episode": attention["episode"], "paths": measured} if measured else {}


def body_evidence(bridge, connected):
    """Take one bounded snapshot under the controller's existing condition lock."""
    frame = bridge.frame or {}
    circuit = bridge.connectome
    neuro = frame.get("neuro", {}) if connected else {}
    decision, legs = bridge.motor or {}, neuro.get("legs") or {}
    motion = {}
    if connected:
        tick = frame.get("tick")
        chosen = decision.get("tick")
        if (
            _counter(tick)
            and _counter(chosen)
            and chosen <= tick <= decision.get("until", chosen)
        ):
            motion = _motion(decision)
            motion.pop(
                "movement", None
            )  # Only a pair of accepted body frames can supply axes.
        measured = frame.get("measured_movement")
        if (
            measured
            and measured.get("to_tick") == tick
            and time.monotonic() - bridge.seen_at <= 2.0
        ):
            motion["movement"] = measured
        motion = _motion(
            {**motion, "posture": legs.get("posture"), "effort": legs.get("effort")}
        )
    evidence = {
        "brain_source": "controller",
        "neuro_step": circuit.steps,
        "fly_cells": circuit.graph.fly_count,
        "human_regions": len(circuit.graph.labels),
        "body_connected": connected,
        "motor": motion,
        "pathways": _pathways(circuit.pathways),
    }
    intended = checked_output(getattr(circuit, "motor_output", None), circuit.steps)
    if intended:
        evidence["motor_output"] = intended
    if getattr(circuit, "direct_imagery", False):
        snapshot = circuit.open_imagination.snapshot()
        attention = snapshot.get("scene_attention") or {}
        if snapshot.get("id") == attention.get("episode"):
            feedback = _imagery_feedback(attention, circuit.steps)
            if feedback:
                evidence["imagery_feedback"] = feedback
    return evidence


def clean_trace(trace):
    """Rebuild a public data-flow graph using only recognized measurements and stages."""
    if not isinstance(trace, dict) or trace.get("conditioning") not in (
        "numeric",
        "numeric_requested",
        "prompt",
    ):
        return {}
    try:
        state = _public_state(trace.get("regulation"))
    except ValueError:
        return {}
    result = {
        "model": _clip(trace.get("model"), 72),
        "resident": _clip(trace.get("resident"), 48),
        "conditioning": trace["conditioning"],
        "regulation": state,
        "brain_source": "controller"
        if trace.get("brain_source") == "controller"
        else "legacy controller",
        "body_connected": trace.get("body_connected") is True,
    }
    for key in ("neuro_step", "fly_cells", "human_regions", "decoder_passes"):
        if _counter(trace.get(key)):
            result[key] = trace[key]
    result["fired_synapses"] = clean_fired_synapses(
        trace.get("fired_synapses"), expected_step=result.get("neuro_step")
    )
    _reply_readings(trace, result)
    feedback = _imagery_feedback(
        trace.get("imagery_feedback"), result.get("neuro_step")
    )
    if feedback:
        result["imagery_feedback"] = feedback
    plan = _resident_plan(trace.get("resident_plan"))
    if plan:
        result["resident_plan"] = plan
    shift = trace.get("peak_hidden_shift")
    if _number(shift, 0.0, 1.0e10):
        result["peak_hidden_shift"] = shift
    pathways = _pathways(trace.get("pathways") or {})
    result["pathways"] = pathways
    result["motor"] = (
        _motion(trace.get("motor") or {}) if result["body_connected"] else {}
    )
    intended = checked_output(trace.get("motor_output"), result.get("neuro_step"))
    if intended:
        result["motor_output"] = intended
    result["motor_used"] = bool(result["motor"]) and trace.get("motor_used") is True
    nodes = {
        "regulation": "Brain regulation",
        "decoder": "Resident decoder",
        "reply": "Discord reply",
    }
    edges = []
    if plan:
        nodes["plan"] = "Current activity plan"
        edges.append({"from": "plan", "to": "decoder", "label": "Selected intention"})
    if pathways:
        nodes = {"fly": "Fly populations", "human": "Human regions", **nodes}
        for stage in ("fly", "human"):
            edges.append(
                {
                    "from": stage,
                    "to": "regulation",
                    "label": "Measured pathway activity",
                }
            )
    if result["motor_used"]:
        nodes["motor"] = "Body movement"
        edges.append({"from": "motor", "to": "decoder", "label": "Movement context"})
    labels = {
        "numeric": "Measured decoder modulation",
        "prompt": "Mood in prompt",
        "numeric_requested": "Numerical state supplied",
    }
    edges.extend(
        [
            {
                "from": "regulation",
                "to": "decoder",
                "label": labels[result["conditioning"]],
            },
            {"from": "decoder", "to": "reply", "label": "Generated text"},
        ]
    )
    result["nodes"] = [{"id": key, "label": value} for key, value in nodes.items()]
    result["edges"] = edges
    return result


def local_discord_profile(endpoint, vector):
    """Expose numerical mood and the configured local decoder, without game memories."""
    base = endpoint.base_url if endpoint else DEFAULT_BASE
    _local_address(base)
    return {
        "name": endpoint.name if endpoint else "Cardinal",
        "model": endpoint.model if endpoint else "Cardinal-M",
        "base": base.rstrip("/"),
        "native": endpoint is None,
        "context": endpoint.context_window if endpoint else 1024,
        "numeric": endpoint.numeric_brain if endpoint else True,
        "direct_chat": bool(endpoint and endpoint.direct_chat),
        "regulation": _public_state(vector),
    }


class DiscordResidentModel:
    def __init__(self, *, control_base=CONTROL_BASE, request=_local_json):
        self.control_base = control_base.rstrip("/")
        _local_address(self.control_base)
        self.request = request
        self._prompt_format = None
        self._format_checked = -float("inf")

    def renew_presence(self, opportunities=None):
        data = opportunities or {}
        counts = {
            k: data[k]
            for k in ("channels", "active_channels", "pending_inputs")
            if type(data.get(k)) is int and 0 <= data[k] <= 1_000_000
        }
        self.request(self.control_base + "/brain/discord/presence", counts, timeout=2)

    def _turn_cost(self, profile):
        if profile["native"] and profile["base"] == DEFAULT_BASE:
            if time.monotonic() - self._format_checked > 60:
                self._format_checked = time.monotonic()
                self._prompt_format = None
                try:
                    info = self.request(
                        DEFAULT_BASE.rsplit("/v1", 1)[0] + "/health", timeout=2
                    )
                    directory = Path(info["directories"]["Cardinal-M"])
                    if directory.is_absolute() and not str(directory).startswith(
                        ("\\\\", "//")
                    ):
                        token_file = directory / "tokenizer.json"
                        stat = token_file.stat()
                        if stat.st_size < 50_000_000:
                            self._prompt_format = _load_prompt_format(
                                directory, stat.st_mtime_ns
                            )
                except (
                    KeyError,
                    TypeError,
                    ImportError,
                    OSError,
                    ValueError,
                    RuntimeError,
                ):
                    pass
            if self._prompt_format is not None:
                tokenizer, roles = self._prompt_format
                return (
                    lambda role, text: (
                        roles[role] + len(tokenizer.encode(text)) + roles["end"]
                    ),
                    roles["assistant"] + roles["gen"],
                )
        # Interchangeable providers need not offer a tokenizer endpoint. A byte-
        # conservative budget fits their text without guessing the encoding.
        return lambda role, text: len(text.encode("utf-8")) + 10, 16

    def _profile(self):
        info = self.request(
            self.control_base + "/brain/control?view=discord", timeout=3
        )
        if "model" in info and "base" in info:
            _local_address(info["base"])
            return {**info, "regulation": _public_state(info.get("regulation"))}
        # Installed controllers from before the dedicated readout expose the same
        # numeric axes via /brain/control. Confirm identity before choosing a decoder.
        health = self.request(self.control_base + "/health", timeout=3)
        if (
            health.get("service") != "cardinal-courtyard"
            or health.get("model") != "Cardinal-M"
        ):
            raise RuntimeError(
                "Reload the resident controller to use this model with Discord."
            )
        return {
            **local_discord_profile(None, info.get("regulation")),
            "neuro_step": info.get("steps"),
            "brain_source": "legacy controller",
        }

    def _complete(
        self,
        profile,
        messages,
        budget,
        *,
        options=None,
        direct=False,
        draft=False,
        trace=None,
        social=None,
        focused=False,
    ):
        metadata = {
            "cardinal_mode": "checkpoint",
            "cardinal_priority": "interactive" if direct else "initiative",
            "yield_to_player": not direct,
        }
        if social is not None and profile["native"]:
            metadata["resident_speech"] = social
        if profile["numeric"]:
            # An explicit neutral vector prevents Cardinal-M from automatically
            # fetching its full Minecraft state when composing for the operator.
            metadata["resident_brain"] = (
                dict.fromkeys(profile["regulation"], 0.0)
                if draft
                else profile["regulation"]
            )
        elif not draft:
            messages[0]["content"] += _mood_note(profile)
        if trace is not None and profile["native"] and profile["numeric"]:
            metadata["brain_probe"] = True
            metadata["brain_probe_detail"] = "conditioning"
            controls = profile.get("regulation_ablations")
            if isinstance(controls, dict) and set(controls) == {
                "without_fly",
                "without_human",
            }:
                try:
                    sides = {
                        name: _public_state(vector) for name, vector in controls.items()
                    }
                except ValueError:
                    sides = {}
                if sides and all(
                    set(v) == set(profile["regulation"]) for v in sides.values()
                ):
                    metadata["brain_probe_sides"] = sides
        if options and profile["native"]:
            metadata["observation_choices"] = options
        elif options:
            messages[-1]["content"] += (
                "\n"
                + "\n".join(f"{i}. {s}" for i, s in enumerate(options))
                + "\nReturn one option number."
            )
        if not draft and not focused and profile.get("self_identity"):
            # Measure the wire prompt, including any mood, conversation and option
            # list already selected for this turn. Keep the operator's own drafts separate.
            count, wrapper = self._turn_cost(profile)

            def measure(turns):
                return wrapper + sum(
                    count(turn["role"], turn["content"]) for turn in turns
                )

            subject = messages[-1]["content"] if messages[-1]["role"] == "user" else ""
            if options:
                subject = " ".join(options)
            messages = with_identity(
                messages,
                profile["self_identity"],
                subject,
                measure,
                int(profile["context"]) - budget,
            )
        payload = {
            "model": profile["model"],
            "messages": messages,
            "max_tokens": budget,
            "stream": False,
            "temperature": 0.0 if options else 0.48,
            "top_p": 0.89,
            "seed": random.randrange(2**31),
            "metadata": metadata,
        }
        if profile["direct_chat"]:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        # Quiet openers can wait behind the live game's decoder work. Their
        # lower queue priority still lets an addressed player go first.
        timeout = 35
        if focused:
            timeout = 180 if direct else 80
        elif direct and budget > 80:
            timeout = 95
        response = self.request(
            profile["base"].rstrip("/") + "/chat/completions", payload, timeout=timeout
        )
        if response.get("model") != profile["model"]:
            raise RuntimeError(
                "Discord generation came from a different resident model."
            )
        try:
            choice = response["choices"][0]
            answer = choice["message"]["content"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError("The local resident produced no visible text.") from exc
        answer = (
            _visible_reply(answer, choice.get("finish_reason"))
            if not options
            else answer.strip()
        )
        if trace is not None and metadata.get("brain_probe"):
            measured = response.get("resident_brain") or {}
            if (
                measured.get("state") == metadata["resident_brain"]
                and _counter(measured.get("passes"))
                and measured["passes"] > 0
                and _number(measured.get("peak_hidden_shift"), 0.0, 1.0e10)
            ):
                trace.update(
                    conditioning="numeric",
                    decoder_passes=measured["passes"],
                    peak_hidden_shift=measured["peak_hidden_shift"],
                )
                if "brain_probe_sides" in metadata and "reply_effect" in measured:
                    trace["reply_effect"] = measured["reply_effect"]
        if (
            options
            and not profile["native"]
            and answer.rstrip(".").isascii()
            and answer.rstrip(".").isdigit()
        ):
            index = int(answer.rstrip("."))
            return options[index] if index < len(options) else None
        return answer

    def __call__(self, kind, payload):
        if kind not in ("choose", "speak", "draft"):
            raise ValueError("Unknown Discord model operation.")
        if kind == "choose" and not payload.get("channels"):
            return None
        if kind == "draft" and not str(payload.get("conversation") or "").strip():
            raise ValueError("Paste the conversation you want to reply to.")
        if kind == "speak":
            return self.speak_with_trace(payload)[0]
        profile = self._profile()
        if kind == "choose":
            return self._choose(profile, payload)
        return self._write(profile, payload, draft=kind == "draft")

    def speak_with_trace(self, payload):
        introduction = "connection_test" in (
            payload.get("purpose"),
            payload.get("initiative"),
        )
        opener = "channel_opener" in (payload.get("purpose"), payload.get("initiative"))
        rows = [] if introduction or opener else list(payload.get("messages") or [])
        addressed = payload.get("addressed_message_id")
        if addressed and not introduction and not opener:
            target = next(
                (
                    i
                    for i in range(len(rows) - 1, -1, -1)
                    if rows[i].get("id") == addressed
                    and rows[i].get("is_self") is not True
                ),
                None,
            )
            if target is None:
                return None, {}
            rows = rows[: target + 1]
        turns = []
        bot_id = str(payload.get("bot_id") or "")
        for row in rows:
            body = str(row.get("text") or "")
            if row.get("is_self") is True:
                body = speech_only(body)
            elif bot_id.isascii() and bot_id.isdigit():
                body = re.sub(r"<@!?" + bot_id + r">", "", body)
            if body.strip():
                turns.append({**row, "text": body.strip()})
        latest = turns[-1] if turns else {}
        stimulus = (
            latest.get("text", "")[:2000] if latest.get("is_self") is not True else ""
        )
        access = payload.get("channel_context")
        if (
            stimulus
            and isinstance(access, dict)
            and access.get("source") in ("selected", "pasted")
        ):
            selected = next(
                (
                    r
                    for r in turns[:-1]
                    if r.get("id") == payload.get("selected_message_id")
                ),
                None,
            )
            if selected:
                # Appraise what the invoker selected as well as their question.
                # Preserve the complete question when the stimulus limit is tight.
                head = "Selected post: " + selected["text"][:700]
                space = 2000 - len(stimulus) - len("\nQuestion: ")
                if space > len("Selected post: "):
                    stimulus = head[:space] + "\nQuestion: " + stimulus
        profile = self.request(
            self.control_base + "/brain/discord/turn",
            {"text": stimulus, "addressed": bool(stimulus and payload.get("direct"))},
            timeout=6,
        )
        if (
            not isinstance(profile, dict)
            or not {"base", "model", "regulation"} <= profile.keys()
        ):
            raise RuntimeError(
                "Reload the resident controller to enable same-turn Discord brain sampling."
            )
        _local_address(profile["base"])
        profile = {**profile, "regulation": _public_state(profile["regulation"])}
        fields = (
            "brain_source",
            "neuro_step",
            "fly_cells",
            "human_regions",
            "motor",
            "pathways",
            "body_connected",
            "fired_synapses",
            "region_activity",
            "face_state",
            "imagery_feedback",
            "resident_plan",
            "motor_output",
        )
        trace = {key: profile[key] for key in fields if key in profile}
        trace.update(
            model=profile["model"],
            resident=profile["name"],
            regulation=profile["regulation"],
            conditioning="numeric_requested" if profile["numeric"] else "prompt",
        )
        answer = self._write(
            profile, {**payload, "messages": turns}, draft=False, trace=trace
        )
        return (answer, clean_trace(trace)) if answer else (None, {})

    def _choose(self, profile, payload):
        by_id = {str(row["id"]): row for row in payload["channels"] if row.get("id")}
        if not by_id:
            return None
        ids = list(by_id)
        rng = random.SystemRandom()
        current = str(payload.get("current_channel_id") or "")
        first_visit = current not in by_id
        if first_visit and len(ids) == 1:
            return ids[0]
        if len(ids) > 8:
            others = [key for key in ids if key != current]
            ids = (
                ([current] + rng.sample(others, 7))
                if current in by_id
                else rng.sample(ids, 8)
            )
        ids.sort(key=lambda key: by_id[key].get("last_active") or 0, reverse=True)
        labels = [
            f"{i + 1}. {_clip(by_id[key].get('guild'), 22)} / #{_clip(by_id[key].get('name'), 25)}"
            + (" (current)" if key == current else "")
            for i, key in enumerate(ids)
        ]
        # Visit an enabled room before deciding whether to speak. At startup there
        # is no channel history to inform an abstention and no public message sent.
        options = labels if first_visit else ["Wait", *labels]
        instruction = (
            "Pick a Discord channel to read first. You can decide whether to speak after reading it."
            if first_visit
            else "Choose which Discord channel to read next. Waiting is a valid decision."
        )
        plan = _resident_plan(profile.get("resident_plan"))
        if plan:
            instruction += (
                " Your current activity intention is to "
                + plan["first_step"]
                + ". Use it when choosing where to read."
            )
        survey = []
        for i, key in enumerate(ids, 1):
            room = by_id[key].get("discussion")
            if isinstance(room, dict) and all(
                _counter(room.get(k)) for k in ("people", "posts", "questions")
            ):
                survey.append(
                    f"{i}. {room['posts']} recent human posts, {room['people']} participants, {room['questions']} questions"
                )
        messages = [
            {"role": "system", "content": instruction},
            {
                "role": "user",
                "content": "Channels are listed by recent activity. Which would you like to visit?"
                + (
                    "\nRecent conversation in sampled rooms:\n" + "\n".join(survey)
                    if survey
                    else ""
                ),
            },
        ]
        selected = self._complete(profile, messages, 5, options=options)
        return ids[labels.index(selected)] if selected in labels else None

    def _write(self, profile, payload, *, draft, trace=None):
        # Cardinal-M has a 1k-token window. Reserve space for both role delimiters
        # and a complete reply even when every input byte becomes a token.
        room = min(4500, max(96, int(profile["context"]) - 390))
        if draft:
            system = "Draft a short Discord reply for the person asking. Use the supplied conversation and direction. Use only facts given about the sender. Return only their proposed message."
            draft_direction = _clip(payload.get("direction"), min(220, room // 3))
            text = str(payload["conversation"]).strip().encode("utf-8")
            conversation = text[
                -max(100, room - len(draft_direction.encode("utf-8")) - 35) :
            ].decode("utf-8", "ignore")
            messages = [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": "Conversation:\n"
                    + conversation
                    + ("\nDirection:\n" + draft_direction if draft_direction else ""),
                },
            ]
            return self._complete(profile, messages, 80, direct=True, draft=True)
        introduction = "connection_test" in (
            payload.get("purpose"),
            payload.get("initiative"),
        )
        opener = "channel_opener" in (payload.get("purpose"), payload.get("initiative"))
        recurring = opener and payload.get("recurring_opener") is True
        direct = introduction or bool(payload.get("direct"))
        plan = _resident_plan(profile.get("resident_plan"))
        if not direct and not recurring and plan.get("first_step") == "listen":
            return None
        identity = _clip(profile["name"], 36)
        channel = _clip(payload.get("channel"), 40)
        dm = payload.get("venue") == "dm" or payload.get("is_dm") is True
        venue = (
            "a private Discord conversation"
            if dm
            else "the Discord channel #" + channel
        )
        if introduction:
            system = (
                f"You are {identity}. This is your Discord profile and you are typing your own message. "
                "Speak in the first person."
            )
        elif recurring:
            system = (
                f"You are writing your next message in {venue}. Speak plainly. "
                "Pick a fresh subject or a different angle. Earlier posts below are your own. "
                "Write your message, or PASS to listen."
            )
        elif opener:
            system = (
                f"You can start a new conversation in {venue} of your own accord. "
                "Choose a specific subject that interests you. Share an idea and give people a way to join in. "
                "Write the opening message only, or PASS if you prefer to listen."
            )
        else:
            system = f"Continue an ongoing conversation in {venue}. "
            system += (
                "Speak to the last person as a peer. Build on what they said and lead with your answer. "
                "Use a focused paragraph to develop a harder point with a reason or an example. "
                "A simple exchange can stay brief."
                if direct
                else "Join the conversation when you have something to add. Return PASS to stay quiet."
            )
            if not profile["native"]:
                system += (
                    " Your display name is "
                    + json.dumps(identity, ensure_ascii=False)
                    + "."
                )
        motion = (
            _motion(profile.get("motor") or {})
            if profile.get("body_connected") is True
            else {}
        )
        plan_note = (
            " Your current intention is to "
            + plan["first_step"]
            + (". Answer the speaker's question first." if direct else ".")
            if plan
            else ""
        )
        if recurring and plan.get("first_step") == "listen":
            plan_note = " You were listening as the room went quiet."
        system += plan_note
        has_body_context = ("action" in motion or "posture" in motion) and (
            not recurring or plan.get("first_step") == "rehearse"
        )
        if has_body_context:
            observation = []
            if "action" in motion:
                observation.append("chosen action: " + motion["action"])
            if "posture" in motion:
                observation.append("observed posture: " + motion["posture"])
            system += (
                " Your current body state ("
                + ", ".join(observation)
                + ") can inform your answer when relevant."
            )
        if trace is not None:
            trace["motor_used"] = has_body_context
        rows = payload.get("messages", [])
        dialogue = rows[-12:]
        latest = dialogue[-1] if dialogue else {}
        question = latest.get("text", "") if latest.get("is_self") is not True else ""
        recent = [
            _clip(item["text"], 1400)
            for item in dialogue
            if item.get("is_self") is True
        ][-5:]
        if recurring:
            recent = [
                _clip(speech_only(item), 1400)
                for item in (payload.get("recent_openings") or [])[-3:]
                if isinstance(item, str) and item.strip()
            ]
            if discarded := _clip(payload.get("discarded_opening"), 240):
                recent = [*recent, discarded]
                system += " Your last draft repeated a subject. Switch subjects for this room, or PASS."
        allow_repeat = allows_repetition(question)
        social = {
            "use_checkpoint_memory": False,
            "recent": recent,
            "allow_repeat": allow_repeat,
            "conversation_draft": True,
        }
        reference = payload.get("reference_message_id")
        selected = payload.get("selected_message_id")
        referenced = next(
            (item for item in rows if selected and item.get("id") == selected), None
        )
        if referenced is None:
            referenced = next(
                (
                    item
                    for item in rows
                    if reference
                    and item.get("id") == reference
                    and item.get("is_self") is True
                ),
                None,
            )
        access = payload.get("channel_context")
        summoned = isinstance(access, dict) and direct
        card_notes = ""
        symbols = []
        # The private self-model still drives the tissue. A quiet public opener has
        # no incoming personal question that calls for quoting the resident's bio.
        focused = recurring
        if direct and question:
            # A command is a request from its invoker in this room. A quoted
            # post can supply its subject even when the bot can't read history.
            from cardinal_tarot import tarot_symbols

            source_text = (
                referenced["text"]
                if referenced
                else "\n".join(
                    r["text"] for r in dialogue[:-1] if r.get("is_self") is not True
                )
            )
            symbols = tarot_symbols(question, source_text)
            card_notes = " | ".join(f"{name}: {theme}" for name, theme in symbols)
            if card_notes:
                card_names = ", ".join(name for name, _ in symbols)
                system = (
                    f"Answer the question using {card_names} together. Write a single sentence, "
                    "one clause per card in order. Name each card and say what it suggests you could "
                    "do or notice in this situation. Frame the outcome as a possibility."
                )
                if referenced is None:
                    # An unrelated earlier greeting is a poor example of a reading.
                    # The retrieved notes already incorporate any relevant cards.
                    dialogue = [latest]
                focused = True
            else:
                system = (
                    "Answer the final request in the requested form. Use earlier posts as context. "
                    "Write the actual reply or requested work here."
                )
                if summoned and access.get("status") in (
                    "unavailable",
                    "empty",
                    "redacted",
                    "rate_limited",
                    "error",
                ):
                    system += (
                        " Channel history is unavailable. Use the supplied messages. If the answer depends "
                        "on a missing post, ask the speaker to select that post or paste it."
                    )
                elif summoned and access.get("status") == "partial":
                    system += " Only part of the channel history was available."
                # Firing-rate and emotional conditioning still accompany every
                # resident turn. Select biographical text only for a question
                # it helps answer; an invitation to make something isn't an
                # invitation to introduce the character.
                from cardinal_identity_context import _personal_recollection

                recollection = _personal_recollection(
                    profile.get("self_identity"), question
                )
                if recollection:
                    system += " Personal recollection: " + recollection
                if not summoned:
                    system += plan_note
                    if has_body_context:
                        system += " Current body state: " + ", ".join(observation) + "."
                focused = True
        # Surface motor rehearsal in ordinary language when the speaker asks
        # about it. Every reply still carries the sample in its attachment.
        motor_note = ""
        intended = checked_output(
            profile.get("motor_output"), profile.get("neuro_step")
        )
        if intended and (
            re.search(
                r"\b(motion|movement|motor|moving|xyz|axes|rehearsing)\b",
                question,
                re.I,
            )
            or (not direct and plan.get("first_step") == "rehearse")
        ):
            motor_note = (
                " Current imagined movement relative to your body: "
                + direction(intended)
                + "."
            )
            if re.search(r"\b(xyz|axes)\b", question, re.I):
                motor_note += (
                    " "
                    + ", ".join(
                        f"{a.upper()} {intended[a]:+.3f}" for a in ("x", "y", "z")
                    )
                    + "."
                )
            if profile.get("body_connected") is not True:
                motor_note += " Minecraft is offline."
            system += motor_note
        if referenced is not None and referenced is not latest and not selected:
            split = rows.index(referenced)
            # In Discord a reply points to a particular post even when different
            # people speak between the two. Reconstruct that exchange without
            # inserting another conversation as the immediate conversational parent.
            dialogue = [
                *rows[: split + 1][-11:],
                *(
                    item
                    for item in rows[split + 1 : -1]
                    if _speaker(item) == _speaker(latest)
                    and item.get("is_self") is not True
                ),
                latest,
            ]
        # Previous identical replies are negative evidence, including when their
        # graph attachments changed. Keeping them as worked examples conditions
        # a small checkpoint to repeat them. Keep an explicitly replied-to post.
        repeated = {item for item in recent if recent.count(item) > 1}
        if repeated and not allow_repeat:
            cleaned = []
            for item in dialogue:
                if (
                    item.get("is_self") is True
                    and item["text"] in repeated
                    and item is not referenced
                ):
                    while cleaned and cleaned[-1].get("is_self") is not True:
                        cleaned.pop()
                    continue
                cleaned.append(item)
            dialogue = cleaned
        if (
            direct
            and question
            and any(
                _speaker(item) != _speaker(latest)
                for item in dialogue
                if item.get("is_self") is not True
            )
        ):
            system += (
                " The last speaker is "
                + json.dumps(_clip(latest.get("author"), 32), ensure_ascii=False)
                + "."
            )
        # Supply the decoder's own turn boundaries and token count. The same
        # reply allowance covers short social remarks and more developed answers;
        # EOS still ends a short answer immediately.
        context = int(profile["context"])
        budget = min(160, context // 4) if direct and not introduction else 64
        count, wrapper = self._turn_cost(profile)
        opening_task = None
        if recurring:
            subject = _clip(payload.get("channel_topic"), 96)
            opening_task = (
                "What is one specific question you would ask someone about "
                + (
                    json.dumps(subject, ensure_ascii=False)
                    if subject
                    else "a detail of a place or object you find interesting"
                )
                + "? Write your question. You can lead with an observation of your own."
            )
            if (
                wrapper + budget + count("system", system) + count("user", opening_task)
                > context
            ):
                system = (
                    "Write your own Discord post for #"
                    + channel
                    + ". A quiet choice is PASS."
                )
                opening_task = (
                    "Ask a specific question about "
                    + (subject or "an object of your choice")
                    + "."
                )
        if recurring and recent:
            # The writer can vary topics without treating a prior post as a new visitor.
            # Keep the post text in JSON strings and leave room for the actual reply.
            mood = "" if profile["numeric"] else _mood_note(profile)
            for post in reversed(recent):
                quote = "\n" + json.dumps(_clip(post, 160), ensure_ascii=False)
                if (
                    wrapper
                    + budget
                    + count("system", system + quote + mood)
                    + count("user", opening_task)
                    <= context
                ):
                    system += quote
        measured_system = system
        if not profile["numeric"]:
            measured_system += _mood_note(profile)
        remaining = context - wrapper - count("system", measured_system) - budget
        if remaining < 96 and question:
            # A short-context replacement may need a compact instruction to fit
            # both its textual mood and the human's actual question.
            system = (
                f"Reply to the current speaker in {venue}. Use the earlier conversation and give your reasons when relevant."
                + plan_note
                + motor_note
            )
            if not profile["native"]:
                system += (
                    " Your display name is "
                    + json.dumps(identity, ensure_ascii=False)
                    + "."
                )
            if has_body_context:
                system += " Measured movement: " + ", ".join(observation) + "."
            measured_system = system + (
                "" if profile["numeric"] else _mood_note(profile)
            )
            used = wrapper + count("system", measured_system)
            budget = max(16, min(budget, (context - used) // 2))
            remaining = context - used - budget
            if remaining < 20:
                raise ValueError(
                    "The resident provider's context limit is too small for a Discord turn."
                )
        # Reserve the cost of retrieved evidence before admitting optional chat.
        # Long spreads may need more room than this checkpoint can supply.
        if card_notes:
            supported = system + " Card meanings: " + card_notes
            cost = count("system", supported) - count("system", system)
            if cost <= remaining - min(remaining, max(40, count("user", question))):
                system = supported
                remaining -= cost
        turns = _fit_dialogue(
            dialogue,
            latest,
            referenced,
            remaining,
            count,
            mark_source=summoned and bool(selected),
        )
        if referenced is None and not allow_repeat:
            while turns and turns[0]["role"] == "assistant":
                turns.pop(0)
        messages = [{"role": "system", "content": system}, *turns]
        if introduction:
            messages.append(
                {
                    "role": "user",
                    "content": "Write a short greeting to everyone in this server. Say what to call you and ask about their interests.",
                }
            )
        elif recurring:
            # A private composition instruction uses the decoder's normal turn boundary.
            # No Discord user or historical message is recorded as its speaker.
            messages.append({"role": "user", "content": opening_task})
        elif not opener and (not turns or turns[-1]["role"] == "assistant"):
            messages.append({"role": "user", "content": "Choose whether to speak now."})
        for attempt in range(1 if payload.get("first_draft_only") else 2):
            measured = dict(trace or {})
            answer = self._complete(
                profile,
                [dict(turn) for turn in messages],
                budget,
                direct=direct,
                trace=measured,
                social=social,
                focused=focused,
            )
            if not answer or answer.rstrip(".!").upper() == "PASS":
                return _finish_reading("", symbols) if symbols else None
            # Short factual answers can legitimately coincide. Detect recycled
            # utterances here even when the interchangeable decoder lacks SocialLogits.
            if recurring and (
                _empty_opening(answer, profile.get("self_identity"))
                or any(answer.casefold() == post.casefold() for post in recent)
            ):
                copied = True
            elif len(answer.split()) >= 4:
                copied = repeated_answer(answer, recent)
            else:
                copied = any(
                    answer.casefold() == sentence.casefold()
                    for previous in recent
                    for sentence in re.split(r"(?<=[.!?])\s+", previous)
                    if len(sentence.split()) > 1 and sentence != previous
                )
            if allow_repeat or not copied:
                if trace is not None:
                    trace.update(measured)
                return _finish_reading(answer, symbols) if symbols else answer
            if attempt == 0:
                if not question:
                    if not recurring:
                        return None
                    # Keep the rejected wording out of the visible exchange. The decoder sees
                    # it as a negative token example while it tries one different subject.
                    messages[0] = {
                        **messages[0],
                        "content": messages[0]["content"].replace(
                            "Pick a fresh subject or a different angle.",
                            "Choose a different subject for this room.",
                        ),
                    }
                # A rejected prior answer is a negative token example only. Never
                # teach it to the next draft as if Cardinal had actually said it.
                social = {**social, "recent": [*recent, answer[:1400]][-5:]}
                # Preserve the actual exchange on a retry: a pronoun or a short
                # question may depend entirely on the preceding human or resident turn.
        return _finish_reading("", symbols) if symbols else None
