"""Time two visible words from real, private, streaming Minecraft dialogue contexts."""

import json
from pathlib import Path
import re
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_shared_speech import shared_reply
from cardinal_regulation import regulating
from cardinal_world import chat_length, checkpoint_request, INFERENCE_WORKLOAD


def run(label="hybrid-turns", game_replies=False, *, cases=None):
    from torch import set_num_threads

    set_num_threads(2)
    with urlopen("http://127.0.0.1:8084/state", timeout=5) as response:
        live_frame = json.load(response)["minecraft"]["frame"]
        measured = live_frame.get("neuro", {})
    # Each trial has its own private scoped conversation. No game messages are transmitted.
    frame = dict(
        neuro={"regulation": measured["regulation"]},
        day=True,
        underfoot="birch_planks",
        place="the hall",
    )
    if cases is None:
        cases = [
            ("Would you take a quiet trail or a busy street?", []),
            (
                "What was my boat called?",
                [
                    ("I named the boat Copper Finch.", "I like that name."),
                    ("Is it getting late?", "The sun is still up."),
                    ("How are you?", "I'm doing fine."),
                ],
            ),
            ("Where would you plant a small garden?", []),
            (
                "Why did I leave early?",
                [
                    (
                        "I left because the drums hurt my ears.",
                        "That sounds uncomfortable.",
                    )
                ],
            ),
            ("Which would you rather learn, carving or baking?", []),
            ("What should I bring for a picnic?", []),
            (
                "Who mended my coat?",
                [
                    ("Tavi sewed my sleeve back on.", "That was kind of Tavi."),
                    ("I'm heading out.", "Take care."),
                    ("The sky looks grey today.", "It does."),
                ],
            ),
            ("Do you enjoy the sound of rain?", []),
            (
                "What color was the ribbon?",
                [("I chose a yellow ribbon for the gate.", "It should stand out.")],
            ),
            ("What are you looking forward to this evening?", []),
        ]
    rows = []
    start = time.perf_counter()
    token = INFERENCE_WORKLOAD.set("interactive")
    try:
        for i, (question, history) in enumerate(cases):
            if not game_replies and time.perf_counter() - start > 160:
                break
            line_at = time.perf_counter()
            frame["tick"] = 503 + i
            words = ""
            first = None
            two = None
            timings = None
            error = None
            try:
                if game_replies:
                    from cardinal_world import Resident, cardinal_stream, expect_player
                    from cardinal_dialogue import (
                        speech_context,
                        conversational_context,
                        free_speech,
                    )
                    from cardinal_preferences import direct_choice, prior_choice

                    expect_player()
                    resident = Resident()
                    game = dict(live_frame, tick=live_frame["tick"] + i)
                    choice = prior_choice(direct_choice(question), history)
                    messages, settings = speech_context(
                        resident,
                        game,
                        question,
                        "Oriole",
                        chat_length,
                        preference_turn=bool(choice),
                        scoped_history=history,
                    )
                    if choice:
                        settings.update(
                            choice=choice,
                            choice_listener="Oriole",
                            choice_measure=chat_length,
                            choice_limit=1024,
                        )
                        from cardinal_shared_speech import roleplay_convention

                        if convention := roleplay_convention(game):
                            settings["choice_setting"] = convention
                    else:
                        messages = conversational_context(
                            messages,
                            settings,
                            game,
                            "Oriole",
                            "Cardinal",
                            question,
                            history=history,
                        )
                    settings.setdefault("use_checkpoint_memory", True)

                    def visible(text):
                        nonlocal first, two
                        elapsed = time.perf_counter() - line_at
                        if first is None and text.strip():
                            first = elapsed
                        if (
                            two is None
                            and len(re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text)) >= 2
                        ):
                            two = elapsed

                    with regulating(game):
                        words = "".join(
                            free_speech(
                                cardinal_stream,
                                messages,
                                32,
                                settings,
                                on_preview=visible,
                                choose=lambda m, opts: "".join(
                                    cardinal_stream(m, 1, opts)
                                ).strip(),
                            )
                        )
                    visible(words)
                    timings = dict(
                        choice=(settings.get("choice_receipt") or {}).get("method"),
                        recall=settings.get("recall_rendering"),
                        attention=settings.get("turn_focus"),
                    )
                else:
                    words, first, two, timings = raw_turn(
                        question, history, frame, line_at, i
                    )
            except (OSError, ValueError) as exc:
                error = str(exc)
            rows.append(
                dict(
                    question=question,
                    first_text_s=round(first, 3) if first is not None else None,
                    two_words_s=round(two, 3) if two is not None else None,
                    draft=words,
                    total_s=round(time.perf_counter() - line_at, 3),
                    timings=timings,
                    error=error,
                )
            )
            print(f"{len(rows)}: {two and round(two, 2)}s", flush=True)
    finally:
        INFERENCE_WORKLOAD.reset(token)
    method = (
        "Full mansion speech renderer, live physiology, private visitor history, two-word preview and complete replies"
        if game_replies
        else "Private Minecraft chat contexts, active resident physiology, native streaming checkpoint, no Paper/network delivery"
    )
    result = dict(
        method=method,
        planned=len(cases),
        measured=len(rows),
        within_five_seconds=sum(
            r["two_words_s"] is not None and r["two_words_s"] <= 5 for r in rows
        ),
        two_words_or_finished_short_reply_within_five_seconds=sum(
            (r["two_words_s"] is not None and r["two_words_s"] <= 5)
            or (bool(r["draft"]) and not r["error"] and r["total_s"] <= 5)
            for r in rows
        ),
        first_visible_within_five_seconds=sum(
            r["first_text_s"] is not None and r["first_text_s"] <= 5 for r in rows
        ),
        turns=rows,
    )
    path = ROOT / "artifacts/cardinal-performance" / (label + ".json")
    path.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k != "turns"}))


def raw_turn(question, history, frame, line_at, index):
    words = ""
    first = None
    two = None
    timings = None
    with regulating(frame):
        messages, settings = shared_reply(
            "Cardinal",
            "Oriole",
            question,
            frame,
            {"channel": "whisper"},
            history,
            "",
            {},
            chat_length,
            640,
        )
        request = checkpoint_request(
            messages, 24 if index < 2 else 8, True, social=settings
        )
        with urlopen(request, timeout=22) as response:
            for raw in response:
                if not raw.startswith(b"data:") or raw[5:].strip() == b"[DONE]":
                    continue
                packet = json.loads(raw[5:])
                if packet.get("error"):
                    raise ValueError(packet["error"])
                words += packet["choices"][0].get("delta", {}).get("content") or ""
                elapsed = time.perf_counter() - line_at
                if first is None and words.strip():
                    first = elapsed
                complete_words = re.findall(
                    r"(?<![\w'’])[^\W_]+(?:['’][^\W_]+)*(?=[^\w'’])", words
                )
                if two is None and len(complete_words) >= 2:
                    two = elapsed
                timings = packet.get("timings", timings)
    return words, first, two, timings


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--release", action="store_true")
    parser.add_argument(
        "--warm-start",
        action="store_true",
        help="Measure the deployed resident after its startup warmup.",
    )
    parser.add_argument(
        "--game-replies",
        action="store_true",
        help="Measure completed replies and previews through the in-game renderer.",
    )
    args = parser.parse_args()
    if args.game_replies:
        run("mansion-rendered-turns", True)
    elif args.warm_start:
        with urlopen("http://127.0.0.1:8083/health", timeout=5) as response:
            if json.load(response).get("resident_warmup", {}).get("phase") != "ready":
                raise SystemExit("Resident CUDA startup warmup has not finished")
        run("hybrid-turns-warm-start")
    else:
        run(
            "hybrid-turns-release"
            if args.release
            else "hybrid-turns-compact"
            if args.compact
            else "hybrid-turns"
        )
