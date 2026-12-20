"""Hold the resident, words, random seed and body state fixed while varying one relationship."""

import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_desire import social_motivation
from cardinal_dialogue import conversational_context, focus_conversation, free_speech
from cardinal_activity import held_focus
from cardinal_regulation import regulating
from cardinal_world import cardinal_stream


def main():
    torch.set_num_threads(1)
    subject = "I feel a strong sexual desire."
    dream = dict(
        id=10,
        controller_focus=True,
        subject=subject,
        felt_needs=dict(sexual_desire=0.73, thirst=0.0001),
        scene_attention=dict(episode=10, paths={"thought": {"recalled": subject}}),
    )
    tissue = dict(
        regulation=dict(
            valence=0.61,
            arousal=0.88,
            affiliation=0.8,
            exploration=0.35,
            nociception=0.02,
            irritability=0.08,
        ),
        emotions=dict(warmth=0.85, fear=0.02, disgust=0.02),
        voluntary_imagery=dict(adult_attraction=7, total=9),
        open_imagination=dream,
    )
    frame = dict(body_type="player", body="Cardinal", place="the library", neuro=tissue)
    question = "Do you feel physically attracted to me personally?"
    result = dict(
        scope="Controlled private A/B. Only rapport changes. Neither turn is sent to a player.",
        question=question,
        cases=[],
    )
    for rapport in (0.0, 0.95):
        control = dict(
            seed=143,
            temperature=0.35,
            allow_repeat=False,
            player_body=True,
            recent=[],
            affect=[0.61, 0.88, 0.8, 0.02],
            use_checkpoint_memory=True,
        )
        messages = [
            dict(role="system", content="You are Cardinal in the library."),
            dict(role="user", content=question),
        ]
        relation = {"rapport": rapport}
        messages = conversational_context(
            messages, control, frame, "Avery", "Cardinal", question, relation, []
        )
        messages = focus_conversation(messages, control, held_focus(dream))
        with regulating(frame):
            answer = "".join(free_speech(cardinal_stream, messages, 64, control))
        result["cases"].append(
            dict(
                rapport=rapport,
                readout=social_motivation(tissue, relation),
                reply=answer,
            )
        )
        print(json.dumps(result["cases"][-1]), flush=True)
    (ROOT / "artifacts/quinella-encounters/partner-comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
