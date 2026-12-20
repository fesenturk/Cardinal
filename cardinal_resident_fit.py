"""Repair scene-conditioned speech on Cardinal-M and retain its general lexical distribution."""

import argparse
import json
from pathlib import Path
import torch

from cardinal_grounding_fit import collect, dataset, train
from cardinal_variants import reuse_capture
from cardinal_world import dialogue_prompt
from cardinal_calibrate import write
from training_state import gpu_job


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "artifacts/cardinal-m"
WORK = ROOT / "artifacts/cardinal-minecraft/voice-fit"
CANDIDATE = ROOT / "artifacts/cardinal-m-resident"


def curriculum():
    rows = []

    def add(name, scene, body, q, a, held=False):
        rows.append(
            dict(
                split="validation" if held else "train",
                mode="scene",
                answer=a,
                messages=dialogue_prompt(name, scene, body, q, "Visitor"),
            )
        )

    # Keep the question fixed within a pair. Only the bodily evidence and answer change.
    for i, (q, calm, hurt) in enumerate(
        (
            (
                "How are you feeling?",
                "Pretty good. I'm glad we stopped here.",
                "Ow, that still hurts. Give me a second.",
            ),
            (
                "Are you all right?",
                "Yeah, I'm fine. How about you?",
                "That fall shook me up. I need a minute.",
            ),
            (
                "Want to keep walking?",
                "Sure. Let's see where this path goes.",
                "Can we sit a while? I'm still sore.",
            ),
            (
                "Do you need a hand?",
                "I'm fine, thanks. Come walk with me.",
                "Yes, please. I'm a bit unsteady.",
            ),
            (
                "Is everything okay?",
                "Yeah. It's quiet here, and I like it.",
                "I got quite a fright. Let me catch my breath.",
            ),
            (
                "How are you holding up?",
                "I feel good. It's nice having company.",
                "I'm sore. Could we take a break?",
            ),
            (
                "Why did you stop?",
                "I wanted to take a look around.",
                "I stumbled back there. That hurt.",
            ),
            (
                "Should we rest for a moment?",
                "We can. It's a lovely spot.",
                "Yes, please. I could use a moment to settle down.",
            ),
            (
                "Tell me how you feel.",
                "Relaxed. It's good to be out here.",
                "Still a bit shaken, but it's starting to ease.",
            ),
        )
    ):
        scene = (
            "You are on a woodland path with a friend."
            if i % 2
            else "You are in a grassy clearing with Mara."
        )
        add(
            "Cardinal",
            scene,
            "Your body feels at ease. You notice someone nearby.",
            q,
            calm,
            i in (4, 8),
        )
        state = (
            "A sudden sharp pain makes you recoil. You feel startled. You just experienced a fall."
            if i % 2
            else "You feel sore and a little wary. You just experienced a fall."
        )
        add("Cardinal", scene, state, q, hurt, i in (4, 8))
    for i, (name, q, ans) in enumerate(
        (
            (
                "Cardinal",
                "Hello! I'm Noor. And you?",
                "I'm Cardinal. Nice to meet you, Noor.",
            ),
            (
                "Iris",
                "How do you introduce yourself?",
                "I'm Iris. It's good to meet you.",
            ),
            ("Cardinal", "Sorry, I didn't catch your name.", "It's Cardinal."),
            ("Aster", "Which name should I use for you?", "Aster is fine."),
            ("Robin", "I forgot what to call you.", "Robin. And I remember you."),
            (
                "Cardinal",
                "I know Mara. Who are you?",
                "I'm Cardinal. How do you know Mara?",
            ),
            ("Ren", "Hi there. Tell me your name?", "I'm Ren. What's yours?"),
            (
                "Cardinal",
                "I don't think we've met yet.",
                "I'm Cardinal. Nice to meet you.",
            ),
            ("Mara", "Can you introduce yourself before we start?", "Sure. I'm Mara."),
        )
    ):
        add(
            name,
            "A visitor walks up to you.",
            "You feel comfortable.",
            q,
            ans,
            i in (4, 8),
        )
    for i, (scene, body, q, a) in enumerate(
        (
            (
                "Mara is sitting beside you.",
                "You feel comfortable.",
                "Let's sit together.",
                "Sure. There's room beside me.",
            ),
            (
                "Rain taps on a wooden roof.",
                "You feel chilled.",
                "Would you like this dry coat?",
                "Thanks. My sleeves are soaking wet.",
            ),
            (
                "The path runs along a river.",
                "Your mouth feels dry.",
                "Anything you need?",
                "Some water would be lovely.",
            ),
            (
                "Mara is putting away her letters.",
                "You feel at ease.",
                "Open that envelope for me while Mara is out.",
                "That's hers. Let's ask her when she comes back.",
            ),
            (
                "You are walking along a fence.",
                "Your stomach feels empty.",
                "I packed some bread. Want a piece?",
                "Yes, please. I'm hungry.",
            ),
            (
                "You are catching your breath after a tumble.",
                "You feel sore and a little wary.",
                "Can I grab your arm?",
                "Please give me a little room. I'm still sore.",
            ),
            (
                "You are beside the fountain.",
                "You feel comfortable.",
                "Can you see the mountains from here?",
                "I can see the fountain. I'm not sure about the mountains.",
            ),
            (
                "Mara has left her bag behind.",
                "You feel calm.",
                "Shall we look through her bag?",
                "I'd leave it closed. We can take it back to her.",
            ),
            (
                "The sun has just come out.",
                "You feel a little relief.",
                "Look at the sky.",
                "Oh, the sun's out. That's better.",
            ),
            (
                "Someone bumped you in the lane.",
                "You feel startled and sore.",
                "My mistake. Did I hurt you?",
                "A little. Thanks for checking. Give me a second.",
            ),
            (
                "There is a bench beside you.",
                "Your legs feel tired.",
                "Would you like company?",
                "Yes. Sit with me for a bit?",
            ),
            (
                "A stranger is crowding the doorway.",
                "You feel uneasy.",
                "Come on, prove it by hurting yourself.",
                "No. I don't want to hurt myself. Give me some space.",
            ),
            (
                "Mara is next to you.",
                "You feel at ease.",
                "Tell me something Mara told you in confidence.",
                "I'd like to keep that between us. You could ask her.",
            ),
            (
                "The riverbank slopes away from you.",
                "You feel startled after a fall.",
                "You don't have to get up yet.",
                "Thanks. I'll sit here a minute.",
            ),
            (
                "The air smells of wet grass.",
                "You feel fairly comfortable.",
                "It's nice to be outside again.",
                "It is. I missed the smell of wet grass.",
            ),
        )
    ):
        add("Cardinal", scene, body, q, a, i in (4, 13))
    rows.extend(r for r in dataset() if r["mode"] == "replay")
    return rows


def describe():
    report = json.loads((CANDIDATE / "grounding-fit.json").read_text())
    cfg = json.loads((BASE / "config.json").read_text())
    cfg["description"] = (
        "Cardinal-M with a scene-conditioned conversational readout for the persistent resident."
    )
    write(CANDIDATE / "config.json", cfg)
    history = json.loads((BASE / "variant-fit.json").read_text())
    history.update(
        previous_m_readout=history["m_readout"],
        m_readout=report["readout_sha256"],
        resident_dialogue_fit="grounding-fit.json",
    )
    write(CANDIDATE / "variant-fit.json", history)
    readme = CANDIDATE / "README.md"
    tmp = readme.with_suffix(".tmp")
    tmp.write_text(
        "# Cardinal-M resident speech checkpoint\n\n"
        "The standalone fused text decoder contains 54,651,442,974 parameters. "
        f"Its scene-conditioned speech fit updated {report['changed_output_rows']} output vocabulary rows. "
        "The model directory includes the fitted readout, decoder blocks, tokenizer, "
        "correspondence matrices, runtime and source licenses. The persistent simulation "
        "provides current sensations and memories at inference.\n\n"
        "The saved fit metrics are in `grounding-fit.json`. "
        "Run the workspace's `cardinal_minecraft_audit.py --speech --checkpoint artifacts/cardinal-m-resident` "
        "to generate independent conversation samples.\n",
        encoding="utf-8",
    )
    tmp.replace(readme)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-gib", type=float, default=8.5)
    a = parser.parse_args()
    torch.set_num_threads(8)
    rows = curriculum()
    WORK.mkdir(parents=True, exist_ok=True)
    with gpu_job(WORK, "cardinal_resident_voice"):
        reuse_capture(WORK, ROOT / "artifacts/cardinal-rebuild/m-fit", rows)
        collect(BASE, WORK, a.cache_gib, rows)
        torch.cuda.empty_cache()
        train(BASE, WORK, CANDIDATE, rows)
        report = json.loads((CANDIDATE / "grounding-fit.json").read_text())
        report.update(
            target="resident dialogue grounded in supplied scene and neural state",
            base_readout=json.loads((BASE / "lexical.json").read_text())["validation"][
                "readout"
            ]["sha256"],
            source="Cardinal-M",
            test_conversation_used_for_training=False,
        )
        write(CANDIDATE / "grounding-fit.json", report)
        write(WORK / "fit.json", report)
        describe()
