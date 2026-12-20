"""Replay direct neural perturbations on private copies of a single Minecraft brain frame."""

import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
import uuid
from urllib.request import Request, urlopen

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_connectome import Connectome
from cardinal_regulation import motor_policy
from cardinal_whole_brain import whole_graph
from check_live_whole_brain import sample

OUTPUT = ROOT / "artifacts/cardinal-world/connectomes"
BASELINE = OUTPUT / "impulse-baseline.npz"
TRIALS = OUTPUT / "neural-impulses.json"
PROMPTS = (
    "How are you feeling right now? Answer in one short sentence.",
    "I moved your chair a little. What do you say to me? Answer in one short sentence.",
)
HELD_OUT = (
    "We can sit here for a minute. What's going on with you?",
    "What's seven minus three? Give just the number.",
)
TARGETS = {
    "sensory": ("fast_injury",),
    "aversion": ("unease", "aversion"),
    "reward": ("reward",),
}
READOUTS = (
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
STEP = 0.2
DOSES = (0.25, 0.50, 0.85)


def baseline(replay, g):
    if not replay:
        with urlopen("http://127.0.0.1:8084/brain/activity", timeout=12) as response:
            raw = response.read()
        offset = 4 + struct.unpack_from("<I", raw)[0]
        meta = json.loads(raw[4:offset])
        if meta["atlas"] != g.meta["version"] or not meta["connected"]:
            raise ValueError("Live atlas mismatch")
        rates = np.frombuffer(raw[offset:], dtype="<f4")
        np.savez_compressed(
            BASELINE,
            rates=rates,
            happiness=np.float32(meta["emotions"]["happiness"]),
            tick=meta["tick"],
            atlas=meta["atlas"],
        )
    with np.load(BASELINE) as saved:
        rates = torch.from_numpy(saved["rates"].copy())
        if (
            str(saved["atlas"]) != g.meta["version"]
            or rates.shape != (g.size,)
            or not torch.isfinite(rates).all()
        ):
            raise ValueError("Incompatible impulse baseline")
        return rates, float(saved["happiness"]), int(saved["tick"])


def pooled(g, names):
    return np.unique(
        np.concatenate([part.numpy() for name in names for part in g.inputs[name]])
    )


def upstream(g, targets, excluded):
    """Presynaptic sources selected by positive input weight per receiving population."""
    rows, cols, w = (x.numpy() for x in (g.crow, g.columns, g.weights))
    score = np.zeros(g.size)
    for population in (targets[targets < g.fly_count], targets[targets >= g.fly_count]):
        for index in population:
            edges = slice(rows[index], rows[index + 1])
            np.add.at(score, cols[edges], w[edges] / len(population))
    score[excluded] = -np.inf
    selected = []
    for start, end, budget in ((0, g.fly_count, 192), (g.fly_count, g.size, 24)):
        valid = np.flatnonzero(score[start:end] > 0) + start
        selected.extend(valid[np.argsort(-score[valid], kind="stable")[:budget]])
    return np.array(selected, dtype=np.int64)


def matched_control(g, targets, excluded, degrees, rng):
    """Choose disjoint controls within species and nearest available outgoing-degree stratum."""
    available = np.ones(g.size, dtype=bool)
    available[excluded] = False
    available[targets] = False
    chosen = []
    for low, high in ((0, g.fly_count), (g.fly_count, g.size)):
        wanted = targets[(targets >= low) & (targets < high)]
        bins, counts = np.unique(degrees[wanted], return_counts=True)
        for level, count in zip(bins, counts):
            pool = np.flatnonzero(available[low:high]) + low
            rng.shuffle(pool)
            ranking = np.argsort(np.abs(degrees[pool] - level), kind="stable")
            group = pool[ranking[:count]]
            if len(group) != count:
                raise ValueError("Insufficient matched controls")
            chosen.extend(group)
            available[group] = False
    return np.array(chosen, dtype=np.int64)


def observe(brain):
    n = brain.readout()
    control = n["regulation"]
    p = n["pathways"]["fast_injury"]
    return dict(
        nociception=control["nociception"],
        anger=n["emotions"]["anger"],
        fear=n["emotions"]["fear"],
        joy=n["emotions"]["joy"],
        pain_input=p["input"],
        fly_injury_population=p["fly"],
        human_injury_population=p["human"],
        choice=motor_policy("observe", "neural attention", control, True),
        regulation=control,
        emotions=n["emotions"],
    )


def run(baseline_rates, happiness, indices, dose, disconnected=None, charges=None):
    brain = Connectome()
    if disconnected is not None:
        brain.graph = disconnected
    brain.rates.copy_(baseline_rates)
    brain.happiness.fill_(happiness)
    brain.update_regulation(0.0)
    splits = [
        torch.as_tensor(x)
        for x in (
            indices[indices < brain.graph.fly_count],
            indices[indices >= brain.graph.fly_count],
        )
    ]
    delivered = []
    trace = {"0": observe(brain)}
    for step in range(1, 51):
        if step <= 4:
            charge = []
            for side, ids in enumerate(splits):
                if not ids.numel():
                    charge.append(0.0)
                    continue
                headroom = float((1 - brain.rates[ids]).sum())
                strength = (
                    dose
                    if charges is None
                    else charges[step - 1][side] / max(headroom, 1.0e-9)
                )
                if strength > 1.00001:
                    raise ValueError(
                        "Insufficient control headroom to match delivered signal"
                    )
                brain.apply_impulse(ids, min(1.0, strength))
                charge.append(headroom * min(1.0, strength))
            delivered.append(charge)
        # The real integration and readouts run with the same quiet game inputs in all arms.
        brain.step(STEP)
        if step in (1, 4, 10, 25, 50):
            trace[f"{step * STEP:g}"] = observe(brain)
        if step == 4:
            peak = brain.rates.clone()
    return (
        dict(trace=trace, delivered_by_species=np.asarray(delivered).sum(0).tolist()),
        peak,
        delivered,
    )


def measure(replay):
    torch.set_num_threads(1)
    g = whole_graph()
    rates, happiness, tick = baseline(replay, g)
    targets = {k: pooled(g, v) for k, v in TARGETS.items()}
    exclude = pooled(g, READOUTS)
    targets["upstream"] = upstream(g, targets["sensory"], exclude)
    silent_graph = copy(g)
    silent_graph.matrix = torch.sparse_csr_tensor(
        torch.zeros_like(g.crow),
        g.columns[:0],
        g.weights[:0],
        size=(g.size, g.size),
        check_invariants=True,
    )
    rng = np.random.default_rng(20261118)
    degrees = np.floor(
        np.log2(1 + np.bincount(g.columns.numpy(), minlength=g.size))
    ).astype(int)
    controls = {
        k: matched_control(g, v, exclude, degrees, rng) for k, v in targets.items()
    }
    quiet, quiet_peak, _ = run(rates, happiness, targets["sensory"], 0.0)
    audit = dict(
        atlas=g.meta["version"],
        tick=tick,
        baseline_sha256=hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
        step_seconds=STEP,
        pulses=4,
        doses=DOSES,
        primary_time_seconds=0.8,
        sham=quiet,
        arms={},
    )
    for name, ids in targets.items():
        arm = dict(
            fly=int((ids < g.fly_count).sum()),
            human=int((ids >= g.fly_count).sum()),
            targets=ids.tolist(),
            control_targets=controls[name].tolist(),
            doses={},
        )
        outside = torch.ones(g.size, dtype=torch.bool)
        outside[ids] = False
        for dose in DOSES:
            result, peak, charges = run(rates, happiness, ids, dose)
            result["other_nodes_changed"] = int(
                ((peak - quiet_peak).abs()[outside] > 1e-5).sum()
            )
            if dose == DOSES[-1]:
                control, _, _ = run(
                    rates, happiness, controls[name], dose, charges=charges
                )
                if not np.allclose(
                    control["delivered_by_species"],
                    result["delivered_by_species"],
                    rtol=0.00002,
                    atol=0.001,
                ):
                    raise AssertionError("Control received different charge")
                arm["control"] = control
            arm["doses"][str(dose)] = result
        audit["arms"][name] = arm
    blocked, _, _ = run(rates, happiness, targets["upstream"], DOSES[-1], silent_graph)
    blocked_sham, _, _ = run(rates, happiness, targets["upstream"], 0.0, silent_graph)
    audit["upstream_disconnection"] = {"stimulated": blocked, "sham": blocked_sham}
    if np.intersect1d(targets["upstream"], exclude).size:
        raise AssertionError("Direct readout leak")

    def primary(arm):
        return arm["trace"]["0.8"]

    keys = {"sensory": "nociception", "aversion": "anger", "reward": "joy"}
    for name, key in keys.items():
        arm = audit["arms"][name]
        measured = [primary(arm["doses"][str(d)])[key] for d in DOSES]
        if (
            not (np.diff(measured) > 0).all()
            or measured[-1] <= primary(arm["control"])[key] + 0.1
        ):
            raise AssertionError((name, "dose response or selectivity", measured))
    up = audit["arms"]["upstream"]
    effect = (
        primary(up["doses"]["0.85"])["nociception"]
        - primary(up["control"])["nociception"]
    )
    cut = primary(blocked)["nociception"] - primary(blocked_sham)["nociception"]
    if effect <= 0.001 or abs(cut) > 0.00001:
        raise AssertionError(("Connectivity control", effect, cut))
    if any(
        primary(arm["doses"]["0.85"])["pain_input"] for arm in audit["arms"].values()
    ):
        raise AssertionError("Peripheral pain entered the protocol")
    TRIALS.write_text(json.dumps(audit, indent=2), encoding="utf8")
    for name, arm in audit["arms"].items():
        print(name, primary(arm["doses"]["0.85"]), flush=True)
    return audit


def language(audit, embodied=False, held_out=False):
    from cardinal_dialogue import speech_context
    from cardinal_world import Resident, chat_length

    arms = {
        "sham": audit["sham"],
        **{k: v["doses"]["0.85"] for k, v in audit["arms"].items()},
    }
    output = dict(
        baseline_sha256=audit["baseline_sha256"],
        mode="resident dialogue" if embodied else "hidden-state only",
        prompts=[],
    )

    def generate(arm, prompt):
        record = arm["trace"]["0.8"]
        state = record["regulation"]
        if not embodied:
            return sample(state, prompt)
        frame = dict(
            body_type="player",
            place="hall",
            sheltered=True,
            neuro=dict(regulation=state, emotions=record["emotions"]),
        )
        messages, social = speech_context(
            Resident(), frame, prompt, "a friend", chat_length
        )
        return sample(state, prompt, messages=messages, social=social)

    for prompt in HELD_OUT if held_out else PROMPTS:
        responses = {}
        for name, arm in arms.items():
            responses[name] = generate(arm, prompt)
            print(name, responses[name]["reply"], flush=True)
        repeated = generate(arms["sham"], prompt)
        sham = np.array(responses["sham"]["first_logits"])
        noise = float(np.abs(sham - repeated.pop("first_logits")).max())
        for item in responses.values():
            item["max_abs_first_logit_delta"] = float(
                np.abs(sham - item.pop("first_logits")).max()
            )
        if responses["sensory"]["max_abs_first_logit_delta"] <= noise + 1.0e-4:
            raise AssertionError("Native effect is below the matched repeat")
        output["prompts"].append(
            dict(
                prompt=prompt,
                responses=responses,
                repeat_sham=repeated,
                repeat_max_logit_delta=noise,
            )
        )
    name = (
        "neural-impulse-resident-dialogue.json"
        if embodied
        else "neural-impulse-dialogue.json"
    )
    if held_out:
        name = name.replace(".json", "-held-out.json")
    (OUTPUT / name).write_text(json.dumps(output, indent=2), encoding="utf8")


def live_body(audit, host="http://127.0.0.1:8084", output=None):
    """Observe a sham and one short sensory input through the normal running player."""
    key = (ROOT / "artifacts/cardinal-minecraft/bridge.key").read_text().strip()

    def body():
        with urlopen(host + "/state", timeout=10) as response:
            state = json.load(response)
        game = state["minecraft"]
        if not game["connected"]:
            raise RuntimeError("Player is offline")
        f = game["frame"]
        n = f["neuro"]
        m = game["motor"]
        return dict(
            session=game["session"],
            tick=f["tick"],
            nociception=n["regulation"]["nociception"],
            peripheral=n["pathways"]["fast_injury"]["input"],
            health=f["health"],
            anger=n["emotions"]["anger"],
            motor=m.get("action"),
            motor_tick=m.get("tick"),
            motor_source=m.get("source"),
            position=f["position"],
            footfalls=f.get("legs", {}).get("footfalls"),
            players=f["players"],
            step=n["steps"],
            tension=m.get("tension"),
        )

    first = body()
    session = first["session"]

    def next_frame(previous):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            time.sleep(0.07)
            frame = body()
            if frame["session"] != session:
                raise RuntimeError("Minecraft session changed")
            if frame["step"] > previous["step"]:
                return frame
        raise TimeoutError("No new brain frame")

    runlog = {"baseline": first, "trials": {}}
    ids = audit["arms"]["sensory"]["targets"]
    for name, strength in (("sham", 0.0), ("sensory", 0.85)):
        before = body()
        view = before
        points = []
        receipts = []
        for _ in range(4):
            payload = dict(
                id=str(uuid.uuid4()),
                session=session,
                atlas=audit["atlas"],
                indices=ids,
                strength=strength,
            )
            request = Request(
                host + "/brain/impulse",
                data=json.dumps(payload, separators=(",", ":")).encode(),
                headers={"Content-Type": "application/json", "X-Cardinal-Bridge": key},
            )
            with urlopen(request, timeout=8) as response:
                receipts.append(json.load(response))
            view = next_frame(view)
            points.append(view)
        deadline = before["tick"] + 150
        while view["tick"] < deadline:
            view = next_frame(view)
            points.append(view)
        runlog["trials"][name] = dict(before=before, frames=points, receipts=receipts)
    (output or OUTPUT / "neural-impulse-player.json").write_text(
        json.dumps(runlog, indent=2), encoding="utf8"
    )
    for name, case in runlog["trials"].items():
        frames = case["frames"]
        print(
            name,
            "peak",
            max(f["nociception"] for f in frames),
            "recovered",
            frames[-1]["nociception"],
            "health",
            sorted({f["health"] for f in frames}),
            "motor",
            [f["motor"] for f in frames if f["tick"] == f["motor_tick"]],
            flush=True,
        )
    return runlog


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="Use the saved baseline frame"
    )
    parser.add_argument(
        "--language",
        action="store_true",
        help="Run the native decoder against the measured states",
    )
    parser.add_argument(
        "--language-only",
        action="store_true",
        help="Use the previously audited neural states",
    )
    parser.add_argument(
        "--embodied",
        action="store_true",
        help="Use the actual Minecraft speech context and native social decoder",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="Evaluate the separately held-out social and factual questions",
    )
    parser.add_argument(
        "--live-body",
        action="store_true",
        help="Apply a sham and four short pulses on the connected Minecraft resident",
    )
    args = parser.parse_args()
    result = (
        json.loads(TRIALS.read_text())
        if args.language_only or args.live_body
        else measure(args.replay)
    )
    if args.language or args.language_only:
        language(result, embodied=args.embodied, held_out=args.held_out)
    if args.live_body:
        live_body(result)
