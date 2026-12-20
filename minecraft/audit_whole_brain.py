"""Causal tests on Cardinal's production PyTorch operator, outside the player's saved world."""

import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_connectome import Connectome, HeadingReference
from cardinal_minecraft import game_clock, injury_response, game_senses
from cardinal_regulation import motor_policy
from cardinal_world import Resident


def check(value, message):
    if not value:
        raise AssertionError(message)


def trial(kind):
    brain = Connectome()
    resident = Resident()
    frame = dict(tick=0, pose=dict(head_yaw=0, speed=0), light=0, biome_heat=0.8)
    game_clock(resident, "audit", 0)
    if kind == "impact":
        injury_response(resident, dict(amount=6, capacity=20, cause="fall"), frame)
    elif kind == "invitation":
        resident.social_contact("guest", "invitation", 1)
    elif kind == "loss":
        resident.brain.affect.appraisal[1] = 0.8
    output = {}
    for tick in [*range(0, 81, 4), *range(100, 601, 20)]:
        game_clock(resident, "audit", tick)
        frame.update(
            tick=tick,
            interoception=dict(
                injury=resident.brain.injury.summary(),
                affect=resident.brain.affect.summary(),
                appraisal=resident.brain.affect.appraisal.tolist(),
            ),
        )
        record = brain.frame("audit", frame)
        resident.brain.sense(game_senses(resident, {**frame, "neuro": record}))
        resident.connectome_state = {"pathway_feedback": record["pathways"]}
        if tick in (20, 80, 600):
            output[str(tick)] = dict(
                emotions=record["emotions"],
                regulation=record["regulation"],
                sharp=record["pathways"]["fast_injury"],
                soreness=record["pathways"]["soreness"],
                distress=round(resident.brain.distress(), 5),
                choice=motor_policy(
                    "observe", "neural attention", record["regulation"], True
                ),
            )
    return output


def main():
    torch.set_num_threads(1)
    brain = Connectome()
    g = brain.graph
    audit = dict(
        atlas=g.meta["version"],
        fly_cells=g.fly_count,
        human_regions=len(g.labels),
        steps_shape=g.size,
        fly_pairs=g.meta["fly_pairs"],
        fly_synapses=g.meta["fly_synapses"],
        bridge_pairs=g.meta["bridge_pairs"],
        human_sources={
            k: v for k, v in g.meta["human_atlases"].items() if k != "registry"
        },
    )
    check(
        len(np.unique(g.roots)) == 139255 and g.roots.dtype == np.uint64,
        "Full exact root-ID roster",
    )
    check(
        g.meta["fly_synapses"] == 54492922 and g.meta["fly_pairs"] == 15091983,
        "Complete unthresholded wiring",
    )
    check(
        g.meta["human_atlases"]["aal3_parcels"] == 166,
        "All populated human atlas labels",
    )
    surface = g.meta["human_atlases"]["surface"]
    check(
        surface["glasser_parcels"] == 360
        and surface["schaefer_fine"] == 1000
        and len(surface["hcp_scales"]) == 4,
        "High-resolution atlas coverage",
    )
    check(
        len(g.receptor_names) == 19 and g.receptors.shape == (len(g.labels), 19),
        "Complete PET map set",
    )
    # Lesion the actual two off-diagonal blocks. Same source, same readout, same remaining edges.
    cut = int(g.crow[g.fly_count])
    weights = g.weights.clone()
    weights[:cut].masked_fill_(g.columns[:cut] >= g.fly_count, 0)
    weights[cut:].masked_fill_(g.columns[cut:] < g.fly_count, 0)
    lesioned = torch.sparse_csr_tensor(
        g.crow, g.columns, weights, size=g.matrix.shape, check_invariants=True
    )
    for direction, src, dst in (
        ("fly_to_human", g.inputs["hearing"][0], slice(g.fly_count, None)),
        ("human_to_fly", g.inputs["hearing"][1], slice(0, g.fly_count)),
    ):
        pulse = torch.zeros(g.size)
        pulse[src] = 1.0
        intact = torch.mv(g.matrix, pulse)[dst]
        cut_result = torch.mv(lesioned, pulse)[dst]
        audit[direction] = dict(
            intact_peak=float(intact.max()),
            responding=int((intact != 0).sum()),
            lesioned_peak=float(cut_result.abs().max()),
        )
        check(intact.abs().max() > 0 and cut_result.abs().max() == 0, direction)
    del weights, lesioned
    audit["trials"] = {
        kind: trial(kind) for kind in ("quiet", "impact", "invitation", "loss")
    }
    neutral, impact, positive, loss = (
        audit["trials"][k] for k in ("quiet", "impact", "invitation", "loss")
    )
    check(
        impact["20"]["sharp"]["fly"] > neutral["20"]["sharp"]["fly"] + 0.08,
        "Injury reaches fly",
    )
    check(
        impact["20"]["sharp"]["human"] > neutral["20"]["sharp"]["human"] + 0.08,
        "Injury reaches human regions",
    )
    check(
        impact["20"]["distress"] > neutral["20"]["distress"],
        "Graph feeds distress population",
    )
    check(
        impact["600"]["sharp"]["input"] < impact["20"]["sharp"]["input"] * 0.01,
        "Injury receptors recover",
    )
    check(
        impact["20"]["choice"] != positive["20"]["choice"],
        "Matched motor proposal responds to brain state",
    )
    check(
        positive["20"]["emotions"]["joy"] > neutral["20"]["emotions"]["joy"] + 0.1,
        "Reward raises joy",
    )
    check(
        positive["80"]["emotions"]["happiness"]
        > positive["20"]["emotions"]["happiness"],
        "Happiness integrates",
    )
    check(
        loss["20"]["emotions"]["sadness"] > neutral["20"]["emotions"]["sadness"] + 0.1,
        "Loss raises sadness",
    )
    legacy = HeadingReference()
    legacy.human_rates.fill_(0.13)
    legacy.step(0.2, bearing=90, strength=0.8)
    brain.restore(legacy.save_dynamic())
    check(
        torch.equal(brain.human_rates[:68], legacy.human_rates),
        "Cortical checkpoint migration",
    )
    clone = Connectome()
    clone.restore(brain.save_dynamic())
    check(torch.equal(brain.rates, clone.rates), "Whole graph round trip")
    migrated = brain.save_dynamic()
    migrated["atlas"] = "fafb-v783-human-multiscale-v1"
    migrated["state"]["rates"] = brain.rates[: g.fly_count + 214].clone()
    older = Connectome()
    older.restore(migrated)
    check(
        torch.equal(older.rates[: g.fly_count + 214], migrated["state"]["rates"])
        and not older.rates[g.fly_count + 214 :].any(),
        "Preserve prior live whole-fly and human states during atlas expansion",
    )
    permanent = clone.rates.clone()
    times = []
    for i in range(60):
        tic = time.perf_counter()
        brain.step(
            0.2,
            turn=1.0,
            bearing=-45 if i % 10 == 0 else None,
            strength=0.7,
            sensory=(0.4, 0.2, 0.12),
        )
        times.append((time.perf_counter() - tic) * 1000)
    check(torch.equal(permanent, clone.rates), "Resident states must be independent")
    brain.body_inputs = {"injury": {"fast": 0.60, "soreness": 0.12}}
    brain.step(0.2)
    audit["pet_peak_gain_shift"] = float((brain.molecular_gain - 1).abs().max())
    check(
        0 < audit["pet_peak_gain_shift"] <= 0.081, "PET modulation is live and bounded"
    )
    audit["cpu_200ms_frame"] = {
        k: round(float(v), 2)
        for k, v in zip(
            ("median_ms", "p95_ms", "max_ms"), np.percentile(times, [50, 95, 100])
        )
    }
    audit["cells_above_0_01_in_test"] = int((brain.fly_rates > 0.01).sum())
    check(audit["cpu_200ms_frame"]["p95_ms"] < 200, "Game frame budget")
    audit.update(
        checkpoint_roundtrip=True, legacy_migration=True, independent_residents=True
    )
    path = ROOT / "artifacts/cardinal-world/connectomes/whole-brain-audit.json"
    path.write_text(json.dumps(audit, indent=2), encoding="utf8")
    print({k: v for k, v in audit.items() if k != "trials"}, flush=True)
    print(
        {
            k: (v["20"]["choice"], v["20"]["emotions"])
            for k, v in audit["trials"].items()
        }
    )


if __name__ == "__main__":
    main()
