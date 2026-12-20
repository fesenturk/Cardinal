"""Regional rates and spike counts from a completed simulation update."""

from functools import lru_cache

import numpy as np

from cardinal_human_circuit import SOURCE as H01_SOURCE
from cardinal_whole_brain import ASSETS


NEUROPIL_NAMES = {
    "AL": "Antennal lobe",
    "AME": "Accessory medulla",
    "AOTU": "Anterior optic tubercle",
    "AMMC": "Antennal mechanosensory and motor center",
    "ATL": "Antler",
    "AVLP": "Anterior ventrolateral protocerebrum",
    "BU": "Bulb",
    "CAN": "Cantle",
    "CRE": "Crepine",
    "EB": "Ellipsoid body",
    "FB": "Fan-shaped body",
    "FLA": "Flange",
    "GA": "Gall",
    "GNG": "Gnathal ganglion",
    "GOR": "Gorget",
    "IB": "Inferior bridge",
    "ICL": "Inferior clamp",
    "IPS": "Inferior posterior slope",
    "LAL": "Lateral accessory lobe",
    "LA": "Lamina",
    "LH": "Lateral horn",
    "LO": "Lobula",
    "LOP": "Lobula plate",
    "MB_CA": "Mushroom body calyx",
    "MB_ML": "Mushroom body medial lobe",
    "MB_PED": "Mushroom body peduncle",
    "MB_VL": "Mushroom body vertical lobe",
    "ME": "Medulla",
    "NO": "Noduli",
    "PB": "Protocerebral bridge",
    "PLP": "Posterior lateral protocerebrum",
    "PVLP": "Posterior ventrolateral protocerebrum",
    "SCL": "Superior clamp",
    "SIP": "Superior intermediate protocerebrum",
    "SLP": "Superior lateral protocerebrum",
    "SMP": "Superior medial protocerebrum",
    "SPS": "Superior posterior slope",
    "VES": "Vest",
    "WED": "Wedge",
}
HEMISPHERES = {"L": "Left", "R": "Right", "M": "Midline"}


def _fly_name(label):
    if label.endswith(("_L", "_R")):
        label, side = label.rsplit("_", 1)
        return HEMISPHERES[side] + " " + NEUROPIL_NAMES.get(label, label)
    return NEUROPIL_NAMES.get(label, label)


@lru_cache(maxsize=1)
def _registers(graph):
    # Each register is in exactly the order of the corresponding model tensor.
    fly = None
    path = ASSETS / "reply-neuropils.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            fly_names = archive["names"].tolist()
            fly_ids = archive["assigned"].astype(np.intp)
            if (
                archive["roots_sha256"].item() == graph.meta["files"]["roots.npy"]
                and archive["contacts"].item() == graph.meta["fly_synapses"]
                and fly_ids.shape == (graph.fly_count,)
                and fly_ids.min() >= 0
                and fly_ids.max() < len(fly_names)
            ):
                fly = (
                    [_fly_name(s) for s in fly_names],
                    fly_ids,
                    {"UNASGD", "No recorded output"},
                )
    with np.load(H01_SOURCE / "metadata.npz", allow_pickle=False) as archive:
        layer_names, layer_ids = np.unique(archive["layers"], return_inverse=True)
    human = (
        [
            HEMISPHERES.get(side, side) + " " + name.replace("_", " ")
            for side, name in graph.labels
        ],
        np.arange(len(graph.labels)),
        set(),
    )
    h01 = (layer_names.tolist(), layer_ids, {"unknown", "unclassified"})
    return fly, human, h01


def _population(rates, events, register):
    rates = rates.detach().cpu().numpy()
    fired = events.detach().cpu().numpy() > 0
    summary = dict(
        units=len(rates),
        firing=int(fired.sum()),
        mean_rate=round(float(rates.mean(dtype=np.float64)), 6),
        regions=[],
    )
    if register is None:
        return summary
    names, groups, unknown = register
    counts = np.bincount(groups, minlength=len(names))
    firing = np.bincount(groups, weights=fired, minlength=len(names)).astype(np.int64)
    sums = np.bincount(groups, weights=rates, minlength=len(names))
    mean = sums / np.maximum(counts, 1)
    # Keep spike counts and graded activation distinct. A high-rate cell need
    # not have crossed its firing threshold during this particular window.
    rows = summary["regions"]
    for i in np.argsort(-mean, kind="stable"):
        if names[i] in unknown or not counts[i] or (not mean[i] and not firing[i]):
            continue
        rows.append(
            dict(
                name=names[i],
                units=int(counts[i]),
                firing=int(firing[i]),
                mean_rate=round(float(mean[i]), 6),
            )
        )
        if len(rows) == 6:
            break
    return summary


def region_activity(circuit):
    fly, human, h01 = _registers(circuit.graph)
    split = circuit.graph.fly_count
    events = circuit.spiking.events
    return dict(
        step=circuit.steps,
        window_ms=round(float(circuit.spiking.last_seconds) * 1000, 1),
        fly=_population(circuit.fly_rates, events[:split], fly),
        human=_population(circuit.human_rates, events[split:], human),
        h01=_population(circuit.h01.rates, circuit.h01.spikes.events, h01),
    )
