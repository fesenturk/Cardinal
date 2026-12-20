"""Convert a Cardinal circuit recording to PNG offline using only NumPy and Pillow."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def connection_currents(data):
    """Independently reconstruct the current reaching each RGB cell from its incoming connections."""
    if int(data["schema"]) != 1:
        raise ValueError("Unsupported circuit recording schema")
    original = data["initial_rgb_rates"]
    height, width, channels = original.shape
    row = np.repeat(np.arange(original.size), np.diff(data["edge_indptr"]))
    pre, weight = data["edge_pre"], data["edge_weight"]
    released = data["released_activity"]
    native = np.stack(
        [
            np.bincount(row, weights=step[pre] * weight, minlength=original.size)
            for step in released
        ]
    ).reshape(-1, height, width, channels)
    # The same two learned projections terminating on the RGB cells: global shape and local neighbours.
    activity = (data["feature_activity"] - 0.5) * 8
    spatial = (activity * data["scale"]) @ data["basis"] + data["mean"]
    spatial = spatial.clip(0, 1).reshape(-1, channels, height, width)
    filters = data["patch_out"]
    k = filters.shape[-1]
    pad = k // 2
    padded = np.pad(
        data["patch_activity"], ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="edge"
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(2, 3))
    neighbor = np.einsum("ocij,tchwij->tohw", filters, windows, optimize=True)
    neighbor = 1 / (1 + np.exp(-neighbor - data["patch_out_bias"][None, :, None, None]))
    visual = 0.78 * spatial + 0.22 * neighbor
    ix = data["eye_steps"]
    if len(ix):
        visual[ix] = 0.05 * visual[ix] + 0.95 * data["eye_samples"]
    mix = float(data["anatomical_mix"])
    visual = (1 - mix) * visual.transpose(0, 2, 3, 1)
    incoming = visual + mix * np.clip(native + data["sensory_drive"], 0, 1)
    return incoming, native, visual


def from_connections(data):
    """Read from initial neuron state, presynaptic release, weights, and timed impulses alone."""
    if int(data["schema"]) == 2:
        from cardinal_neural_imagination import replay

        return replay(data)
    currents, _, _ = connection_currents(data)
    state = data["initial_rgb_rates"].astype(np.float64)
    frames = []
    for drive, gain, jump in zip(
        currents, data["integration_gain"], data["phasic_input"], strict=True
    ):
        state += jump
        state += gain * (drive - state)
        frames.append(state.copy())
    return np.stack(frames)


def raster(data, source, step=None):
    if int(data["schema"]) == 3:
        if source != "rates" or step is not None:
            raise ValueError(
                "This exposure records downstream firing rates over one full optical scan"
            )
        from cardinal_retinocortical import decode

        return decode(data)
    if int(data["schema"]) == 2:
        if step is not None and not 1 <= step < len(data["sigmas"]):
            raise ValueError("Step outside neural recording")
        if source == "spikes" and step not in (None, len(data["sigmas"]) - 1):
            raise ValueError("Only the final spike snapshot is available")
        if source == "synapses":
            activity = from_connections(data)[-1 if step is None else step - 1]
        elif step is not None and step != len(data["sigmas"]) - 1:
            activity = data["frames"][step - 1]
        else:
            import torch
            from cardinal_denoising import OpticCode, LATENT, unpack_rates

            code = OpticCode()
            code.load_state_dict(
                {k: torch.from_numpy(data["p_code." + k]) for k in code.state_dict()}
            )
            rates = torch.from_numpy(
                data["rates" if source == "rates" else "spike_trace"][
                    data["optic_indices"][:LATENT]
                ]
            )
            if source == "spikes":
                rates = rates.clamp(0.08, 0.92)
            activity = (
                code.decode(unpack_rates(rates)[None])[0].permute(1, 2, 0).numpy()
            )
        return np.rint(255 * activity.clip(0, 1)).astype(np.uint8)
    if source == "spikes":
        if step is not None and step != len(data["integration_gain"]):
            raise ValueError(
                "The archive contains the final whole-graph spike snapshot."
            )
        activity = data["spike_trace"][data["rgb_indices"]]
    else:
        frames = from_connections(data) if source == "synapses" else data["frames"]
        if step is not None and not 1 <= step <= len(frames):
            raise ValueError("The requested step is outside the recording")
        activity = frames[-1 if step is None else step - 1]
    return np.rint(255 * activity.clip(0, 1)).astype(np.uint8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", choices=("synapses", "rates", "spikes"))
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    with np.load(args.recording, allow_pickle=False) as recording:
        schema = int(recording["schema"])
        if schema in (2, 3):
            import torch

            torch.set_num_threads(1)
        Image.fromarray(
            raster(
                recording,
                args.source or ("rates" if schema == 3 else "synapses"),
                args.step,
            )
        ).save(args.output, format="PNG")
