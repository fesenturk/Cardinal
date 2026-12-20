"""Render the measured state traces from the reproducible neural perturbation trial."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "artifacts/cardinal-world/connectomes"


def main():
    report = json.loads((OUT / "neural-impulses.json").read_text())
    arms = report["arms"]
    teal, orange, purple, gray = "#006c75", "#a34b20", "#735ba0", "#697683"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#26333c",
            "text.color": "#26333c",
        }
    )
    fig, (time_ax, dose_ax) = plt.subplots(1, 2, figsize=(12.4, 5.8))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.77, bottom=0.235, wspace=0.31)
    fig.text(
        0.075,
        0.928,
        "Direct neural stimulation in Cardinal",
        fontsize=23,
        fontweight="semibold",
    )
    fig.text(
        0.075,
        0.867,
        "A matched replay of one live Minecraft brain state with zero game-damage input.",
        fontsize=11,
    )
    time_ax.axvspan(0, 0.8, color="#edf1f3", zorder=0)
    for record, label, color, style in (
        (arms["sensory"]["doses"]["0.85"], "Sensory population", teal, "-o"),
        (arms["upstream"]["doses"]["0.85"], "Upstream cells", purple, "-s"),
        (arms["sensory"]["control"], "Matched control", orange, "--^"),
        (report["sham"], "Sham", gray, ":d"),
    ):
        trace = record["trace"]
        time_ax.plot(
            [float(t) for t in trace],
            [v["nociception"] for v in trace.values()],
            style,
            color=color,
            linewidth=1.8,
            markersize=4,
            label=label,
        )
    time_ax.set(
        title="Recovery after four impulses",
        xlabel="Simulated time (seconds)",
        ylabel="Nociception readout",
        xlim=(-0.16, 10.25),
        ylim=(-0.025, 0.86),
    )
    time_ax.set_xticks([0, 2, 4, 6, 8, 10])
    time_ax.legend(frameon=False, fontsize=9)
    for name, key, title, color, shape in (
        ("sensory", "nociception", "Sensory target · nociception", teal, "o"),
        ("aversion", "anger", "Aversion target · anger", orange, "^"),
    ):
        xs = [0, *report["doses"]]
        ys = [
            report["sham"]["trace"]["0.8"][key],
            *[arms[name]["doses"][str(d)]["trace"]["0.8"][key] for d in xs[1:]],
        ]
        dose_ax.plot(xs, ys, marker=shape, color=color, linewidth=2, label=title)
    dose_ax.set(
        title="Response at 0.8 seconds",
        xlabel="Impulse strength (model units)",
        ylabel="Readout (0 to 1)",
        xlim=(-0.035, 0.9),
        ylim=(-0.025, 1.0),
    )
    dose_ax.set_xticks([0, 0.25, 0.5, 0.85])
    dose_ax.legend(frameon=False, fontsize=9)
    for ax in (time_ax, dose_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e5e8", linewidth=0.8)
        ax.spines["left"].set_color("#aeb7be")
        ax.spines["bottom"].set_color("#aeb7be")
        ax.title.set_fontsize(13)
        ax.title.set_weight("semibold")
    fig.text(
        0.075,
        0.085,
        "Each point is a deterministic simulation measurement. The underlying readouts are dimensionless.",
        fontsize=9,
    )
    fig.text(
        0.075,
        0.045,
        "Targets and controls share the starting state. The active control also matches species, degree stratum and delivered signal.",
        fontsize=9,
    )
    fig.savefig(OUT / "neural-impulses.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
