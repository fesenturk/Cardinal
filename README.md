# Cardinal

Cardinal is an experimental resident that can converse on Discord and act in Minecraft. A local language model shares state with a simulated circuit built from fly connectivity, human regional data, and engineered connections. Cardinal Manager displays the resident's brain activity, expression, visual imagination, and intended movement.

## Try the source

From the repository root, run this offline check with Python 3.13. It exercises the tarot context parser across all 78 cards and requires only the Python standard library.

```sh
python -m unittest -v test_cardinal_tarot
```

## Explore the implementation

| Area | Entry points |
| --- | --- |
| Neural simulation and movement | [Hybrid circuit](cardinal_connectome.py), [motor output](cardinal_motor_output.py) |
| Language, memory and activity | [Dialogue](cardinal_dialogue.py), [conversation memory](cardinal_conversation_memory.py), [planner](cardinal_resident_plan.py) |
| Discord and desktop | [Discord adapter](cardinal_discord.py), [Manager](cardinal_manager.py), [interface](cardinal_manager.html) |
| Minecraft | [World controller](cardinal_minecraft.py), [Paper bridge](minecraft/CardinalBridge.java), [multiplayer client](minecraft/remote/package.json) |
| Training and evaluation | [Simulation training](simulation_training/README.md), [visual search trial](minecraft/search_lantern_trial.py) |

## Running the full resident

This source distribution requires separately provisioned model checkpoints, connectome data, and runtime assets to reproduce the full installation. The trained resident, Discord credentials, account sessions, and Minecraft world are private deployment data. A fresh checkout can run the offline check above immediately.

The desktop launcher targets Windows. Use Python 3.13 with a compatible PyTorch installation, then install the additional Python packages with `python -m pip install -r requirements.txt`. The [Paper release manifest](minecraft/release.json) specifies the server and Java versions. The multiplayer client uses Node.js 22 or later and installs its dependencies with `npm ci` in `minecraft/remote`.

For a provisioned installation, review the machine-specific paths in [Manage-Cardinal.ps1](Manage-Cardinal.ps1). Start the Manager with `python cardinal_manager.py --serve` and open `http://127.0.0.1:8085`.
