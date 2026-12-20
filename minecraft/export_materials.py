"""Export the material names registered by the installed Minecraft API, for grounding noun arguments."""

import json
import re
import subprocess
from local_server import ROOT, STAGE, jdk

if __name__ == "__main__":
    content = subprocess.check_output(
        [
            str(jdk() / "javap.exe"),
            "-classpath",
            str(STAGE / "lib" / "*"),
            "org.bukkit.Material",
        ],
        text=True,
    )
    names = sorted(
        {
            n.lower()
            for n in re.findall(
                r"public static final org\.bukkit\.Material ([A-Z0-9_]+);", content
            )
            if not n.startswith("LEGACY_")
        }
    )
    if len(names) < 500:
        raise ValueError("The server API material registry could not be read")
    (ROOT / "artifacts/embodied-action-policy/minecraft-materials.json").write_text(
        json.dumps(names)
    )
    print(len(names), "material names")
    entities = subprocess.check_output(
        [
            str(jdk() / "javap.exe"),
            "-classpath",
            str(STAGE / "lib" / "*"),
            "org.bukkit.entity.EntityType",
        ],
        text=True,
    )
    names = sorted(
        {
            n.lower()
            for n in re.findall(
                r"public static final org\.bukkit\.entity\.EntityType ([A-Z0-9_]+);",
                entities,
            )
        }
    )
    if len(names) < 60:
        raise ValueError("Missing entity registry")
    (ROOT / "artifacts/embodied-action-policy/minecraft-entities.json").write_text(
        json.dumps(names)
    )
