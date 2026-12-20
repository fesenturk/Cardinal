"""Prepare the installed Java Edition client for Cardinal without touching either player's launcher."""

import json
import os
import subprocess
from pathlib import Path

from minecraft.eye_client import classpath, ROOT, VERSION
from minecraft.local_server import jdk, LAB


def command(game=None):
    install, meta, cp = classpath()
    if not (install / "versions" / VERSION / (VERSION + ".jar")).is_file():
        raise RuntimeError(
            f"Install Minecraft Java {VERSION} in the Minecraft Launcher first."
        )
    build = LAB / "remote-client"
    classes = build / "classes"
    source_dir = ROOT / "minecraft/remote/vanilla"
    sources = sorted(source_dir.glob("*.java"))
    compiled = classes / "local/cardinal/multiplayer/RemoteGame.class"
    if not compiled.is_file() or any(
        src.stat().st_mtime_ns >= compiled.stat().st_mtime_ns for src in sources
    ):
        classes.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(jdk() / "javac.exe"),
                "-proc:none",
                "--release",
                "25",
                "-encoding",
                "UTF-8",
                "-cp",
                cp,
                "-d",
                str(classes),
                *map(str, sources),
            ],
            check=True,
        )
    game = Path(game) if game else build / "game"
    game.mkdir(parents=True, exist_ok=True)
    options = game / "options.txt"
    if not options.exists():
        options.write_text(
            "onboardAccessibility:false\nrenderDistance:5\nsimulationDistance:5\nmaxFps:30\n"
            "enableVsync:false\npauseOnLostFocus:false\nskipMultiplayerWarning:true\n"
            "inactivityFpsLimit:minimized\nsoundCategory_master:0.0\ntutorialStep:none\n",
            encoding="utf8",
        )
    return [
        str(jdk() / "java.exe"),
        "-Xms192M",
        "-Xmx1300M",
        "-XX:ActiveProcessorCount=4",
        "-XX:StackShadowPages=32",
        "--enable-native-access=ALL-UNNAMED",
        "--add-exports",
        "java.base/jdk.internal.misc=ALL-UNNAMED",
        "-Djdk.net.hosts.file=" + str(source_dir / "fixture.hosts"),
        "-Djdk.http.auth.tunneling.disabledSchemes=",
        "-Dorg.lwjgl.system.SharedLibraryExtractPath=" + str(build / "natives"),
        "-cp",
        str(classes) + os.pathsep + cp,
        "local.cardinal.multiplayer.RemoteGame",
        "--version",
        VERSION,
        "--gameDir",
        str(game),
        "--assetsDir",
        str(install / "assets"),
        "--assetIndex",
        meta["assetIndex"]["id"],
        "--versionType",
        "release",
        "--width",
        "1920",
        "--height",
        "1080",
    ]


if __name__ == "__main__":
    print(json.dumps(command()))
