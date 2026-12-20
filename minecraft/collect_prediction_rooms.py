"""Capture paired current and future views with Cardinal's own Paper sensor, outside the live world."""

import os
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

from local_server import LAB, ROOT, SERVER, STAGE, jdk


def collect(search=False, motion=False, confirm=False, family=0):
    if not 0 <= family <= 1000:
        raise ValueError("Invalid room family")
    family = family or int(confirm)
    motion = motion or bool(family)
    lab = LAB / (
        f"visual-motion-family-{family}"
        if family > 1
        else "visual-motion-confirm"
        if family
        else "visual-motion-trial"
        if motion
        else "visual-search-trial"
        if search
        else "visual-prediction-trial"
    )
    lab.mkdir(exist_ok=True)
    target = lab / ("motion.bin" if motion else "search.bin" if search else "views.bin")
    size = (
        64 * 16 * (6 + 4 * 24 * 16 * 3)
        if motion
        else 64 * 4 * (2 + 6 * 24 * 16 * 3)
        if search
        else 64 * 64 * (5 + 2 * 24 * 16 * 3)
    )
    if target.is_file() and target.stat().st_size == size:
        return target
    libraries = SERVER / "libraries"

    def link(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.link(src, dst)

    for jar in libraries.rglob("*.jar"):
        link(jar, lab / "libraries" / jar.relative_to(libraries))
    native = Path("versions/26.3/paper-26.3.jar")
    link(SERVER / native, lab / native)
    link(STAGE / "paper.jar", lab / "paper.jar")
    link(STAGE / "mojang_26.3.jar", lab / "cache/mojang_26.3.jar")
    shutil.copyfile(SERVER / "eula.txt", lab / "eula.txt")
    (lab / "server.properties").write_text(
        "server-ip=127.0.0.1\nserver-port=25567\nlevel-name=optics\nonline-mode=true\nenable-rcon=false\nlevel-type=minecraft:flat\ndifficulty=peaceful\nview-distance=2\nsimulation-distance=2\npause-when-empty-seconds=-1\n",
        encoding="ascii",
    )
    classes = lab / "camera-classes"
    classes.mkdir(exist_ok=True)
    source = ROOT / "minecraft"
    cp = os.pathsep.join(
        map(str, (STAGE / "lib/*", SERVER / native, STAGE / "classes"))
    )
    subprocess.run(
        [
            jdk() / "javac.exe",
            "-proc:none",
            "--release",
            "25",
            "-cp",
            cp,
            "-d",
            classes,
            source / "ResidentRetina.java",
            source / "experiments/RoomCamera.java",
        ],
        check=True,
    )
    plugin = lab / "plugins/RoomCamera.jar"
    plugin.parent.mkdir(exist_ok=True)
    with ZipFile(plugin, "w") as out:
        out.writestr(
            "plugin.yml",
            "name: RoomCamera\nversion: '1.0'\nmain: local.cardinal.RoomCamera\napi-version: '26.3'\n",
        )
        for file in classes.rglob("*.class"):
            out.write(file, file.relative_to(classes))
    with (lab / "camera.log").open("w") as log:
        subprocess.run(
            [
                jdk() / "java.exe",
                "-Dcardinal.searchLab=" + str(search).lower(),
                "-Dcardinal.motionLab=" + str(motion).lower(),
                "-Dcardinal.motionFamily=" + str(family),
                "-Xms256m",
                "-Xmx1400m",
                "-jar",
                "paper.jar",
                "--nogui",
            ],
            cwd=lab,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=450,
        )
    if not target.exists() or target.stat().st_size != size:
        raise RuntimeError(f"Incomplete optics trial. See {lab / 'camera.log'}")
    return target


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument(
        "--family",
        type=int,
        default=0,
        help="Capture a disjoint seeded motion-room family.",
    )
    args = parser.parse_args()
    print(collect(motion=args.motion, confirm=args.confirm, family=args.family))
