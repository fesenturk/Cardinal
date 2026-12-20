"""Run the installed vanilla renderer on an isolated local copy, driven by Paper's eye feed."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import struct

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "artifacts/cardinal-minecraft"
CAMERA = LAB / "eye-client"
IO = CAMERA / "feed"
VERSION = json.loads((ROOT / "minecraft/release.json").read_text())["game"]


def classpath():
    install = Path(os.environ["APPDATA"]) / ".minecraft"
    folder = install / "versions" / VERSION
    meta = json.loads((folder / (VERSION + ".json")).read_text())
    jars = [folder / (VERSION + ".jar")]
    for lib in meta["libraries"]:
        item = lib.get("downloads", {}).get("artifact", {})
        if not item:
            continue
        f = install / "libraries" / item["path"]
        if f.is_file():
            jars.append(f)
    return install, meta, os.pathsep.join(map(str, [CAMERA / "classes", *jars]))


def prepare():
    from minecraft.local_server import jdk

    install, meta, cp = classpath()
    classes = CAMERA / "classes"
    classes.mkdir(parents=True, exist_ok=True)
    sources = list((ROOT / "minecraft/eye").glob("*.java"))
    compiled = classes / "local/cardinal/eye/VanillaEye.class"
    if not compiled.is_file() or any(
        f.stat().st_mtime_ns > compiled.stat().st_mtime_ns for f in sources
    ):
        subprocess.run(
            [
                jdk() / "javac.exe",
                "-proc:none",
                "--release",
                "25",
                "-encoding",
                "UTF-8",
                "-cp",
                cp,
                "-d",
                classes,
                *sources,
            ],
            check=True,
        )
    IO.mkdir(parents=True, exist_ok=True)
    game = CAMERA / "game"
    save = game / "saves" / "ResidentCamera"
    src = LAB / "server/cardinal-world"
    settings = src / "dimensions/minecraft/overworld/data/minecraft"
    for name in ("world_gen_settings.dat", "world_clocks.dat", "weather.dat"):
        for dest in (
            save / "data/minecraft",
            save / "dimensions/minecraft/overworld/data/minecraft",
        ):
            dest.mkdir(parents=True, exist_ok=True)
            if (settings / name).is_file() and not (dest / name).exists():
                shutil.copyfile(settings / name, dest / name)
    if not (save / "level.dat").is_file():
        # Only the terrain and world parameters are needed for rendering. Each subsequent chunk
        # packet around the camera is sourced from the live server, including current lighting.
        for name in ["dimensions/minecraft/overworld/region", "datapacks"]:
            if (src / name).is_dir():
                shutil.copytree(src / name, save / name, dirs_exist_ok=True)
        opt = game / "options.txt"
        if not opt.exists():
            opt.write_text(
                "onboardAccessibility:false\nrenderDistance:7\nsimulationDistance:5\nmaxFps:20\nenableVsync:false\npauseOnLostFocus:false\nshowSubtitles:false\nmasterVolume:0.0\nsoundCategory_master:0.0\ntutorialStep:none\n",
                encoding="utf8",
            )
        shutil.copyfile(src / "level.dat", save / "level.pending")
        (save / "level.pending").replace(save / "level.dat")
    return [
        str(jdk() / "javaw.exe"),
        "-Xms256M",
        "-Xmx1700M",
        "-XX:ActiveProcessorCount=4",
        "-XX:StackShadowPages=32",
        "--enable-native-access=ALL-UNNAMED",
        "--add-exports",
        "java.base/jdk.internal.misc=ALL-UNNAMED",
        "-Dcardinal.eye=" + str(IO),
        "-Dorg.lwjgl.system.SharedLibraryExtractPath=" + str(CAMERA / "natives"),
        "-cp",
        cp,
        "local.cardinal.eye.VanillaEye",
        "--username",
        "ResidentCamera",
        "--version",
        VERSION,
        "--gameDir",
        str(game),
        "--assetsDir",
        str(install / "assets"),
        "--assetIndex",
        meta["assetIndex"]["id"],
        "--uuid",
        "05b83553db2647a7aa418c995b345811",
        "--accessToken",
        "0",
        "--versionType",
        "release",
        "--width",
        "1920",
        "--height",
        "1080",
        "--quickPlaySingleplayer",
        "ResidentCamera",
    ]


def ensure_running():
    """Use a native exclusive lock for this workspace's one renderer."""
    import msvcrt

    CAMERA.mkdir(parents=True, exist_ok=True)
    with (CAMERA / "owner.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return
        cmd = prepare()
        (IO / "stop").unlink(missing_ok=True)
        with (CAMERA / "renderer.log").open("w", encoding="utf8") as log:
            process = subprocess.Popen(
                cmd,
                cwd=CAMERA / "game",
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            (CAMERA / "renderer.pid").write_text(str(process.pid))
            try:
                beginning = time.monotonic()
                while process.poll() is None:
                    time.sleep(2)
                    heartbeat = IO / "controller.alive"
                    if time.monotonic() - beginning > 90 and (
                        not heartbeat.is_file()
                        or time.time() - heartbeat.stat().st_mtime > 60
                    ):
                        (IO / "stop").touch()
                        break
                return process.wait(timeout=25)
            finally:
                if process.poll() is None:
                    process.terminate()


class CameraReceiver:
    """Admit a framebuffer only when the live resident, exposure and local renderer agree."""

    def __init__(self, folder=IO, *, supervise=True):
        self.folder = folder
        self.supervise = supervise
        self.process = None
        self.next_start = self.heartbeat = 0.0
        self.previous = None
        folder.mkdir(parents=True, exist_ok=True)

    def frame(self, session, tick, position, pose):
        import numpy as np

        now = time.monotonic()
        if now - self.heartbeat >= 4:
            (self.folder / "controller.alive").touch()
            self.heartbeat = now
            if (
                self.supervise
                and now >= self.next_start
                and (self.process is None or self.process.poll() is not None)
            ):
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "minecraft.eye_client"],
                    cwd=ROOT,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self.next_start = now + 50
        path = self.folder / "current.frame"
        try:
            stat = path.stat()
            if (
                stat.st_mtime_ns == self.previous
                or time.time() - stat.st_mtime > 3
                or stat.st_size > 9_000_000
            ):
                return
            with path.open("rb") as f:
                length = struct.unpack(">I", f.read(4))[0]
                if not 0 < length <= 4_000_000:
                    return
                metadata = json.loads(f.read(length))
                w, h = struct.unpack(">II", f.read(8))
                stamp = metadata["tick"]
                if (
                    metadata["session"] != session
                    or metadata.get("source") != "live Paper eye"
                    or not 0 <= tick - stamp <= 52
                    or not 0 < min(w, h) <= max(w, h) <= 1920
                    or w * h > 2073600
                    or abs(
                        (pose.get("head_yaw", 0) - metadata["yaw"] + 180) % 360 - 180
                    )
                    > 15
                    or abs(pose.get("pitch", 0) - metadata["pitch"]) > 12
                    or sum((metadata["eye"][i] - position[i]) ** 2 for i in (0, 2)) > 1
                    or not -0.15 <= metadata["eye"][1] - position[1] <= 2.5
                    or metadata.get("camera_position_error", 99) > 0.16
                    or metadata.get("camera_yaw_error", 99) > 2
                    or metadata.get("mirrored_chunks", 0) < 1
                ):
                    return
                rgb = f.read(w * h * 3 + 1)
            if len(rgb) != w * h * 3:
                return
            self.previous = stat.st_mtime_ns
            details = {
                k: metadata[k]
                for k in (
                    "yaw",
                    "pitch",
                    "eye",
                    "camera_position_error",
                    "camera_yaw_error",
                    "mirrored_chunks",
                    "captured_ms",
                )
            }
            details.update(
                tracked_entities=len(metadata.get("actors", [])), vertical_fov=70
            )
            return stamp, np.frombuffer(rgb, np.uint8).reshape(h, w, 3), details
        except (OSError, ValueError, KeyError, struct.error):
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        sys.exit(ensure_running())
