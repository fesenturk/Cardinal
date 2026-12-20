"""Prepare, build and run the JET-local Minecraft Java research server."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from zipfile import ZipFile, ZIP_DEFLATED


SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
LAB = ROOT / "artifacts/cardinal-minecraft"
SERVER = LAB / "server"
RELEASE = json.loads((SOURCE / "release.json").read_text())
STAGE = LAB / "releases" / (RELEASE["game"] + "-" + str(RELEASE["build"]))


def sha(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def binary(path, url, digest, algorithm="sha256"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and sha(path, algorithm) == digest:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "CardinalLocalResearch/1.0 (private Minecraft instance on JET)"
            },
        )
        with (
            urllib.request.urlopen(req, timeout=120) as response,
            tmp.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        if sha(tmp, algorithm) != digest:
            raise ValueError("Distribution hash check failed")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def jdk():
    candidates = []
    fn = LAB / "jdk-path.txt"
    if fn.exists():
        candidates.append(Path(fn.read_text(encoding="utf-8-sig").strip()))
    candidates.extend(Path("C:/Program Files/Microsoft").glob("jdk-25*"))
    if os.environ.get("JAVA_HOME"):
        candidates.append(Path(os.environ["JAVA_HOME"]))
    javac = shutil.which("javac")
    if javac:
        candidates.append(Path(javac).resolve().parent.parent)
    for p in candidates:
        if (p / "bin" / "javac.exe").exists():
            return p / "bin"
    raise RuntimeError(
        "Install Microsoft OpenJDK 25 or specify its installation in jdk-path.txt."
    )


def prepare():
    paper = STAGE / "paper.jar"
    stock = STAGE / ("mojang_" + RELEASE["game"] + ".jar")
    binary(paper, RELEASE["paper_url"], RELEASE["paper_sha256"])
    binary(stock, RELEASE["mojang_url"], RELEASE["mojang_sha1"], "sha1")
    with ZipFile(paper) as archive:
        expected, _, filename = (
            archive.read("META-INF/download-context").decode().strip().split("\t")
        )
        if sha(stock) != expected or filename != stock.name:
            raise ValueError(
                "Paper and Mojang disagree about the upstream distribution"
            )
    return paper, stock


def compile_bridge():
    paper, stock = prepare()
    life_plugins()
    libs = STAGE / "lib"
    out = STAGE / "classes"
    libs.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    for jar in (stock, paper):
        with ZipFile(jar) as z:
            for entry in z.infolist():
                if entry.filename.startswith(
                    "META-INF/libraries/"
                ) and entry.filename.endswith(".jar"):
                    dep = libs / Path(entry.filename).name
                    if not dep.exists() or dep.stat().st_size != entry.file_size:
                        with z.open(entry) as src, dep.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
    nms = SERVER / "versions" / RELEASE["game"] / ("paper-" + RELEASE["game"] + ".jar")
    if not nms.exists():
        cache = STAGE / "cache" / stock.name
        cache.parent.mkdir(exist_ok=True)
        if not cache.exists():
            os.link(stock, cache)
        subprocess.run(
            [str(jdk() / "java.exe"), "-Dpaperclip.patchonly=true", "-jar", paper.name],
            cwd=STAGE,
            check=True,
        )
        nms = (
            STAGE / "versions" / RELEASE["game"] / ("paper-" + RELEASE["game"] + ".jar")
        )
    subprocess.run(
        [
            str(jdk() / "javac.exe"),
            "-proc:none",
            "--release",
            str(RELEASE["java"]),
            "-encoding",
            "UTF-8",
            "-cp",
            os.pathsep.join((str(libs / "*"), str(nms), str(STAGE / "life-plugins/*"))),
            "-d",
            str(out),
            *map(str, sorted(SOURCE.glob("*.java"))),
            str(SOURCE / "homes/CardinalHomes.java"),
        ],
        check=True,
    )
    plugin = STAGE / "CardinalBridge.jar"
    with ZipFile(plugin.with_suffix(".tmp"), "w", ZIP_DEFLATED) as target:
        target.write(SOURCE / "plugin.yml", "plugin.yml")
        for cls in out.rglob("*.class"):
            if "homes" not in cls.relative_to(out).parts:
                target.write(cls, cls.relative_to(out))
    plugin.with_suffix(".tmp").replace(plugin)
    homes = STAGE / "CardinalHomes.jar"
    with ZipFile(homes.with_suffix(".tmp"), "w", ZIP_DEFLATED) as target:
        target.write(SOURCE / "homes/plugin.yml", "plugin.yml")
        target.write(
            out / "local/cardinal/homes/CardinalHomes.class",
            "local/cardinal/homes/CardinalHomes.class",
        )
    homes.with_suffix(".tmp").replace(homes)
    return paper, stock, plugin


def life_plugins():
    folder = STAGE / "life-plugins"
    files = {
        "GSit-3.8.0.jar": (
            "https://cdn.modrinth.com/data/GOHbQGyX/versions/ybfOKLzp/GSit-3.8.0.jar",
            "df3f3e1de5e466071330c7b96ce84508c445bde64470f18660ad1e06b07d13e540acf88495c5b925dfd922c3d18548fa5695936c750636da18cf01d3ee349470",
        ),
        "Seasons-1.4.2.jar": (
            "https://cdn.modrinth.com/data/R9i0HmgS/versions/bmpYujAk/Seasons-1.4.2-bb9c5f1.jar",
            "4d8a962bb67bb12c617ef42bebff1dea2b93c6e848a434fed187d9ab4797463dd6aeaf1ce08b62b0e5a8efdbcdd05312d5bd9baba992cea83609317dfa4ec59b",
        ),
    }
    for name, (url, digest) in files.items():
        binary(folder / name, url, digest, "sha512")
    return [folder / name for name in files]


def backup():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = LAB / "backups" / stamp
    shutil.copytree(SERVER, dest / "server")
    resident = ROOT / "artifacts/cardinal-world/resident.pt"
    if resident.is_file():
        shutil.copy2(resident, dest / "resident.pt")
    count = 0
    for source in SERVER.rglob("*"):
        if not source.is_file():
            continue
        saved = dest / "server" / source.relative_to(SERVER)
        if sha(saved) != sha(source):
            raise IOError(f"Backup verification failed for {source.name}")
        count += 1
    (dest / "backup.json").write_text(
        json.dumps(
            dict(files=count, source=str(SERVER), verified_sha256=True), indent=2
        )
    )
    print("Verified pre-upgrade backup:", dest, "files:", count, flush=True)


def build(accept):
    sys.path.insert(0, str(ROOT))
    from cardinal_minecraft import bridge_key
    from training_state import alive

    pid = SERVER / "host-java.pid"
    if pid.is_file() and alive(int(pid.read_text().strip())):
        raise RuntimeError(
            "Stop the active game server before installation. Use prepare to stage while it is running."
        )
    paper, stock, compiled = compile_bridge()
    live = SERVER / "paper.jar"
    if live.exists() and sha(live) != RELEASE["paper_sha256"]:
        backup()
    plugin = SERVER / "plugins/CardinalBridge.jar"
    for src, target in (
        (paper, live),
        (stock, SERVER / "cache" / stock.name),
        (compiled, plugin),
        (STAGE / "CardinalHomes.jar", plugin.parent / "CardinalHomes.jar"),
        *((p, plugin.parent / p.name) for p in life_plugins()),
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".installing")
        shutil.copy2(src, tmp)
        tmp.replace(target)
    seasonal = plugin.parent / "Seasons/config.yml"
    if not seasonal.exists():
        seasonal.parent.mkdir(exist_ok=True)
        with ZipFile(STAGE / "life-plugins/Seasons-1.4.2.jar") as archive:
            settings = archive.read("config.yml").decode()
        settings = settings.replace(
            "display-temperature: true", "display-temperature: false"
        ).replace("season-duration: 15", "season-duration: 140")
        settings = settings.replace(
            "berry-bush-spawning: true", "berry-bush-spawning: false"
        )
        settings = re.sub(
            r"(    (?:freezing-damage|burning):\s*\n\s*enabled:) true",
            r"\1 false",
            settings,
        )
        seasonal.write_text(settings, encoding="utf8")
    (SERVER / "distribution.json").write_text(json.dumps(RELEASE, indent=2))
    config = plugin.parent / "CardinalBridge"
    config.mkdir(exist_ok=True)
    (config / "bridge.key").write_text(bridge_key(LAB / "bridge.key"), encoding="ascii")
    props = SERVER / "server.properties"
    if not props.exists():
        props.write_text(
            "server-ip=127.0.0.1\nserver-port=25565\nonline-mode=true\nenable-rcon=false\nenable-query=false\n"
            "level-name=cardinal-world\nmotd=Cardinal and Mara on JET\nmax-players=4\nview-distance=6\n"
            "simulation-distance=4\nspawn-protection=0\npause-when-empty-seconds=-1\n",
            encoding="ascii",
        )
    if accept:
        (SERVER / "eula.txt").write_text(
            "# Accepted by the operator for the private JET server.\neula=true\n",
            encoding="ascii",
        )
    print("Built", plugin, sha(plugin), flush=True)


def host():
    if (
        not (SERVER / "eula.txt").exists()
        or "eula=true" not in (SERVER / "eula.txt").read_text().splitlines()
    ):
        raise ValueError("The operator must accept the Minecraft EULA before startup.")
    if not (SERVER / "plugins/CardinalBridge.jar").exists():
        raise ValueError("Build CardinalBridge first.")
    settings = dict(
        line.split("=", 1)
        for line in (SERVER / "server.properties")
        .read_text(encoding="utf-8")
        .splitlines()
        if line and not line.startswith("#") and "=" in line
    )
    if (
        settings.get("server-ip") != "127.0.0.1"
        or settings.get("online-mode") != "true"
    ):
        raise ValueError(
            "This launcher expects a private loopback server with account authentication."
        )
    with (SERVER / "console.log").open("a", encoding="utf-8") as log:
        console_path = SERVER / "console.log"
        position = console_path.stat().st_size
        ready_at = None
        stop_sent = False
        process = subprocess.Popen(
            [
                str(jdk() / "java.exe"),
                "-Xms512M",
                "-Xmx2G",
                "-jar",
                "paper.jar",
                "--nogui",
            ],
            cwd=SERVER,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        (SERVER / "host-java.pid").write_text(str(process.pid), encoding="ascii")
        print("Minecraft Java PID", process.pid, flush=True)
        try:
            while process.poll() is None:
                if ready_at is None:
                    with console_path.open("rb") as reader:
                        reader.seek(position)
                        new = reader.read()
                    if b"Done (" in new:
                        ready_at = time.monotonic() + 1.5
                    position = max(position, position + len(new) - 16)
                admin = SERVER / "admin.request.json"
                if (
                    admin.is_file()
                    and ready_at is not None
                    and time.monotonic() >= ready_at
                ):
                    request = json.loads(admin.read_text(encoding="utf-8-sig"))
                    name = request.get("operator", "")
                    if request.get("peaceful") is True:
                        process.stdin.write("difficulty peaceful\n")
                    if re.fullmatch(r"[A-Za-z0-9_]{1,16}", name):
                        process.stdin.write("op " + name + "\n")
                    if request.get("verify") is True:
                        process.stdin.write("difficulty\n")
                    visitor = request.get("return_home", "")
                    if re.fullmatch(r"[A-Za-z0-9_]{1,16}", visitor):
                        process.stdin.write("cardinal recoverhome " + visitor + "\n")
                    if request.get("restart_notice") is True:
                        process.stdin.write(
                            "say Cardinal's player body is updating. The world will save and restart briefly.\n"
                        )
                    map_action = request.get("roleplay_map")
                    if map_action == "reload":
                        process.stdin.write("minecraft:reload\n")
                    if map_action in ("prepare", "install", "verify", "finish"):
                        process.stdin.write(
                            "minecraft:function cardinal_house:" + map_action + "\n"
                        )
                    process.stdin.flush()
                    admin.unlink()
                stop = SERVER / "stop.request"
                if stop.exists():
                    stop.unlink()
                    process.stdin.write("stop\n")
                    process.stdin.flush()
                    stop_sent = True
                    break
                time.sleep(0.6)
        finally:
            if process.poll() is None and not stop_sent:
                try:
                    process.stdin.write("stop\n")
                    process.stdin.flush()
                except OSError:
                    pass
            code = process.wait()
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("prepare", "compile", "build", "run"))
    p.add_argument("--accept-eula", action="store_true")
    opt = p.parse_args()
    if opt.operation == "prepare":
        print(*prepare(), sep="\n")
    elif opt.operation == "compile":
        print(compile_bridge()[-1])
    elif opt.operation == "build":
        build(opt.accept_eula)
    else:
        host()
