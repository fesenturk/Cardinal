"""Coordinate long child GPU jobs with the local chat service."""

from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path


def alive(pid):
    if pid < 1:
        return False
    if os.name == "nt":
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32)
        api.OpenProcess.restype = ctypes.c_void_p
        api.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        api.WaitForSingleObject.restype = ctypes.c_uint32
        api.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = api.OpenProcess(0x00100000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            return api.WaitForSingleObject(handle, 0) == 258
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def active(path):
    if path is None:
        return False
    try:
        return alive(int(json.loads(Path(path).read_text())["pid"]))
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
        return False


@contextmanager
def gpu_job(directory, action):
    path = Path(__file__).resolve().parent / "artifacts/training.lock.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if active(path):
        raise RuntimeError("A Quinella training or evaluation job already owns the GPU")
    if path.exists():
        path.unlink()
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            {
                "pid": os.getpid(),
                "action": action,
                "directory": str(directory.resolve()),
            },
            file,
        )
    try:
        yield
    finally:
        if json.loads(path.read_text())["pid"] == os.getpid():
            path.unlink()
