"""use tmp file and renaming when complete so no corrupted file gets read when interrupted

Everything a run writes goes through here, so an interrupted run (killed job, preempted Slurm task) can simply be
started again: a file is complete or absent, and a log line cut off mid-write is skipped instead of crashing."""
import json
import os
import threading
from pathlib import Path


def write_atomic(path: Path, data: bytes) -> None:
    """write to a temporary file next to path then rename"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")  # unique per process and thread
    tmp.write_bytes(data)
    os.replace(tmp, path)


def append_jsonl(path: Path, entry: dict) -> None:
    """append one line"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(entry) + "\n").encode())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return entries
