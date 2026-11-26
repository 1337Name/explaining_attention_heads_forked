"""Where a result came from. Every command that writes results appends one line per call to a runs.jsonl next to
them: its arguments plus date and git commit, so each output can be traced to the code and settings that made it."""
import datetime
import subprocess
from pathlib import Path

from ..evaluation.storage import append_jsonl

REP2 = Path(__file__).resolve().parent.parent


def provenance() -> dict:
    """date and git commit; dirty: the working tree had uncommitted changes, so the commit alone doesn't pin the code"""
    git = lambda *a: subprocess.run(["git", *a], cwd=REP2, capture_output=True, text=True).stdout.strip()
    return {"date": datetime.datetime.now().isoformat(timespec="seconds"), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def log_run(folder: Path, settings: dict) -> None:
    """append settings + provenance to folder/runs.jsonl"""
    append_jsonl(folder / "runs.jsonl", {**settings, **provenance()})
