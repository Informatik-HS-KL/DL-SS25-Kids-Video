import json
import os
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path, default: dict | None = None) -> dict:
    if not path.exists():
        return default or {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def _is_process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _monitor_process(job_id: str, process: subprocess.Popen, log_path: Path, meta_path: Path) -> None:
    return_code = process.wait()
    log_line = f"\n[{_now_iso()}] Process finished with exit code {return_code}\n"
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(log_line)
    meta = _read_json(meta_path)
    meta["return_code"] = return_code
    meta["finished_at"] = _now_iso()
    meta["status"] = "success" if return_code == 0 else "failed"
    _write_json(meta_path, meta)


def create_job(topics: list[str]) -> str:
    job_id = uuid.uuid4().hex[:12]
    job_dir = RUNS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    log_path = job_dir / "console.log"
    meta_path = job_dir / "meta.json"

    command = [sys.executable, "main.py", *topics]
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"[{_now_iso()}] Starting command: {' '.join(command)}\n")
        log_file.flush()
        process = subprocess.Popen(
            command,
            cwd=BASE_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

    _write_json(
        meta_path,
        {
            "job_id": job_id,
            "topics": topics,
            "pid": process.pid,
            "status": "running",
            "created_at": _now_iso(),
            "command": command,
        },
    )

    monitor = threading.Thread(
        target=_monitor_process,
        args=(job_id, process, log_path, meta_path),
        daemon=True,
    )
    monitor.start()
    return job_id


def get_job_meta(job_id: str) -> dict | None:
    """Load meta.json only (no log read, no artifact scan)."""
    job_dir = RUNS_DIR / job_id
    meta_path = job_dir / "meta.json"
    if not meta_path.exists():
        return None
    meta = _read_json(meta_path)
    pid = meta.get("pid")
    if meta.get("status") == "running" and not _is_process_alive(pid):
        meta["status"] = "unknown"
    return meta


def get_job(job_id: str) -> dict | None:
    job_dir = RUNS_DIR / job_id
    meta_path = job_dir / "meta.json"
    log_path = job_dir / "console.log"
    if not meta_path.exists():
        return None
    meta = _read_json(meta_path)
    pid = meta.get("pid")
    if meta.get("status") == "running" and not _is_process_alive(pid):
        # Fallback for server restarts: infer status if process is gone.
        meta["status"] = "unknown"
    log_text = ""
    if log_path.exists():
        with log_path.open("r", encoding="utf-8", errors="replace") as log_file:
            log_text = log_file.read()
    meta["log_text"] = log_text
    meta["artifacts"] = _collect_artifacts(meta.get("topics", []))
    return meta


def list_jobs() -> list[dict]:
    items: list[dict] = []
    for meta_path in sorted(RUNS_DIR.glob("*/meta.json"), reverse=True):
        meta = _read_json(meta_path)
        pid = meta.get("pid")
        if meta.get("status") == "running" and not _is_process_alive(pid):
            meta["status"] = "unknown"
        items.append(meta)
    return sorted(items, key=lambda row: row.get("created_at", ""), reverse=True)


def _collect_artifacts(topics: list[str]) -> dict:
    groups = {
        "images": [],
        "videos": [],
        "audios": [],
        "layouts": [],
        "final_movies": [],
    }
    for topic in topics:
        groups["images"].extend((BASE_DIR / "videogen" / "images" / topic).glob("*.png"))
        groups["videos"].extend((BASE_DIR / "videogen" / "videos" / topic).glob("*.mp4"))
        groups["audios"].extend((BASE_DIR / "audiogen" / "audios" / topic).glob("*.wav"))
        groups["audios"].extend((BASE_DIR / "audiogen" / "audios" / topic / "meta").glob("*.wav"))
        groups["layouts"].extend((BASE_DIR / "moviegen" / "layouts" / topic).glob("*.png"))
        final_movie = BASE_DIR / "moviegen" / "videos" / f"{topic}.mp4"
        if final_movie.exists():
            groups["final_movies"].append(final_movie)

    def to_rel(paths: list[Path]) -> list[str]:
        rel = [str(path.relative_to(BASE_DIR)) for path in paths if path.exists()]
        return sorted(rel)

    return {k: to_rel(v) for k, v in groups.items()}


def artifact_abs_path(rel: str) -> Path:
    """Project-relative posix path -> absolute Path (caller must validate)."""
    return (BASE_DIR / rel).resolve()
