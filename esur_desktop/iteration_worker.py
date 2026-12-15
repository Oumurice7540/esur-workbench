"""Detached, single-writer worker for the desktop's authorized iteration queue."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
from time import monotonic, sleep, time
from uuid import UUID, uuid4

if __package__ in (None, ""):
    project = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(project), str(project / "python-trainer" / "src")]

from esur_desktop import k4_iteration, k4_runner, ollama


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_folder(root, run_id):
    if not run_id.startswith("iteration-") or str(UUID(run_id[10:])) != run_id[10:]:
        raise ValueError("INVALID_ITERATION_ID")
    return root / run_id


def next_engine(engines, history, use_ai):
    tried = {item["engine"] for item in history}
    candidates = [engine for engine in engines if engine not in tried]
    if not candidates or not use_ai:
        return (candidates[0] if candidates else None), "固定順序"
    if len(candidates) == 1:
        return candidates[0], "唯一剩餘候選"
    summary = [{key: item[key] for key in ("engine", "f1", "baselineF1", "ap", "recall", "fn")} for item in history]
    connection = HTTPConnection("127.0.0.1", 11434, timeout=10)
    try:
        payload = {
            "model": ollama.MODEL, "stream": False, "keep_alive": 0, "think": False,
            "format": {"type": "object", "properties": {"engine": {"enum": candidates}},
                       "required": ["engine"], "additionalProperties": False},
            "options": {"temperature": 0, "num_predict": 64},
            "messages": [
                {"role": "system", "content": "根據已完成的開發集探索指標，從清單挑一個新演算法驗證。僅輸出 JSON engine。"},
                {"role": "user", "content": json.dumps({"engines": candidates, "completed": summary})},
            ],
        }
        connection.request("POST", "/api/chat", json.dumps(payload).encode("utf-8"),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status == 200:
            decision = json.loads(json.loads(response.read(32_768))["message"]["content"])
            if isinstance(decision, dict) and set(decision) == {"engine"} and decision["engine"] in candidates:
                return decision["engine"], "本機 AI 選擇"
    except (OSError, HTTPException, ValueError, KeyError, TypeError, UnicodeError):
        pass
    finally:
        connection.close()
    return candidates[0], "本機 AI 未提供有效選擇，使用固定順序"


def run_iteration(job, state, run_dir, private_dir, pause, save, limit):
    offset = (run_dir / "events.jsonl").stat().st_size if (run_dir / "events.jsonl").is_file() else 0
    attempt = uuid4().hex
    state.update(offset=offset, phase="running", reason=None)
    save()
    args = [
        "--data", job["source"]["path"], "--run-dir", str(run_dir), "--private-dir", str(private_dir),
        "--run-id", state["runId"], "--digest", job["digest"], "--mode", job["source"]["mode"],
        "--device", state["device"], "--engine", state["engine"], "--budget", str(job["budget"]),
        "--attempt", attempt,
    ]
    if job.get("smokeTest"):
        os.environ["ESUR_ELECTRON_TEST"] = "1"
        args.append("--smoke-test")
    stop = Event()
    started = monotonic()
    prior = state["seconds"]
    reason = []

    def monitor():
        while not stop.is_set():
            state["seconds"] = prior + monotonic() - started
            if pause.is_file():
                reason[:] = ["user"]
            elif state["seconds"] >= limit:
                reason[:] = ["time"]
            elif shutil.disk_usage(run_dir).free < 1024**3:
                reason[:] = ["disk"]
            if reason:
                (run_dir / f".cancel-{attempt}").touch()
            save()
            stop.wait(1)

    watcher = Thread(target=monitor, daemon=True)
    original_argv = sys.argv
    sys.argv = [original_argv[0], *args]
    try:
        watcher.start()
        code = k4_iteration.main()
    finally:
        stop.set()
        watcher.join()
        sys.argv = original_argv
        state["seconds"] = prior + monotonic() - started
    if code != 0:
        return "failed"
    if (run_dir / "evaluation.json").is_file():
        return None
    return ("paused" if reason[0] == "user" else reason[0]) if reason else "failed"


def work(private_dir):
    root = private_dir / "esur-electron-iterations"
    folder = run_folder(root, read(root / "latest.json")["id"])
    job = read(folder / "background-job.json")
    request = read(folder / "background-request.json")
    state_file = folder / "background-state.json"
    pause = folder / f"pause-{UUID(request['session']).hex}"
    state = read(state_file) if state_file.is_file() else {
        "runId": folder.name, "engine": job["engine"], "device": job["device"],
        "seconds": 0, "offset": 0, "history": [],
    }
    if state.get("session") == request["session"] and state.get("phase") != "running":
        return
    interrupted = state.get("session") == request["session"]
    state["recoveries"] = state.get("recoveries", 0) + 1 if interrupted else 0
    state["session"] = request["session"]

    def save():
        state["updated"] = time()
        for retry in range(5):
            try:
                k4_runner.atomic_json(state_file, state)
                return
            except PermissionError:
                if retry == 4:
                    raise
                sleep(.05)

    limit = job["minutes"] * 60
    try:
        if state["recoveries"] > 2 and not pause.is_file():
            state.update(phase="failed", reason="interrupted")
            save()
            return
        while True:
            run_dir = run_folder(root, state["runId"])
            report_path = run_dir / "evaluation.json"
            if not report_path.is_file():
                if pause.is_file():
                    state.update(phase="paused", reason="user")
                    break
                if state["seconds"] >= limit:
                    state.update(phase="time", reason="time")
                    break
                if shutil.disk_usage(folder).free < 1024**3:
                    state.update(phase="disk", reason="disk")
                    break
                run_dir.mkdir(exist_ok=True)
                for name in ("selected-features.json", "feature-types.json", "data-mapping.json"):
                    if folder != run_dir and (folder / name).is_file() and not (run_dir / name).exists():
                        k4_runner.atomic_json(run_dir / name, read(folder / name))
                outcome = run_iteration(job, state, run_dir, private_dir, pause, save, limit)
                if outcome:
                    state.update(phase=outcome, reason=outcome)
                    break
            report = read(report_path)
            history = state["history"]
            history.append({
                "engine": state["engine"], "runId": state["runId"],
                "f1": report["tuned"]["f1"], "baselineF1": report["baseline"]["f1"],
                "ap": report["tuned"]["ap"], "recall": report["tuned"]["recall"],
                "fn": report["tuned"]["confusion_matrix"]["fn"],
            })
            if len(history) >= job["rounds"]:
                state.update(phase="complete", reason="rounds")
                break
            if len(history) >= 2:
                earlier = history[:-2]
                best = max(history[0]["baselineF1"], *(item["f1"] for item in earlier), -1)
                first, second = history[-2:]
                if first["f1"] - best < .001 and second["f1"] - max(best, first["f1"]) < .001:
                    state.update(phase="complete", reason="no_gain")
                    break
            engine, decision = next_engine(job["engines"], history, not pause.is_file() and not job.get("test"))
            if engine is None:
                state.update(phase="complete", reason="rounds")
                break
            if pause.is_file():
                state.update(phase="paused", reason="user")
            else:
                state.update(phase="running", reason="alternative_engine")
            state.update(runId=f"iteration-{uuid4()}", engine=engine, device="cpu", offset=0, decision=decision)
            save()
            if state["phase"] == "paused":
                return
    except Exception:
        state.update(phase="failed", reason="worker")
    save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("private_dir", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.private_dir / "esur-electron-iterations"
    if not (root / "latest.json").is_file():
        return
    if not args.worker:
        try:
            folder = run_folder(root, read(root / "latest.json")["id"])
            if not (folder / "background-request.json").is_file():
                return
            supervisor = root / "supervisor"
            supervisor.mkdir(exist_ok=True)
            with k4_iteration._lock(supervisor):
                command = [sys.executable, str(Path(__file__).resolve()), str(args.private_dir), "--worker"]
                for _ in range(4):
                    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL, check=False,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    if result.returncode == 0:
                        break
        except (OSError, ValueError, KeyError):
            return
        return
    try:
        with k4_iteration._lock(root):
            with (root / "background-worker.log").open("a", encoding="utf-8", buffering=1) as log:
                with redirect_stdout(log), redirect_stderr(log):
                    work(args.private_dir)
    except (OSError, ValueError, KeyError):
        return


if __name__ == "__main__":
    main()
