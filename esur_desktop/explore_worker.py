"""Detached, single-writer background worker for AI autonomous OOF exploration.

Supports >=24h bounded execution, live worker heartbeat, 4-stage atomic checkpoints,
5-fingerprint resume verification, strict single-writer locking, and bounded crash recovery.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
from time import monotonic, sleep, time
from uuid import UUID, uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esur_desktop import auto_explore, iai, k4_iteration, k4_runner


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_folder(root: Path, run_id: str) -> Path:
    if not run_id.startswith("explore-") or str(UUID(run_id[8:])) != run_id[8:]:
        raise ValueError("INVALID_EXPLORE_ID")
    return root / run_id


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_json_retry(path: Path, data: dict) -> None:
    for retry in range(6):
        try:
            k4_runner.atomic_json(path, data)
            return
        except PermissionError:
            if retry == 5:
                raise
            sleep(0.05)


def _cloud_transport(job: dict):
    is_test = os.environ.get("ESUR_ELECTRON_TEST") == "1"
    test_endpoint = os.environ.get("ESUR_EXPLORE_CLOUD_URL") if is_test else None
    endpoint = (test_endpoint or job.get("testCloudEndpoint")) if is_test else None
    timeout = int(float(os.environ.get("ESUR_EXPLORE_TEST_TIMEOUT_SEC", "120"))) if is_test else 120

    def _send(payload_bytes: bytes) -> bytes:
        return auto_explore.default_cloud_transport(payload_bytes, endpoint=endpoint, timeout=timeout)

    return _send


def _maybe_simulate_test_crash(folder: Path, stage_name: str) -> None:
    """Test-only hook (ESUR_ELECTRON_TEST=1): simulate an unexpected hard crash once at a chosen stage."""
    if os.environ.get("ESUR_ELECTRON_TEST") != "1":
        return
    target = os.environ.get("ESUR_EXPLORE_SIMULATE_CRASH_AT", "").strip()
    if target != stage_name:
        return
    marker = folder / f".simulated-crash-{stage_name}.done"
    if marker.is_file():
        return
    marker.write_text(_iso_now(), encoding="utf-8")
    os._exit(99)


def _default_budget_used() -> dict:
    return {
        "elapsedSeconds": 0.0,
        "roundsExecuted": 0,
        "cloudRequestsUsed": 0,
        "consecutiveFailures": 0,
        "autoRecoveriesUsed": 0,
        "unknownOutcomeRequests": 0,
    }


def _normalize_job_budgets(job: dict) -> dict:
    max_rounds = int(job.get("maxRounds", 4))
    max_minutes = int(job.get("maxMinutes", 60))
    max_cloud = int(job.get("maxCloudRequests", max(max_rounds * 3, 6)))
    max_failures = int(job.get("maxConsecutiveFailures", 3))
    auto_recover = bool(job.get("autoRecover", True))
    max_auto_recoveries = int(job.get("maxAutoRecoveries", 2))
    return {
        "maxRounds": max_rounds,
        "maxMinutes": max_minutes,
        "maxCloudRequests": max_cloud,
        "maxConsecutiveFailures": max_failures,
        "autoRecover": auto_recover,
        "maxAutoRecoveries": max_auto_recoveries,
    }


def work(private_dir: Path) -> None:
    root = private_dir / "esur-electron-explore"
    latest_path = root / "latest.json"
    if not latest_path.is_file():
        return
    folder = _run_folder(root, _read_json(latest_path)["id"])
    job = _read_json(folder / "job.json")
    request = _read_json(folder / "request.json")
    state_file = folder / "state.json"
    heartbeat_file = folder / "heartbeat.json"
    pause_marker = folder / f"pause-{UUID(request['session']).hex}"

    # Load existing NKUST iAI API key securely via existing local helper (never written to job/state/log)
    iai.load_startup_key(os.environ.get("LOCALAPPDATA"))

    budgets = _normalize_job_budgets(job)
    raw_goal = job.get("structuredGoal") or auto_explore.default_structured_goal()
    local_note = str(job.get("localNote") or "")
    worker_instance_id = f"wk-{uuid4().hex[:12]}"
    worker_pid = os.getpid()
    is_recovery = bool(request.get("recovery"))

    state = _read_json(state_file) if state_file.is_file() else {
        "id": job["id"],
        "phase": "running",
        "stage": "initializing",
        "reason": "",
        "stopDetail": "",
        "resumable": False,
        "model": job["model"],
        "baseline": job["baseline"],
        "seed": job["seed"],
        "structuredGoal": raw_goal,
        "localNote": local_note,
        "maxRounds": budgets["maxRounds"],
        "maxMinutes": budgets["maxMinutes"],
        "maxCloudRequests": budgets["maxCloudRequests"],
        "maxConsecutiveFailures": budgets["maxConsecutiveFailures"],
        "autoRecover": budgets["autoRecover"],
        "maxAutoRecoveries": budgets["maxAutoRecoveries"],
        "budgetUsed": _default_budget_used(),
        "elapsedSeconds": 0.0,
        "round": 0,
        "currentHypothesis": "",
        "currentStep": "正在載入並驗證 OOF 快取…",
        "nextDecision": "",
        "workerPid": worker_pid,
        "workerInstanceId": worker_instance_id,
        "lastHeartbeat": time(),
        "lastActivityAt": time(),
        "lastRequestNotice": "",
        "fingerprints": None,
        "pendingRequest": None,
        "pendingProposal": None,
        "baselineMetrics": None,
        "cacheStatus": None,
        "rounds": [],
        "updated": time(),
    }

    # Ensure backward-compatible fields exist
    budget_used = state.setdefault("budgetUsed", _default_budget_used())
    for k, v in _default_budget_used().items():
        budget_used.setdefault(k, v)
    budget_used["elapsedSeconds"] = float(budget_used.get("elapsedSeconds", state.get("elapsedSeconds", 0.0)))

    # Idempotency guard: if this exact session already reached a non-running terminal/paused state, do not re-run!
    if state.get("session") == request["session"] and state.get("phase") != "running":
        return

    # If a previous worker crashed while a cloud request was in-flight (never saved response), record unknown outcome!
    prev_pending_req = state.get("pendingRequest")
    if isinstance(prev_pending_req, dict) and prev_pending_req.get("status") == "in_flight":
        budget_used["unknownOutcomeRequests"] = int(budget_used.get("unknownOutcomeRequests", 0)) + 1
        state["lastRequestNotice"] = (
            f"第 {prev_pending_req.get('round', '?')} 輪先前的雲端請求（{prev_pending_req.get('requestId', '')[:8]}）"
            "在收到結果前中斷，狀態不明並已計入雲端請求預算（不保證雲端未扣次）。"
        )
        state["pendingRequest"] = None

    if is_recovery:
        budget_used["autoRecoveriesUsed"] = int(budget_used.get("autoRecoveriesUsed", 0)) + 1

    state["session"] = request["session"]
    state["phase"] = "running"
    state["stage"] = "initializing"
    state["reason"] = ""
    state["stopDetail"] = ""
    state["resumable"] = False
    state["workerPid"] = worker_pid
    state["workerInstanceId"] = worker_instance_id
    state["lastActivityAt"] = time()
    state["lastHeartbeat"] = time()

    hb_lock = threading.Lock()
    hb_stop = threading.Event()
    hb_interval = float(os.environ.get("ESUR_EXPLORE_HEARTBEAT_SEC", "3.0")) if os.environ.get("ESUR_ELECTRON_TEST") == "1" else 3.0

    def write_heartbeat() -> None:
        now_ts = time()
        with hb_lock:
            payload = {
                "id": job["id"],
                "session": request["session"],
                "workerInstanceId": worker_instance_id,
                "workerPid": worker_pid,
                "phase": state["phase"],
                "stage": state["stage"],
                "round": state["round"],
                "lastHeartbeat": now_ts,
                "lastActivityAt": state["lastActivityAt"],
            }
        try:
            _atomic_json_retry(heartbeat_file, payload)
        except OSError:
            pass

    def _hb_loop() -> None:
        while not hb_stop.wait(max(0.25, hb_interval)):
            write_heartbeat()

    hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    hb_thread.start()

    def save(touch_activity: bool = True) -> None:
        now_ts = time()
        with hb_lock:
            state["updated"] = now_ts
            state["lastHeartbeat"] = now_ts
            if touch_activity:
                state["lastActivityAt"] = now_ts
            snapshot = json.loads(json.dumps(state, ensure_ascii=False))
        _atomic_json_retry(state_file, snapshot)
        write_heartbeat()

    started = monotonic()
    prior_elapsed = float(budget_used["elapsedSeconds"])
    time_limit = float(budgets["maxMinutes"]) * 60.0
    max_rounds = budgets["maxRounds"]
    max_cloud_requests = budgets["maxCloudRequests"]
    max_consecutive_failures = budgets["maxConsecutiveFailures"]
    bootstrap_repeats = int(job.get("bootstrapRepeats", 250 if os.environ.get("ESUR_ELECTRON_TEST") == "1" else 1000))
    step_delay = float(os.environ.get("ESUR_EXPLORE_TEST_DELAY_SEC", "0")) if os.environ.get("ESUR_ELECTRON_TEST") == "1" else 0.0

    def sync_elapsed() -> float:
        elapsed = prior_elapsed + (monotonic() - started)
        rounded = round(elapsed, 2)
        state["elapsedSeconds"] = rounded
        budget_used["elapsedSeconds"] = rounded
        return elapsed

    save()

    try:
        # 1. Validate structured goal & load local OOF caches
        structured_goal = auto_explore.validate_structured_goal(raw_goal)
        state["structuredGoal"] = structured_goal

        source_mode = job.get("sourceMode", "real_r1")
        if source_mode == "synthetic" and job.get("syntheticPath"):
            bundle = auto_explore.load_synthetic_oof_bundle(Path(job["syntheticPath"]))
        else:
            cache_root = Path(job["cacheRoot"]) if job.get("cacheRoot") else None
            bundle = auto_explore.load_real_r1_bundle(private_dir=cache_root, seed=str(job["seed"]))
        manifest = bundle.public_manifest()

        current_fps = {
            **bundle.fingerprints(),
            "settingsFingerprint": auto_explore.compute_settings_fingerprint(
                baseline=str(job["baseline"]),
                seed=str(job["seed"]),
                model=str(job["model"]),
                structured_goal=structured_goal,
                max_rounds=max_rounds,
                max_minutes=budgets["maxMinutes"],
                max_cloud_requests=max_cloud_requests,
                max_consecutive_failures=max_consecutive_failures,
                auto_recover=budgets["autoRecover"],
                max_auto_recoveries=budgets["maxAutoRecoveries"],
            ),
        }

        # Verify all 5 fingerprints on resume/recovery!
        saved_fps = state.get("fingerprints")
        if isinstance(saved_fps, dict):
            mismatched = [k for k, v in current_fps.items() if saved_fps.get(k) != v]
            if mismatched:
                sync_elapsed()
                state.update(
                    phase="paused",
                    stage="paused",
                    reason="FINGERPRINT_MISMATCH",
                    stopDetail=f"續跑前指紋核對不一致（{', '.join(mismatched)}），為避免混用不同資料／快取／設定已停止續跑並保留原紀錄。",
                    resumable=False,
                    currentStep="指紋核對不一致（已阻止續跑）",
                    nextDecision="請以目前快取與設定建立新任務，已完成結果已安全保留。",
                )
                save()
                return
        else:
            state["fingerprints"] = current_fps

        state["baselineMetrics"] = manifest["baseline"]["metrics"]
        state["cacheStatus"] = {
            "rows": manifest["baseline"]["rows"],
            "positives": manifest["baseline"]["positives"],
            "models": manifest["models"],
            "scopes": manifest["scopes"],
            "cacheIssues": manifest["cacheIssues"],
            "replicationStatus": manifest["replicationStatus"],
        }
        save()
    except auto_explore.ExploreError as exc:
        sync_elapsed()
        state.update(
            phase="failed",
            stage="failed",
            reason=exc.code,
            stopDetail=exc.message,
            resumable=False,
            currentStep="OOF 快取或設定驗證未通過",
        )
        save()
        return
    except Exception:
        sync_elapsed()
        state.update(
            phase="failed",
            stage="failed",
            reason="CACHE_LOAD_ERROR",
            stopDetail="載入本機 OOF 快取時發生非預期錯誤。",
            resumable=False,
            currentStep="載入失敗",
        )
        save()
        return

    seen_fps = {
        item["fingerprint"]
        for item in state["rounds"]
        if item.get("status") == "executed" and item.get("fingerprint")
    }
    transport = _cloud_transport(job)
    # Local paths + free-text localNote are explicitly placed in second-layer forbidden strings
    forbidden_list = [
        str(private_dir),
        str(folder),
        str(job.get("syntheticPath") or ""),
    ]
    if len(local_note.strip()) >= 6:
        forbidden_list.append(local_note.strip())
    forbidden = tuple(s for s in forbidden_list if s)

    try:
        while True:
            executed_count = sum(1 for item in state["rounds"] if item.get("status") == "executed")
            budget_used["roundsExecuted"] = executed_count

            if executed_count >= max_rounds:
                sync_elapsed()
                state.update(
                    phase="complete",
                    stage="complete",
                    reason="rounds",
                    stopDetail=f"已完成設定的 {max_rounds} 輪探索。",
                    resumable=False,
                    currentStep="探索完成",
                    nextDecision="已達輪數上限，請檢視候選結果並由使用者決定是否凍結複驗。",
                )
                break

            if pause_marker.is_file():
                sync_elapsed()
                state.update(
                    phase="paused",
                    stage="paused",
                    reason="user",
                    stopDetail="使用者已暫停探索，已完成輪次與已消耗預算已保存，可隨時續跑。",
                    resumable=True,
                    currentStep="已暫停",
                    nextDecision="等待使用者點擊「續跑」。",
                )
                break

            if sync_elapsed() >= time_limit:
                state.update(
                    phase="complete",
                    stage="complete",
                    reason="time",
                    stopDetail=f"已達時間上限（{budgets['maxMinutes']} 分鐘）。",
                    resumable=False,
                    currentStep="已達時間上限",
                    nextDecision="已達時間預算，已保存所有已完成輪次。",
                )
                break

            next_round_no = executed_count + 1
            state["round"] = next_round_no

            # Stage 1 vs Stage 2/3: If a saved pendingProposal already exists from before an interruption,
            # resume local evaluation directly WITHOUT sending another cloud request!
            pending_prop = state.get("pendingProposal")
            if isinstance(pending_prop, dict) and isinstance(pending_prop.get("proposal"), dict):
                proposal = pending_prop["proposal"]
                state["stage"] = "proposal_validation"
                state["currentStep"] = f"第 {next_round_no}／{max_rounds} 輪：接續已保存提案並於本機驗證評估（未重複送雲端）…"
                save()
            else:
                if int(budget_used["cloudRequestsUsed"]) >= max_cloud_requests:
                    sync_elapsed()
                    state.update(
                        phase="complete",
                        stage="complete",
                        reason="cloud_requests_budget",
                        stopDetail=f"已達雲端請求上限（{budget_used['cloudRequestsUsed']}／{max_cloud_requests} 次），已保存所有已完成輪次。",
                        resumable=False,
                        currentStep="已達雲端請求上限",
                        nextDecision="雲端請求預算已用罄，請檢視已完成候選結果。",
                    )
                    break

                state["stage"] = "cloud_request"
                state["currentStep"] = f"第 {next_round_no}／{max_rounds} 輪：向高科 iAI（{job['model']}）請求實驗提案…"
                save()

                if step_delay > 0:
                    deadline = monotonic() + step_delay
                    while monotonic() < deadline:
                        if pause_marker.is_file():
                            break
                        sleep(0.05)
                    if pause_marker.is_file():
                        sync_elapsed()
                        state.update(
                            phase="paused",
                            stage="paused",
                            reason="user",
                            stopDetail="使用者已暫停探索，已完成輪次與已消耗預算已保存，可隨時續跑。",
                            resumable=True,
                            currentStep="已暫停",
                            nextDecision="等待使用者點擊「續跑」。",
                        )
                        break

                # Persist in-flight request + increment cloudRequestsUsed BEFORE sending HTTP!
                req_id = uuid4().hex
                budget_used["cloudRequestsUsed"] = int(budget_used["cloudRequestsUsed"]) + 1
                state["pendingRequest"] = {
                    "round": next_round_no,
                    "requestId": req_id,
                    "sentAt": _iso_now(),
                    "status": "in_flight",
                }
                save()

                _maybe_simulate_test_crash(folder, "cloud_request")

                try:
                    proposal, _sent = auto_explore.request_cloud_proposal(
                        model=job["model"],
                        structured_goal=structured_goal,
                        manifest=manifest,
                        history=state["rounds"],
                        round_index=next_round_no,
                        max_rounds=max_rounds,
                        elapsed_seconds=sync_elapsed(),
                        max_minutes=budgets["maxMinutes"],
                        cloud_requests_used=int(budget_used["cloudRequestsUsed"]),
                        max_cloud_requests=max_cloud_requests,
                        consecutive_failures=int(budget_used["consecutiveFailures"]),
                        max_consecutive_failures=max_consecutive_failures,
                        forbidden_strings=forbidden,
                        transport=transport,
                    )
                except auto_explore.CloudPlannerError as exc:
                    state["pendingRequest"] = None
                    budget_used["consecutiveFailures"] = int(budget_used["consecutiveFailures"]) + 1
                    sync_elapsed()
                    hard_stop = exc.code in ("CLOUD_AUTH", "CLOUD_QUOTA", "CLOUD_KEY_MISSING", "OUTBOUND_SCHEMA_BLOCKED", "OUTBOUND_FIREWALL_BLOCKED")
                    state.update(
                        phase="paused",
                        stage="paused",
                        reason=exc.code,
                        stopDetail=exc.message,
                        resumable=not hard_stop or exc.code in ("CLOUD_QUOTA", "CLOUD_AUTH"),
                        currentStep=f"雲端規劃暫停（{exc.code}）",
                        nextDecision="已保留已完成結果與已消耗預算；確認連線、金鑰或額度後可按「續跑」。",
                    )
                    break

                # Cloud response received -> save pendingProposal atomically and clear pendingRequest!
                state["pendingRequest"] = None
                state["pendingProposal"] = {
                    "round": next_round_no,
                    "requestId": req_id,
                    "receivedAt": _iso_now(),
                    "proposal": proposal,
                }
                state["stage"] = "proposal_validation"
                save()

            if pause_marker.is_file():
                sync_elapsed()
                state.update(
                    phase="paused",
                    stage="paused",
                    reason="user",
                    stopDetail="使用者已暫停探索，已完成輪次與本輪已收提案已保存，可隨時續跑。",
                    resumable=True,
                    currentStep="已暫停",
                    nextDecision="等待使用者點擊「續跑」。",
                )
                break

            state["currentHypothesis"] = str(proposal.get("hypothesis") or proposal.get("stop_reason") or "")
            state["stage"] = "local_evaluation"
            state["currentStep"] = f"第 {next_round_no}／{max_rounds} 輪：本機驗證提案與快取…"
            save()

            _maybe_simulate_test_crash(folder, "local_evaluation")

            def _on_step(msg: str) -> None:
                sync_elapsed()
                state["currentStep"] = f"第 {next_round_no}／{max_rounds} 輪：{msg}"
                save()

            try:
                outcome = auto_explore.execute_proposal(
                    bundle,
                    proposal,
                    seen_fingerprints=seen_fps,
                    bootstrap_repeats=bootstrap_repeats,
                    on_step=_on_step,
                )
            except auto_explore.ExploreError as exc:
                state["pendingProposal"] = None
                budget_used["consecutiveFailures"] = int(budget_used["consecutiveFailures"]) + 1
                sync_elapsed()
                state["rounds"].append({
                    "round": next_round_no,
                    "attempt": len(state["rounds"]) + 1,
                    "model": job["model"],
                    "fingerprint": "",
                    "status": "rejected",
                    "proposal": proposal if isinstance(proposal, dict) else {},
                    "actualParams": {},
                    "toolTrace": [],
                    "diagnostics": None,
                    "metrics": None,
                    "paired": None,
                    "thresholdCheck": None,
                    "errorCode": exc.code,
                    "errorMessage": exc.message,
                    "errorSummary": exc.summary,
                    "evidenceTag": auto_explore.EVIDENCE_TAG_EXPLORE,
                    "timestamp": _iso_now(),
                })
                if int(budget_used["consecutiveFailures"]) >= max_consecutive_failures:
                    state.update(
                        phase="paused",
                        stage="paused",
                        reason=exc.code,
                        stopDetail=f"連續 {budget_used['consecutiveFailures']} 次提案未通過本機驗證（{exc.code}：{exc.message}），已保留已完成結果，可調整或續跑。",
                        resumable=True,
                        currentStep="提案驗證未通過（已暫停）",
                        nextDecision="已將固定錯誤碼與摘要寫入紀錄；續跑時會要求 AI 改提新方向。",
                    )
                    break
                state["nextDecision"] = f"本機已攔截無效／無解提案（{exc.code}），下一輪將回傳固定錯誤碼與數值摘要供 AI 改提方案。"
                save()
                continue

            # Stage 4: Persist verified result atomically & clear pendingProposal
            state["stage"] = "persisting_result"
            budget_used["consecutiveFailures"] = 0

            if outcome["status"] == "stopped":
                state["pendingProposal"] = None
                sync_elapsed()
                state["rounds"].append({
                    "round": next_round_no,
                    "attempt": len(state["rounds"]) + 1,
                    "model": job["model"],
                    "fingerprint": outcome["fingerprint"],
                    "status": "stopped",
                    "proposal": outcome["proposal"],
                    "actualParams": {},
                    "toolTrace": [],
                    "diagnostics": None,
                    "metrics": None,
                    "paired": None,
                    "thresholdCheck": None,
                    "errorCode": "",
                    "errorMessage": "",
                    "errorSummary": None,
                    "stopReason": outcome["stopReason"],
                    "evidenceTag": outcome["evidenceTag"],
                    "timestamp": _iso_now(),
                })
                state.update(
                    phase="complete",
                    stage="complete",
                    reason="ai_stop",
                    stopDetail=outcome["stopReason"],
                    resumable=False,
                    currentStep="AI 決策停止",
                    nextDecision=f"AI 依證據停止：{outcome['stopReason']}",
                )
                break

            # Final dedup guard so an already-persisted candidate can NEVER be appended twice
            if outcome["fingerprint"] in seen_fps:
                state["pendingProposal"] = None
                save()
                continue

            seen_fps.add(outcome["fingerprint"])
            sync_elapsed()
            decision_note = "完成診斷，下一輪交由 AI 依核准彙總提出候選方案。"
            if outcome.get("paired") and "all" in outcome["paired"]:
                p = outcome["paired"]["all"]
                decision_note = (
                    f"相對 R1：ΔF1 {p['delta_f1']:+.5f} · ΔRecall {p['delta_recall']:+.5f} · "
                    f"修正誤報 {p['corrected_fp']}／增加誤報 {p['added_fp']} · "
                    f"救回陽性 {p['rescued_positive']}／新增漏判 {p['added_fn']}（交由 AI 判斷下一步）"
                )
            elif outcome.get("metrics") and "all" in outcome["metrics"]["pooled"]:
                m = outcome["metrics"]["pooled"]["all"]
                decision_note = f"整體 F1={m['f1']:.5f} · Precision={m['precision']:.5f} · Recall={m['recall']:.5f} · FP={m['fp']} · FN={m['fn']}"

            state["rounds"].append({
                "round": next_round_no,
                "attempt": len(state["rounds"]) + 1,
                "model": job["model"],
                "fingerprint": outcome["fingerprint"],
                "status": "executed",
                "proposal": outcome["proposal"],
                "actualParams": outcome["actualParams"],
                "toolTrace": outcome["toolTrace"],
                "diagnostics": outcome["diagnostics"],
                "metrics": outcome["metrics"],
                "paired": outcome["paired"],
                "thresholdCheck": outcome.get("thresholdCheck"),
                "errorCode": "",
                "errorMessage": "",
                "errorSummary": None,
                "stopReason": "",
                "evidenceTag": outcome["evidenceTag"],
                "decisionNote": decision_note,
                "timestamp": _iso_now(),
            })
            budget_used["roundsExecuted"] = sum(1 for item in state["rounds"] if item.get("status") == "executed")
            state["pendingProposal"] = None
            state["nextDecision"] = decision_note
            save()
    except Exception:
        sync_elapsed()
        state.update(
            phase="failed",
            stage="failed",
            reason="WORKER_ERROR",
            stopDetail="背景探索程序發生非預期錯誤，已完成輪次與預算紀錄已保留，可續跑。",
            resumable=True,
            currentStep="背景程序異常",
        )
    finally:
        hb_stop.set()
        hb_thread.join(timeout=1.0)
        save(touch_activity=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("private_dir", type=Path)
    args = parser.parse_args()
    root = args.private_dir / "esur-electron-explore"
    root.mkdir(parents=True, exist_ok=True)
    try:
        with k4_iteration._lock(root):
            with (root / "explore-worker.log").open("a", encoding="utf-8", buffering=1) as log:
                with redirect_stdout(log), redirect_stderr(log):
                    work(args.private_dir)
    except (OSError, ValueError, KeyError):
        return


if __name__ == "__main__":
    main()
