"""Budgeted experiments on prepared binary tables with a sealed group holdout."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from shutil import copyfile, rmtree
import threading
from time import monotonic, sleep, time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd

from surgery_risk.cross_validation import create_cv_splits
from surgery_risk.threshold_optimizer import optimize_f1_threshold
from . import exploration_features as features_engine, iai, prepared_training, project_identity
from .k4_iteration import _lock
from .k4_runner import _binary_metrics, atomic_json, atomic_npz
from .auto_explore import ExploreError, select_threshold_exact


BASELINES = ("catboost", "lightgbm")
ENGINES = (*BASELINES, "xgboost", "logistic")
FORMAT = 1
SEED = 20260914
ACTIVE = frozenset(("ready", "running"))
RESUMABLE = frozenset(("ready", "running", "paused", "planner_failed", "interrupted"))
TERMINAL_CACHEABLE = frozenset(("complete", "paused", "failed", "no_feasible_model", "time_limit", "fit_limit", "planner_failed"))
DEFAULT_GOAL = {"objective": "f1", "target": None, "max_f1_drop": None}
PLANNERS = ("local", "hybrid", "cloud")
_CACHE_LOCK = threading.Lock()
_BUNDLE_CACHE: OrderedDict[tuple, tuple[dict, list]] = OrderedDict()
_BUNDLE_CACHE_LIMIT = 8
_GOAL_RECORD_CACHE: dict[str, tuple[tuple[int, int, int, int], dict]] = {}
_MODEL_SUFFIXES = {"catboost": "cbm", "lightgbm": "txt", "xgboost": "ubj", "logistic": "json"}


def _fit_threads() -> int:
    override = os.environ.get("ESUR_TRAIN_THREADS")
    if override:
        try:
            parsed = int(override)
            if 1 <= parsed <= 64:
                return parsed
        except ValueError:
            pass
    cpus = os.cpu_count() or 4
    return max(2, min(8, cpus - 2 if cpus >= 4 else cpus))
FOCUSES = {
    "median": {"preprocessing": "median"}, "missing_flags": {"preprocessing": "missing_flags"},
    "signed_log": {"preprocessing": "signed_log"}, "protect_codes": {"typing": "protect_codes"},
    "numeric_only": {"ablation": "numeric_only"}, "categorical_only": {"ablation": "categorical_only"},
    "drop_sparse": {"ablation": "drop_sparse"},
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def runtime_signature():
    runtime = {p: version(p) for p in ("catboost", "lightgbm", "xgboost", "numpy", "scipy", "scikit-learn", "pandas")}
    source_code = fingerprint({p.name: file_sha(p) for p in (
        Path(__file__), Path(prepared_training.__file__), Path(features_engine.__file__),
        Path(__file__).with_name("auto_explore.py"),
    )})
    return runtime, source_code


def bounded_integer(value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"請提供 {lower} 到 {upper} 的整數。")
    return value


def validate_budget(candidates, minutes, requests, min_recall):
    if min_recall is not None and (type(min_recall) not in (float, int) or not 0 <= min_recall <= 1):
        raise ValueError("Recall 下限須介於 0 和 1。")
    return {
        "candidates": bounded_integer(candidates, 3, 20),
        "minutes": bounded_integer(minutes, 1, 1440),
        "requests": bounded_integer(requests, 0, 40),
        "min_recall": min_recall,
    }


def validate_goal(objective="f1", target=None, max_f1_drop=None):
    if objective not in ("f1", "recall"):
        raise ValueError("目標須為 F1 或 Recall。")
    if any(value is not None and (type(value) not in (int, float) or not 0 <= value <= 1)
           for value in (target, max_f1_drop)):
        raise ValueError("目標分數與最大 F1 降幅須介於 0 和 1。")
    if objective == "recall" and max_f1_drop is None:
        raise ValueError("以 Recall 為目標時，請指定允許的 F1 降幅（0 代表不可下降）。")
    return {"objective": objective, "target": target, "max_f1_drop": max_f1_drop}


def job_folder(root: Path, run_id: str) -> Path:
    if not isinstance(run_id, str) or not re.fullmatch(r"autonomous-[a-f0-9]{32}", run_id):
        raise ValueError("自主訓練任務代號無效。")
    folder = root / run_id
    if not (folder / "job.json").is_file():
        raise ValueError("找不到這個自主訓練任務。")
    return folder


def read_status(folder: Path) -> dict:
    report = read_json(folder / "state.json")
    keys = ("id", "phase", "stage", "elapsed", "fits", "requests", "winner", "candidates", "holdout",
            "holdout_reused", "budget", "pid", "reason", "stop_code", "goal_status", "goal_reference_f1",
            "events", "pending", "local_proposals", "local_fallback")
    result = {k: report[k] for k in keys if k in report}
    # The writer owns the OS lock for its entire run, so reopens can distinguish a crash from a live PID.
    if result["phase"] == "running":
        try:
            with _lock(folder):
                latest = read_json(folder / "state.json")
                if latest != report:
                    result = {k: latest[k] for k in keys if k in latest}
                if result["phase"] == "running":
                    result.update(phase="interrupted", reason="背景程序中斷，可從保留的檢查點續跑。")
        except OSError:
            pass
    result["pause_requested"] = result["phase"] in ACTIVE and (folder / "pause").exists()
    return result


def goal_record(folder: Path) -> dict:
    job_path = folder / "job.json"
    state_path = folder / "state.json"
    key = str(folder.resolve())
    try:
        j_stat = job_path.stat()
        s_stat = state_path.stat()
        stamp = (j_stat.st_mtime_ns, j_stat.st_size, s_stat.st_mtime_ns, s_stat.st_size)
    except OSError:
        stamp = None
    if stamp is not None:
        with _CACHE_LOCK:
            cached = _GOAL_RECORD_CACHE.get(key)
            if cached is not None and cached[0] == stamp:
                return copy.deepcopy(cached[1])
    job = read_json(job_path)
    status = read_status(folder)
    record = {**status, "goal": job.get("goal", DEFAULT_GOAL),
              "planner_mode": job.get("planner_mode", "cloud"), "parent_id": job.get("parent_id"),
              "project_id": job.get("project_id", "project-" + job["data_sha"][:16]),
              "project_title": job.get("project_title"),
              "focus": job.get("focus", ""),
              "dataset_summary": job.get("dataset_summary"),
              "quality_summary": job.get("quality_summary"),
              "resumable": False, "created": job.get("created", j_stat.st_mtime if stamp else job_path.stat().st_mtime)}
    if stamp is not None and status.get("phase") in TERMINAL_CACHEABLE and not status.get("pause_requested"):
        with _CACHE_LOCK:
            if len(_GOAL_RECORD_CACHE) >= 256:
                _GOAL_RECORD_CACHE.clear()
            _GOAL_RECORD_CACHE[key] = (stamp, copy.deepcopy(record))
    return record


def goal_records(root: Path) -> list[dict]:
    latest = resolve_job(root) if (root / "latest.json").is_file() else None
    records = []
    for folder in root.glob("autonomous-*"):
        if (folder / "job.json").is_file() and (folder / "state.json").is_file():
            records.append(goal_record(folder))
    active = any(row["phase"] in ACTIVE for row in records)
    for row in records:
        row["resumable"] = (row["phase"] in RESUMABLE - {"running"}
                            and (not active or latest is not None and row["id"] == latest.name))
    return sorted(records, key=lambda row: (row["created"], row["id"]), reverse=True)


def resolve_job(root: Path, run_id: str = "") -> Path:
    if not run_id:
        if not (root / "latest.json").is_file():
            raise ValueError("尚未建立自主訓練任務。")
        run_id = read_json(root / "latest.json")["id"]
    return job_folder(root, run_id)


def change_job(root: Path, run_id: str, action: str) -> dict:
    with _lock(root):
        folder = resolve_job(root, run_id)
        latest = resolve_job(root)
        status = read_status(folder)
        marker = folder / "pause"
        if action == "pause":
            if folder != latest or status["phase"] not in ACTIVE:
                raise ValueError("目前沒有執行中的自主訓練。")
            marker.touch()
            return {**status, "pause_requested": True}
        if (action != "resume" or status["phase"] not in RESUMABLE - {"running"}
                or folder != latest and read_status(latest)["phase"] in ACTIVE):
            raise ValueError("目前的自主訓練無法續跑。")
        try:
            with _lock(folder):
                state_path = folder / "state.json"
                state = read_json(state_path)
                if state["phase"] not in RESUMABLE:
                    raise ValueError("目前的自主訓練無法續跑。")
                marker.unlink(missing_ok=True)
                atomic_json(state_path, {**state, "phase": "ready", "pid": None})
                if folder != latest:
                    atomic_json(root / "latest.json", {"id": run_id})
        except OSError as exc:
            raise ValueError("目前仍有工作者執行，請等安全停止後再續跑。") from exc
        return read_status(folder)


def delete_job(root: Path, run_id: str) -> None:
    if not root.is_dir():
        raise ValueError("找不到這個自主訓練任務。")
    with _lock(root):
        folder = job_folder(root, run_id)
        status = read_status(folder)
        if status.get("phase") in ACTIVE:
            raise ValueError("此自主訓練任務正在執行中，請先暫停後再刪除。")
        try:
            with _lock(folder):
                pass
        except OSError as exc:
            raise ValueError("此任務仍有背景程序使用中，請稍後再試。") from exc
        clear_bundle_cache()
        rmtree(folder)
        pointer = root / "latest.json"
        if pointer.is_file():
            try:
                current_latest = read_json(pointer).get("id")
            except (OSError, ValueError):
                current_latest = None
            if current_latest == run_id or not current_latest:
                remaining = []
                for candidate in root.glob("autonomous-*"):
                    job_path = candidate / "job.json"
                    if job_path.is_file() and (candidate / "state.json").is_file():
                        try:
                            created = float(read_json(job_path).get("created", job_path.stat().st_mtime))
                        except (OSError, ValueError, TypeError):
                            created = 0.0
                        remaining.append((created, candidate.name))
                if remaining:
                    remaining.sort(reverse=True)
                    atomic_json(pointer, {"id": remaining[0][1]})
                else:
                    pointer.unlink(missing_ok=True)


def create_job(root: Path, source: Path, expected_sha: str, mapping: dict, budget: dict, model: str, exclude=(), goal=None,
               planner_mode="cloud", parent_id="", project_title="", focus="", quality_summary=None) -> str:
    if source.suffix.lower() not in (".csv", ".xlsx") or not iai.MODEL_ALIAS.fullmatch(model):
        raise ValueError("請使用已匯入的 CSV 或 XLSX 與有效的規劃模型。")
    budget = validate_budget(**budget)
    goal = validate_goal(**(goal or {}))
    if planner_mode not in PLANNERS or (planner_mode != "local" and not budget["requests"]):
        raise ValueError("雲端規劃需要至少一次請求預算。")
    if planner_mode == "local":
        budget["requests"] = 0
    if not isinstance(project_title, str) or len(project_title.strip()) > 64:
        raise ValueError("專案名稱最多 64 個字。")
    if not isinstance(focus, str) or (focus and focus not in FOCUSES):
        raise ValueError("指定的優先變更無效。")
    root.mkdir(parents=True, exist_ok=True)
    with _lock(root):
        pointer = root / "latest.json"
        if pointer.exists():
            previous = job_folder(root, read_json(pointer)["id"])
            if read_status(previous)["phase"] in ACTIVE:
                raise ValueError("已有尚未結束的自主訓練，請先處理目前任務。")
        run_id = f"autonomous-{uuid4().hex}"
        folder = root / run_id
        folder.mkdir()
        data = folder / f"training-data{source.suffix.lower()}"
        try:
            copyfile(source, data)
            if file_sha(data) != expected_sha:
                raise ValueError("準備後訓練資料已變更，請重新建立草案。")
            table = prepared_training.read_table(data, mapping)
            identity = project_identity.identify(table)
            project = "project-" + identity[:16]
            reference = None
            if parent_id:
                parent = job_folder(root, parent_id)
                original = read_json(parent / "job.json")
                if read_status(parent)["phase"] != "complete" or project_identity.job_identity(parent, original) != identity:
                    raise ValueError("分支須沿用已完成任務的資料與欄位定義。")
                project = original.get("project_id", "project-" + original["data_sha"][:16])
                project_title = original.get("project_title") or project_title
                parent_state = read_status(parent)
                winner = next(row["recipe"] for row in parent_state["candidates"] if row["ref"] == parent_state["winner"])
                if winner["action"] == "fit":
                    reference = winner
            holdout_reused = _has_revealed_holdout(root, identity, expected_sha)
        except Exception:
            data.unlink(missing_ok=True)
            folder.rmdir()
            raise
        job = {
            "format": FORMAT, "id": run_id, "data": data.name, "data_sha": expected_sha,
            "mapping": mapping, "budget": budget, "model": model, "seed": SEED, "exclude": list(exclude),
            "goal": goal, "created": time(),
            "data_identity": identity, "project_id": project, "project_title": project_title.strip() or None,
            "parent_id": parent_id or None, "planner_mode": planner_mode,
            "focus": focus, "reference_recipe": reference,
            "quality_summary": quality_summary,
            "dataset_summary": {"rows": len(table.truth), "positives": int(table.truth.sum()),
                                "groups": int(len(set(table.groups))), "features": int(len(table.frame.columns.difference(exclude)))},
        }
        atomic_json(folder / "job.json", job)
        atomic_json(folder / "state.json", {
            "id": run_id, "phase": "ready", "stage": "split", "budget": budget, "elapsed": 0.0,
            "fits": 0, "requests": 0, "candidates": [], "winner": None, "pid": None, "reason": "",
            "job_sha": fingerprint(job), "holdout_reused": holdout_reused, "events": [],
        })
        atomic_json(pointer, {"id": run_id})
    return run_id


def _has_revealed_holdout(root, identity, data_sha):
    for existing in root.glob("autonomous-*/job.json"):
        folder = existing.parent
        if not (folder / "report.md").is_file():
            continue
        previous = read_json(existing)
        if previous["data_sha"] == data_sha or project_identity.job_identity(folder, previous) == identity:
            return True
    return False


def focused_recipe(focus, reference=None):
    anchor = reference or {"action": "fit", "engine": "catboost", "trees": 60, "depth": 5, "l2": 3, "weight": 1}
    return validate_proposal({**anchor, **FOCUSES[focus]}, [])


def local_proposal(candidates, routing_available, objective="f1", focus="", reference=None):
    """Walk an immutable, bounded candidate sequence using the active workspace only."""
    known = [item["recipe"] for item in candidates]
    bases = {"action": "fit", "trees": 100, "depth": 5, "l2": 3, "weight": 1}
    priority = []
    if focus:
        priority.append(focused_recipe(focus, reference))
    choices = [*priority, {**bases, "engine": "xgboost"},
               {"action": "fit", "engine": "logistic", "l2": 3, "weight": 1},
               {**bases, "engine": "lightgbm", "preprocessing": "missing_flags"}]
    models = [row for row in candidates if row["recipe"]["action"] == "fit" and row.get("metrics")]
    ranked = sorted(models, key=lambda row: (row["metrics"][objective], row["metrics"]["f1"], row["metrics"]["ap"]), reverse=True)
    if len(ranked) > 1:
        members = [item["ref"] for item in ranked[:2]]
        choices.append({"action": "blend", "members": sorted(members)})
        if routing_available and all(item.get("groups") for item in ranked[:2]):
            first = max(ranked[:2], key=lambda row: row["groups"]["complete"][objective])
            second = next(row for row in ranked[:2] if row["ref"] != first["ref"])
            choices.append({"action": "route", "members": [first["ref"], second["ref"]]})
    choices.extend({**bases, "engine": engine, **changes} for engine in ENGINES[:-1] for changes in (
        {"weight": 2}, {"weight": 4}, {"typing": "protect_codes"}, {"preprocessing": "median"},
        {"preprocessing": "signed_log"}, {"ablation": "drop_sparse"},
    ))
    return next((choice for choice in choices if choice not in known), {"action": "stop"})


class PauseRun(Exception):
    pass


def _split(table, seed):
    outer, _ = create_cv_splits(table.truth, table.groups, n_splits=5, seed=seed)
    dev, holdout = outer[0]
    inner, _ = create_cv_splits(table.truth[dev], table.groups[dev], n_splits=3, seed=seed)
    if np.intersect1d(table.groups[dev], table.groups[holdout]).size:
        raise ValueError("開發集與保留集包含重疊的病患分組。")
    if any(set(table.truth[ids]) != {0, 1} for ids in (dev, holdout)):
        raise ValueError("開發集與保留集均須至少含一筆陽性及陰性。")
    for train, valid in inner:
        if set(table.truth[dev[train]]) != {0, 1} or set(table.truth[dev[valid]]) != {0, 1}:
            raise ValueError("開發集分折不足以供兩類 OOF 評估。")
    return dev, holdout, inner


def _categorical(panel, cats, train_size):
    vocab = {name: panel[name].iloc[:train_size].dropna().unique().tolist() for name in cats}
    for name, levels in vocab.items():
        panel[name] = pd.Categorical(panel[name], categories=levels)
    return vocab


def _fit(table, train, valid, recipe, seed):
    features = tuple(table.frame.columns)
    overrides = (features_engine.code_overrides(table.frame, train)
                 if recipe.get("typing") == "protect_codes" else None)
    panel, original_cats = prepared_training.feature_view(table, features, train, valid, overrides)
    count = len(train)
    panel, transform = features_engine.fit_transform(panel, original_cats, count, recipe)
    cats = [name for name in original_cats if name in panel]
    threads = _fit_threads()
    options = dict(random_seed=seed, thread_count=threads, verbose=False, allow_writing_files=False)
    vocabulary = {}
    linear = None
    if recipe["engine"] == "catboost":
        from catboost import CatBoostClassifier
        clf = CatBoostClassifier(
            iterations=recipe["trees"], depth=recipe["depth"], l2_leaf_reg=recipe["l2"],
            learning_rate=0.05, class_weights=[1, recipe["weight"]], **options,
        )
        clf.fit(panel.iloc[:count], table.truth[train], cat_features=cats)
    elif recipe["engine"] == "lightgbm":
        from lightgbm import LGBMClassifier
        vocabulary = _categorical(panel, cats, count)
        clf = LGBMClassifier(
            n_estimators=recipe["trees"], max_depth=recipe["depth"], reg_lambda=recipe["l2"],
            learning_rate=0.05, scale_pos_weight=recipe["weight"], random_state=seed, n_jobs=threads,
            device_type="cpu", verbosity=-1, deterministic=True, force_col_wise=True,
        )
        clf.fit(panel.iloc[:count], table.truth[train])
    elif recipe["engine"] == "xgboost":
        from xgboost import XGBClassifier
        vocabulary = _categorical(panel, cats, count)
        clf = XGBClassifier(
            n_estimators=recipe["trees"], max_depth=recipe["depth"], reg_lambda=recipe["l2"],
            learning_rate=0.05, scale_pos_weight=recipe["weight"], random_state=seed, n_jobs=threads,
            device="cpu", tree_method="hist", enable_categorical=True,
        )
        clf.fit(panel.iloc[:count], table.truth[train])
    else:
        from sklearn.linear_model import LogisticRegression
        panel, linear = features_engine.logistic_design(panel, cats, size=count)
        clf = LogisticRegression(C=1.0 / recipe["l2"], class_weight={0: 1, 1: recipe["weight"]},
                                 max_iter=1000, random_state=seed)
        clf.fit(panel[:count], table.truth[train])
    if list(clf.classes_) != [0, 1]:
        raise ValueError("模型的分類順序不符。")
    return (
        clf, np.asarray(clf.predict_proba(panel[count:] if linear is not None else panel.iloc[count:])[:, 1], dtype=float),
        {"categorical": original_cats, "vocabulary": vocabulary, "transform": transform, "linear": linear},
    )


def _pick_threshold(truth, prob, floor, objective="f1", min_f1=None):
    if floor is None and objective == "f1" and min_f1 is None:
        return float(optimize_f1_threshold(truth, prob).threshold)
    return float(select_threshold_exact(
        truth, prob, objective="max_recall" if objective == "recall" else "f1_with_min_recall",
        min_recall=0.0 if floor is None else floor, min_f1=min_f1,
    )["threshold"])


def validate_proposal(raw, candidates):
    if not isinstance(raw, dict):
        raise ValueError("計畫格式無效。")
    action = raw.get("action")
    if action == "stop" and set(raw) == {"action"}:
        return raw
    if action == "fit":
        core = {"action", "engine", "l2", "weight"}
        variants = {"preprocessing": features_engine.PREPROCESSING, "typing": features_engine.TYPING,
                    "ablation": features_engine.ABLATIONS}
        if raw.get("engine") != "logistic":
            core |= {"trees", "depth"}
        if not core <= set(raw) <= core | variants.keys():
            raise ValueError("候選的設定欄位不符。")
        l2 = raw["l2"]
        if raw["engine"] not in ENGINES or type(l2) not in (int, float) or not 1 <= l2 <= 20:
            raise ValueError("演算法或 L2 超出範圍。")
        if raw["engine"] != "logistic":
            bounded_integer(raw["trees"], 30, 250)
            bounded_integer(raw["depth"], 3, 8)
        if type(raw["weight"]) is not int or raw["weight"] not in (1, 2, 4):
            raise ValueError("陽性權重只接受 1、2 或 4。")
        for key, values in variants.items():
            if raw.get(key, values[0]) not in values:
                raise ValueError("特徵處理方式超出範圍。")
        recipe = {key: value for key, value in raw.items() if key not in variants or value != variants[key][0]}
        if recipe["engine"] == "logistic" and recipe.get("preprocessing") == "median":
            del recipe["preprocessing"]
        return recipe
    if action in ("blend", "route") and set(raw) == {"action", "members"}:
        members = raw["members"]
        choices = {c["ref"] for c in candidates if c["recipe"]["action"] == "fit" and not c.get("unavailable_code")}
        if (isinstance(members, list) and len(members) == 2
                and all(isinstance(member, str) and member in choices for member in members)
                and members[0] != members[1]):
            return {"action": action, "members": sorted(members) if action == "blend" else members}
    raise ValueError("提案須為支援的模型、等權融合、依缺失分流或停止。")


def cloud_plan(model, summary, timeout):
    from .deep_assistant import default_deep_iai_transport, _validate_deep_outbound

    system = (
        "你規劃二元分類實驗，只看開發 OOF 彙總。依過去 F1、Recall、AP、FP、FN 選下一步，"
        "不可選重複設定。只回一個 JSON。fit 格式為 action、engine(catboost/lightgbm/xgboost/logistic)、"
        "l2(1–20數值)、weight(1/2/4)；樹模型另填 trees(30–250整數)、depth(3–8整數)。"
        "可選 preprocessing(native/median/missing_flags/signed_log)、typing(auto/protect_codes)、"
        "ablation(all/numeric_only/categorical_only/drop_sparse)。"
        "blend 或 route 格式為 action、members(兩個已擬合的候選代號)。blend 等權，route 完整列用第一個、"
        "有缺失欄的列用第二個，只有開發彙總顯示兩群可用時才試。也可回 action=stop。"
    )
    payload = {"model": model, "temperature": 0, "max_tokens": 500,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": json.dumps(summary, allow_nan=False)}]}
    _validate_deep_outbound(payload, ())
    endpoint = os.environ.get("ESUR_AUTONOMOUS_CLOUD_URL") if os.environ.get("ESUR_ELECTRON_TEST") == "1" else None
    raw = default_deep_iai_transport(json.dumps(payload, ensure_ascii=False).encode(), endpoint=endpoint, timeout=timeout)
    content = json.loads(raw)["choices"][0]["message"]["content"].strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(content)


def _bundle_signature(folder: Path, bundle: dict) -> tuple:
    resolved = str(folder.resolve())
    from .file_revision import file_revision
    parts = [resolved, file_revision(folder / "bundle.json")]
    for index, member in enumerate(bundle["members"]):
        suffix = _MODEL_SUFFIXES[member["engine"]]
        parts.append(file_revision(folder / f"model-{index}.{suffix}"))
    return tuple(parts)


def _load_bundle_models(folder: Path, *, use_cache: bool = True) -> tuple[dict, list]:
    bundle = read_json(folder / "bundle.json")
    key = _bundle_signature(folder, bundle) if use_cache else None
    if key is not None:
        with _CACHE_LOCK:
            cached = _BUNDLE_CACHE.get(key)
            if cached is not None:
                _BUNDLE_CACHE.move_to_end(key)
                return cached
    models = []
    for index, member in enumerate(bundle["members"]):
        engine = member["engine"]
        if engine == "catboost":
            from catboost import CatBoostClassifier
            model = CatBoostClassifier()
            model.load_model(str(folder / f"model-{index}.cbm"))
            models.append(model)
        elif engine == "logistic":
            parameter = read_json(folder / f"model-{index}.json")
            models.append((np.asarray(parameter["coef"], dtype=float), float(parameter["intercept"])))
        elif engine == "xgboost":
            from xgboost import XGBClassifier
            model = XGBClassifier(enable_categorical=True)
            model.load_model(str(folder / f"model-{index}.ubj"))
            models.append(model)
        else:
            from lightgbm import Booster
            models.append(Booster(model_file=str(folder / f"model-{index}.txt")))
    entry = (bundle, models)
    if key is not None:
        with _CACHE_LOCK:
            _BUNDLE_CACHE[key] = entry
            _BUNDLE_CACHE.move_to_end(key)
            while len(_BUNDLE_CACHE) > _BUNDLE_CACHE_LIMIT:
                _BUNDLE_CACHE.popitem(last=False)
    return entry


def clear_bundle_cache() -> None:
    with _CACHE_LOCK:
        _BUNDLE_CACHE.clear()
        _GOAL_RECORD_CACHE.clear()


def predict_bundle(folder: Path, frame: pd.DataFrame, *, use_cache: bool = True) -> np.ndarray:
    bundle, models = _load_bundle_models(folder, use_cache=use_cache)
    features = tuple(bundle["features"])
    if frame.columns.has_duplicates or not set(features).issubset(frame.columns) or not len(frame):
        raise ValueError("輸入缺少模型需要的欄位、重複欄名或資料列。")
    raw = frame.loc[:, list(features)].fillna("").astype(str).apply(lambda col: col.str.strip())
    scores = []
    for member, model in zip(bundle["members"], models, strict=True):
        choices = {name: "categorical" if f"feature_{i}" in member["categorical"] else "numeric"
                   for i, name in enumerate(features, 1)}
        view, _ = prepared_training.feature_view(
            SimpleNamespace(frame=raw, categorical=()), features, np.arange(len(raw)), np.empty(0, dtype=int), choices,
        )
        view = features_engine.apply_transform(view, member["categorical"], member.get("transform"))
        if member["engine"] == "catboost":
            scores.append(model.predict_proba(view)[:, 1])
        elif member["engine"] == "logistic":
            from scipy.special import expit
            design, _ = features_engine.logistic_design(
                view, [name for name in member["categorical"] if name in view], member["linear"],
            )
            coef, intercept = model
            scores.append(expit(design @ coef + intercept))
        else:
            for name, levels in member["vocabulary"].items():
                view[name] = pd.Categorical(view[name], categories=levels)
            if member["engine"] == "xgboost":
                scores.append(model.predict_proba(view)[:, 1])
            else:
                scores.append(model.predict(view))
    return features_engine.combine(scores, bundle.get("action", "blend"), raw)


def _save_native_model(folder, index, engine, model):
    if engine == "catboost":
        model.save_model(str(folder / f"model-{index}.cbm"))
    elif engine == "xgboost":
        model.save_model(str(folder / f"model-{index}.ubj"))
    elif engine == "logistic":
        atomic_json(folder / f"model-{index}.json", {
            "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        })
    else:
        model.booster_.save_model(str(folder / f"model-{index}.txt"))


def run(folder: Path, planner=cloud_plan):
    with _lock(folder):
        _run(folder, planner)


def _run(folder, planner):
    path = folder / "state.json"
    job, state = read_json(folder / "job.json"), read_json(path)
    if state["phase"] not in RESUMABLE:
        return
    data = folder / job["data"]
    budget = job["budget"]
    goal = job.get("goal", DEFAULT_GOAL)
    mode = job.get("planner_mode", "cloud")
    started = monotonic()
    prior = state["elapsed"]

    def save(event=None, event_ref=None, **changes):
        elapsed = prior + monotonic() - started
        if event:
            state.setdefault("events", []).append({"kind": event, "elapsed": elapsed,
                                                    "request": changes.get("requests", state["requests"]),
                                                    "ref": event_ref})
        state.update(changes, elapsed=elapsed)
        for attempt in range(6):
            try:
                atomic_json(path, state)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                sleep(0.05)

    def remaining():
        return budget["minutes"] * 60 - prior - (monotonic() - started)

    def checkpoint():
        if (folder / "pause").exists():
            raise PauseRun("paused")
        if remaining() <= 0:
            raise PauseRun("time_limit")

    def fit(table, train, valid, recipe):
        checkpoint()
        if state["fits"] >= 3 * budget["candidates"] + 2:
            raise PauseRun("fit_limit")
        save(fits=state["fits"] + 1)
        return _fit(table, train, valid, recipe, job["seed"])

    try:
        if state["job_sha"] != fingerprint(job) or job["format"] != FORMAT or file_sha(data) != job["data_sha"]:
            raise ValueError("任務或資料快照指紋改變。")
        runtime, source_code = runtime_signature()
        if ("runtime" in state and state["runtime"] != runtime) or state.get("source_code", source_code) != source_code:
            raise ValueError("套件版本改變，無法混用檢查點。")
        if state.get("request_in_flight"):
            save("request_interrupted", request_in_flight=False)
        save("run_resumed" if state.get("events") else "run_started",
             phase="running", pid=os.getpid(), reason="", runtime=runtime, source_code=source_code)
        table = prepared_training.read_table(data, job["mapping"])
        table.frame = table.frame.drop(columns=job["exclude"], errors="ignore")
        if table.frame.empty:
            raise ValueError("排除欄位後沒有可用的訓練特徵。")
        dev, holdout, inner = _split(table, job["seed"])
        candidates = state["candidates"]
        split_id = fingerprint([dev.tolist(), holdout.tolist(), [valid.tolist() for _, valid in inner]])
        if state.get("split_id", split_id) != split_id:
            raise ValueError("病患分折變更，無法混用檢查點。")
        save(split_id=split_id)
        development_frame = table.frame.iloc[dev]
        route_mask = features_engine.missing_route(development_frame)
        route_ready = min(int(route_mask.sum()), int((~route_mask).sum())) >= 5
        truth = table.truth[dev]

        def evaluate_metrics(truth, scores, reference_f1=None):
            floor = goal["max_f1_drop"]
            min_f1 = max(0.0, reference_f1 - floor) if floor is not None and reference_f1 is not None else None
            try:
                threshold = _pick_threshold(truth, scores, budget["min_recall"], goal["objective"], min_f1)
                return threshold, _binary_metrics(truth, scores, threshold)
            except ExploreError as exc:
                if exc.code != "THRESHOLD_INFEASIBLE_EXHAUSTIVE":
                    raise
                return None, None

        def evaluate(recipe, baseline=False):
            checkpoint()
            ref = "candidate-" + fingerprint(recipe)[:16]
            if any(c["ref"] == ref for c in candidates):
                raise ValueError("重複候選。")
            fold_feature_counts = []
            if recipe["action"] != "fit":
                if recipe["action"] == "route" and not route_ready:
                    raise features_engine.CandidateUnavailable("ROUTING_GROUP_TOO_SMALL")
                member_scores = []
                for name in recipe["members"]:
                    with np.load(folder / f"{name}.npz") as stored:
                        member_scores.append(stored["scores"])
                scores = features_engine.combine(member_scores, recipe["action"], development_frame)
            else:
                scores = np.full(len(dev), np.nan)
                for i, (train, valid) in enumerate(inner):
                    cache = folder / f"{ref}-fold-{i}.npz"
                    if cache.exists():
                        with np.load(cache) as stored:
                            if not np.array_equal(stored["valid"], valid):
                                raise ValueError("候選檢查點與分折不相符。")
                            scores[valid] = stored["scores"]
                            count = int(stored["feature_count"].item())
                    else:
                        _, scores[valid], metadata = fit(table, dev[train], dev[valid], recipe)
                        applied = metadata["transform"]
                        count = len(applied["kept"]) + len(applied["flags"]) + len(applied["log_columns"]) + int(applied["row_summary"])
                        atomic_npz(cache, valid=valid, scores=scores[valid], feature_count=np.array(count))
                    fold_feature_counts.append(count)
            if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                raise ValueError("OOF 分數無效。")
            threshold, metrics = evaluate_metrics(truth, scores, state.get("goal_reference_f1"))
            atomic_npz(folder / f"{ref}.npz", scores=scores)
            record = {"ref": ref, "recipe": recipe, "metrics": metrics, "threshold": threshold,
                      "fold_feature_counts": fold_feature_counts}
            if route_ready and threshold is not None:
                record["groups"] = {key: _binary_metrics(truth[rows], scores[rows], threshold)
                                    for key, rows in (("complete", ~route_mask), ("incomplete", route_mask))}
            if baseline:
                unbounded = _pick_threshold(truth, scores, None)
                record["reference_f1"] = _binary_metrics(truth, scores, unbounded)["f1"]
            candidates.append(record)
            save("baseline_evaluated" if baseline else "candidate_evaluated", ref, pending=None)

        for engine in BASELINES:
            if len(candidates) >= len(BASELINES):
                break
            if len(candidates) == BASELINES.index(engine):
                save(stage="baseline")
                evaluate({"action": "fit", "engine": engine, "trees": 60, "depth": 5, "l2": 3, "weight": 1}, baseline=True)
        if goal["max_f1_drop"] is not None and state.get("goal_reference_f1") is None:
            reference = max(candidate["reference_f1"] for candidate in candidates[:len(BASELINES)])
            for candidate in candidates[:len(BASELINES)]:
                with np.load(folder / f"{candidate['ref']}.npz") as cached:
                    threshold, metrics = evaluate_metrics(table.truth[dev], cached["scores"], reference)
                    candidate.update(threshold=threshold, metrics=metrics)
                    if route_ready and threshold is not None:
                        candidate["groups"] = {key: _binary_metrics(truth[rows], cached["scores"][rows], threshold)
                                               for key, rows in (("complete", ~route_mask), ("incomplete", route_mask))}
                    elif "groups" in candidate:
                        del candidate["groups"]
            save("baseline_frozen", goal_reference_f1=reference)

        def goal_reached():
            target = goal["target"]
            return target is not None and any(
                item["metrics"] is not None and item["metrics"][goal["objective"]] >= target
                for item in candidates
            )

        while state["winner"] is None and not state.get("stop_code"):
            checkpoint()
            if goal_reached():
                save("target_reached", stop_code="target_reached")
                break
            if len(candidates) >= budget["candidates"]:
                save("candidate_budget", stop_code="candidate_budget")
                break
            proposal = state.get("pending")
            if proposal is None:
                focus = job.get("focus", "")
                prioritized = focused_recipe(focus, job.get("reference_recipe")) if focus else None
                first_change = prioritized is not None and prioritized not in [item["recipe"] for item in candidates]
                if mode == "hybrid" and state["requests"] >= budget["requests"] and not state.get("local_fallback"):
                    save("local_fallback", local_fallback=True)
                local = first_change or mode == "local" or state.get("local_fallback", False)
                if not local and state["requests"] >= budget["requests"]:
                    save("request_budget", stop_code="request_budget")
                    break
                allowed = {
                    "development_oof": candidates, "feature_count": len(table.frame.columns),
                    "remaining_candidates": budget["candidates"] - len(candidates),
                    "min_recall": budget["min_recall"], "previous_error": state.get("proposal_error"),
                    "goal": goal, "goal_reference_f1": state.get("goal_reference_f1"),
                    "routing_available": route_ready, "requested_focus": job.get("focus") or None,
                }
                if local:
                    raw = local_proposal(candidates, route_ready, goal["objective"], job.get("focus", ""), job.get("reference_recipe"))
                else:
                    save("request_started", stage="planning", requests=state["requests"] + 1, request_in_flight=True)
                    try:
                        raw = planner(job["model"], allowed, min(120, max(1, int(remaining()))))
                    except Exception:
                        if mode == "hybrid":
                            save("local_fallback", local_fallback=True, request_in_flight=False)
                            continue
                        save("request_failed", phase="planner_failed", request_in_flight=False, pid=None,
                             reason="規劃請求失敗，可保留預算內的檢查點續跑。")
                        return
                try:
                    proposal = validate_proposal(raw, candidates)
                    if proposal in [record["recipe"] for record in candidates]:
                        raise ValueError("重複候選。")
                except ValueError:
                    if local:
                        raise
                    save("proposal_rejected", proposal_error="INVALID_OR_DUPLICATE", request_in_flight=False)
                    continue
                if proposal["action"] == "stop":
                    save("planner_stop", stop_code="planner_stop", request_in_flight=False)
                    break
                save("local_proposal" if local else "proposal_saved", pending=proposal, proposal_error=None,
                     local_proposals=state.get("local_proposals", 0) + int(local), request_in_flight=False)
            save(stage="candidate")
            try:
                evaluate(proposal)
            except features_engine.CandidateUnavailable as exc:
                ref = "candidate-" + fingerprint(proposal)[:16]
                candidates.append({"ref": ref, "recipe": proposal, "metrics": None, "threshold": None,
                                   "unavailable_code": str(exc)})
                save("candidate_unavailable", ref, pending=None)

        eligible = [candidate for candidate in candidates if candidate["metrics"] is not None]
        if not eligible:
            save("no_feasible_model", phase="no_feasible_model", reason="沒有候選符合開發集指標限制。",
                 goal_status="unmet", pid=None)
            return
        winner = (next(c for c in eligible if c["ref"] == state["winner"])
                  if state["winner"] else max(eligible, key=lambda c: (
                      c["metrics"][goal["objective"]], c["metrics"]["f1"], c["metrics"]["ap"])))
        goal_status = "no_target" if goal["target"] is None else "met" if goal_reached() else "unmet"
        save("winner_frozen" if state["winner"] is None else None, winner["ref"],
             stage="delivery", winner=winner["ref"], goal_status=goal_status)
        by_ref = {c["ref"]: c["recipe"] for c in candidates}
        action = winner["recipe"]["action"]
        recipes = [winner["recipe"]] if action == "fit" else [by_ref[r] for r in winner["recipe"]["members"]]
        bundle = folder / "bundle"
        bundle.mkdir(exist_ok=True)
        members, scores = [], []
        for i, recipe in enumerate(recipes):
            saved = bundle / f"member-{i}.json"
            cached_scores = bundle / f"member-{i}.npz"
            if saved.exists():
                members.append(read_json(saved))
                with np.load(cached_scores) as cached:
                    scores.append(cached["scores"])
                continue
            model, prediction, preprocessing = fit(table, dev, holdout, recipe)
            _save_native_model(bundle, i, recipe["engine"], model)
            member = {"engine": recipe["engine"], **preprocessing}
            atomic_npz(cached_scores, scores=prediction)
            atomic_json(saved, member)
            members.append(member)
            scores.append(prediction)
        atomic_json(bundle / "bundle.json", {
            "format": FORMAT, "features": list(table.frame.columns), "threshold": winner["threshold"],
            "mapping": job["mapping"], "members": members, "winner": winner["ref"], "runtime": runtime,
            "action": action,
        })
        final = features_engine.combine(scores, action, table.frame.iloc[holdout])
        if not np.allclose(predict_bundle(bundle, table.frame.iloc[holdout], use_cache=False), final, rtol=0, atol=1e-12):
            raise ValueError("儲存後重載的機率不一致。")
        holdout_metrics = _binary_metrics(table.truth[holdout], final, winner["threshold"])
        # Re-evaluate at disclosure to cover branches created before another sibling finished.
        if "data_identity" in job:
            save(holdout_reused=_has_revealed_holdout(folder.parent, job["data_identity"], job["data_sha"])
                 if not (folder / "report.md").exists() else state["holdout_reused"])
        lines = ["# 自主訓練實驗報告", "", f"選定方案 {winner['ref']}", "",
                 f"- 開發 OOF 目標 {goal['objective'].upper()}，指定值 {goal['target']}",
                 f"- 目標結果 {goal_status}，探索結束原因 {state.get('stop_code', 'completed')}",
                 f"- 已完成候選 {len(candidates)}／{budget['candidates']}，已用規劃請求 {state['requests']}／{budget['requests']}", "",
                 "|候選|方法與設定|各折特徵欄數|開發 OOF F1|Recall|", "|---|---|---|---|---|"]
        for candidate in candidates:
            metrics = candidate["metrics"]
            method = json.dumps(candidate["recipe"], ensure_ascii=False)
            counts = "／".join(map(str, candidate.get("fold_feature_counts", []))) or "—"
            line = f"{metrics['f1']:.5f}|{metrics['recall']:.5f}" if metrics else f"{candidate.get('unavailable_code', '未達限制')}|—"
            lines.append(f"|{candidate['ref']}|`{method}`|{counts}|{line}|")
        lines.extend(["", "## 病患分組保留集", "", f"- F1 {holdout_metrics['f1']:.5f}",
                      f"- AP {holdout_metrics['ap']:.5f} · Recall {holdout_metrics['recall']:.5f}",
                      f"- FP {holdout_metrics['confusion_matrix']['fp']} · FN {holdout_metrics['confusion_matrix']['fn']}",
                      "- 比較與選擇使用開發 OOF，凍結方案後評估保留集。", "- 模型套件已驗證重載機率一致。"])
        holdout_routes = features_engine.missing_route(table.frame.iloc[holdout])
        for label, rows in (("完整列", ~holdout_routes), ("有缺失列", holdout_routes)):
            if int(rows.sum()) >= 5:
                group = _binary_metrics(table.truth[holdout][rows], final[rows], winner["threshold"])
                lines.append(f"- {label} {group['rows']} 筆，F1 {group['f1']:.5f}，Recall {group['recall']:.5f}。")
        if state["holdout_reused"]:
            lines.append("- 此資料已有另一輪已揭露保留集結果，因此本輪保留集分數視為重複開發評估。")
        report = folder / "report.md"
        pending = folder / "report.md.tmp"
        pending.write_text("\n".join(lines) + "\n", encoding="utf-8")
        pending.replace(report)
        from .experiment_review import seal_experiment
        seal_experiment(folder, job, state)
        save("run_completed", phase="complete", stage="done", holdout=holdout_metrics, pid=None)
    except PauseRun as stop:
        save(str(stop), phase=str(stop), reason=str(stop), pid=None)
    except Exception as exc:
        # Detailed errors can contain input metadata. Keep them local and out of planner summaries.
        save("run_failed", phase="failed", reason=str(exc), pid=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = job_folder(args.root, args.run_id)
    if args.predict or args.output:
        if not args.predict or not args.output or read_status(folder)["phase"] != "complete":
            parser.error("預測須指定輸入、輸出與已完成的任務。")
        if args.predict.suffix.lower() == ".xlsx":
            data = pd.read_excel(args.predict, dtype=str, keep_default_na=False)
        elif args.predict.suffix.lower() == ".csv":
            data = pd.read_csv(args.predict, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        else:
            parser.error("預測輸入須為 UTF-8 CSV 或 XLSX。")
        bundle = folder / "bundle"
        probability = predict_bundle(bundle, data)
        threshold = read_json(bundle / "bundle.json")["threshold"]
        result = pd.DataFrame({"probability": probability, "prediction": (probability >= threshold).astype(int)})
        with args.output.open("x", encoding="utf-8-sig", newline="") as out:
            result.to_csv(out, index=False)
        return
    if read_json(folder / "job.json").get("planner_mode") != "local":
        iai.load_startup_key(os.environ.get("LOCALAPPDATA"))
    run(folder)


if __name__ == "__main__":
    main()
