"""Read-only experiment comparison and score reproduction from private snapshots."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from . import autonomous_training as training, exploration_features


FEATURE_REF = re.compile(r"candidate-[0-9a-f]{16}")
SEALED = "reproduction.json"


def _receipt_paths(folder, job, candidates):
    files = [folder / "job.json", _data_path(folder, job), folder / "report.md"]
    for candidate in candidates:
        if candidate.get("unavailable_code"):
            continue
        ref = _ref(candidate["ref"])
        files.append(folder / f"{ref}.npz")
        if candidate["recipe"]["action"] == "fit":
            files.extend(folder / f"{ref}-fold-{i}.npz" for i in range(3))
    files.extend(sorted(path for path in (folder / "bundle").iterdir() if path.is_file()))
    return files


def _data_path(folder, job):
    if job["data"] not in ("training-data.csv", "training-data.xlsx"):
        raise ValueError("資料快照名稱無效。")
    return folder / job["data"]


def _ref(value):
    if not isinstance(value, str) or not FEATURE_REF.fullmatch(value):
        raise ValueError("候選代號無效。")
    return value


def _hashes(folder, job, candidates):
    return {path.relative_to(folder).as_posix(): training.file_sha(path)
            for path in _receipt_paths(folder, job, candidates)}


def seal_experiment(folder, job, state):
    training.atomic_json(folder / SEALED, {
        "format": 1, "run_id": job["id"], "winner": state["winner"],
        "candidates_sha": training.fingerprint(state["candidates"]),
        "files": _hashes(folder, job, state["candidates"]),
    })


def _scores(file, length):
    with np.load(file, allow_pickle=False) as cache:
        values = cache["scores"]
    if values.shape != (length,) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("預測快取不完整或機率無效。")
    return values


def _same(left, right, message):
    if not np.array_equal(left, right):
        raise ValueError(message)


def _recompute_metrics(truth, scores, record, reference, budget, goal):
    minimum = (max(0.0, reference - goal["max_f1_drop"])
               if reference is not None and goal["max_f1_drop"] is not None else None)
    try:
        threshold = training._pick_threshold(truth, scores, budget["min_recall"], goal["objective"], minimum)
    except training.ExploreError as error:
        if error.code != "THRESHOLD_INFEASIBLE_EXHAUSTIVE" or record["threshold"] is not None or record["metrics"] is not None:
            raise ValueError("候選的限制判定不一致。") from error
        return
    if threshold != record["threshold"] or training._binary_metrics(truth, scores, threshold) != record["metrics"]:
        raise ValueError("候選門檻或開發 OOF 指標不一致。")


def review(folder, left="", right=""):
    job = training.read_json(folder / "job.json")
    state = training.read_json(folder / "state.json")
    if state["phase"] != "complete":
        raise ValueError("完成交付後才能重現實驗。")
    data = _data_path(folder, job)
    if training.fingerprint(job) != state["job_sha"] or training.file_sha(data) != job["data_sha"]:
        raise ValueError("資料快照或任務內容與原始指紋不同。")
    if (folder / SEALED).exists():
        sealed = training.read_json(folder / SEALED)
        if (sealed["run_id"] != job["id"] or sealed["winner"] != state["winner"]
                or sealed["candidates_sha"] != training.fingerprint(state["candidates"])
                or sealed["files"] != _hashes(folder, job, state["candidates"])):
            raise ValueError("封存清單與現有實驗檔不一致。")
    else:
        sealed = None
    table = training.prepared_training.read_table(data, job["mapping"])
    table.frame = table.frame.drop(columns=job["exclude"], errors="ignore")
    dev, holdout, inner = training._split(table, job["seed"])
    split = training.fingerprint([dev.tolist(), holdout.tolist(), [valid.tolist() for _, valid in inner]])
    if split != state["split_id"]:
        raise ValueError("病患分折與原實驗不一致。")
    coverage = np.zeros(len(dev), dtype=int)
    for fit, valid in inner:
        if np.intersect1d(table.groups[dev[fit]], table.groups[dev[valid]]).size:
            raise ValueError("開發折存在病患重疊。")
        coverage[valid] += 1
    if not np.all(coverage == 1):
        raise ValueError("開發 OOF 覆蓋不完整。")
    records = {}
    predictions = {}
    seen = set()
    goal = job.get("goal", training.DEFAULT_GOAL)
    frame = table.frame.iloc[dev]
    truth = table.truth[dev]
    for record in state["candidates"]:
        ref = _ref(record["ref"])
        recipe = record["recipe"]
        if ref != "candidate-" + training.fingerprint(recipe)[:16] or ref in seen:
            raise ValueError("候選的設定或代號不一致。")
        seen.add(ref)
        if record.get("unavailable_code"):
            continue
        scores = _scores(folder / f"{ref}.npz", len(dev))
        if recipe["action"] == "fit":
            for index, (_, valid) in enumerate(inner):
                path = folder / f"{ref}-fold-{index}.npz"
                with np.load(path, allow_pickle=False) as cached:
                    _same(cached["valid"], valid, "折級查詢列與原分折不一致。")
                _same(_scores(path, len(valid)), scores[valid], "折級機率與合併 OOF 不一致。")
        else:
            rebuilt = exploration_features.combine([predictions[_ref(member)] for member in recipe["members"]],
                                                   recipe["action"], frame)
            _same(rebuilt, scores, "融合或分流的 OOF 機率不一致。")
        _recompute_metrics(truth, scores, record, state.get("goal_reference_f1"), job["budget"], goal)
        if record["threshold"] is not None:
            records[ref] = record
        predictions[ref] = scores
    if state["winner"] not in records:
        raise ValueError("找不到交付候選。")
    expected = max(records.values(), key=lambda c: (c["metrics"][goal["objective"]], c["metrics"]["f1"], c["metrics"]["ap"]))
    if expected["ref"] != state["winner"]:
        raise ValueError("交付候選與已凍結的目標選擇規則不一致。")
    if state.get("goal_reference_f1") is not None:
        refs = [row["ref"] for row in state["candidates"][:len(training.BASELINES)]]
        baseline = max(training._binary_metrics(truth, predictions[ref], training._pick_threshold(truth, predictions[ref], None))["f1"]
                       for ref in refs)
        if baseline != state["goal_reference_f1"]:
            raise ValueError("固定基準的 F1 保護線不一致。")
    bundle = folder / "bundle"
    info = training.read_json(bundle / "bundle.json")
    if info["winner"] != expected["ref"] or info["threshold"] != expected["threshold"]:
        raise ValueError("套件門檻或交付代號不一致。")
    probabilities = training.predict_bundle(bundle, table.frame.iloc[holdout], use_cache=False)
    by_member = [_scores(bundle / f"member-{index}.npz", len(holdout)) for index in range(len(info["members"]))]
    saved = exploration_features.combine(by_member, info.get("action", "blend"), table.frame.iloc[holdout])
    if not np.allclose(probabilities, saved, rtol=0, atol=1e-12):
        raise ValueError("模型重載的保留集機率與交付快取不一致。")
    _same(probabilities >= expected["threshold"], saved >= expected["threshold"], "重載分類不一致。")
    holdout_metrics = training._binary_metrics(table.truth[holdout], probabilities, expected["threshold"])
    if holdout_metrics != state["holdout"]:
        raise ValueError("保留集指標不一致。")
    left = left or next(iter(records))
    right = right or state["winner"]
    first, second = (records.get(_ref(value)) for value in (left, right))
    if first is None or second is None:
        raise ValueError("請選擇有合法門檻與 OOF 成績的候選。")
    a = predictions[left] >= first["threshold"]
    b = predictions[right] >= second["threshold"]
    positive = truth == 1
    recipe_changes = {key: [first["recipe"].get(key), second["recipe"].get(key)]
                      for key in sorted(first["recipe"].keys() | second["recipe"].keys())
                      if first["recipe"].get(key) != second["recipe"].get(key)}
    runtime, code = training.runtime_signature()
    return {
        "run_id": job["id"], "winner": state["winner"], "seed": job["seed"], "split_verified": True,
        "sealed_files": len(sealed["files"]) if sealed else None, "candidates_verified": len(predictions),
        "runtime_matches": runtime == state.get("runtime"), "source_matches": code == state.get("source_code"),
        "left": first, "right": second, "recipe_changes": recipe_changes,
        "deltas": {key: second["metrics"][key] - first["metrics"][key] for key in ("f1", "recall", "precision", "ap")},
        "paired": {"rescued": int((positive & ~a & b).sum()), "added_fn": int((positive & a & ~b).sum()),
                   "corrected_fp": int((~positive & a & ~b).sum()), "added_fp": int((~positive & ~a & b).sum())},
        "holdout": holdout_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("--left", default="")
    parser.add_argument("--right", default="")
    args = parser.parse_args()
    print(json.dumps(review(training.job_folder(args.root, args.run_id), args.left, args.right),
                     ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
