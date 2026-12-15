"""Bounded K4-only nested evaluation for the Electron training workbench."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib import import_module
import json
import os
from pathlib import Path
import platform
from uuid import UUID

import catboost
import numpy as np
import optuna
import pandas as pd
import sklearn

from surgery_risk.threshold_optimizer import optimize_f1_threshold

from . import contract, k4_data, k4_runner, prepared_training

_CPU_ENGINES = {"lightgbm": ("lightgbm", "LGBMClassifier"), "xgboost": ("xgboost", "XGBClassifier")}


@contextmanager
def _lock(run_dir):
    # The kernel releases the lock after crashes, so an interrupted run remains resumable.
    with (run_dir / ".iteration.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _inputs(data_path, mode, private_dir, selected, digest, overrides, mapping):
    if mode == prepared_training.MODE:
        table = prepared_training.read_table(data_path, mapping)
        features = prepared_training.select_columns(table, selected)
        prepared_training.validate_feature_types(features, overrides)
        seed = k4_data.SEED
        plans = prepared_training.grouped_plans(table.truth, table.groups, seed)
        fold_ids = np.zeros(len(table.truth), dtype=np.uint8)
        for plan in plans:
            fold_ids[plan["valid"]] = plan["fold"]
        split_sha = k4_data.sha_bytes(fold_ids.tobytes())

        def view(train, valid):
            return prepared_training.feature_view(table, features, train, valid, overrides)

        return table.truth, table.groups, plans, view, seed, digest, split_sha, features
    report = k4_data.inspect_dataset(data_path, mode=mode, private_dir=private_dir)
    if not report.ok:
        raise ValueError("ITERATION_DATA_CHECK")
    if mode == k4_data.MODE_FORMAL:
        source, feature, _ = k4_data.research.load_inputs()
        y, groups, _, plans, _ = k4_data.historical.check_source(source)

        def view(train, valid):
            return k4_data.research.make_view(source, feature, "K4", train, valid, "catboost")

        return (y, groups, plans, view, report.split_seed, report.source_sha256,
                report.split_sha256, contract.FEATURE_ORDER)

    frame, y, groups, seed, _ = k4_data.load_synthetic_dataset_arrays(data_path)
    rows = [contract.parse_input({name: "" if pd.isna(row[name]) else str(row[name])
                                  for name in contract.RAW_ORDER})
            for row in frame.to_dict(orient="records")]
    hierarchy = contract.diagnosis_levels(rows)

    def view(train, valid):
        known = {level: frozenset(hierarchy[level].iloc[train].dropna().astype(str)) for level in contract.LEVELS}
        panel = contract.prepare_rows([rows[index] for index in np.r_[train, valid]], known)
        return panel, list(contract.CATEGORICAL)

    plans = prepared_training.grouped_plans(y, groups, seed)
    return y, groups, plans, view, seed, report.source_sha256, report.split_sha256, contract.FEATURE_ORDER


def _parameters(args, trial, weight, seed):
    if trial is not None:
        weight = trial.suggest_categorical("positive_class_weight", list(k4_data.WEIGHTS))
    is_synthetic = args.mode == k4_data.MODE_SYNTHETIC or args.smoke_test
    fixed_rounds = 6 if is_synthetic else 180
    if args.engine == "catboost":
        params = k4_runner._catboost_params(weight, seed, args.device, mode=args.mode, synthetic_iterations=fixed_rounds)
    else:
        params = {"iterations": fixed_rounds,
                  "depth": 6, "l2_leaf_reg": 3.0, "learning_rate": .05}
    if trial is not None:
        rounds = (4, 8) if is_synthetic else (120, 600)
        params.update(
            iterations=trial.suggest_int("iterations", *rounds),
            depth=trial.suggest_int("depth", 4, 8),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
        )
    return weight, params


def _categorical_view(panel, cats, train_size):
    result = panel.copy()
    for name in cats:
        vocabulary = panel[name].iloc[:train_size].dropna().unique()
        result[name] = pd.Categorical(panel[name], categories=vocabulary)
    return result


def _fit_probability(engine, classifier, panel, cats, y_train, params, weight, seed):
    train_size = len(y_train)
    if engine == "catboost":
        model = classifier(**params, verbose=False)
        model.fit(panel.iloc[:train_size], y_train, cat_features=cats)
    else:
        options = {
            "n_estimators": params["iterations"], "max_depth": params["depth"],
            "reg_lambda": params["l2_leaf_reg"], "learning_rate": params["learning_rate"],
            "scale_pos_weight": weight, "random_state": seed, "n_jobs": 2,
        }
        if engine == "lightgbm":
            options.update(device_type="cpu", verbosity=-1, deterministic=True, force_col_wise=True)
        else:
            options.update(device="cpu", tree_method="hist", enable_categorical=True, verbosity=0)
        model = classifier(**options)
        model.fit(panel.iloc[:train_size], y_train)
    if list(model.classes_) != [0, 1]:
        raise ValueError("ITERATION_CLASS_ORDER")
    return np.asarray(model.predict_proba(panel.iloc[train_size:])[:, 1], dtype=float)


def _metrics(y, scores, threshold):
    return k4_runner._binary_metrics(y, scores, threshold)


def _outer_metrics(y, scores, thresholds, pred):
    # _binary_metrics uses a scalar cutoff. Use binary frozen decisions for the CM
    # and preserve AP from the original scores across held-out folds.
    metrics = _metrics(y, pred.astype(float), .5)
    metrics["threshold"] = None
    metrics["ap"] = _metrics(y, scores, .5)["ap"]
    if not np.isfinite(thresholds).all() or not np.array_equal(pred, scores >= thresholds):
        raise ValueError("ITERATION_OUTER_COVERAGE")
    return metrics


def _check_cancel(args):
    if (args.run_dir / f".cancel-{args.attempt}").is_file():
        raise k4_runner.CancelledError()


def _run(args, emitter, counters):
    if args.engine == "catboost":
        if args.mode == "formal" and args.device != "gpu":
            raise ValueError("ITERATION_FORMAL_GPU_REQUIRED")
        if catboost.__version__ != k4_data.EXPECTED_CATBOOST_VERSION:
            raise ValueError("ITERATION_CATBOOST_VERSION")
        if args.device == "gpu" and not k4_data.inspect_gpu().available:
            raise ValueError("ITERATION_GPU_UNAVAILABLE")
        engine_version, classifier = catboost.__version__, catboost.CatBoostClassifier
    else:
        if args.device != "cpu":
            raise ValueError("ITERATION_ENGINE_CPU_REQUIRED")
        module_name, class_name = _CPU_ENGINES[args.engine]
        try:
            module = import_module(module_name)
        except ImportError:
            raise ValueError(f"ITERATION_MISSING_{args.engine.upper()}") from None
        engine_version, classifier = module.__version__, getattr(module, class_name)
    _check_cancel(args)
    if k4_data.sha_file(args.data) != args.digest:
        raise ValueError("ITERATION_INPUT_CHANGED")
    emitter.emit("stage", stage="iteration_data")
    selected = json.loads((args.run_dir / "selected-features.json").read_text(encoding="utf-8")) if args.mode == prepared_training.MODE else None
    type_path = args.run_dir / "feature-types.json"
    overrides = json.loads(type_path.read_text(encoding="utf-8")) if selected is not None and type_path.is_file() else {}
    mapping_path = args.run_dir / "data-mapping.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8")) if selected is not None and mapping_path.is_file() else None
    y, groups, plans, raw_view, seed, source_sha, split_sha, features = _inputs(
        args.data, args.mode, args.private_dir, selected, args.digest, overrides, mapping)
    if k4_data.sha_file(args.data) != args.digest:
        raise ValueError("ITERATION_INPUT_CHANGED")
    seed = int(seed)
    expected_columns = tuple(f"feature_{index}" for index in range(1, len(features) + 1)) if selected is not None else features

    def view(train, valid):
        panel, cats = raw_view(train, valid)
        if args.engine != "catboost":
            panel = _categorical_view(panel, cats, len(train))
        return panel, cats

    sources = [__file__, contract.__file__, k4_data.__file__, k4_runner.__file__, prepared_training.__file__,
               k4_data.research.__file__, k4_data.historical.__file__]
    protocol = {
        "mode": args.mode, "device": args.device, "budget": args.budget, "seed": seed,
        "engine": args.engine, "engine_version": engine_version,
        "input": args.digest, "source": source_sha, "split": split_sha,
        "features": list(features), "smoke_test": args.smoke_test,
        "runtime": [platform.python_version(), catboost.__version__, optuna.__version__,
                    sklearn.__version__, np.__version__, pd.__version__],
        "code": {Path(name).name: k4_data.sha_file(Path(name)) for name in sources},
    }
    if overrides:
        protocol["feature_types"] = overrides
    if mapping is not None:
        protocol["data_mapping"] = mapping
    identity = k4_data.sha_bytes(k4_data.canonical_json(protocol))
    protocol_path = args.run_dir / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("ITERATION_PROTOCOL_CHANGED")
    else:
        k4_runner.atomic_json(protocol_path, protocol)
    total = 5 * (3 * args.budget + 2)
    emitter.emit("started", total_folds=total)
    scores = {key: np.full(len(y), np.nan) for key in ("baseline", "tuned")}
    thresholds = {key: np.full(len(y), np.nan) for key in scores}
    folds = []

    def predict(tag, train, valid, panel, cats, params, weight):
        _check_cancel(args)
        checkpoint = args.run_dir / "fits" / f"{tag}.npz"
        token = k4_data.sha_bytes(k4_data.canonical_json(
            {"run": identity, "fit": tag, "params": params, "positive_weight": weight}))
        reused = checkpoint.is_file()
        if reused:
            probability = k4_data._read_verified_cache(checkpoint, token, train, valid)
            if probability is None:
                raise ValueError("ITERATION_CHECKPOINT_INVALID")
        else:
            if tuple(panel.columns) != expected_columns or len(np.unique(y[train])) != 2:
                raise ValueError("ITERATION_FIT_SCHEMA_OR_CLASS")
            probability = _fit_probability(args.engine, classifier, panel, cats, y[train], params, weight, seed)
            if probability.shape != (len(valid),) or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
                raise ValueError("ITERATION_PROBABILITY")
            k4_runner.atomic_npz(checkpoint, identity=np.asarray(token), train=train, query=valid, probability=probability)
        counters["completed"] += 1
        counters["cache"] += int(reused)
        counters["new_fits"] += int(not reused)
        emitter.emit("fold_progress", completed_folds=counters["completed"], cache_hits=counters["cache"], new_fits=counters["new_fits"])
        return probability

    (args.run_dir / "fits").mkdir(exist_ok=True)
    for plan in plans:
        _check_cancel(args)
        fold, train, valid = (plan[key] for key in ("fold", "train", "valid"))
        if set(groups[train]).intersection(groups[valid]):
            raise ValueError("ITERATION_PATIENT_OVERLAP")
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=seed + fold, n_startup_trials=3))
        emitter.emit("iteration_scope", fold=fold)
        views = [view(fit, query) for _, _, fit, query in plan["inner"]]
        history = []
        for index in range(args.budget):
            trial = study.ask() if index >= len(k4_data.WEIGHTS) else None
            weight, params = _parameters(args, trial, k4_data.WEIGHTS[index] if trial is None else None, seed)
            inner = np.full(len(train), np.nan)
            for number, ((_, query_local, fit, query), (panel, cats)) in enumerate(zip(plan["inner"], views, strict=True), 1):
                if np.isfinite(inner[query_local]).any() or set(groups[fit]).intersection(groups[query]):
                    raise ValueError("ITERATION_INNER_OVERLAP")
                inner[query_local] = predict(f"{fold}-{index + 1}-inner-{number}", fit, query, panel, cats, params, weight)
            if not np.isfinite(inner).all():
                raise ValueError("ITERATION_INNER_COVERAGE")
            optimum = optimize_f1_threshold(y[train], inner)
            metrics = _metrics(y[train], inner, float(optimum.threshold))
            if trial is not None:
                study.tell(trial, metrics["f1"])
            trial_result = dict(index=index + 1, control=trial is None, weight=weight, metrics=metrics,
                                iterations=params["iterations"], depth=params["depth"], l2=params["l2_leaf_reg"])
            history.append((trial_result, params))
            emitter.emit("iteration_trial", fold=fold, trial=trial_result)
        _check_cancel(args)
        selections = {
            "baseline": max(history[:len(k4_data.WEIGHTS)], key=lambda pair: pair[0]["metrics"]["f1"]),
            "tuned": max(history, key=lambda pair: pair[0]["metrics"]["f1"]),
        }
        panel, cats = view(train, valid)
        by_candidate = {}
        result = {"fold": fold, "trials": [item for item, _ in history]}
        for key, (item, params) in selections.items():
            cutoff = item["metrics"]["threshold"]
            if np.isfinite(scores[key][valid]).any():
                raise ValueError("ITERATION_OUTER_OVERLAP")
            if item["index"] not in by_candidate:
                by_candidate[item["index"]] = predict(
                    f"{fold}-{item['index']}-outer", train, valid, panel, cats, params, item["weight"])
            else:
                counters["completed"] += 1
                counters["cache"] += 1
                emitter.emit("fold_progress", completed_folds=counters["completed"], cache_hits=counters["cache"], new_fits=counters["new_fits"])
            scores[key][valid], thresholds[key][valid] = by_candidate[item["index"]], cutoff
            result[key] = dict(index=item["index"], metrics=_metrics(y[valid], scores[key][valid], cutoff))
        folds.append(result)
    _check_cancel(args)
    summary = {key: _outer_metrics(y, scores[key], thresholds[key], scores[key] >= thresholds[key]) for key in scores}
    summary["folds"] = folds
    summary["delta_f1"] = summary["tuned"]["f1"] - summary["baseline"]["f1"]
    summary["budget"] = args.budget
    summary["engine"] = args.engine
    summary["device"] = args.device
    summary["feature_count"] = len(features)
    summary["data_mode"] = args.mode
    if overrides:
        summary["feature_types"] = overrides
    summary["total"] = total
    summary.update(counters)
    k4_runner.atomic_npz(args.run_dir / "outer-oof.npz", truth=y, **scores,
                         **{f"{key}_threshold": value for key, value in thresholds.items()})
    k4_runner.atomic_json(args.run_dir / "evaluation.json", summary)
    emitter.emit("iteration_completed", summary=summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--mode", choices=("formal", "synthetic", prepared_training.MODE), required=True)
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--engine", choices=("catboost", *_CPU_ENGINES), default="catboost")
    parser.add_argument("--budget", type=int, choices=range(4, 31), required=True)
    parser.add_argument("--attempt", required=True, type=lambda value: UUID(value).hex)
    args = parser.parse_args()
    if args.smoke_test and (args.mode != prepared_training.MODE or os.environ.get("ESUR_ELECTRON_TEST") != "1"):
        parser.error("test-only option")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    counters = {"completed": 0, "cache": 0, "new_fits": 0}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        with _lock(args.run_dir):
            emitter = k4_runner.EventEmitter(args.run_dir, args.run_id)
            try:
                if (args.run_dir / "evaluation.json").exists():
                    raise ValueError("ITERATION_ALREADY_COMPLETE")
                _run(args, emitter, counters)
            except k4_runner.CancelledError:
                emitter.emit("cancelled", saved_checkpoints=len(list((args.run_dir / "fits").glob("*.npz"))),
                             completed_folds=counters["completed"])
                return 0
            except Exception as exc:
                emitter.emit("failed", error_code=str(exc) if str(exc).startswith("ITERATION_") else type(exc).__name__)
                return 1
    except OSError:
        print(json.dumps({"event": "failed", "run_id": args.run_id, "error_code": "ITERATION_RUN_LOCKED"}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
