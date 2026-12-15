"""Autonomous training, model release, comparison, and report catalog handlers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from esur_desktop import (
    autonomous_training,
    experiment_review,
    iai,
    prepared_quality,
    prepared_training,
    project_identity,
)


class AutonomousMixin:
    def _prepare_generic_training(self, action):
        ref = action.get("file_ref") or self._deep_store.active_dataset_ref
        dataset = self._deep_store.datasets.get(ref)
        path = dataset.path if dataset else self._deep_store.staged_files.get(ref)
        if path is None:
            raise ValueError("請先指定已匯入的訓練資料。")
        header = prepared_training.inspect_header(path)["columns"]
        mapping = prepared_training._validate_mapping(header, {
            "label": action["label"], "group": action["group"], "encounter": action.get("encounter", ""),
            "positive": action.get("positive"), "negative": action.get("negative"),
        })
        budget = autonomous_training.validate_budget(
            action["candidates"], action["minutes"], action["requests"], action.get("min_recall"),
        )
        goal = autonomous_training.validate_goal(
            action.get("objective", "f1"), action.get("target"), action.get("max_f1_drop"),
        )
        exclude = sorted(set(action.get("exclude", [])))
        if any(name not in header for name in exclude):
            raise ValueError("排除欄位必須在訓練表內。")
        ref = "training_draft_" + uuid4().hex[:12]
        self._autonomous_drafts[ref] = {
            "source": path, "expected_sha": autonomous_training.file_sha(path), "mapping": mapping,
            "budget": budget, "model": self._deep_session.model, "exclude": exclude, "goal": goal, "planner_mode": "hybrid",
            "chat": self._deep_conversation,
        }
        return {"draft_ref": ref, "label": mapping["label"], "group": mapping["group"], "budget": budget, "goal": goal}

    def _confirmed_training_draft(self, params):
        draft = self._autonomous_drafts.get(params.get("ref"))
        if draft is None or draft.get("chat") != params.get("chat"):
            raise ValueError("找不到自主訓練草案。")
        return draft

    def autonomous_draft(self, params):
        draft = self._confirmed_training_draft(params)
        return {k: draft.get(k) for k in ("mapping", "budget", "model", "exclude", "goal", "planner_mode", "parent_id")}

    def autonomous_branch(self, params):
        folder = autonomous_training.job_folder(self._autonomous_root, params["id"])
        if autonomous_training.read_status(folder)["phase"] != "complete":
            raise ValueError("可從已交付的任務建立分支。")
        job = autonomous_training.read_json(folder / "job.json")
        header = prepared_training.inspect_header(project_identity.snapshot(folder, job))
        return {"id": job["id"], "mapping": job["mapping"], "columns": header["columns"], "exclude": job["exclude"],
                "goal": job.get("goal", autonomous_training.DEFAULT_GOAL), "budget": job["budget"],
                "planner_mode": job.get("planner_mode", "cloud"), "project_title": job.get("project_title") or ""}

    def autonomous_wizard_prepare(self, params):
        settings = params["settings"]
        parent = params.get("parent_id", "")
        title = settings["project_title"]
        if parent:
            folder = autonomous_training.job_folder(self._autonomous_root, parent)
            original = autonomous_training.read_json(folder / "job.json")
            if autonomous_training.read_status(folder)["phase"] != "complete":
                raise ValueError("請選擇已交付的原任務。")
            path = project_identity.snapshot(folder, original)
            mapping = original["mapping"]
            title = original.get("project_title") or title
        else:
            path = Path(params["path"])
            mapping = settings["mapping"]
        if not isinstance(title, str) or len(title.strip()) > 64:
            raise ValueError("專案名稱最多 64 個字。")
        budget = autonomous_training.validate_budget(**settings["budget"])
        goal = autonomous_training.validate_goal(**settings["goal"])
        mode = settings["planner_mode"]
        if mode not in ("local", "hybrid") or (mode == "hybrid" and (not budget["requests"] or not iai.api_key())):
            raise ValueError("混合規劃需要已設定的 iAI 金鑰與請求預算。")
        if mode == "local":
            budget["requests"] = 0
        focus = settings.get("focus", "")
        if not isinstance(focus, str) or (focus and focus not in autonomous_training.FOCUSES):
            raise ValueError("優先變更無效。")
        if parent and focus:
            state = autonomous_training.read_status(folder)
            recipe = next(row["recipe"] for row in state["candidates"] if row["ref"] == state["winner"])
            if recipe["action"] == "fit" and autonomous_training.focused_recipe(focus, recipe) == recipe:
                raise ValueError("原模型已使用相同變更，請選不同的優先變更。")
        sha = autonomous_training.file_sha(path)
        if parent and sha != original["data_sha"]:
            raise ValueError("原任務的資料快照已變更。")
        table = prepared_training.read_table(path, mapping)
        excluded = settings["exclude"]
        if not isinstance(excluded, list) or any(not isinstance(name, str) for name in excluded):
            raise ValueError("排除欄位格式無效。")
        remaining = table.frame.columns.difference(excluded)
        if not len(remaining) or set(excluded) - set(prepared_training.inspect_header(path)["columns"]):
            raise ValueError("請使用資料表中的欄名，並至少保留一個特徵。")
        dev, holdout, inner = autonomous_training._split(table, autonomous_training.SEED)
        quality = prepared_quality.summarize(replace(
            table, frame=table.frame.iloc[dev], groups=table.groups[dev], truth=table.truth[dev],
            source_rows=tuple(table.source_rows[i] for i in dev), encounters=tuple(table.encounters[i] for i in dev),
        ))
        summary = {"missing_cells": quality["missingCells"], "mixed_columns": quality["mixedColumns"],
                   "suspected_shift_rows": quality["shift"]["count"], "duplicate_rows": quality["duplicates"]["extraRows"]}
        if autonomous_training.file_sha(path) != sha:
            raise ValueError("資料在檢查期間已變更，請重新檢查。")
        ref = "training_draft_" + uuid4().hex[:12]
        self._autonomous_drafts[ref] = {
            "source": path, "expected_sha": sha, "mapping": table.schema, "budget": budget, "goal": goal,
            "model": iai.MODEL, "exclude": sorted(set(excluded)), "planner_mode": mode, "parent_id": parent,
            "project_title": title, "focus": focus, "quality_summary": summary,
        }
        return {"ref": ref, "rows": len(table.truth), "positives": int(table.truth.sum()), "features": len(remaining),
                "dev_rows": len(dev), "holdout_rows": len(holdout), "folds": len(inner),
                "auto_excluded": list(table.excluded), "max_fits": 3 * budget["candidates"] + 2, "quality": summary}

    def autonomous_start(self, params):
        draft = self._confirmed_training_draft(params)
        run_id = autonomous_training.create_job(
            self._autonomous_root, **{key: value for key, value in draft.items() if key != "chat"},
        )
        del self._autonomous_drafts[params["ref"]]
        return {"id": run_id}

    def autonomous_change(self, params):
        return autonomous_training.change_job(self._autonomous_root, params["id"], params["action"])

    def autonomous_goals(self, params):
        records = autonomous_training.goal_records(self._autonomous_root)
        if "linkedRuns" in params:
            linked = set(params["linkedRuns"])
            return [record for record in records if record["id"] in linked]
        return records

    def autonomous_review(self, params):
        folder = autonomous_training.resolve_job(self._autonomous_root, params["id"])
        return experiment_review.review(folder, params["left"], params["right"])

    def autonomous_bundle(self, params):
        folder = autonomous_training.resolve_job(self._autonomous_root, params["id"])
        if autonomous_training.read_status(folder)["phase"] != "complete":
            raise ValueError("自主訓練尚未產生可使用的模型套件。")
        return str(folder / "bundle")

    def _default_model_id(self):
        return self.registry.default_model.model_id if self.registry.default_model else ""

    def report_catalog(self, _params):
        rows = []
        evaluation_sets = {}
        for folder in sorted(self._autonomous_root.glob("autonomous-*")):
            if not (folder / "job.json").is_file() or not (folder / "state.json").is_file():
                continue
            try:
                state = autonomous_training.read_json(folder / "state.json")
                if state.get("phase") != "complete" or not state.get("holdout"):
                    continue
                job = autonomous_training.read_json(folder / "job.json")
                bundle = autonomous_training.read_json(folder / "bundle" / "bundle.json")
            except (OSError, ValueError, KeyError):
                continue
            model_id = folder.name
            algorithms = "＋".join(item["engine"] for item in bundle["members"])
            metrics = state["holdout"]
            identity = job.get("data_identity")
            split = state.get("split_id")
            key = (str(identity), split) if identity and split else (model_id, "")
            evaluation_set = evaluation_sets.setdefault(key, str(len(evaluation_sets) + 1))
            rows.append({
                "name": f"{algorithms} · {model_id[11:19]}",
                "family": "自主訓練",
                "seed": str(job["seed"]),
                "evidence": "病患分組保留集（重複評估）" if state.get("holdout_reused") else "病患分組保留集",
                "source": "本工作區",
                "folds": [],
                "evaluationSet": evaluation_set,
                "projectTitle": job.get("project_title") or "未命名專案",
                "scores": {"all": {
                    "F1": metrics["f1"], "AP": metrics["ap"], "ROC-AUC": None,
                    "Precision": metrics["precision"], "Recall": metrics["recall"],
                    **{k.upper(): value for k, value in metrics["confusion_matrix"].items()},
                    "rows": metrics["rows"], "positives": metrics["positives"],
                }},
            })
        for folder in sorted(self._manual_models_root.glob("manual-*")):
            meta_path = folder / "meta.json"
            if not meta_path.is_file():
                continue
            try:
                meta = autonomous_training.read_json(meta_path)
                metrics = meta.get("holdout")
                if not isinstance(metrics, dict) or not isinstance(metrics.get("confusion_matrix"), dict):
                    continue
            except (OSError, ValueError, KeyError):
                continue
            key = (meta["id"], "manual")
            evaluation_set = evaluation_sets.setdefault(key, str(len(evaluation_sets) + 1))
            seed_val = str(meta.get("split", {}).get("seed", "20260914"))
            rows.append({
                "name": meta["name"],
                "family": "手動訓練",
                "seed": seed_val,
                "evidence": "手動訓練 · 病患分組保留集",
                "source": "本工作區",
                "folds": [],
                "evaluationSet": evaluation_set,
                "projectTitle": "手動訓練模型",
                "scores": {"all": {
                    "F1": metrics["f1"], "AP": metrics["ap"], "ROC-AUC": None,
                    "Precision": metrics["precision"], "Recall": metrics["recall"],
                    **{k.upper(): value for k, value in metrics["confusion_matrix"].items()},
                    "rows": metrics["rows"], "positives": metrics["positives"],
                }},
            })
        # Include non-synthetic imported research models under their own isolated evaluation protocol
        # (never mixed with holdout rankings and never displaying synthetic test results as research).
        if hasattr(self, "model_manager"):
            for adapter in self.model_manager.registry.list_adapters(include_demo=False):
                try:
                    meta = adapter.get_model_info()
                except Exception:
                    continue
                if meta.demo or meta.source.value != "imported" or not isinstance(meta.metrics, dict):
                    continue
                if meta.metrics.get("is_synthetic"):
                    continue
                ref_block = meta.metrics.get("delivery_threshold_lock_dev_oof")
                if not isinstance(ref_block, dict) or not isinstance(ref_block.get("confusion_matrix"), dict):
                    continue
                cm = ref_block["confusion_matrix"]
                proto_key = ("imported-research-dev-oof", meta.model_id)
                evaluation_set = evaluation_sets.setdefault(proto_key, str(len(evaluation_sets) + 1))
                rows.append({
                    "name": f"{meta.name} (v{meta.version})",
                    "family": "匯入研究模型",
                    "seed": str(meta.metrics.get("primary_nested_cv_seed_20260914", {}).get("seed", "20260914")),
                    "evidence": "研究開發集五折 OOF 參考（原研究報告，非新部署模型重新驗證）",
                    "source": "已匯入模型套件",
                    "folds": [],
                    "evaluationSet": evaluation_set,
                    "projectTitle": f"{meta.name} · 開發集 OOF 參考（獨立協定，不與保留集混排）",
                    "scores": {"all": {
                        "F1": ref_block.get("f1", meta.f1),
                        "AP": meta.ap,
                        "ROC-AUC": None,
                        "Precision": ref_block.get("precision", meta.precision),
                        "Recall": ref_block.get("recall", meta.recall),
                        "TP": int(cm.get("tp", 0)),
                        "FP": int(cm.get("fp", 0)),
                        "FN": int(cm.get("fn", 0)),
                        "TN": int(cm.get("tn", 0)),
                        "rows": int(ref_block.get("rows", 0)),
                        "positives": int(ref_block.get("positives", 0)),
                    }},
                })
        return {"rows": rows, "cohorts": {"all": "整體"}, "seeds": sorted({row["seed"] for row in rows}),
                "issues": [], "pairs": [], "protocol": "病患分組保留集"}
