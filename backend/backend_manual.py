"""Manual 6-step training handlers mixed into Workbench."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from backend_cleaning import format_cleaning_report
from esur_desktop import manual_training
from file_preview import LocalPreview
from surgery_risk.prepare_real_data import OUTPUT_FILES as CLEANING_OUTPUT_FILES
from surgery_risk.ui.cleaning_service import CleaningRequest, run_cleaning


class ManualMixin:
    def _reset_manual_downstream(self, draft: dict, *, from_stage: str) -> None:
        order = ("clean", "split", "trained")
        if from_stage not in order:
            return
        for key in order[order.index(from_stage):]:
            draft.pop(key, None)

    def manual_inspect(self, params):
        path = Path(params["path"])
        encoding = str(params.get("encoding") or "utf-8-sig")
        raw_header = params.get("headerRow")
        header_row = None if raw_header is None else int(raw_header)
        info = manual_training.inspect_source(path, encoding=encoding, header_row=header_row)

        # Open read-only preview on the right pane without replacing prediction dataset
        with self._import_lock:
            self.import_revision += 1
            previous = self.preview
        if previous is not None:
            previous.cancel_stream()
        preview = LocalPreview.open(path)
        opened = self.set_preview(preview, None)

        self._manual_draft = {
            "source_path": path,
            "encoding": info["encoding"],
            "header_row": info["headerRow"],
            "is_emergency": info["isEmergencyCsv"],
        }
        return {**info, "preview": opened["preview"]}

    def manual_clean_preview(self, params):
        draft = self._manual_draft
        if not draft or "source_path" not in draft:
            raise ValueError("請先在步驟 1 匯入訓練資料。")
        source = str(draft["source_path"])
        encoding = str(params.get("encoding") or draft["encoding"])
        header_record = int(params.get("headerRow") or draft["header_row"])
        outcome = run_cleaning(CleaningRequest(source, encoding, header_record, None, None))
        if outcome.error_code is not None:
            raise ValueError(outcome.message)
        draft["clean_preview"] = {
            "source": str(Path(source).resolve()),
            "encoding": encoding,
            "headerRecord": header_record,
            "digest": outcome.source_digest,
        }
        return format_cleaning_report(outcome.report)

    def manual_clean_apply(self, params):
        draft = self._manual_draft
        if not draft or "source_path" not in draft:
            raise ValueError("請先在步驟 1 匯入訓練資料。")
        mode = str(params.get("mode") or "prepared")
        if mode not in ("emergency", "prepared"):
            raise ValueError("未知的資料清洗模式。")
        self._reset_manual_downstream(draft, from_stage="clean")
        source_path: Path = draft["source_path"]
        encoding = str(params.get("encoding") or draft["encoding"])
        header_row = int(params.get("headerRow") or draft["header_row"])

        report = None
        output_dir = None
        files = []
        if mode == "emergency":
            preview_state = draft.get("clean_preview")
            resolved_source = str(source_path.resolve())
            if (
                preview_state is None
                or preview_state["source"] != resolved_source
                or preview_state["encoding"] != encoding
                or preview_state["headerRecord"] != header_row
            ):
                # Auto-preview first so users can apply seamlessly in one click if needed
                pre = run_cleaning(CleaningRequest(str(source_path), encoding, header_row, None, None))
                if pre.error_code is not None:
                    raise ValueError(pre.message)
                digest = pre.source_digest
            else:
                digest = preview_state["digest"]

            destination = params.get("destination")
            if destination:
                dest_base = Path(str(destination))
                if dest_base.exists():
                    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                    dest_path = dest_base / f"{source_path.stem}-cleaned-{stamp}"
                    if dest_path.exists():
                        dest_path = dest_base / f"{source_path.stem}-cleaned-{stamp}-{uuid4().hex[:6]}"
                else:
                    dest_path = dest_base
            else:
                dest_path = self._private_base / "manual-training-drafts" / f"cleaned-{uuid4().hex[:10]}"
                dest_path.parent.mkdir(parents=True, exist_ok=True)
            outcome = run_cleaning(CleaningRequest(str(source_path), encoding, header_row, str(dest_path), digest))
            if outcome.error_code is not None:
                raise ValueError(outcome.message)
            report = format_cleaning_report(outcome.report)
            if not report["candidateSucceeded"] or report["records"]["acceptedCandidates"] <= 0:
                raise ValueError("清洗後保留候選為 0 筆，無法進入下一步。請檢視隔離原因。")
            output_dir = str(dest_path.resolve())
            files = list(CLEANING_OUTPUT_FILES)
            prepared_path = dest_path / "prepared.csv"
            mapping = {
                "label": "OPwithin72hr",
                "group": "hisnummark",
                "encounter": "hcaseno",
                "positive": None,
                "negative": None,
            }
            table = manual_training.read_table_with_options(
                prepared_path, mapping, encoding="utf-8-sig", header_row=1,
            )
            working_path = prepared_path
        else:
            mapping = params.get("mapping")
            table = manual_training.read_table_with_options(
                source_path, mapping, encoding=encoding, header_row=header_row,
            )
            working_path = source_path

        quality, feature_info = manual_training.summarize_columns_for_manual(table)
        draft["clean"] = {
            "mode": mode,
            "working_path": working_path,
            "table": table,
            "report": report,
            "output_dir": output_dir,
        }
        return {
            "mode": mode,
            "report": report,
            "outputDir": output_dir,
            "files": files,
            "rows": int(len(table.truth)),
            "positives": int(table.truth.sum()),
            "negatives": int(len(table.truth) - int(table.truth.sum())),
            "patients": int(len(set(table.groups.tolist()))),
            "mapping": table.schema,
            "excluded": list(table.excluded),
            "features": feature_info,
            "quality": quality,
        }

    def manual_split(self, params):
        draft = self._manual_draft
        clean = draft.get("clean") if draft else None
        if not clean:
            raise ValueError("請先完成步驟 2（資料清洗／檢查）。")
        self._reset_manual_downstream(draft, from_stage="split")
        table = clean["table"]
        holdout_ratio = float(params.get("holdoutRatio", 0.2))
        seed = int(params.get("seed", 20260914))
        dev, holdout, summary = manual_training.group_holdout_split(
            table.truth, table.groups, holdout_ratio=holdout_ratio, seed=seed,
        )
        draft["split"] = {"dev": dev, "holdout": holdout, "summary": summary}
        return summary

    def manual_train(self, params):
        draft = self._manual_draft
        clean = draft.get("clean") if draft else None
        split = draft.get("split") if draft else None
        if not clean or not split:
            raise ValueError("請先完成資料清洗與資料拆分。")
        self._reset_manual_downstream(draft, from_stage="trained")
        table = clean["table"]
        model, bundle_spec, holdout_probs, summary = manual_training.train_catboost_manual(
            table,
            split["dev"],
            split["holdout"],
            features=params.get("features", []),
            feature_types=params.get("featureTypes", {}),
            missing_strategy=str(params.get("missingStrategy", "native")),
            hyperparams=params.get("hyperparams", {}),
            seed=split["summary"]["seed"],
        )
        draft["trained"] = {
            "model": model,
            "bundle_spec": bundle_spec,
            "holdout_probs": holdout_probs,
            "summary": summary,
        }
        return summary

    def manual_save(self, params):
        draft = self._manual_draft
        clean = draft.get("clean") if draft else None
        split = draft.get("split") if draft else None
        trained = draft.get("trained") if draft else None
        if not clean or not split or not trained:
            raise ValueError("請先完成模型訓練再儲存。")
        table = clean["table"]
        saved = manual_training.save_manual_model(
            self._manual_models_root,
            name=params.get("name", ""),
            model=trained["model"],
            bundle_spec=trained["bundle_spec"],
            holdout_frame=table.frame.iloc[split["holdout"]],
            holdout_probs=trained["holdout_probs"],
            split_summary=split["summary"],
            train_summary=trained["summary"],
        )
        if params.get("activate", True):
            self.model({"id": saved["id"]})
        return {"saved": saved, "info": self.info({})}
