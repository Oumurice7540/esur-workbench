"""Cleaning report formatting and preview/export handlers for Workbench."""

from __future__ import annotations

from pathlib import Path

from surgery_risk.prepare_real_data import OUTPUT_FILES as CLEANING_OUTPUT_FILES
from surgery_risk.real_data_spec import (
    CATEGORICAL_FEATURES as CLEANING_CATEGORICAL_FEATURES,
    FEATURE_ORDER as CLEANING_FEATURE_ORDER,
    NUMERICAL_FEATURES as CLEANING_NUMERICAL_FEATURES,
)
from surgery_risk.ui.cleaning_service import CleaningRequest, run_cleaning


CLEANING_REASON_LABELS = {
    "PATIENT_ID_MISSING": "病患識別值缺失",
    "ENCOUNTER_ID_MISSING": "就醫序號缺失",
    "TARGET_MISSING_OR_INVALID": "標籤缺失或非 0／1",
    "UNREVIEWED_COLUMN_POPULATED": "未命名／未審核欄有值",
    "FEATURE_NUMERIC_UNRESOLVED": "數值格式待處理（可能是合法特殊碼）",
    "FEATURE_TEXT_ENCODING_UNVERIFIED": "類別文字編碼未確認",
    "IDENTIFIER_TEXT_ENCODING_UNVERIFIED": "識別值編碼未確認",
    "SURGERY_INTERVAL_INVALID": "手術時間差格式待處理",
    "SURGERY_INTERVAL_NEGATIVE": "手術時間差為負",
    "TARGET_INTERVAL_MISMATCH": "標籤與含 72 小時時間差矛盾",
    "EXACT_DUPLICATE_AFTER_FIRST": "完全重複的額外紀錄",
    "CONFLICTING_ENCOUNTER": "同就醫序號有衝突紀錄",
    "RESERVED_CATEGORY_TOKEN": "類別值與保留缺值碼衝突",
    "BLANK_RECORD": "空白紀錄",
    "EMPTY_RECORD": "全部儲存格皆空白的紀錄",
    "MALFORMED_RECORD": "紀錄欄數不符",
}

CLEANING_CV_LABELS = {
    "verified": "五折病患分組通過",
    "insufficient_samples": "樣本不足以建立五折",
    "fold_class_missing": "部分折缺少其中一類",
    "split_verification_failed": "分組尚未通過",
}


def format_cleaning_report(report):
    counts = report["records"]
    cv_status = report["cv"]["status"]
    quarantine_reasons = [
        {
            "code": reason,
            "label": CLEANING_REASON_LABELS.get(reason, "其他隔離原因"),
            "count": int(count),
        }
        for reason, count in report["quarantine_reasons_overlapping"].items()
    ]
    feature_formats = []
    for name, formats in report["format_counts_all_well_formed_records"].items():
        if name not in CLEANING_FEATURE_ORDER:
            continue
        missing = sum(int(formats.get(key, 0)) for key in ("blank", "missing_marker", "missing"))
        unresolved = sum(
            int(value)
            for key, value in formats.items()
            if key not in ("blank", "missing_marker", "missing", "number", "text")
        )
        if missing or unresolved:
            feature_formats.append({"name": name, "missing": missing, "unresolved": unresolved})
    return {
        "records": {
            "total": int(counts["total"]),
            "acceptedCandidates": int(counts["accepted_candidates"]),
            "quarantined": int(counts["quarantined"]),
            "acceptedNegative": int(counts["accepted_negative"]),
            "acceptedPositive": int(counts["accepted_positive"]),
        },
        "cv": {
            "status": cv_status,
            "label": CLEANING_CV_LABELS.get(cv_status, "分組尚未確認"),
        },
        "encoding": report["input"]["encoding"],
        "headerRecord": int(report["input"]["header_record"]),
        "textDecodingVerified": bool(report["input"]["text_decoding_verified"]),
        "quarantineReasons": quarantine_reasons,
        "featureFormats": feature_formats,
        "ruleSummary": {
            "numericalCount": len(CLEANING_NUMERICAL_FEATURES),
            "categoricalCount": len(CLEANING_CATEGORICAL_FEATURES),
        },
        "candidateSucceeded": bool(report["candidate_preparation_succeeded"]),
    }


class CleaningMixin:
    def cleaning_preview(self, params):
        source = str(params["source"])
        encoding = str(params["encoding"])
        header_record = int(params["headerRecord"])
        self.cleaning_preview_state = None
        outcome = run_cleaning(CleaningRequest(source, encoding, header_record, None, None))
        if outcome.error_code is not None:
            raise ValueError(outcome.message)
        self.cleaning_preview_state = {
            "source": str(Path(source).resolve()),
            "encoding": encoding,
            "headerRecord": header_record,
            "digest": outcome.source_digest,
        }
        return format_cleaning_report(outcome.report)

    def cleaning_export(self, params):
        source = str(params["source"])
        encoding = str(params["encoding"])
        header_record = int(params["headerRecord"])
        destination = str(params["destination"])
        resolved_source = str(Path(source).resolve())
        state = self.cleaning_preview_state
        if (
            state is None
            or state["source"] != resolved_source
            or state["encoding"] != encoding
            or state["headerRecord"] != header_record
        ):
            raise ValueError("請先使用目前設定完成試跑，再匯出。")
        outcome = run_cleaning(
            CleaningRequest(source, encoding, header_record, destination, state["digest"])
        )
        if outcome.error_code is not None:
            if outcome.error_code in ("SOURCE_CHANGED_SINCE_PREVIEW", "SOURCE_CHANGED_DURING_PREPARATION"):
                self.cleaning_preview_state = None
            raise ValueError(outcome.message)
        self.cleaning_preview_state = None
        formatted = format_cleaning_report(outcome.report)
        output_dir = str(Path(destination).resolve())
        return {
            "report": formatted,
            "outputDir": output_dir,
            "preparedName": f"{Path(output_dir).name} / prepared.csv",
            "files": list(CLEANING_OUTPUT_FILES),
            "canLoadDevelopment": formatted["candidateSucceeded"],
        }
