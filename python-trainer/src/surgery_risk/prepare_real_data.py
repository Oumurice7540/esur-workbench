"""Prepare real data locally or dry-run; console/report contain aggregates only."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import warnings

from surgery_risk.intake_schema import INTAKE_FIELDS, within_target_window
from surgery_risk.private_audit import AuditError, SafeParser, _fingerprint, save_report
from surgery_risk.private_source import source_records, file_digest
from surgery_risk.real_data_spec import (
    POLICY_VERSION, PATIENT_COLUMN, ENCOUNTER_COLUMN, TARGET_COLUMN,
    FEATURE_ORDER, NUMERICAL_FEATURES, CATEGORICAL_FEATURES,
    MISSING_CATEGORY, is_missing, parse_numeric, parse_binary_label, preparation_schema,
    BASE_PROFILE, PROFILES, get_profile,
)

OUTPUT_FILES = ("prepared.csv", "quarantine.csv", "fold_assignments.csv",
                "preparation_schema.json", "summary.json")


def _row_reasons(record, positions, extra, width, encoding, formats, profile=BASE_PROFILE):
    reasons = []
    if not record:
        return ["BLANK_RECORD"], {}, None, None, None
    if len(record) != width:
        return ["MALFORMED_RECORD"], {}, None, None, None
    if all(not cell.strip() for cell in record):
        for name in profile.numerical_features:
            formats[name]["blank"] += 1
        for name in profile.categorical_features:
            formats[name]["missing"] += 1
        return ["EMPTY_RECORD"], {}, None, None, None
    value = lambda name: record[positions[name]].strip()
    patient, encounter = value(PATIENT_COLUMN), value(ENCOUNTER_COLUMN)
    if is_missing(patient):
        reasons.append("PATIENT_ID_MISSING")
    if is_missing(encounter):
        reasons.append("ENCOUNTER_ID_MISSING")
    if encoding == "latin1" and (not patient.isascii() or not encounter.isascii()):
        reasons.append("IDENTIFIER_TEXT_ENCODING_UNVERIFIED")
    label = parse_binary_label(value(TARGET_COLUMN))
    if label is None:
        reasons.append("TARGET_MISSING_OR_INVALID")
    if any(record[i].strip() for i in extra):
        reasons.append("UNREVIEWED_COLUMN_POPULATED")
    if "OPtm_hr" in positions and not is_missing(value("OPtm_hr")):
        interval = parse_numeric(value("OPtm_hr"))
        if interval.status != "number":
            reasons.append("SURGERY_INTERVAL_INVALID")
        elif interval.value < 0:
            reasons.append("SURGERY_INTERVAL_NEGATIVE")
        elif label is not None and label != int(within_target_window(interval.value)):
            reasons.append("TARGET_INTERVAL_MISMATCH")
    adapted = {}
    for name in profile.numerical_features:
        parsed = parse_numeric(value(name))
        formats[name][parsed.status] += 1
        adapted[name] = parsed.value
        if not parsed.accepted:
            reasons.append("FEATURE_NUMERIC_UNRESOLVED")
    for name in profile.categorical_features:
        text = value(name)
        if is_missing(text):
            formats[name]["missing"] += 1
            adapted[name] = MISSING_CATEGORY
        elif text == MISSING_CATEGORY:
            formats[name]["reserved_token"] += 1
            reasons.append("RESERVED_CATEGORY_TOKEN")
        elif encoding == "latin1" and not text.isascii():
            formats[name]["encoding_unverified"] += 1
            reasons.append("FEATURE_TEXT_ENCODING_UNVERIFIED")
        else:
            formats[name]["text"] += 1
            adapted[name] = text
    return list(dict.fromkeys(reasons)), adapted, patient, encounter, label


def _encounter_conflicts(source, encoding, header_record):
    first, conflicts = {}, set()
    with source_records(source, encoding=encoding, header_record=header_record) as (width, positions, _, rows):
        for _, record in rows:
            if len(record) != width:
                continue
            encounter = record[positions[ENCOUNTER_COLUMN]].strip()
            if is_missing(encounter):
                continue
            key, signature = _fingerprint([encounter]), _fingerprint(record)
            previous = first.setdefault(key, signature)
            if signature != previous:
                conflicts.add(key)
    return conflicts


def _fold_summary(labels, groups, seed):
    import numpy as np
    from surgery_risk.cross_validation import create_cv_splits
    counts = Counter(labels)
    if len(counts) != 2 or min(counts.values()) < 5 or len(set(groups)) < 5:
        return {"status": "insufficient_samples", "folds": []}, None
    try:
        # Warnings/exception text are not forwarded from a data-consuming library.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            splits, splitter = create_cv_splits(labels, groups, n_splits=5, seed=seed)
        assignments = np.full(len(labels), -1, dtype=int)
        summaries = []
        for fold, (train, valid) in enumerate(splits, 1):
            train_counts = Counter(labels[i] for i in train)
            valid_counts = Counter(labels[i] for i in valid)
            if len(train_counts) != 2 or len(valid_counts) != 2:
                return {"status": "fold_class_missing", "folds": []}, None
            assignments[valid] = fold
            summaries.append({"fold": fold, "train_rows": len(train), "validation_rows": len(valid),
                              "train_positive": train_counts[1], "validation_positive": valid_counts[1]})
        return {"status": "verified", "splitter": splitter, "seed": seed,
                "every_row_once": True, "patient_overlap": False, "folds": summaries}, assignments
    except Exception:
        return {"status": "split_verification_failed", "folds": []}, None


def _scan(source, encoding, header_record, seed, writers=None, expected_source_digest=None, profile=BASE_PROFILE):
    before = file_digest(source)
    if expected_source_digest is not None and before != expected_source_digest:
        raise AuditError("SOURCE_CHANGED_SINCE_PREVIEW")
    conflicts = _encounter_conflicts(source, encoding, header_record)
    formats = {name: Counter() for name in profile.feature_order}
    reasons_count, primary, seen = Counter(), Counter(), set()
    labels, groups = [], []
    count = quarantined = 0
    with source_records(source, encoding=encoding, header_record=header_record,
                        required_columns=profile.required_columns) as (width, positions, extra, rows):
        for source_record, record in rows:
            count += 1
            reasons, adapted, patient, encounter, label = _row_reasons(
                record, positions, extra, width, encoding, formats, profile)
            if len(record) == width:
                signature = _fingerprint(record)
                if signature in seen:
                    reasons.append("EXACT_DUPLICATE_AFTER_FIRST")
                seen.add(signature)
                if encounter and _fingerprint([encounter]) in conflicts:
                    reasons.append("CONFLICTING_ENCOUNTER")
            if reasons:
                quarantined += 1
                reasons_count.update(reasons)
                primary[reasons[0]] += 1
                if writers:
                    writers["quarantine"].writerow([source_record, "|".join(reasons)])
                continue
            labels.append(label)
            groups.append(_fingerprint([patient]).hex())  # in-memory grouping only
            if writers:
                writers["prepared"].writerow(
                    [patient, encounter] + [adapted[name] for name in profile.feature_order] + [label])
    if before != file_digest(source):
        raise AuditError("SOURCE_CHANGED_DURING_PREPARATION")
    folds, assignments = _fold_summary(labels, groups, seed)
    if writers and assignments is not None:
        writers["folds"].writerows((i, int(fold)) for i, fold in enumerate(assignments, start=1))
    return {
        "preparation_version": profile.version,
        "mode": "private_files" if writers else "dry_run",
        "privacy": {"raw_rows_in_console_or_report": False, "source_values_in_report": False,
                    "private_record_files_written": bool(writers), "network_used": False},
        "input": {"header_record": header_record, "encoding": encoding,
                  "text_decoding_verified": encoding != "latin1"},
        "records": {"total": count, "accepted_candidates": len(labels),
                    "quarantined": quarantined,
                    "accepted_negative": labels.count(0), "accepted_positive": labels.count(1)},
        "quarantine_reasons_overlapping": dict(sorted(reasons_count.items())),
        "quarantine_primary_reasons_exclusive": dict(sorted(primary.items())),
        "format_counts_all_well_formed_records": {
            name: dict(sorted(value.items())) for name, value in formats.items()
        },
        "features": {"numerical": list(profile.numerical_features), "categorical": list(profile.categorical_features),
                     "feature_order": list(profile.feature_order),
                     "excluded_source_columns": [
                         name for name in INTAKE_FIELDS
                         if name not in profile.feature_order and name not in
                         (PATIENT_COLUMN, ENCOUNTER_COLUMN, TARGET_COLUMN)]},
        "cv": folds,
        "candidate_preparation_succeeded": bool(labels),
        "training_ready": False,
        "unresolved": ["PREDICTION_TIME_COHORT_ELIGIBILITY",
                       "LAB_UNITS_AND_UNSUPPORTED_FORMAT_REVIEW"],
        "policy": {"missing_markers_explicit": True, "invalid_numeric_rows_quarantined": True,
                   "target_rebuilt_from_surgery_fields": False,
                   "clinical_range_clipping": False, "fitted_transformations": False,
                   "outcome_and_late_columns_excluded": True},
    }


def _check_private_destination(destination, source):
    path = Path(destination).resolve()
    if path.exists():
        raise AuditError("PRIVATE_OUTPUT_ALREADY_EXISTS")
    if path == source or source.is_relative_to(path):
        raise AuditError("UNSAFE_PRIVATE_OUTPUT")
    sync_roots = [Path(value).resolve() for key, value in os.environ.items()
                  if key.casefold().startswith("onedrive") and value]
    if any(part.casefold().startswith("onedrive") for part in path.parts) or any(
        path == root or path.is_relative_to(root) for root in sync_roots
    ):
        raise AuditError("PRIVATE_OUTPUT_IN_SYNC_DIRECTORY")
    # Reject this checkout and its backup/workspace siblings, even if relocated.
    workspace = Path(__file__).resolve().parents[4]
    if path == workspace or path.is_relative_to(workspace):
        raise AuditError("PRIVATE_OUTPUT_IN_PROJECT_WORKSPACE")
    return path


@contextmanager
def _private_files(destination, profile=BASE_PROFILE):
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".surgery-preparation-", dir=destination.parent)).resolve()
    handles = []
    try:
        writers = {}
        for key, name, header in (
            ("prepared", "prepared.csv", [PATIENT_COLUMN, ENCOUNTER_COLUMN, *profile.feature_order, TARGET_COLUMN]),
            ("quarantine", "quarantine.csv", ["source_record", "reason_codes"]),
            ("folds", "fold_assignments.csv", ["prepared_row", "validation_fold"]),
        ):
            handle = (staging / name).open("x", encoding="utf-8", newline="")
            handles.append(handle)
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            writers[key] = writer
        yield staging, writers
        for handle in handles:
            handle.close()
        # No replacement: destination must remain absent, rename publishes the bundle.
        staging.rename(destination)
    finally:
        for handle in handles:
            handle.close()
        if staging.exists():
            if staging.parent != destination.parent.resolve() or not staging.name.startswith(".surgery-preparation-"):
                raise AuditError("UNSAFE_STAGING_CLEANUP")
            shutil.rmtree(staging)


def prepare_csv(source, *, encoding="utf-8-sig", header_record=2, seed=20260914,
                private_output_dir=None, expected_source_digest=None, profile=BASE_PROFILE):
    try:
        profile = get_profile(profile)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise AuditError("INVALID_RANDOM_SEED")
        source = Path(source).resolve()
        if private_output_dir is None:
            return _scan(source, encoding, header_record, seed,
                         expected_source_digest=expected_source_digest, profile=profile)
        destination = _check_private_destination(private_output_dir, source)
        with _private_files(destination, profile) as (staging, writers):
            report = _scan(source, encoding, header_record, seed, writers,
                           expected_source_digest=expected_source_digest, profile=profile)
            (staging / "preparation_schema.json").write_text(
                json.dumps(preparation_schema(profile), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8")
            (staging / "summary.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return report
    except AuditError:
        raise
    except UnicodeError:
        raise AuditError("CSV_DECODE_ERROR") from None
    except csv.Error:
        raise AuditError("CSV_PARSE_ERROR") from None
    except OSError:
        raise AuditError("PREPARATION_IO_ERROR") from None
    except Exception:
        raise AuditError("PREPARATION_FAILED") from None


def main(argv=None):
    try:
        parser = SafeParser(description="Local real-data preparation; default dry-run, aggregate console only.")
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--encoding", choices=("utf-8-sig", "cp950", "latin1"), default="utf-8-sig")
        parser.add_argument("--header-record", type=int, choices=(1, 2), default=2)
        parser.add_argument("--seed", type=int, default=20260914)
        parser.add_argument("--report", type=Path)
        parser.add_argument("--private-output-dir", type=Path)
        parser.add_argument("--profile", choices=tuple(PROFILES), default="baseline76")
        args = parser.parse_args(argv)
        report = prepare_csv(args.input, encoding=args.encoding, header_record=args.header_record,
                             seed=args.seed, private_output_dir=args.private_output_dir, profile=args.profile)
        if args.report:
            save_report(report, args.report, args.input)
        print(json.dumps({key: value for key, value in report.items()
                          if key not in ("features", "format_counts_all_well_formed_records")},
                         ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except AuditError as error:
        print(json.dumps({"status": "failed", "error_code": str(error)}), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(json.dumps({"status": "cancelled"}), file=sys.stderr)
        return 130
    except Exception:
        print(json.dumps({"status": "failed", "error_code": "PREPARATION_FAILED"}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
