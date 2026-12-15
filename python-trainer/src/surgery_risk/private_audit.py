"""Local, aggregate-only CSV audit. Never prints records or exception messages.

No network code, model calls, row exports, examples, category values, ID hashes,
or timestamp extrema. This is data minimization, NOT an anonymity guarantee.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

from surgery_risk.intake_schema import (
    INTAKE_FIELDS, REQUIRED_AUDIT_FIELDS, LAB_COLUMN_AUTHORITY,
    PREDICTION_TIME, TARGET_WINDOW_HOURS, within_target_window,
)


class AuditError(Exception):
    """Carries a fixed internal code, never a source value."""


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise AuditError("INVALID_ARGUMENTS")


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, OverflowError):
        return None


def _fingerprint(values):
    # Length-prefixed sequence avoids ambiguous delimiters. Never exported.
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.digest()


def _scan(source: Path, encoding: str, header_record: int):
    if encoding not in ("utf-8-sig", "cp950", "latin1"):
        raise AuditError("UNSUPPORTED_ENCODING")
    if header_record not in (1, 2):
        raise AuditError("INVALID_HEADER_RECORD")
    stats = {}
    patient_counts, encounter_counts = Counter(), Counter()
    row_hashes = set()
    duplicate_rows = rows = malformed = blank_records = 0
    target = dict(zero=0, one=0, blank=0, invalid=0)
    consistency = dict(comparable=0, mismatch_strict_lt72=0, mismatch_inclusive_le72=0,
                       negative_interval=0, exactly_72_hours=0)
    with source.open(encoding=encoding, errors="strict", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = None
        for _ in range(header_record):
            header = next(reader, None)
            if header is None:
                raise AuditError("HEADER_NOT_FOUND")
        normalized = [name.strip().casefold() for name in header]
        nonempty = [name for name in normalized if name]
        if len(nonempty) != len(set(nonempty)):
            raise AuditError("DUPLICATE_HEADERS")
        lookup = {name.casefold(): name for name in INTAKE_FIELDS}
        known = {index: lookup[name] for index, name in enumerate(normalized) if name in lookup}
        # Fail closed if the supposed header is really a data row or wrong file.
        if not set(REQUIRED_AUDIT_FIELDS).issubset(known.values()):
            raise AuditError("REQUIRED_HEADERS_NOT_FOUND")
        unknown_indices = [i for i, name in enumerate(normalized) if name and i not in known]
        unnamed_indices = [i for i, name in enumerate(normalized) if not name]
        unknown_nonempty = unnamed_nonempty = 0
        for name in known.values():
            stats[name] = dict(role=INTAKE_FIELDS[name].role, blank=0, marker_like=0,
                               non_numeric=0 if INTAKE_FIELDS[name].numeric else None)
        numeric_indices = [(i, name) for i, name in known.items() if INTAKE_FIELDS[name].numeric]
        positions = {name: i for i, name in known.items()}
        for record in reader:
            if not record:
                blank_records += 1
                continue
            if len(record) != len(header):
                malformed += 1
                continue
            rows += 1
            digest = _fingerprint(record)
            duplicate_rows += digest in row_hashes
            row_hashes.add(digest)
            for i, name in known.items():
                value = record[i].strip()
                stats[name]["blank"] += not value
                stats[name]["marker_like"] += value.casefold() in {"na", "n/a", "null", "none", "nan", "."}
            for i, name in numeric_indices:
                value = record[i].strip()
                stats[name]["non_numeric"] += bool(value) and number(value) is None
            unknown_nonempty += sum(bool(record[i].strip()) for i in unknown_indices)
            unnamed_nonempty += sum(bool(record[i].strip()) for i in unnamed_indices)
            for name, counts in (("hisnummark", patient_counts), ("hcaseno", encounter_counts)):
                value = record[positions[name]].strip()
                if value:
                    counts[_fingerprint([value])] += 1
            value = record[positions["OPwithin72hr"]].strip()
            label = number(value) if value else None
            if not value:
                target["blank"] += 1
            elif label == 0:
                target["zero"] += 1
            elif label == 1:
                target["one"] += 1
            else:
                target["invalid"] += 1
            if "OPtm_hr" in positions:
                hours = number(record[positions["OPtm_hr"]].strip())
                if hours is not None:
                    consistency["negative_interval"] += hours < 0
                    consistency["exactly_72_hours"] += hours == 72
                if label in (0, 1) and hours is not None and hours >= 0:
                    consistency["comparable"] += 1
                    consistency["mismatch_strict_lt72"] += label != int(hours < 72)
                    consistency["mismatch_inclusive_le72"] += label != int(within_target_window(hours))
    for field in stats.values():
        field["blank_pct"] = round(100 * field["blank"] / rows, 2) if rows else None
    issues = []
    for condition, code in (
        (not rows, "NO_VALID_ROWS"),
        (malformed > 0, "MALFORMED_RECORDS"),
        (blank_records > 0, "BLANK_RECORDS"),
        (target["blank"] > 0, "TARGET_BLANK"),
        (target["invalid"] > 0, "TARGET_NOT_BINARY"),
        (stats["hisnummark"]["blank"] > 0, "PATIENT_ID_BLANK"),
        (stats["hcaseno"]["blank"] > 0, "ENCOUNTER_ID_BLANK"),
        (unknown_nonempty > 0, "UNREVIEWED_COLUMNS_HAVE_VALUES"),
        (unnamed_nonempty > 0, "UNNAMED_COLUMNS_HAVE_VALUES"),
        (duplicate_rows > 0, "EXACT_DUPLICATE_RECORDS"),
        (consistency["mismatch_inclusive_le72"] > 0, "TARGET_INTERVAL_MISMATCH"),
        (consistency["negative_interval"] > 0, "NEGATIVE_SURGERY_INTERVAL"),
    ):
        if condition:
            issues.append(code)
    return {
        "audit_version": "1.1",
        "confirmed_definitions": {
            "source": "user_confirmation_2026-10-16",
            "prediction_time": PREDICTION_TIME,
            "lab_results": "first_tests_reported_by_prediction_time",
            "lab_column_authority": LAB_COLUMN_AUTHORITY,
            "target_window_hours_from_arrival": TARGET_WINDOW_HOURS,
            "target_upper_boundary_inclusive": True,
        },
        "privacy": {"raw_rows_exported": False, "raw_values_exported": False,
                    "exception_details_exported": False, "network_used": False,
                    "formal_anonymization": False},
        "read_mode": {"encoding": encoding, "header_record": header_record,
                      "text_decoding_verified": encoding != "latin1"},
        "shape": {"header_columns": len(header), "recognized_columns": len(known),
                  "unknown_columns": len(unknown_indices), "unnamed_columns": len(unnamed_indices),
                  "valid_width_rows": rows, "malformed_records": malformed,
                  "blank_records": blank_records,
                  "unknown_nonempty_cells": unknown_nonempty,
                  "unnamed_nonempty_cells": unnamed_nonempty},
        "identity": {"unique_patients": len(patient_counts),
                     "patients_with_multiple_rows": sum(c > 1 for c in patient_counts.values()),
                     "unique_encounters": len(encounter_counts),
                     "encounters_with_multiple_rows": sum(c > 1 for c in encounter_counts.values()),
                     "exact_duplicate_rows_after_first": duplicate_rows},
        "target": {"column": "OPwithin72hr", **target,
                   "positive_pct_among_valid_labels":
                       round(100 * target["one"] / (target["one"] + target["zero"]), 2)
                       if target["one"] + target["zero"] else None},
        "interval_label_audit": consistency,
        "columns": stats,
        "data_issues": issues,
        "training_ready": False,
        "unresolved": [
            "PER_RECORD_PREDICTION_TIMESTAMP_UNAVAILABLE",
            "ALREADY_OPERATED_AT_PREDICTION_TIME_NOT_RESOLVED",
            "INVALID_AND_MISSING_TARGET_HANDLING_NOT_DEFINED",
            "LAB_UNITS_AND_SPECIAL_VALUE_HANDLING_NOT_DEFINED",
        ],
    }


def audit_csv(source: str | Path, *, encoding="utf-8-sig", header_record=1):
    # Do not chain source exceptions: callers can safely print only this code.
    try:
        return _scan(Path(source), encoding, header_record)
    except AuditError:
        raise
    except UnicodeError:
        raise AuditError("CSV_DECODE_ERROR") from None
    except csv.Error:
        raise AuditError("CSV_PARSE_ERROR") from None
    except OSError:
        raise AuditError("CSV_READ_ERROR") from None
    except Exception:
        raise AuditError("AUDIT_FAILED") from None


def save_report(report, destination: str | Path, source: str | Path):
    try:
        path = Path(destination).resolve()
        if path == Path(source).resolve() or path.suffix.lower() != ".json":
            raise AuditError("UNSAFE_REPORT_PATH")
        # Do not overwrite anything, including existing reports or artifacts.
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload + "\n")
    except AuditError:
        raise
    except FileExistsError:
        raise AuditError("REPORT_ALREADY_EXISTS") from None
    except Exception:
        raise AuditError("REPORT_WRITE_ERROR") from None


def main(argv=None):
    try:
        parser = SafeParser(description="Local aggregate-only CSV audit; does not train or export patient rows.")
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--encoding", choices=("utf-8-sig", "cp950", "latin1"), default="utf-8-sig")
        parser.add_argument("--header-record", type=int, choices=(1, 2), default=1)
        parser.add_argument("--report", type=Path)
        args = parser.parse_args(argv)
        report = audit_csv(args.input, encoding=args.encoding, header_record=args.header_record)
        if args.report:
            save_report(report, args.report, args.input)
        # The detailed report contains only allowlisted column names and counts.
        # Keep console output smaller, to reduce accidental unnecessary sharing.
        summary = {key: value for key, value in report.items() if key != "columns"}
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except AuditError as error:
        print(json.dumps({"status": "failed", "error_code": str(error)}), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(json.dumps({"status": "cancelled"}), file=sys.stderr)
        return 130
    except Exception:
        print(json.dumps({"status": "failed", "error_code": "AUDIT_FAILED"}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
