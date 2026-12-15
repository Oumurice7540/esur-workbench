"""Strict local source reader. Header names and exception details stay local."""
from contextlib import contextmanager
import csv
import hashlib
from pathlib import Path

from surgery_risk.intake_schema import INTAKE_FIELDS
from surgery_risk.private_audit import AuditError
from surgery_risk.real_data_spec import REQUIRED_COLUMNS


@contextmanager
def source_records(path, *, encoding, header_record, required_columns=REQUIRED_COLUMNS):
    if encoding not in ("utf-8-sig", "cp950", "latin1") or header_record not in (1, 2):
        raise AuditError("INVALID_SOURCE_OPTIONS")
    with Path(path).open(encoding=encoding, errors="strict", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = None
        for _ in range(header_record):
            header = next(reader, None)
            if header is None:
                raise AuditError("HEADER_NOT_FOUND")
        normalized = [name.strip().casefold() for name in header]
        names = [name for name in normalized if name]
        if len(names) != len(set(names)):
            raise AuditError("DUPLICATE_HEADERS")
        lookup = {name.casefold(): name for name in INTAKE_FIELDS}
        positions = {lookup[name]: i for i, name in enumerate(normalized) if name in lookup}
        if set(required_columns) - positions.keys():
            raise AuditError("REQUIRED_PREPARATION_FEATURES_MISSING")
        extra = [i for i, name in enumerate(normalized) if name not in lookup]
        yield len(header), positions, extra, enumerate(reader, start=header_record + 1)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()  # Never return through the CLI or include in report.
