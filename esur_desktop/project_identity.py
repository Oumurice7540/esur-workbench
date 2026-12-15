"""Canonical identities for prepared datasets and their local experiment projects."""

from hashlib import sha256
import json
from pathlib import Path

from surgery_risk.real_data_spec import is_missing
from . import prepared_training


def _hash(value):
    return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def identify(table):
    """Preserve duplicate multiplicity and code strings while ignoring order and export format."""
    columns = sorted(table.frame.columns)
    records = []
    for values, label, group in zip(table.frame[columns].itertuples(index=False, name=None),
                                    table.truth, table.groups, strict=True):
        values = [None if is_missing(value) else value for value in values]
        records.append(_hash([str(group), int(label), values]))
    return _hash([columns, sorted(records)])


def snapshot(folder, job):
    if job["data"] not in ("training-data.csv", "training-data.xlsx"):
        raise ValueError("資料快照名稱無效。")
    return Path(folder) / job["data"]


def job_identity(folder, job):
    return job.get("data_identity") or identify(prepared_training.read_table(snapshot(folder, job), job["mapping"]))
