"""Look up the chart's existing diagnosis code in local official references."""

import csv
from functools import lru_cache
import re
from zipfile import BadZipFile, ZipFile

from .contract import REFERENCE_DIR, REFERENCE_HASHES, record


NHI_FILENAME = "icd10cm-zh-tw-2023.csv"
NHI_SHA256 = "acd950e2ae193ac7c1438165584d48cfa239a9ac6ae9819444cae4d679e123dc"
CODE_PATTERN = re.compile(r"[A-Z][0-9][A-Z0-9](?:\.?[A-Z0-9]{1,4})?")


def _normalize(code):
    code = code.strip().upper()
    return code.replace(".", "") if CODE_PATTERN.fullmatch(code) else None


@lru_cache(maxsize=1)
def _nhi_names():
    path = REFERENCE_DIR / NHI_FILENAME
    try:
        if record.digest(path) != NHI_SHA256:
            return {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            result = {}
            for row in reader:
                code = _normalize(row["2023年版ICD-10-CM/PCS"])
                name = row["ICD-10-CM/PCS中文名稱"].strip()
                if code and name:
                    result[code] = (name, row["USE"] == "1")
            return result
    except (OSError, UnicodeError, TypeError, AttributeError, KeyError, csv.Error):
        return {}


@lru_cache(maxsize=2)
def _cdc_names(year):
    filename = f"{year}.zip"
    path = REFERENCE_DIR / filename
    try:
        if record.digest(path) != REFERENCE_HASHES[filename]:
            return {}
        with ZipFile(path) as archive:
            member, = [name for name in archive.namelist() if "order" in name.lower()
                       and name.lower().endswith(".txt") and "addenda" not in name.lower()]
            with archive.open(member) as stream:
                names = {}
                for raw in stream:
                    line = raw.decode("latin-1")
                    code = _normalize(line[6:13])
                    if code and line[:5].isdigit() and line[14:15] in ("0", "1"):
                        names[code] = (line[77:].strip(), line[14] == "1")
                return names
    except (OSError, ValueError, BadZipFile):
        return {}


def describe_recorded_diagnosis(raw_code):
    if raw_code is None:
        return "目前這筆的急診主診斷欄未填。"
    code = _normalize(raw_code)
    if code:
        for label, mapping in (("健保署 2023 中文版", _nhi_names), ("CDC 2023 英文版", lambda: _cdc_names(2023)),
                               ("CDC 2014 英文版", lambda: _cdc_names(2014))):
            match = mapping().get(code)
            if match and match[0]:
                name, specific = match
                suffix = "。"
                if not specific:
                    suffix = "。此代碼在參照表中屬於分類標題，資料未提供更細的代碼。"
                return f"這筆資料記載的急診主診斷代碼是 {raw_code}。{label}對照名稱為「{name}」{suffix}"
    return f"這筆資料記載的急診主診斷代碼是 {raw_code}。本機參照表查不到完全相符的名稱。"
