"""Read-only diagnostics for prepared training tables. Report counts and row references only."""

from collections import defaultdict

import numpy as np
import pandas as pd

from surgery_risk.real_data_spec import is_missing, parse_numeric

from . import contract


_LIMIT = 30
_MISSING, _BINARY, _NUMERIC, _TEXT = range(4)
_KNOWN_BINARY = {name.casefold() for name in contract.BINARY}
_KNOWN_NUMERIC = {name.casefold() for name in contract.NUMERICAL}


def _kind(value):
    if is_missing(value):
        return _MISSING
    parsed = parse_numeric(value)
    if parsed.value in (0, 1):
        return _BINARY
    return _NUMERIC if parsed.status == "number" else _TEXT


def _column_profiles(table):
    matrix = np.empty(table.frame.shape, dtype=np.uint8)
    profiles, expectations = [], []
    declared_categories = set(table.categorical)
    for index, name in enumerate(table.frame.columns):
        column = table.frame[name]
        codes, values = column.factorize(sort=False)
        kinds = np.fromiter((_kind(value) for value in values), dtype=np.uint8)
        matrix[:, index] = kinds[codes]
        counts = np.bincount(matrix[:, index], minlength=4)
        missing, binary, number, text = map(int, counts)
        numeric = binary + number
        nonmissing = numeric + text
        expected = "unknown"
        if name.casefold() in _KNOWN_BINARY:
            expected = "binary"
        elif name.casefold() in _KNOWN_NUMERIC:
            expected = "numeric"
        elif name not in declared_categories and nonmissing >= 8:
            if numeric / nonmissing >= .95:
                expected = "numeric"
            elif text / nonmissing >= .95:
                expected = "text"
        # Deliberately ignore alphanumeric mixtures in declared categorical columns
        # unless the column has an explicit binary contract.
        mixed = bool(numeric and text and (name not in declared_categories or expected == "binary"))
        mismatch = _mismatches(matrix[:, index], expected)
        invalid = int(mismatch.sum())
        if expected == "unknown" and mixed:
            minority = "text" if numeric >= text else "numeric"
            mismatch = _mismatches(matrix[:, index], "numeric" if minority == "text" else "text")
        mismatched = np.flatnonzero(mismatch)[:_LIMIT]
        profiles.append({
            "name": name, "missing": missing, "numeric": numeric, "text": text, "mixed": mixed,
            "invalid": invalid, "expected": expected,
            "exampleRows": [table.source_rows[row] for row in mismatched],
            "numericErrorRows": [table.source_rows[row]
                                 for row in np.flatnonzero(matrix[:, index] == _TEXT)[:_LIMIT]],
        })
        expectations.append(expected)
    return matrix, profiles, expectations


def _mismatches(values, expectation):
    if expectation == "binary":
        return values >= _NUMERIC
    if expectation == "numeric":
        return values == _TEXT
    if expectation == "text":
        return (values == _BINARY) | (values == _NUMERIC)
    return np.zeros(len(values), dtype=bool)


def _shift_candidates(table, matrix, expectations):
    # Score only adjacent source columns with useful type expectations at both ends.
    # A blank cell never serves as evidence that a mismatch was repaired.
    rows, columns = matrix.shape
    position_map = {position: index for index, position in enumerate(table.feature_positions)}
    corrections = np.zeros((2, rows), dtype=np.int32)
    new_errors = np.zeros_like(corrections)
    repairs = [[], []]
    for index in range(columns):
        expected = expectations[index]
        if expected == "unknown":
            continue
        values = matrix[:, index]
        mismatch = _mismatches(values, expected)
        for side, delta in enumerate((-1, 1)):
            neighbor = position_map.get(table.feature_positions[index] + delta)
            if neighbor is None or expectations[neighbor] == "unknown":
                continue
            becomes_mismatch = _mismatches(values, expectations[neighbor])
            fixed = mismatch & ~becomes_mismatch
            corrections[side] += fixed
            new_errors[side] += ~mismatch & becomes_mismatch
            if fixed.any():
                repairs[side].append((table.frame.columns[index], fixed))
    gain = corrections - new_errors
    direction = gain.argmax(axis=0)
    best = gain[direction, np.arange(rows)]
    candidates = np.flatnonzero((best >= 2) & (gain[0] != gain[1]))
    findings = []
    for row in candidates[:_LIMIT]:
        side = int(direction[row])
        findings.append({
            "row": table.source_rows[row],
            "shift": "right" if side == 0 else "left",
            "netImprovement": int(best[row]),
            "columns": [name for name, fixed in repairs[side] if fixed[row]][:_LIMIT],
        })
    return {"count": int(len(candidates)), "examples": findings}


def _duplicates(table):
    # A row number ("no") is not used as an encounter key.
    missing_id = sum(value is None for value in table.encounters)
    by_key = defaultdict(list)
    uses_encounter = missing_id < len(table.truth)
    if uses_encounter:
        for index, (patient, encounter) in enumerate(zip(table.groups, table.encounters, strict=True)):
            if encounter is not None:
                by_key[(patient, encounter)].append(index)
    else:
        # Only build full row tuples for hash collisions or actual repeated records.
        rows_hash = pd.util.hash_pandas_object(table.frame, index=False).to_numpy()
        coarse = pd.DataFrame({"patient": table.groups, "hash": rows_hash})
        for index in np.flatnonzero(coarse.duplicated(keep=False).to_numpy()):
            by_key[(table.groups[index], tuple(table.frame.iloc[index]))].append(index)

    examples = []
    group_count = excess = contradictions = 0
    for indices in by_key.values():
        if len(indices) < 2:
            continue
        conflict = bool(len(np.unique(table.truth[indices])) > 1)
        group_count += 1
        excess += len(indices) - 1
        contradictions += conflict
        if len(examples) < _LIMIT:
            examples.append({"rows": [table.source_rows[index] for index in indices[:_LIMIT]],
                             "size": len(indices), "conflictingLabels": conflict})
    return {"method": "encounter" if uses_encounter else "identical_features",
            "encounterColumn": table.encounter_column, "withoutEncounterId": missing_id,
            "groups": group_count, "extraRows": excess, "conflictingGroups": contradictions,
            "examples": examples}


def summarize(table):
    matrix, profiles, expectations = _column_profiles(table)
    return {
        "columns": profiles,
        "missingCells": sum(item["missing"] for item in profiles),
        "mixedColumns": sum(item["mixed"] for item in profiles),
        "emptyColumns": sum(item["missing"] == len(table.truth) for item in profiles),
        "shift": _shift_candidates(table, matrix, expectations),
        "duplicates": _duplicates(table),
    }
