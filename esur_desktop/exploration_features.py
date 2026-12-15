"""Fold-local, serializable transforms for autonomous binary classification."""

import re

import numpy as np
import pandas as pd
from scipy import sparse

from surgery_risk.real_data_spec import MISSING_CATEGORY, is_missing


PREPROCESSING = ("native", "median", "missing_flags", "signed_log")
TYPING = ("auto", "protect_codes")
ABLATIONS = ("all", "numeric_only", "categorical_only", "drop_sparse")
PADDED_CODE = re.compile(r"0[0-9]+")


class CandidateUnavailable(ValueError):
    """A fixed candidate cannot be evaluated on this dataset."""


def code_overrides(frame, train):
    result = {}
    for name in frame:
        values = {value for value in frame[name].iloc[train] if not is_missing(value)}
        if values and all(value.isascii() and value.isdigit() for value in values) and any(
            PADDED_CODE.fullmatch(value) for value in values
        ):
            result[name] = "categorical"
    return result


def missing_columns(panel, cats):
    categorical = set(cats)
    return {name: panel[name].eq(MISSING_CATEGORY) if name in categorical else panel[name].isna()
            for name in panel}


def fit_transform(panel, cats, size, recipe):
    chosen = recipe.get("ablation", "all")
    transform = recipe.get("preprocessing", "native")
    missing = missing_columns(panel, cats)
    kept = []
    for name in panel:
        if chosen == "numeric_only" and name in cats or chosen == "categorical_only" and name not in cats:
            continue
        if chosen == "drop_sparse" and missing[name].iloc[:size].mean() >= 0.95:
            continue
        kept.append(name)
    if not kept:
        raise CandidateUnavailable("NO_FEATURES_AFTER_ABLATION")
    numeric = [name for name in kept if name not in cats]
    medians = {}
    if transform == "median" or recipe["engine"] == "logistic":
        for name in numeric:
            observed = panel[name].iloc[:size].dropna()
            medians[name] = float(observed.median()) if not observed.empty else 0.0
    flags = []
    row_summary = transform == "missing_flags"
    if row_summary:
        flags = [name for name in kept if missing[name].iloc[:size].nunique() > 1]
    log_columns = ([name for name in numeric if panel[name].iloc[:size].nunique() > 1][:32]
                   if transform == "signed_log" else [])
    metadata = {"kept": kept, "medians": medians, "flags": flags, "row_summary": row_summary,
                "log_columns": log_columns}
    return apply_transform(panel, cats, metadata), metadata


def apply_transform(panel, cats, metadata):
    if not metadata:
        return panel
    kept = metadata["kept"]
    output = panel.loc[:, kept].copy()
    if metadata["row_summary"]:
        missing = missing_columns(output, cats)
        additions = {f"{name}_missing": missing[name].to_numpy(dtype=float) for name in metadata["flags"]}
        additions["row_missing_share"] = np.mean([mask.to_numpy(dtype=float) for mask in missing.values()], axis=0)
        output = pd.concat((output, pd.DataFrame(additions, index=panel.index)), axis=1)
    output = output.fillna(metadata["medians"])
    if metadata.get("log_columns"):
        numeric = output[metadata["log_columns"]]
        logged = (np.sign(numeric) * np.log1p(numeric.abs())).add_suffix("_signed_log")
        output = pd.concat((output, logged), axis=1)
    return output


def logistic_design(panel, cats, schema=None, *, size=None):
    numeric = [name for name in panel if name not in cats]
    if schema is None:
        train = panel.iloc[:size]
        vocabulary = {name: train[name].value_counts(sort=True).head(64).index.tolist() for name in cats}
        max_abs = train[numeric].abs().max().replace(0.0, 1.0).tolist()
        schema = {"vocabulary": vocabulary, "numeric_scale": max_abs}
    matrices = [sparse.csr_matrix(np.clip(panel[numeric].to_numpy(dtype=float) / schema["numeric_scale"], -1e6, 1e6))]
    for name in cats:
        codes = pd.Categorical(panel[name], categories=schema["vocabulary"][name]).codes
        rows = np.flatnonzero(codes >= 0)
        matrices.append(sparse.csr_matrix((np.ones(len(rows)), (rows, codes[rows])),
                                          shape=(len(panel), len(schema["vocabulary"][name]))))
    return sparse.hstack(matrices, format="csr"), schema


def missing_route(frame):
    """Use the first branch on complete rows and the second when at least one value is missing."""
    incomplete = np.zeros(len(frame), dtype=bool)
    for name in frame:
        incomplete |= frame[name].map(is_missing).to_numpy(dtype=bool)
    return incomplete


def combine(scores, action, frame):
    if action == "route":
        return np.where(missing_route(frame), scores[1], scores[0])
    return np.mean(scores, axis=0)
