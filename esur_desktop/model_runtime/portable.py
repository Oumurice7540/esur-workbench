"""Offline inspection of a portable artifact before installation."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .archive import _payload, unpack_archive
from .base import ModelRuntimeError
from .loader import build_adapter_for_bundle
from .schema import ModelSource
from .validation import read_json_object, sha256_file


def lineage(adapter):
    manifest = getattr(adapter, "_manifest", None) or getattr(adapter, "manifest", None)
    raw = manifest.get("calibration") if isinstance(manifest, dict) else None
    if not isinstance(raw, dict):
        return None
    return {k: raw[k] for k in ("parent", "parentVersion", "parentFingerprint", "created", "objective", "method")
            if isinstance(raw.get(k), str)}


def threshold_map(meta):
    structure = meta.inference_structure or {}
    if structure.get("kind") == "visual_flow_v1":
        return {n["id"]:n["threshold"] for n in structure["nodes"] if n["type"] in ("threshold","vote")}
    return meta.thresholds


def fingerprints(meta):
    """Compare portable contents and, separately, learned artifacts without installation paths."""
    entries, weights = {}, []
    for name, item in _payload(meta).items():
        digest = sha256_file(item) if isinstance(item, Path) else hashlib.sha256(item).hexdigest()
        entries[name] = digest
        if Path(name).suffix in (".cbm", ".safetensors", ".ubj", ".txt") or Path(name).match("model-*.json"):
            weights.append(digest)
    content = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return content, sorted(weights)


def preview(manager, path):
    with TemporaryDirectory(dir=manager.private_base, prefix="inspect-") as temp:
        root = Path(temp)
        unpack_archive(path, root)
        extra = read_json_object(root / "meta.json") if (root / "meta.json").is_file() else {}
        adapter = build_adapter_for_bundle("preview-" + uuid4().hex, root, source=ModelSource.IMPORTED, extra_meta=extra)
        report = adapter.validate_bundle()
        if not report.valid:
            raise ModelRuntimeError("；".join(report.errors) or report.status.label)
        meta = adapter.get_model_info()
        content, weights = fingerprints(meta)
        matches = []
        for installed in manager.registry.list_adapters(include_demo=False):
            try:
                old = installed.get_model_info()
                if not old.bundle_path:
                    continue
                old_content, old_weights = fingerprints(old)
            except (ValueError, OSError, KeyError, TypeError, AttributeError):
                continue
            if old_content == content or (weights and weights == old_weights):
                matches.append({"name": old.name, "id": old.model_id, "exact": old_content == content,
                                "changedThresholds": threshold_map(old) != threshold_map(meta)})
        env = adapter.check_environment()
        return dict(filename=path.name, size=path.stat().st_size, fingerprint=content, matches=matches,
                    fileCount=sum(p.is_file() for p in root.rglob("*")),
                    model=dict(id="preview", name=meta.name, version=meta.version, engine=meta.engine,
                               targetName=meta.target_name, modelType=meta.model_type, features=meta.feature_count,
                               threshold=meta.threshold, thresholds=threshold_map(meta), runtime=meta.runtime.to_dict(),
                               environmentStatusLabel=env.status.label, usable=env.ready and env.execution_supported,
                               calibration=lineage(adapter), inferenceStructure=meta.inference_structure,
                               components=(meta.metrics or {}).get("components", [])))

