"""Portable .esurmodel v1 archives. Only model artifacts travel between workspaces."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile, ZIP_STORED, ZIP_DEFLATED
from zlib import error as ZlibError

from .. import inference
from .adapters.tabular import ENGINE_SUFFIXES
from .base import ModelRuntimeError
from .schema import ModelMetadata
from .validation import (
    _is_reparse_or_symlink, _validate_bundle_hash_key, detect_bundle_format, read_json_object,
)

INDEX = "esurmodel.json"
FORMAT = "esurmodel_v1"
MAX_FILES = 1024
MAX_BYTES = 8 * 1024**3
MAX_INDEX = 1024**2
ALLOWED = {".json", ".safetensors"} | {"." + ext for ext in ENGINE_SUFFIXES.values()}


def check_name(name: str) -> None:
    try:
        _validate_bundle_hash_key(name)
    except ValueError as exc:
        raise ModelRuntimeError(f"模型套件路徑無效：{name}") from exc
    parts = name.split("/")
    if (len(name) > 240 or len(parts) > 16 or Path(name).suffix.lower() not in ALLOWED
            or any(p.startswith(".") or p.endswith((" ", ".")) or ":" in p
                   or os.path.isreserved(p) or p.lower() in {"context", "context_manifest.json"}
                   for p in parts)):
        raise ModelRuntimeError(f"不允許的模型套件路徑或檔案類型：{name}")


def _tabular_files(directory: Path) -> list[Path]:
    spec = directory / "bundle.json"
    members = read_json_object(spec)["members"]
    return [spec, *(directory / f"model-{i}.{ENGINE_SUFFIXES[m['engine']]}" for i, m in enumerate(members))]


def _payload(meta: ModelMetadata) -> dict[str, Path | bytes]:
    root = Path(meta.bundle_path)
    kind, root = detect_bundle_format(root)
    if kind == "legacy_k4":
        return {name: root / name for name in inference.BUNDLE_FILES}
    if kind == "legacy_tabular":
        files = {file.name: file for file in _tabular_files(root)}
        # Never copy the parent training run, data previews or local import metadata.
        public = {"name": meta.name, "version": meta.version, "protocol": meta.protocol,
                  "holdout": {"f1": meta.f1, "ap": meta.ap, "precision": meta.precision, "recall": meta.recall}}
        return {**files, "meta.json": json.dumps(public, allow_nan=False).encode()}
    if kind != "unified_v1":
        raise ModelRuntimeError("此模型沒有可匯出的套件。")

    manifest = read_json_object(root / "model_manifest.json")
    hashes = manifest.get("sha256", {})
    # A synthetic bundle may have an embedded context. Retain required_context
    # fingerprints, but remove the files and their entries from the portable copy.
    for name in list(hashes):
        if name.lower().startswith("context/"):
            del hashes[name]
    names = set(hashes)
    # Some unified adapters locate companion files by convention rather than
    # listing every member in the optional sha256 table.
    if manifest.get("engine") == "tabular_bundle":
        weights = manifest.get("weights")
        ref = weights.get("bundle") if isinstance(weights, dict) else weights
        directory = root / "bundle" if (root / "bundle/bundle.json").is_file() else root
        if isinstance(ref, str):
            check_name(ref)
            directory = (root / ref).parent
        names.update(p.relative_to(root).as_posix() for p in _tabular_files(directory))
    elif manifest.get("engine") == "k4_catboost":
        prefix = "k4/" if (root / "k4/manifest.json").is_file() else ""
        names.update(prefix + name for name in inference.BUNDLE_FILES)
    for key in ("input_schema", "feature_schema", "preprocessing", "routing", "thresholds",
                "metrics", "provenance", "runtime", "weights", "artifacts"):
        value = manifest.get(key)
        if isinstance(value, str):
            names.add(value)
        elif key in ("weights", "artifacts") and isinstance(value, (list, dict)):
            names.update(v for v in (value.values() if isinstance(value, dict) else value) if isinstance(v, str))
    return {**{name: root / name for name in names},
            "model_manifest.json": json.dumps(manifest, ensure_ascii=False, allow_nan=False).encode()}


def _transfer(source, target, size: int) -> str:
    digest = hashlib.sha256()
    remaining = size
    while chunk := source.read(1024 * 1024):
        remaining -= len(chunk)
        if remaining < 0:
            raise ModelRuntimeError("模型套件檔案大小不符。")
        target.write(chunk)
        digest.update(chunk)
    if remaining:
        raise ModelRuntimeError("模型套件檔案不完整。")
    return digest.hexdigest()


def export_archive(meta: ModelMetadata, destination: Path) -> None:
    if destination.suffix.lower() != ".esurmodel" or destination.is_symlink():
        raise ModelRuntimeError("請選擇 .esurmodel 檔案。")
    if not meta.bundle_path or destination.resolve().is_relative_to(Path(meta.bundle_path).resolve()):
        raise ModelRuntimeError("請另選模型套件以外的儲存位置。")
    files = _payload(meta)
    hashes = {}
    seen = {INDEX}
    total = 0
    if len(files) >= MAX_FILES:
        raise ModelRuntimeError("模型套件檔案數量超出限制。")
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with ZipFile(temp, "w", allowZip64=True) as archive:
            for name, data in files.items():
                check_name(name)
                if name.casefold() in seen:
                    raise ModelRuntimeError("模型套件含重複檔名。")
                seen.add(name.casefold())
                if isinstance(data, Path):
                    if not data.resolve().is_relative_to(Path(meta.bundle_path).resolve()) or _is_reparse_or_symlink(data):
                        raise ModelRuntimeError("模型檔案路徑不合法。")
                    size = data.stat().st_size
                else:
                    size = len(data)
                total += size
                if total > MAX_BYTES:
                    raise ModelRuntimeError("模型套件超過 8 GiB 限制。")
                with (data.open("rb") if isinstance(data, Path) else io.BytesIO(data)) as src:
                    with archive.open(name, "w", force_zip64=True) as dst:
                        hashes[name] = _transfer(src, dst, size)
            index = json.dumps({"format": FORMAT, "sha256": hashes}, ensure_ascii=False).encode()
            if len(index) > MAX_INDEX:
                raise ModelRuntimeError("模型套件索引超出限制。")
            archive.writestr(INDEX, index)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def unpack_archive(source: Path, root: Path) -> None:
    """Extract only into a fresh private staging directory, before normal adapter validation."""
    if source.suffix.lower() != ".esurmodel" or not source.is_file():
        raise ModelRuntimeError("請選擇 .esurmodel 檔案或完整模型套件資料夾。")
    try:
        with ZipFile(source) as archive:
            items = archive.infolist()
            if len(items) > MAX_FILES or sum(i.file_size for i in items if i.filename != INDEX) > MAX_BYTES:
                raise ModelRuntimeError("模型套件檔案數量或容量超出限制。")
            seen = set()
            for item in items:
                name = item.orig_filename
                check_name(name)
                if (name != item.filename or name.casefold() in seen or item.flag_bits & 1
                        or item.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                        or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)
                        or item.external_attr & 0x400):
                    raise ModelRuntimeError(f"模型套件含重複或不支援的項目：{name}")
                seen.add(name.casefold())
            if INDEX not in seen or archive.getinfo(INDEX).file_size > MAX_INDEX:
                raise ModelRuntimeError("缺少有效的 esurmodel.json 套件索引。")
            index_file = root / INDEX
            index_file.write_bytes(archive.read(INDEX))
            index = read_json_object(index_file)
            index_file.unlink()
            hashes = index.get("sha256")
            if (index.get("format") != FORMAT or not isinstance(hashes, dict)
                    or set(hashes) != {i.filename for i in items} - {INDEX}):
                raise ModelRuntimeError("模型套件版本或檔案清單不符。")
            for name, expected in hashes.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, target.open("xb") as dst:
                    actual = _transfer(src, dst, archive.getinfo(name).file_size)
                if actual != expected:
                    raise ModelRuntimeError(f"模型套件 SHA-256 驗證失敗：{name}")
    except (BadZipFile, EOFError, ZlibError, KeyError, NotImplementedError, OSError) as exc:
        raise ModelRuntimeError(f"無法讀取 .esurmodel，請確認檔案完整及磁碟空間充足。{exc}") from exc
