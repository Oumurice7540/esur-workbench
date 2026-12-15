"""Local workspace discovery and importable allowlisted data workflows."""

from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

from . import analysis_sandbox
from .autonomous_training import file_sha
from .generic_data_tools import ToolOperationError
from .k4_iteration import _lock
from .k4_runner import atomic_json


STEPS = ("overview", "missing_summary", "quality_check", "role_mapping", "quality_pdf")
BUILTIN = {"id": "skill_data_quality", "title": "資料健檢與 PDF", "steps": ["quality_check", "role_mapping", "quality_pdf"]}
FILE_TYPES = (".csv", ".xlsx", ".json", ".pdf", ".txt", ".docx", ".doc")
MAX_FILES = 256
MAX_SCRIPT = 2500


class WorkspaceOperations:
    def __init__(self, root, store):
        self.root = Path(root)
        self.store = store
        self.analysis_drafts = {}

    def index_directory(self, path):
        folder = Path(path).resolve(strict=True)
        if not folder.is_dir():
            raise ValueError("請選擇資料夾。")
        files = sorted((entry for entry in folder.iterdir() if entry.suffix.lower() in FILE_TYPES
                        and not entry.is_symlink() and entry.is_file()), key=lambda entry: entry.name.casefold())
        for file in files[:MAX_FILES]:
            self.store.stage_local_file(file)
        return {"indexed": min(len(files), MAX_FILES), "limited": len(files) > MAX_FILES}

    def search(self, query="", format="", *, limit=25):
        word = query.strip().casefold()
        matches = []
        for ref, path in self.store.staged_files.items():
            if (not format or path.suffix.lower() == "." + format) and word in path.name.casefold() and path.is_file():
                matches.append({"file_ref": ref, "name": path.name, "format": path.suffix.lower()[1:]})
        return matches[:limit]

    def _read_skill(self, raw):
        if not isinstance(raw, dict) or set(raw) != {"version", "title", "steps"} or type(raw["version"]) is not int or raw["version"] != 1:
            raise ValueError("技能必須包含 version=1、title 與 steps。")
        title, steps = raw["title"], raw["steps"]
        if not isinstance(title, str) or not title.strip() or len(title) > 80 or any(ord(char) < 32 for char in title):
            raise ValueError("技能名稱無效。")
        if not isinstance(steps, list) or not 1 <= len(steps) <= len(STEPS) or any(step not in STEPS for step in steps):
            raise ValueError("技能含有未支援的步驟。")
        if len(set(steps)) != len(steps):
            raise ValueError("技能步驟不可重複。")
        if "quality_pdf" in steps and ("quality_check" not in steps or steps.index("quality_check") > steps.index("quality_pdf")):
            raise ValueError("PDF 步驟必須在同一次技能的健檢之後。")
        return {"version": 1, "title": title.strip(), "steps": steps}

    def import_skill(self, source):
        with Path(source).open("rb") as stream:
            encoded = stream.read(16385)
        if len(encoded) > 16384:
            raise ValueError("技能 JSON 超過 16 KiB。")
        spec = self._read_skill(json.loads(encoded.decode("utf-8-sig")))
        ref = "skill_" + sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
        directory = self.root / "skills"
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / f"{ref}.json", spec)
        return {"id": ref, "title": spec["title"], "steps": spec["steps"]}

    def skills(self):
        result = [BUILTIN]
        for path in sorted((self.root / "skills").glob("skill_*.json")):
            if not re.fullmatch(r"skill_[0-9a-f]{16}", path.stem):
                continue
            try:
                if path.is_symlink() or path.stat().st_size > 16384:
                    continue
                spec = self._read_skill(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
            result.append({"id": path.stem, "title": spec["title"], "steps": spec["steps"]})
        return result

    def run_skill(self, skill_id, dataset_ref):
        skill = next((row for row in self.skills() if row["id"] == skill_id), None)
        if skill is None:
            raise ToolOperationError("SKILL_NOT_FOUND", "找不到指定技能。")
        ref = self.store._resolve_dataset(dataset_ref).ref
        result = {"ok": True, "skill_id": skill_id, "dataset_ref": ref, "completed_steps": []}
        check_ref = ""
        for step in skill["steps"]:
            if step == "overview":
                overview = self.store.tool_inspect_dataset_overview(dataset_ref=ref)
                result.update(rows=overview["rows"], column_count=overview["column_count"])
            elif step == "missing_summary":
                summary = self.store.tool_query_column_stats(dataset_ref=ref, operation="missing_summary")
                result.update(rows_with_missing=summary["rows_with_missing"], total_missing_cells=summary["total_missing_cells"])
            elif step == "quality_check":
                check = self.store.tool_run_data_quality_check(dataset_ref=ref)
                check_ref = check["check_ref"]
                result["check_ref"] = check_ref
            elif step == "role_mapping":
                mapping = self.store.tool_suggest_role_mapping(dataset_ref=ref)
                result["needs_user_confirmation"] = mapping.get("needs_user_confirmation", False)
            elif step == "quality_pdf":
                report = self.store.tool_export_check_report_pdf(check_ref=check_ref)
                result.update(artifact_ref=report["artifact_ref"], pages=report["pages"])
            result["completed_steps"].append(step)
        return result

    def prepare_analysis(self, file_refs, code):
        if (not isinstance(code, str) or not code.strip() or len(code) > MAX_SCRIPT or "\x00" in code
                or not isinstance(file_refs, list) or len(file_refs) > 5
                or any(not isinstance(ref, str) or not re.fullmatch(r"(?:att|ds)_[1-9][0-9]*", ref) for ref in file_refs)
                or len(file_refs) != len(set(file_refs))):
            raise ValueError("分析腳本須使用已授權的檔案代號，且符合長度限制。")
        files = {}
        for ref in file_refs:
            dataset = self.store.datasets.get(ref)
            path = dataset.path if dataset else self.store.staged_files.get(ref)
            if path is None or path.suffix.lower() not in analysis_sandbox.ALLOWED_INPUT_SUFFIXES or not path.is_file():
                raise ValueError("分析輸入須為已加入的 CSV、Excel 或 JSON 檔。")
            if path.stat().st_size > analysis_sandbox.MAX_INPUT_FILE_BYTES:
                raise ValueError("分析輸入超過單檔 50 MiB 上限。")
            files[ref] = path
        if sum(path.stat().st_size for path in files.values()) > analysis_sandbox.MAX_TOTAL_INPUT_BYTES:
            raise ValueError("分析輸入總容量超過 100 MiB 上限。")
        draft = f"analysis-{uuid4().hex}"
        self.analysis_drafts[draft] = (code, files, {ref: file_sha(path) for ref, path in files.items()})
        return {"id": draft, "files": [f"{ref} · {' '.join(path.name.split())}" for ref, path in files.items()]}

    def run_analysis(self, draft):
        try:
            code, files, hashes = self.analysis_drafts.pop(draft)
        except KeyError:
            raise ValueError("此分析授權已用過或不存在。") from None
        directory = self.root / "analysis"
        directory.mkdir(parents=True, exist_ok=True)
        with _lock(directory):
            result = analysis_sandbox.run_isolated_analysis(code, files, directory / draft, input_hashes=hashes)
        return {"id": draft, "ok": result.ok, "status": result.status, "elapsed_ms": result.elapsed_ms,
                "summary": result.summary, "stdout": result.stdout, "error": result.error_message,
                "artifacts": [artifact.name for artifact in result.artifacts]}

    def analysis_folder(self, ref):
        if not re.fullmatch(r"analysis-[0-9a-f]{32}", ref):
            raise ValueError("分析產物代號無效。")
        root = (self.root / "analysis").resolve()
        folder = (root / ref).resolve()
        if folder.parent != root or not folder.is_dir():
            raise ValueError("找不到分析產物。")
        return folder
