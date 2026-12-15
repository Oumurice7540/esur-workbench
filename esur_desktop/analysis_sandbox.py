"""OS-enforced Windows AppContainer + Job Object sandbox for ad-hoc Python data analysis.

Isolation guarantees enforced by the Windows kernel (NOT keyword filtering):
- AppContainer LowBox token with CapabilityCount=0 -> WFP blocks external & loopback sockets.
- Per-run staged read-only input directory (RX only) + isolated writable output directory (M only).
- Host filesystem, user profile, AppData, repo files, and other drives denied by NTFS + AppContainer.
- Minimal environment block -> zero host environment variables leaked.
- Windows Job Object -> hard RAM cap, active process cap, UI restrictions, and kill-on-close/timeout/cancel.
"""

from __future__ import annotations

import csv
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from hashlib import file_digest
from itertools import chain
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any
import uuid

from openpyxl import load_workbook


SANDBOX_PROFILE_NAME = "ESUR.Workbench.AdHocAnalysis.Sandbox.v1"
SANDBOX_DISPLAY_NAME = "ESUR Desktop Ad-Hoc Analysis Sandbox"
DEFAULT_TIMEOUT_SEC = 30.0
MAX_MEMORY_BYTES = 1024 * 1024 * 1024  # 1 GiB
MAX_ACTIVE_PROCESSES = 8
MAX_INPUT_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB
MAX_TOTAL_INPUT_BYTES = 100 * 1024 * 1024  # 100 MiB
MAX_ARTIFACT_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_TOTAL_OUTPUT_BYTES = 25 * 1024 * 1024  # 25 MiB
MAX_ARTIFACTS = 8
MAX_PIPE_BYTES = 64 * 1024
MAX_STDOUT_CHARS = 2400
MAX_SUMMARY_CHARS = 3500
MAX_SUMMARY_LIST_ITEMS = 40

ALLOWED_INPUT_SUFFIXES = (".csv", ".xlsx", ".json")
ALLOWED_ARTIFACT_SUFFIXES = (".csv", ".png")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_SAFE_ARTIFACT_NAME = re.compile(r"^[A-Za-z0-9\u4e00-\u9fff._-]{1,80}$")
_HOST_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'<>|*?]+")

# Win32 constants
_PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x00020009
_EXTENDED_STARTUPINFO_PRESENT = 0x00080000
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_CREATE_NO_WINDOW = 0x08000000
_CREATE_SUSPENDED = 0x00000004
_STARTF_USESTDHANDLES = 0x00000100
_HANDLE_FLAG_INHERIT = 0x00000001
_WAIT_OBJECT_0 = 0x00000000
_HRESULT_ALREADY_EXISTS = -2147024713  # 0x800700B7

_JOB_OBJECT_BASIC_UI_RESTRICTIONS = 4
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_UILIMIT_READCLIPBOARD = 0x00000002
_JOB_OBJECT_UILIMIT_WRITECLIPBOARD = 0x00000004
_JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS = 0x00000008
_JOB_OBJECT_UILIMIT_DISPLAYSETTINGS = 0x00000010
_JOB_OBJECT_UILIMIT_GLOBALATOMS = 0x00000020
_JOB_OBJECT_UILIMIT_DESKTOP = 0x00000040
_JOB_OBJECT_UILIMIT_EXITWINDOWS = 0x00000080


@dataclass(frozen=True)
class AnalysisArtifact:
    ref: str
    kind: str  # "csv" | "png"
    name: str
    path: Path
    size_bytes: int
    rows: int | None = None
    columns: tuple[str, ...] = ()

    def to_safe_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ref": self.ref,
            "kind": self.kind,
            "name": self.name,
            "size_bytes": self.size_bytes,
        }
        if self.kind == "csv":
            payload["rows"] = self.rows
            payload["columns"] = list(self.columns)
        return payload


@dataclass(frozen=True)
class AnalysisExecutionResult:
    ok: bool
    status: str  # success | error | timeout | cancelled | sandbox_unavailable | output_limit_exceeded | invalid_input
    elapsed_ms: int
    summary: dict[str, Any]
    stdout: str
    error_type: str
    error_message: str
    input_schemas: dict[str, dict[str, Any]]
    artifacts: tuple[AnalysisArtifact, ...]

    def to_tool_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "elapsed_ms": self.elapsed_ms,
            "input_schemas": self.input_schemas,
            "artifacts": [art.to_safe_dict() for art in self.artifacts],
        }
        if self.summary:
            payload["summary"] = self.summary
        if self.stdout:
            payload["stdout"] = self.stdout
        if not self.ok:
            payload["error_type"] = self.error_type or self.status
            payload["error_message"] = self.error_message
        return payload


if sys.platform == "win32":
    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _userenv = ctypes.WinDLL("userenv", use_last_error=True)

    class _SECURITY_CAPABILITIES(ctypes.Structure):
        _fields_ = [
            ("AppContainerSid", ctypes.c_void_p),
            ("Capabilities", ctypes.c_void_p),
            ("CapabilityCount", wintypes.DWORD),
            ("Reserved", wintypes.DWORD),
        ]

    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [
            ("StartupInfo", _STARTUPINFOW),
            ("lpAttributeList", ctypes.c_void_p),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", ctypes.c_void_p),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
        _fields_ = [("UIRestrictionsClass", wintypes.DWORD)]

    _userenv.CreateAppContainerProfile.argtypes = [
        wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
        ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
    ]
    _userenv.CreateAppContainerProfile.restype = ctypes.c_long
    _userenv.DeriveAppContainerSidFromAppContainerName.argtypes = [
        wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p),
    ]
    _userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long

    _advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    _advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    _advapi32.FreeSid.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]

    _kernel32.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t),
    ]
    _kernel32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    _kernel32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ]
    _kernel32.UpdateProcThreadAttribute.restype = wintypes.BOOL
    _kernel32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]

    _kernel32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
        wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
        ctypes.c_void_p, ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    _kernel32.CreateProcessW.restype = wintypes.BOOL
    _kernel32.CreatePipe.argtypes = [
        ctypes.POINTER(wintypes.HANDLE), ctypes.POINTER(wintypes.HANDLE),
        ctypes.POINTER(_SECURITY_ATTRIBUTES), wintypes.DWORD,
    ]
    _kernel32.CreatePipe.restype = wintypes.BOOL
    _kernel32.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD]
    _kernel32.SetHandleInformation.restype = wintypes.BOOL
    _kernel32.ReadFile.argtypes = [
        wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
    ]
    _kernel32.ReadFile.restype = wintypes.BOOL
    _kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel32.WaitForSingleObject.restype = wintypes.DWORD
    _kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    _kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    _kernel32.ResumeThread.restype = wintypes.DWORD
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL


_RUNTIME_LOCK = Lock()
_RUNTIME_READY_SID: str | None = None


def _ensure_appcontainer_sid() -> tuple[ctypes.c_void_p, str]:
    if sys.platform != "win32":
        raise RuntimeError("僅支援 Windows AppContainer 隔離環境。")
    psid = ctypes.c_void_p()
    hr = _userenv.CreateAppContainerProfile(
        SANDBOX_PROFILE_NAME,
        SANDBOX_DISPLAY_NAME,
        "ESUR Desktop isolated ad-hoc analysis runtime",
        None,
        0,
        ctypes.byref(psid),
    )
    if hr == _HRESULT_ALREADY_EXISTS:
        hr = _userenv.DeriveAppContainerSidFromAppContainerName(SANDBOX_PROFILE_NAME, ctypes.byref(psid))
    if hr != 0 or not psid.value:
        raise RuntimeError(f"無法建立或取得 Windows AppContainer 設定檔（HRESULT {hr:#x}）。")
    sid_buf = wintypes.LPWSTR()
    if not _advapi32.ConvertSidToStringSidW(psid, ctypes.byref(sid_buf)):
        _advapi32.FreeSid(psid)
        raise RuntimeError("無法轉換 AppContainer SID。")
    try:
        sid_str = str(sid_buf.value)
    finally:
        _kernel32.LocalFree(sid_buf)
    return psid, sid_str


def _has_acl_sid(path: Path, sid_str: str) -> bool:
    proc = subprocess.run(
        ["icacls", str(path)],
        capture_output=True,
        creationflags=_CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    if proc.returncode != 0:
        return False
    text = proc.stdout.decode("mbcs", errors="replace")
    return sid_str in text


def _grant_acl(path: Path, sid_str: str, perm: str) -> None:
    proc = subprocess.run(
        ["icacls", str(path), "/grant", f"*{sid_str}:{perm}", "/Q"],
        capture_output=True,
        creationflags=_CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).decode("mbcs", errors="replace").strip()
        raise RuntimeError(f"無法設定隔離目錄 ACL：{detail or proc.returncode}")


def _ensure_python_runtime_acl(sid_str: str) -> None:
    global _RUNTIME_READY_SID
    with _RUNTIME_LOCK:
        if _RUNTIME_READY_SID == sid_str:
            return
        roots = [Path(sys.base_prefix).resolve()]
        venv_root = Path(sys.prefix).resolve()
        if venv_root != roots[0]:
            roots.append(venv_root)
        for root in roots:
            if not _has_acl_sid(root, sid_str):
                _grant_acl(root, sid_str, "(OI)(CI)RX")
        _RUNTIME_READY_SID = sid_str


def probe_isolation_support() -> tuple[bool, str]:
    """Check whether OS-level Windows AppContainer + Job Object isolation is available."""
    if sys.platform != "win32":
        return False, "目前非 Windows 系統，缺少 Windows AppContainer 隔離環境。"
    try:
        psid, sid_str = _ensure_appcontainer_sid()
    except Exception as error:
        return False, str(error)
    try:
        h_job = _kernel32.CreateJobObjectW(None, None)
        if not h_job:
            return False, "無法建立 Windows Job Object 以限制資源。"
        _kernel32.CloseHandle(h_job)
        return True, f"Windows AppContainer + Job Object 已就緒（SID {sid_str[:22]}…）。"
    finally:
        _advapi32.FreeSid(psid)


def _inspect_staged_input_schema(path: Path) -> dict[str, Any]:
    """Extract only safe schema/count metadata (NEVER raw row values)."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        raw_bytes = path.read_bytes()
        text = None
        for enc in ("utf-8-sig", "utf-8", "cp950", "latin-1"):
            try:
                text = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None or not text.strip():
            return {"format": "csv", "rows": 0, "columns": [], "empty": True}
        rows_iter = csv.reader(text.splitlines())
        header = next(rows_iter, [])
        columns = [str(col).strip() for col in header]
        non_null = [0] * len(columns)
        row_count = 0
        for row in rows_iter:
            if not any(cell.strip() for cell in row):
                continue
            row_count += 1
            for idx in range(min(len(columns), len(row))):
                val = row[idx].strip()
                if val and val.lower() not in ("na", "nan", "null", "none"):
                    non_null[idx] += 1
        return {
            "format": "csv",
            "rows": row_count,
            "columns": columns[:120],
            "non_null_counts": {col: non_null[i] for i, col in enumerate(columns[:60]) if col},
            "empty": row_count == 0,
        }

    if suffix == ".xlsx":
        book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
        try:
            sheet_names = list(book.sheetnames)[:10]
            ws = book.worksheets[0] if book.worksheets else None
            if ws is None:
                return {"format": "xlsx", "sheets": sheet_names, "rows": 0, "columns": [], "empty": True}
            values = ws.values
            first = next(values, None)
            if first is None:
                return {"format": "xlsx", "sheets": sheet_names, "rows": 0, "columns": [], "empty": True}
            columns = [str(v).strip() if v is not None else "" for v in first]
            row_count = sum(1 for r in values if any(v is not None and str(v).strip() != "" for v in r))
            return {
                "format": "xlsx",
                "sheets": sheet_names,
                "rows": row_count,
                "columns": [c for c in columns if c][:120],
                "empty": row_count == 0,
            }
        finally:
            book.close()

    if suffix == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            return {"format": "json", "empty": True, "parse_error": True}
        if isinstance(obj, list):
            keys = sorted({str(k) for item in obj[:20] if isinstance(item, dict) for k in item.keys()})[:60]
            return {"format": "json", "kind": "list", "rows": len(obj), "columns": keys, "empty": len(obj) == 0}
        if isinstance(obj, dict):
            return {"format": "json", "kind": "dict", "keys": [str(k) for k in list(obj.keys())[:60]], "empty": len(obj) == 0}
        return {"format": "json", "kind": type(obj).__name__, "empty": False}

    return {"format": suffix.removeprefix("."), "empty": path.stat().st_size == 0}


def _scrub_text(text: str, forbidden_roots: tuple[str, ...]) -> str:
    cleaned = text
    for root in forbidden_roots:
        if root:
            cleaned = cleaned.replace(root, "<sandbox>")
    cleaned = _HOST_PATH_RE.sub("<path>", cleaned)
    return cleaned.strip()


def _sanitize_summary_value(value: Any, forbidden_roots: tuple[str, ...], depth: int = 0) -> Any:
    if depth > 4:
        return str(value)[:120]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return round(value, 6)
    if isinstance(value, str):
        return _scrub_text(value, forbidden_roots)[:400]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= 40:
                out["_truncated_keys"] = len(value) - idx
                break
            out[_scrub_text(str(k), forbidden_roots)[:80]] = _sanitize_summary_value(v, forbidden_roots, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        items = [_sanitize_summary_value(v, forbidden_roots, depth + 1) for v in value[:MAX_SUMMARY_LIST_ITEMS]]
        if len(value) > MAX_SUMMARY_LIST_ITEMS:
            items.append(f"...(共 {len(value)} 筆，其餘留在本機產物)")
        return items
    return _scrub_text(str(value), forbidden_roots)[:200]


def _harness_source(input_map: dict[str, str], out_dir: str, user_script: str) -> str:
    return f"""# Trusted read-only sandbox harness for ESUR ad-hoc analysis
import json
import os
from pathlib import Path
import sys
import traceback

# Disable WMI/pyarrow before importing pandas so Python 3.13 runs cleanly inside Windows AppContainer.
sys.modules["_wmi"] = None
sys.modules["pyarrow"] = None
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

os.environ.setdefault("MPLBACKEND", "Agg")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    _plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft JhengHei UI", "SimHei", "DejaVu Sans"]
    _plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

INPUTS = {{k: Path(v) for k, v in {json.dumps(input_map, ensure_ascii=False)}.items()}}
OUTPUT_DIR = Path({json.dumps(out_dir, ensure_ascii=False)})
RESULT = {{}}

def save_summary(data):
    if isinstance(data, dict):
        RESULT.update(data)
    else:
        RESULT["value"] = data

def _to_jsonable(obj):
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if (obj != obj or obj in (float("inf"), float("-inf"))) else obj
    if isinstance(obj, Path):
        return obj.name
    if isinstance(obj, dict):
        return {{str(k): _to_jsonable(v) for k, v in obj.items()}}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _to_jsonable(obj.item())
        except Exception:
            pass
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            return _to_jsonable(obj.to_dict())
        except Exception:
            pass
    return str(obj)

_script_path = Path({json.dumps(user_script, ensure_ascii=False)})
_ns = {{
    "__name__": "__main__",
    "__file__": "<analysis_script>",
    "INPUTS": INPUTS,
    "OUTPUT_DIR": OUTPUT_DIR,
    "RESULT": RESULT,
    "save_summary": save_summary,
}}
try:
    _src = _script_path.read_text(encoding="utf-8")
    exec(compile(_src, "<analysis_script>", "exec"), _ns)
except BaseException as _err:
    _tb = traceback.format_exc(limit=6)
    try:
        (OUTPUT_DIR / ".sandbox_error.json").write_text(
            json.dumps(
                {{
                    "error_type": type(_err).__name__,
                    "error_message": str(_err)[:600],
                    "traceback": _tb[-1600:],
                }},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass
    sys.exit(1)
else:
    if isinstance(_ns.get("RESULT"), dict) and _ns["RESULT"]:
        try:
            (OUTPUT_DIR / ".sandbox_result.json").write_text(
                json.dumps(_to_jsonable(_ns["RESULT"]), ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
"""


def _configure_job_object(h_job: wintypes.HANDLE, *, memory_limit_bytes: int, active_process_limit: int) -> None:
    ext = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    ext.BasicLimitInformation.LimitFlags = (
        _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        | _JOB_OBJECT_LIMIT_JOB_MEMORY
        | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
        | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
    )
    ext.BasicLimitInformation.ActiveProcessLimit = int(active_process_limit)
    ext.ProcessMemoryLimit = int(memory_limit_bytes)
    ext.JobMemoryLimit = int(memory_limit_bytes)
    if not _kernel32.SetInformationJobObject(
        h_job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(ext), ctypes.sizeof(ext)
    ):
        raise RuntimeError(f"SetInformationJobObject(EXTENDED) failed: winerr={ctypes.get_last_error()}")

    ui_lim = _JOBOBJECT_BASIC_UI_RESTRICTIONS()
    ui_lim.UIRestrictionsClass = (
        _JOB_OBJECT_UILIMIT_READCLIPBOARD
        | _JOB_OBJECT_UILIMIT_WRITECLIPBOARD
        | _JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
        | _JOB_OBJECT_UILIMIT_DISPLAYSETTINGS
        | _JOB_OBJECT_UILIMIT_GLOBALATOMS
        | _JOB_OBJECT_UILIMIT_DESKTOP
        | _JOB_OBJECT_UILIMIT_EXITWINDOWS
    )
    if not _kernel32.SetInformationJobObject(
        h_job, _JOB_OBJECT_BASIC_UI_RESTRICTIONS, ctypes.byref(ui_lim), ctypes.sizeof(ui_lim)
    ):
        raise RuntimeError(f"SetInformationJobObject(UI) failed: winerr={ctypes.get_last_error()}")


def _verify_output_tree(out_dir: Path, max_bytes: int):
    total = 0
    for index, item in enumerate(chain((out_dir,), out_dir.iterdir())):
        if getattr(item.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or item.is_symlink():
            raise ValueError("沙箱輸出含有不允許的重新解析連結。")
        if index >= 128:
            raise ValueError("沙箱輸出檔案過多。")
    for index, item in enumerate(out_dir.rglob("*")):
        metadata = item.lstat()
        if getattr(metadata, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or item.is_symlink():
            raise ValueError("沙箱輸出含有不允許的重新解析連結。")
        if stat.S_ISREG(metadata.st_mode):
            total += metadata.st_size
        if index >= 512 or total > max_bytes:
            raise ValueError("沙箱輸出超過檔案數或容量上限。")


def _collect_validated_artifacts(
    out_dir: Path,
    artifact_dir: Path,
    *,
    max_artifact_bytes: int,
    max_total_output_bytes: int,
) -> tuple[list[AnalysisArtifact], str]:
    """Validate and copy ONLY safe .csv and .png artifacts out of the sandbox."""
    # Guard total disk written anywhere inside out_dir (excluding small matplotlib cache) against disk-fill scripts.
    non_mpl_bytes = 0
    for item in out_dir.rglob("*"):
        if item.is_symlink():
            return [], f"偵測到不允許的符號連結產物：{item.name}"
        if item.is_file():
            rel_parts = item.relative_to(out_dir).parts
            if len(rel_parts) >= 2 and rel_parts[0] == ".sandbox_tmp" and rel_parts[1] == "mpl":
                continue
            non_mpl_bytes += item.stat().st_size
            if non_mpl_bytes > max_total_output_bytes:
                return [], f"沙箱輸出目錄總大小超過上限（{max_total_output_bytes:,} bytes）。"

    candidates: list[Path] = []
    for entry in sorted(out_dir.iterdir(), key=lambda p: p.name.casefold()):
        if entry.name.startswith("."):
            continue
        if entry.is_symlink():
            return [], f"偵測到不允許的符號連結產物：{entry.name}"
        if entry.is_dir():
            continue
        if entry.suffix.lower() not in ALLOWED_ARTIFACT_SUFFIXES:
            continue
        candidates.append(entry)

    if len(candidates) > MAX_ARTIFACTS:
        return [], f"產物數量超過上限（最多 {MAX_ARTIFACTS} 個 CSV/PNG 檔案）。"

    total_bytes = 0
    for entry in candidates:
        if not _SAFE_ARTIFACT_NAME.fullmatch(entry.name):
            return [], f"產物檔名包含不允許的字元：{entry.name}"
        size = entry.stat().st_size
        if size <= 0:
            return [], f"產物檔案為空：{entry.name}"
        if size > max_artifact_bytes:
            return [], f"產物 {entry.name} 大小（{size:,} bytes）超過單檔上限（{max_artifact_bytes:,} bytes）。"
        total_bytes += size
        if total_bytes > max_total_output_bytes:
            return [], f"產物總大小超過上限（{max_total_output_bytes:,} bytes）。"

    artifact_dir.mkdir(parents=True, exist_ok=True)
    collected: list[AnalysisArtifact] = []
    for idx, entry in enumerate(candidates, start=1):
        suffix = entry.suffix.lower()
        size = entry.stat().st_size
        if suffix == ".png":
            head = entry.read_bytes()[:8]
            if head != _PNG_MAGIC:
                return [], f"產物 {entry.name} 不是有效的 PNG 影像。"
            dest = artifact_dir / entry.name
            shutil.copy2(entry, dest)
            collected.append(AnalysisArtifact(f"artifact_{idx}", "png", entry.name, dest, size))
        else:
            schema = _inspect_staged_input_schema(entry)
            dest = artifact_dir / entry.name
            shutil.copy2(entry, dest)
            collected.append(
                AnalysisArtifact(
                    f"artifact_{idx}",
                    "csv",
                    entry.name,
                    dest,
                    size,
                    rows=int(schema.get("rows", 0)),
                    columns=tuple(schema.get("columns", ())),
                )
            )
    return collected, ""


def run_isolated_analysis(
    code: str,
    input_files: dict[str, Path],
    artifact_dir: Path,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    cancel_event: Event | None = None,
    memory_limit_bytes: int = MAX_MEMORY_BYTES,
    max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
    max_total_output_bytes: int = MAX_TOTAL_OUTPUT_BYTES,
    input_hashes: dict[str, str] | None = None,
) -> AnalysisExecutionResult:
    """Execute a Qwen-generated Python analysis script inside a Windows AppContainer + Job Object."""
    started = monotonic()
    if not isinstance(code, str) or not code.strip() or "\x00" in code:
        return AnalysisExecutionResult(
            False, "invalid_input", 0, {}, "", "ValueError", "分析腳本內容無效或為空。", {}, (),
        )

    ok_env, reason = probe_isolation_support()
    if not ok_env:
        return AnalysisExecutionResult(
            False, "sandbox_unavailable", 0, {}, "", "SandboxUnavailable", reason, {}, (),
        )

    psid, sid_str = _ensure_appcontainer_sid()
    sandbox_root = Path(tempfile.mkdtemp(prefix=f"esur-ac-{uuid.uuid4().hex[:8]}-"))
    in_dir = sandbox_root / "in"
    out_dir = sandbox_root / "out"
    tmp_dir = out_dir / ".sandbox_tmp"
    mpl_dir = tmp_dir / "mpl"

    try:
        _ensure_python_runtime_acl(sid_str)
        in_dir.mkdir()
        out_dir.mkdir()
        tmp_dir.mkdir()
        mpl_dir.mkdir()

        staged_map: dict[str, str] = {}
        input_schemas: dict[str, dict[str, Any]] = {}
        total_in_bytes = 0
        for ref, src_path in input_files.items():
            resolved = Path(src_path).resolve(strict=True)
            if not resolved.is_file():
                raise ValueError(f"輸入檔案 {ref} 不存在或不是一般檔案。")
            suffix = resolved.suffix.lower()
            if suffix not in ALLOWED_INPUT_SUFFIXES:
                raise ValueError(f"輸入檔案 {ref} 格式（{suffix or '無副檔名'}）不在支援範圍（CSV/XLSX/JSON）。")
            fsize = resolved.stat().st_size
            if fsize > MAX_INPUT_FILE_BYTES:
                raise ValueError(f"輸入檔案 {ref} 大小超過 50 MB 上限。")
            total_in_bytes += fsize
            if total_in_bytes > MAX_TOTAL_INPUT_BYTES:
                raise ValueError("本次輸入檔案總大小超過 100 MB 上限。")
            staged = in_dir / f"{ref}{suffix}"
            shutil.copy2(resolved, staged)
            if input_hashes is not None:
                with staged.open("rb") as stream:
                    if staged.stat().st_size > MAX_INPUT_FILE_BYTES or file_digest(stream, "sha256").hexdigest() != input_hashes[ref]:
                        raise ValueError("分析輸入在確認後已變更，請重新檢查並確認。")
            staged_map[ref] = str(staged)
            input_schemas[ref] = _inspect_staged_input_schema(staged)

        user_script_path = in_dir / "_user_script.py"
        harness_path = in_dir / "_harness.py"
        user_script_path.write_text(code, encoding="utf-8")
        harness_path.write_text(_harness_source(staged_map, str(out_dir), str(user_script_path)), encoding="utf-8")

        # Apply kernel-enforced NTFS ACLs: in_dir READ-ONLY (RX), out_dir READ/WRITE (M).
        _grant_acl(in_dir, sid_str, "(OI)(CI)RX")
        _grant_acl(out_dir, sid_str, "(OI)(CI)M")

        forbidden_roots = (
            str(sandbox_root),
            str(in_dir),
            str(out_dir),
            str(Path(sys.prefix).resolve()),
            str(Path(sys.base_prefix).resolve()),
        )

        # Build clean, minimal environment block (ZERO host secrets or user vars).
        sysroot = os.environ.get("SystemRoot", r"C:\Windows")
        sysdrive = os.environ.get("SystemDrive", "C:")
        clean_env = {
            "SystemRoot": sysroot,
            "WINDIR": sysroot,
            "SystemDrive": sysdrive,
            "USERPROFILE": str(tmp_dir),
            "LOCALAPPDATA": str(tmp_dir),
            "APPDATA": str(tmp_dir),
            "TEMP": str(tmp_dir),
            "TMP": str(tmp_dir),
            "MPLCONFIGDIR": str(mpl_dir),
            "MPLBACKEND": "Agg",
            "PATH": f"{Path(sys.prefix) / 'Scripts'};{Path(sys.base_prefix)};{sysroot}\\System32;{sysroot}",
            "PYTHONUTF8": "1",
            "PYTHONNOUSERSITE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
        }
        sorted_env = sorted(clean_env.items(), key=lambda kv: kv[0].upper())
        env_buf = ctypes.create_unicode_buffer("\0".join(f"{k}={v}" for k, v in sorted_env) + "\0\0")

        # Prepare stdout/stderr pipe.
        sa = _SECURITY_ATTRIBUTES(ctypes.sizeof(_SECURITY_ATTRIBUTES), None, True)
        h_read, h_write = wintypes.HANDLE(), wintypes.HANDLE()
        if not _kernel32.CreatePipe(ctypes.byref(h_read), ctypes.byref(h_write), ctypes.byref(sa), 0):
            raise RuntimeError("CreatePipe failed")
        _kernel32.SetHandleInformation(h_read, _HANDLE_FLAG_INHERIT, 0)

        # Prepare AppContainer SECURITY_CAPABILITIES with ZERO capabilities (no network!).
        sec_cap = _SECURITY_CAPABILITIES(psid, None, 0, 0)
        attr_size = ctypes.c_size_t(0)
        _kernel32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(attr_size))
        attr_buf = ctypes.create_string_buffer(attr_size.value)
        if not _kernel32.InitializeProcThreadAttributeList(attr_buf, 1, 0, ctypes.byref(attr_size)):
            _kernel32.CloseHandle(h_read)
            _kernel32.CloseHandle(h_write)
            raise RuntimeError("InitializeProcThreadAttributeList failed")
        if not _kernel32.UpdateProcThreadAttribute(
            attr_buf, 0, _PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
            ctypes.byref(sec_cap), ctypes.sizeof(sec_cap), None, None,
        ):
            _kernel32.DeleteProcThreadAttributeList(attr_buf)
            _kernel32.CloseHandle(h_read)
            _kernel32.CloseHandle(h_write)
            raise RuntimeError("UpdateProcThreadAttribute failed")

        si = _STARTUPINFOEXW()
        si.StartupInfo.cb = ctypes.sizeof(_STARTUPINFOEXW)
        si.StartupInfo.lpDesktop = r"WinSta0\Default"
        si.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
        si.StartupInfo.hStdInput = wintypes.HANDLE(0)
        si.StartupInfo.hStdOutput = h_write
        si.StartupInfo.hStdError = h_write
        si.lpAttributeList = ctypes.cast(attr_buf, ctypes.c_void_p)

        h_job = _kernel32.CreateJobObjectW(None, None)
        if not h_job:
            _kernel32.DeleteProcThreadAttributeList(attr_buf)
            _kernel32.CloseHandle(h_read)
            _kernel32.CloseHandle(h_write)
            raise RuntimeError("CreateJobObjectW failed")
        _configure_job_object(h_job, memory_limit_bytes=memory_limit_bytes, active_process_limit=MAX_ACTIVE_PROCESSES)

        cmd = f'"{sys.executable}" -I "{harness_path}"'
        pi = _PROCESS_INFORMATION()
        ctypes.set_last_error(0)
        created = _kernel32.CreateProcessW(
            None,
            ctypes.create_unicode_buffer(cmd),
            None,
            None,
            True,
            _EXTENDED_STARTUPINFO_PRESENT | _CREATE_UNICODE_ENVIRONMENT | _CREATE_NO_WINDOW | _CREATE_SUSPENDED,
            env_buf,
            str(out_dir),
            ctypes.byref(si),
            ctypes.byref(pi),
        )
        create_err = ctypes.get_last_error()
        _kernel32.CloseHandle(h_write)
        _kernel32.DeleteProcThreadAttributeList(attr_buf)
        if not created:
            _kernel32.CloseHandle(h_read)
            _kernel32.CloseHandle(h_job)
            raise RuntimeError(f"無法啟動 AppContainer 隔離程序（WinError {create_err}）。")

        pipe_chunks: list[bytes] = []
        pipe_total = 0

        def _drain_pipe() -> None:
            nonlocal pipe_total
            buf = ctypes.create_string_buffer(4096)
            nread = wintypes.DWORD(0)
            try:
                while _kernel32.ReadFile(h_read, buf, 4096, ctypes.byref(nread), None) and nread.value > 0:
                    if pipe_total < MAX_PIPE_BYTES:
                        take = min(nread.value, MAX_PIPE_BYTES - pipe_total)
                        pipe_chunks.append(buf.raw[:take])
                        pipe_total += take
            finally:
                _kernel32.CloseHandle(h_read)

        reader = Thread(target=_drain_pipe, daemon=True)
        reader.start()

        timed_out = False
        cancelled = False
        output_error = ""
        exit_code = wintypes.DWORD(1)
        try:
            if not _kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
                _kernel32.TerminateJobObject(h_job, 1)
                raise RuntimeError(f"AssignProcessToJobObject failed: winerr={ctypes.get_last_error()}")
            _kernel32.ResumeThread(pi.hThread)

            deadline = monotonic() + float(timeout_sec)
            next_output_check = monotonic() + 0.25
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    _kernel32.TerminateJobObject(h_job, 1)
                    break
                wait_res = _kernel32.WaitForSingleObject(pi.hProcess, 50)
                if wait_res == _WAIT_OBJECT_0:
                    break
                now = monotonic()
                if now >= deadline:
                    timed_out = True
                    _kernel32.TerminateJobObject(h_job, 1)
                    break
                if now >= next_output_check:
                    next_output_check = now + 0.25
                    try:
                        _verify_output_tree(out_dir, max_total_output_bytes)
                    except FileNotFoundError:
                        # Outputs may be transient while the process is running.
                        pass
                    except (ValueError, OSError):
                        output_error = "沙箱輸出違反容量、檔案數或連結限制，已停止執行。"
                        _kernel32.TerminateJobObject(h_job, 1)
                        break

            _kernel32.WaitForSingleObject(pi.hProcess, 2000)
            _kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code))
        finally:
            _kernel32.CloseHandle(pi.hThread)
            _kernel32.CloseHandle(pi.hProcess)
            _kernel32.CloseHandle(h_job)
            reader.join(timeout=2.0)

        elapsed_ms = round((monotonic() - started) * 1000)
        raw_stdout = b"".join(pipe_chunks).decode("utf-8", errors="replace")
        safe_stdout = _scrub_text(raw_stdout, forbidden_roots)[:MAX_STDOUT_CHARS]

        if output_error:
            return AnalysisExecutionResult(
                False, "output_limit_exceeded", elapsed_ms, {}, "", "OutputLimitError", output_error, input_schemas, (),
            )
        if cancelled:
            return AnalysisExecutionResult(
                False, "cancelled", elapsed_ms, {}, "", "Cancelled", "分析工作已由使用者取消。", input_schemas, (),
            )
        if timed_out:
            return AnalysisExecutionResult(
                False,
                "timeout",
                elapsed_ms,
                {},
                safe_stdout,
                "TimeoutError",
                f"分析腳本執行超過 {timeout_sec:.0f} 秒上限，已強制終止。",
                input_schemas,
                (),
            )

        _verify_output_tree(out_dir, max_total_output_bytes)
        err_file = out_dir / ".sandbox_error.json"
        if exit_code.value != 0 or err_file.is_file():
            err_type = "RuntimeError"
            err_msg = f"分析腳本異常結束（exit code {exit_code.value}）。"
            if err_file.is_file() and err_file.stat().st_size <= MAX_PIPE_BYTES:
                try:
                    info = json.loads(err_file.read_text(encoding="utf-8"))
                    err_type = str(info.get("error_type") or err_type)[:60]
                    raw_msg = str(info.get("error_message") or "")
                    tb = str(info.get("traceback") or "")
                    err_msg = _scrub_text(f"{raw_msg}\n{tb}".strip(), forbidden_roots)[:1200]
                except Exception:
                    pass
            elif safe_stdout:
                err_msg = f"{err_msg}\n{safe_stdout[-800:]}"
            return AnalysisExecutionResult(
                False, "error", elapsed_ms, {}, safe_stdout, err_type, err_msg, input_schemas, (),
            )

        # Parse optional structured RESULT summary.
        summary: dict[str, Any] = {}
        res_file = out_dir / ".sandbox_result.json"
        if res_file.is_file() and res_file.stat().st_size <= MAX_PIPE_BYTES:
            try:
                loaded = json.loads(res_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    summary = _sanitize_summary_value(loaded, forbidden_roots)
                    encoded = json.dumps(summary, ensure_ascii=False)
                    if len(encoded) > MAX_SUMMARY_CHARS:
                        summary = {"truncated_summary": encoded[:MAX_SUMMARY_CHARS] + "…"}
            except Exception:
                summary = {}

        artifacts, art_err = _collect_validated_artifacts(
            out_dir,
            artifact_dir,
            max_artifact_bytes=max_artifact_bytes,
            max_total_output_bytes=max_total_output_bytes,
        )
        if art_err:
            return AnalysisExecutionResult(
                False, "output_limit_exceeded", elapsed_ms, summary, safe_stdout, "OutputLimitError", art_err, input_schemas, (),
            )

        return AnalysisExecutionResult(
            True, "success", elapsed_ms, summary, safe_stdout, "", "", input_schemas, tuple(artifacts),
        )
    except ValueError as error:
        return AnalysisExecutionResult(
            False, "invalid_input", round((monotonic() - started) * 1000), {}, "", "ValueError", str(error), {}, (),
        )
    except Exception as error:
        return AnalysisExecutionResult(
            False,
            "error",
            round((monotonic() - started) * 1000),
            {},
            "",
            type(error).__name__,
            _scrub_text(str(error), (str(sandbox_root),)),
            {},
            (),
        )
    finally:
        shutil.rmtree(sandbox_root, ignore_errors=True)
        _advapi32.FreeSid(psid)
