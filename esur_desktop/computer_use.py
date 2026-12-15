"""Local-only Windows Computer Use backend via native UI Automation (COM) + window-bounded screenshot fallback."""

from __future__ import annotations

import base64
from collections import deque
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import hashlib
import io
import logging
import os
import re
import sys
import time
from typing import Any

from PIL import Image


LOGGER = logging.getLogger(__name__)

MAX_OBSERVED_CONTROLS = 80
MAX_TREE_DEPTH = 12
MAX_SCREENSHOT_WIDTH = 1024
MAX_TYPE_TEXT_LEN = 500

# Strictly allowlisted safe key names/combos (NO Win+*, Alt+F4, Ctrl+Alt+Del, Ctrl+Shift+Esc, or shell hotkeys).
ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "enter",
        "escape",
        "esc",
        "tab",
        "shift+tab",
        "space",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "backspace",
        "pageup",
        "pagedown",
        "ctrl+a",
        "ctrl+c",
        "ctrl+v",
        "alt+down",
    }
)

# Controls that MUST NOT be clicked/bypassed directly via generic Computer Use without explicit confirmation.
_PROTECTED_CONTROL_RE = re.compile(
    r"(?:開始訓練|取消訓練|設為預設|回復上一個預設|回復預設|確認執行|永久刪除|刪除檔案|刪除|"
    r"覆寫|格式化|一般語音（高科\s*iAI）|送出郵件|傳送檔案|上傳)",
    re.IGNORECASE,
)

# Common explicit external application names a user may mention in a turn.
_EXTERNAL_APP_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("檔案總管", ("檔案總管", "explorer", "資料夾視窗")),
    ("記事本", ("記事本", "notepad")),
    ("小算盤", ("小算盤", "calculator")),
    ("excel", ("microsoft excel", "excel 視窗")),
)

# UIA ControlType IDs -> readable labels
_UIA_CONTROL_TYPES: dict[int, str] = {
    50000: "Button",
    50001: "Calendar",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50006: "Image",
    50007: "ListItem",
    50008: "List",
    50009: "Menu",
    50010: "MenuBar",
    50011: "MenuItem",
    50012: "ProgressBar",
    50013: "RadioButton",
    50014: "ScrollBar",
    50015: "Slider",
    50016: "Spinner",
    50017: "StatusBar",
    50018: "Tab",
    50019: "TabItem",
    50020: "Text",
    50021: "ToolBar",
    50022: "ToolTip",
    50023: "Tree",
    50024: "TreeItem",
    50025: "Custom",
    50026: "Group",
    50027: "Thumb",
    50028: "DataGrid",
    50029: "DataItem",
    50030: "Document",
    50031: "SplitButton",
    50032: "Window",
    50033: "Pane",
    50034: "Header",
    50035: "HeaderItem",
    50036: "Table",
    50037: "TitleBar",
    50038: "Separator",
}

_INTERACTIVE_TYPES: frozenset[str] = frozenset(
    {
        "Button",
        "CheckBox",
        "ComboBox",
        "Edit",
        "Hyperlink",
        "ListItem",
        "MenuItem",
        "RadioButton",
        "Spinner",
        "TabItem",
        "TreeItem",
        "SplitButton",
        "DataItem",
    }
)

_UIA_INVOKE_PATTERN = 10000
_UIA_SELECTION_ITEM_PATTERN = 10010
_UIA_VALUE_PATTERN = 10002
_UIA_TOGGLE_PATTERN = 10015
_UIA_EXPAND_COLLAPSE_PATTERN = 10005


@dataclass(frozen=True)
class ObservedControl:
    control_id: str
    hwnd: int
    name: str
    control_type: str
    automation_id: str
    enabled: bool
    rect: tuple[int, int, int, int]  # (left, top, right, bottom) in physical screen pixels
    value: str = ""

    def to_model_dict(self) -> dict[str, Any]:
        left, top, right, bottom = self.rect
        d: dict[str, Any] = {
            "id": self.control_id,
            "name": self.name[:80],
            "type": self.control_type,
            "enabled": self.enabled,
            "rect": [left, top, max(0, right - left), max(0, bottom - top)],
        }
        if self.automation_id:
            d["automation_id"] = self.automation_id[:60]
        if self.value:
            d["value"] = self.value[:80]
        return d


@dataclass(frozen=True)
class ScreenshotSnapshot:
    capture_id: str
    hwnd: int
    window_title: str
    window_rect: tuple[int, int, int, int]  # (left, top, right, bottom)
    dpi: int
    img_width: int
    img_height: int
    timestamp: float


@dataclass(frozen=True)
class ComputerUseResult:
    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str = ""
    screen_hash: str = ""
    image_base64: str = ""  # Local-only PNG base64 for Ollama vision (NEVER sent to cloud!)
    native_dialog_open: bool = False
    dialog_title: str = ""


def is_protected_control(name: str, automation_id: str = "") -> bool:
    """Return True if clicking/activating this control would bypass a protected confirmation or destructive action."""
    combined = f"{name} {automation_id}".strip()
    return bool(combined and _PROTECTED_CONTROL_RE.search(combined))


def normalize_key_combo(keys: str) -> str:
    """Validate and normalize a safe key or hotkey string."""
    cleaned = "+".join(part.strip().lower() for part in str(keys or "").split("+") if part.strip())
    if cleaned not in ALLOWED_KEYS:
        raise ValueError(f"不允許的按鍵組合：{keys}")
    return cleaned


def extract_authorized_external_targets(user_text: str) -> tuple[str, ...]:
    """Return external window/app hints explicitly named by the user in this turn."""
    text = (user_text or "").strip()
    if not text:
        return ()
    lowered = text.casefold()
    found: list[str] = []
    for canonical, aliases in _EXTERNAL_APP_HINTS:
        if any(alias in lowered for alias in aliases):
            found.append(canonical)
    # Also allow explicitly quoted window titles when user says e.g. 切到「記事本」視窗
    for m in re.finditer(r"(?:切到|打開|操作|查看|在)[「『\"]([^」』\"\r\n]{2,40})[」』\"]", text):
        cand = m.group(1).strip()
        if cand and cand not in found:
            found.append(cand)
    return tuple(found)


def compute_screen_hash(hwnd: int, rect: tuple[int, int, int, int], controls: list[ObservedControl]) -> str:
    sig_parts = [f"h={hwnd}", f"r={rect}"]
    for c in controls[:60]:
        sig_parts.append(f"{c.name}|{c.control_type}|{int(c.enabled)}|{c.rect}|{c.value[:24]}")
    return hashlib.sha256("\n".join(sig_parts).encode("utf-8")).hexdigest()[:16]


def map_screenshot_coord_to_screen(
    snapshot: ScreenshotSnapshot,
    x: int,
    y: int,
) -> tuple[int, int]:
    """Map screenshot image pixel (x, y) to physical desktop screen coordinates."""
    left, top, right, bottom = snapshot.window_rect
    win_w = max(1, right - left)
    win_h = max(1, bottom - top)
    scale_x = win_w / float(max(1, snapshot.img_width))
    scale_y = win_h / float(max(1, snapshot.img_height))
    screen_x = int(round(left + (x + 0.5) * scale_x))
    screen_y = int(round(top + (y + 0.5) * scale_y))
    return screen_x, screen_y


# ---- Win32 & UIA COM low-level helpers (Windows-only, zero third-party packages) ----

if sys.platform == "win32":
    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

        @classmethod
        def from_str(cls, s: str) -> "_GUID":
            g = cls()
            ctypes.windll.ole32.CLSIDFromString(s, ctypes.byref(g))
            return g

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    class _POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_long),
            ("dy", ctypes.c_long),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", ctypes.c_long),
            ("biHeight", ctypes.c_long),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", ctypes.c_long),
            ("biYPelsPerMeter", ctypes.c_long),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    _VK_MAP: dict[str, int] = {
        "enter": 0x0D,
        "escape": 0x1B,
        "esc": 0x1B,
        "tab": 0x09,
        "space": 0x20,
        "up": 0x26,
        "down": 0x28,
        "left": 0x25,
        "right": 0x27,
        "home": 0x24,
        "end": 0x23,
        "backspace": 0x08,
        "pageup": 0x21,
        "pagedown": 0x22,
        "ctrl": 0x11,
        "shift": 0x10,
        "alt": 0x12,
        "a": 0x41,
        "c": 0x43,
        "v": 0x56,
    }


def _com_call(ptr: int, slot: int, restype: Any, argtypes: list[Any], *args: Any) -> Any:
    vtable = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[slot])
    return fn(ptr, *args)


def _com_release(ptr: int | None) -> None:
    if ptr:
        try:
            _com_call(ptr, 2, wintypes.ULONG, [])
        except Exception:
            pass


def _bstr_to_str(bstr_ptr: int | None) -> str:
    if not bstr_ptr:
        return ""
    try:
        return ctypes.wstring_at(bstr_ptr)
    finally:
        ctypes.windll.oleaut32.SysFreeString(ctypes.c_void_p(bstr_ptr))


class ComputerUseBackend:
    """Abstract interface for local Windows Computer Use (mockable in offscreen unit tests)."""

    def reset_turn(self, *, esur_hwnd: int, authorized_external_targets: tuple[str, ...] = ()) -> None:
        raise NotImplementedError

    def observe_window(self, target: str = "") -> ComputerUseResult:
        raise NotImplementedError

    def click_control(self, control_id: str) -> ComputerUseResult:
        raise NotImplementedError

    def type_text(self, control_id: str, text: str, *, clear_first: bool = False) -> ComputerUseResult:
        raise NotImplementedError

    def press_key(self, keys: str) -> ComputerUseResult:
        raise NotImplementedError

    def capture_screenshot(self, target: str = "") -> ComputerUseResult:
        raise NotImplementedError

    def click_coord(self, capture_id: str, x: int, y: int) -> ComputerUseResult:
        raise NotImplementedError


class Win32ComputerUseBackend(ComputerUseBackend):
    """Real Windows UI Automation + DPI-aware SendInput + window-only screenshot backend.

    All methods are designed to be called on a dedicated worker thread (never the Qt GUI thread)
    so COM UIA calls never deadlock the target Qt window or native modal dialogs.
    """

    def __init__(self, *, esur_pid: int | None = None) -> None:
        self._esur_pid = int(esur_pid if esur_pid is not None else os.getpid())
        self._esur_hwnd: int = 0
        self._authorized_external_targets: tuple[str, ...] = ()
        self._allowed_external_hwnds: set[int] = set()
        self._active_target_hwnd: int = 0
        self._controls: dict[str, ObservedControl] = {}
        self._last_screenshot: ScreenshotSnapshot | None = None
        self._capture_seq: int = 0

    def reset_turn(self, *, esur_hwnd: int, authorized_external_targets: tuple[str, ...] = ()) -> None:
        self._esur_hwnd = int(esur_hwnd or 0)
        self._authorized_external_targets = tuple(authorized_external_targets)
        self._allowed_external_hwnds.clear()
        self._active_target_hwnd = self._esur_hwnd
        self._controls.clear()
        self._last_screenshot = None

    # ---- Win32 window utilities ----

    def _get_window_title(self, hwnd: int) -> str:
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.user32.GetWindowTextW(wintypes.HWND(hwnd), buf, 256)
        return buf.value.strip()

    def _get_window_class(self, hwnd: int) -> str:
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.user32.GetClassNameW(wintypes.HWND(hwnd), buf, 256)
        return buf.value.strip()

    def _get_window_pid(self, hwnd: int) -> int:
        wpid = wintypes.DWORD(0)
        ctypes.windll.user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(wpid))
        return int(wpid.value)

    def _get_window_rect(self, hwnd: int) -> tuple[int, int, int, int]:
        rc = _RECT()
        if not ctypes.windll.user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rc)):
            return (0, 0, 0, 0)
        return (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom))

    def _get_window_dpi(self, hwnd: int) -> int:
        try:
            dpi = int(ctypes.windll.user32.GetDpiForWindow(wintypes.HWND(hwnd)))
            return dpi if dpi > 0 else 96
        except Exception:
            return 96

    def _get_foreground_hwnd(self) -> int:
        return int(ctypes.windll.user32.GetForegroundWindow() or 0)

    def _is_window_valid(self, hwnd: int) -> bool:
        return bool(hwnd and ctypes.windll.user32.IsWindow(wintypes.HWND(hwnd)) and ctypes.windll.user32.IsWindowVisible(wintypes.HWND(hwnd)))

    def _is_hwnd_in_scope(self, hwnd: int) -> bool:
        if not self._is_window_valid(hwnd):
            return False
        if hwnd == self._esur_hwnd or hwnd in self._allowed_external_hwnds:
            return True
        # Native dialogs owned by the ESUR process are always in scope!
        return self._get_window_pid(hwnd) == self._esur_pid

    def _find_owned_native_dialogs(self) -> list[tuple[int, str, str]]:
        user32 = ctypes.windll.user32
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        found: list[tuple[int, str, str]] = []

        def cb(hwnd: int, _lp: int) -> bool:
            if hwnd == self._esur_hwnd or not user32.IsWindowVisible(hwnd):
                return True
            if self._get_window_pid(hwnd) != self._esur_pid:
                return True
            title = self._get_window_title(hwnd)
            cls = self._get_window_class(hwnd)
            if not title:
                return True
            if cls.startswith(("UAC", "MSCTFIME", "IME", "Default IME", "tooltips_class")):
                return True
            if "ToolTip" in cls or "Popup" in cls or title.casefold() == "python":
                return True
            found.append((int(hwnd), title, cls))
            return True

        user32.EnumWindows(enum_proc(cb), 0)
        return found

    def _find_external_windows(self, query: str) -> list[tuple[int, str]]:
        user32 = ctypes.windll.user32
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        q = query.strip().casefold()
        aliases = {q}
        for canonical, names in _EXTERNAL_APP_HINTS:
            if q == canonical.casefold() or q in names:
                aliases.add(canonical.casefold())
                aliases.update(n.casefold() for n in names)
        matches: list[tuple[int, str]] = []

        def cb(hwnd: int, _lp: int) -> bool:
            if not user32.IsWindowVisible(hwnd) or hwnd == self._esur_hwnd:
                return True
            title = self._get_window_title(hwnd)
            if not title:
                return True
            cls = self._get_window_class(hwnd)
            if cls in ("Progman", "WorkerW", "Shell_TrayWnd"):
                return True
            tl = title.casefold()
            if any(a and a in tl for a in aliases):
                matches.append((int(hwnd), title))
            return True

        user32.EnumWindows(enum_proc(cb), 0)
        return matches

    def _resolve_target_hwnd(self, target: str) -> tuple[int | None, str, str]:
        """Return (hwnd, error_code, error_message) honoring default ESUR scope vs authorized external target."""
        cleaned = (target or "").strip()
        lowered = cleaned.casefold()
        esur_title = self._get_window_title(self._esur_hwnd).casefold() if self._is_window_valid(self._esur_hwnd) else ""
        is_esur_self = (
            not cleaned
            or "esur" in lowered
            or lowered in (
                "main",
                "main_window",
                "main window",
                "self",
                "current",
                "active",
                "window",
                "主視窗",
                "目前視窗",
            )
            or (bool(esur_title) and len(lowered) >= 3 and lowered in esur_title)
        )
        if is_esur_self:
            dialogs = self._find_owned_native_dialogs()
            if dialogs:
                return dialogs[0][0], "", ""
            if self._is_window_valid(self._esur_hwnd):
                return self._esur_hwnd, "", ""
            return None, "window_not_found", "找不到可視的 ESUR 主視窗。"

        # Check owned native dialogs first (e.g. target="選擇 ESUR 測試檔" or "選檔視窗")
        dialogs = self._find_owned_native_dialogs()
        for dh, dtitle, _dcls in dialogs:
            if cleaned.casefold() in dtitle.casefold() or "選檔" in cleaned or "對話框" in cleaned:
                return dh, "", ""

        # External window MUST be authorized by user's explicit mention in this turn!
        if not self._authorized_external_targets:
            return (
                None,
                "external_window_unauthorized",
                f"預設僅允許操作 ESUR 視窗與其原生對話框；若要操作外部視窗「{cleaned}」，請先於訊息中明確指定。",
            )
        auth_ok = any(
            hint.casefold() in cleaned.casefold() or cleaned.casefold() in hint.casefold()
            for hint in self._authorized_external_targets
        )
        if not auth_ok:
            return (
                None,
                "external_window_unauthorized",
                f"未獲使用者在本輪明確授權操作外部視窗「{cleaned}」，請先向使用者確認目標視窗。",
            )
        matches = self._find_external_windows(cleaned)
        if not matches:
            return None, "target_not_found", f"找不到標題符合「{cleaned}」的可見視窗，請確認該程式已開啟或告知正確視窗名稱。"
        if len(matches) > 1:
            titles = "、".join(t for _, t in matches[:5])
            return None, "target_ambiguous", f"找到多個符合「{cleaned}」的視窗（{titles}），請先向使用者確認要操作哪一個。"
        hwnd = matches[0][0]
        self._allowed_external_hwnds.add(hwnd)
        return hwnd, "", ""

    def _bring_to_foreground(self, hwnd: int) -> bool:
        user32 = ctypes.windll.user32
        if user32.IsIconic(wintypes.HWND(hwnd)):
            user32.ShowWindow(wintypes.HWND(hwnd), 9)  # SW_RESTORE
        user32.SetForegroundWindow(wintypes.HWND(hwnd))
        time.sleep(0.06)
        return self._get_foreground_hwnd() == hwnd

    # ---- Win32 SendInput helpers ----

    def _send_mouse_click(self, screen_x: int, screen_y: int) -> None:
        user32 = ctypes.windll.user32
        vx = int(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
        vy = int(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
        vw = max(1, int(user32.GetSystemMetrics(78)))  # SM_CXVIRTUALSCREEN
        vh = max(1, int(user32.GetSystemMetrics(79)))  # SM_CYVIRTUALSCREEN
        abs_x = int(round(((screen_x - vx) * 65535.0) / max(1, vw - 1)))
        abs_y = int(round(((screen_y - vy) * 65535.0) / max(1, vh - 1)))
        abs_x = max(0, min(65535, abs_x))
        abs_y = max(0, min(65535, abs_y))

        flags_move = 0x0001 | 0x8000 | 0x4000  # MOVE | ABSOLUTE | VIRTUALDESK
        inputs = (_INPUT * 3)()
        inputs[0].type = 0
        inputs[0].union.mi = _MOUSEINPUT(abs_x, abs_y, 0, flags_move, 0, 0)
        inputs[1].type = 0
        inputs[1].union.mi = _MOUSEINPUT(abs_x, abs_y, 0, 0x0002 | 0x8000 | 0x4000, 0, 0)  # LEFTDOWN
        inputs[2].type = 0
        inputs[2].union.mi = _MOUSEINPUT(abs_x, abs_y, 0, 0x0004 | 0x8000 | 0x4000, 0, 0)  # LEFTUP
        user32.SendInput(3, ctypes.byref(inputs), ctypes.sizeof(_INPUT))

    def _send_vk_combo(self, normalized: str) -> None:
        user32 = ctypes.windll.user32
        parts = normalized.split("+")
        vks = [_VK_MAP[p] for p in parts]
        seq: list[_INPUT] = []
        for vk in vks:
            inp = _INPUT()
            inp.type = 1  # INPUT_KEYBOARD
            inp.union.ki = _KEYBDINPUT(vk, 0, 0, 0, 0)
            seq.append(inp)
        for vk in reversed(vks):
            inp = _INPUT()
            inp.type = 1
            inp.union.ki = _KEYBDINPUT(vk, 0, 0x0002, 0, 0)  # KEYEVENTF_KEYUP
            seq.append(inp)
        arr = (_INPUT * len(seq))(*seq)
        user32.SendInput(len(seq), ctypes.byref(arr), ctypes.sizeof(_INPUT))

    def _send_unicode_text(self, text: str) -> None:
        user32 = ctypes.windll.user32
        seq: list[_INPUT] = []
        for ch in text:
            code = ord(ch)
            for flags in (0x0004, 0x0004 | 0x0002):  # KEYEVENTF_UNICODE, KEYUP
                inp = _INPUT()
                inp.type = 1
                inp.union.ki = _KEYBDINPUT(0, code, flags, 0, 0)
                seq.append(inp)
        if seq:
            arr = (_INPUT * len(seq))(*seq)
            user32.SendInput(len(seq), ctypes.byref(arr), ctypes.sizeof(_INPUT))

    # ---- UIA COM session helper ----

    def _create_uia(self) -> tuple[int, int]:
        ole32 = ctypes.windll.ole32
        ole32.CoInitializeEx(None, 0x0)  # COINIT_MULTITHREADED
        clsid = _GUID.from_str("{FF48DBA4-60EF-4201-AA87-54103EEF594E}")
        iid = _GUID.from_str("{30CBE57D-D9D0-452A-AB13-7AC5AC4825EE}")
        uia = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(ctypes.byref(clsid), None, 1, ctypes.byref(iid), ctypes.byref(uia))
        if hr != 0 or not uia.value:
            ole32.CoUninitialize()
            raise RuntimeError(f"CoCreateInstance UIA failed: {hex(hr & 0xFFFFFFFF)}")
        walker = ctypes.c_void_p()
        hr2 = _com_call(uia.value, 14, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(walker))
        if hr2 != 0 or not walker.value:
            _com_release(uia.value)
            ole32.CoUninitialize()
            raise RuntimeError(f"GetControlViewWalker failed: {hex(hr2 & 0xFFFFFFFF)}")
        return int(uia.value), int(walker.value)

    def _read_element_info(self, elem_ptr: int) -> tuple[str, str, str, bool, bool, tuple[int, int, int, int], str]:
        bname = ctypes.c_void_p()
        ctype = ctypes.c_int(0)
        bauto = ctypes.c_void_p()
        enabled = wintypes.BOOL(False)
        offscreen = wintypes.BOOL(False)
        rc = _RECT()
        _com_call(elem_ptr, 23, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(bname))
        _com_call(elem_ptr, 21, ctypes.c_long, [ctypes.POINTER(ctypes.c_int)], ctypes.byref(ctype))
        _com_call(elem_ptr, 29, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(bauto))
        _com_call(elem_ptr, 28, ctypes.c_long, [ctypes.POINTER(wintypes.BOOL)], ctypes.byref(enabled))
        _com_call(elem_ptr, 35, ctypes.c_long, [ctypes.POINTER(wintypes.BOOL)], ctypes.byref(offscreen))
        _com_call(elem_ptr, 43, ctypes.c_long, [ctypes.POINTER(_RECT)], ctypes.byref(rc))
        name = _bstr_to_str(bname.value).strip()
        auto_id = _bstr_to_str(bauto.value).strip()
        type_name = _UIA_CONTROL_TYPES.get(int(ctype.value), f"Type{ctype.value}")

        val_str = ""
        if type_name in ("Edit", "ComboBox", "Spinner"):
            pat = ctypes.c_void_p()
            hrp = _com_call(elem_ptr, 16, ctypes.c_long, [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)], _UIA_VALUE_PATTERN, ctypes.byref(pat))
            if hrp == 0 and pat.value:
                bval = ctypes.c_void_p()
                # CurrentValue on IUIAutomationValuePattern is slot 4
                if _com_call(pat.value, 4, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(bval)) == 0:
                    val_str = _bstr_to_str(bval.value).strip()
                _com_release(pat.value)
        return name, type_name, auto_id, bool(enabled.value), bool(offscreen.value), (rc.left, rc.top, rc.right, rc.bottom), val_str

    # ---- Public ComputerUseBackend methods ----

    def observe_window(self, target: str = "") -> ComputerUseResult:
        if sys.platform != "win32":
            return ComputerUseResult(False, "目前僅支援 Windows 桌面自動化。", error_code="unsupported_platform")
        hwnd, err_code, err_msg = self._resolve_target_hwnd(target)
        if hwnd is None:
            return ComputerUseResult(False, err_msg, error_code=err_code)

        title = self._get_window_title(hwnd)
        rect = self._get_window_rect(hwnd)
        dpi = self._get_window_dpi(hwnd)
        dialogs = self._find_owned_native_dialogs()
        is_fg = self._get_foreground_hwnd() == hwnd

        uia = walker = root = cond = arr = 0
        observed: list[ObservedControl] = []
        _CHROME_NAMES = {"系統", "最小化", "最大化", "還原", "關閉", "System", "Minimize", "Maximize", "Restore", "Close"}
        try:
            uia, walker = self._create_uia()
            root_ptr = ctypes.c_void_p()
            hr = _com_call(uia, 6, ctypes.c_long, [wintypes.HWND, ctypes.POINTER(ctypes.c_void_p)], wintypes.HWND(hwnd), ctypes.byref(root_ptr))
            if hr != 0 or not root_ptr.value:
                return ComputerUseResult(False, "無法透過 Windows UI Automation 讀取目標視窗。", error_code="uia_element_failed")
            root = int(root_ptr.value)

            cond_ptr = ctypes.c_void_p()
            hr_c = _com_call(uia, 21, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(cond_ptr))
            if hr_c != 0 or not cond_ptr.value:
                return ComputerUseResult(False, "無法建立 UI Automation 查詢條件。", error_code="uia_condition_failed")
            cond = int(cond_ptr.value)

            arr_ptr = ctypes.c_void_p()
            # FindAll(TreeScope_Descendants=4, condition, &elementArray) is vtable slot 6 on IUIAutomationElement
            hr_f = _com_call(
                root,
                6,
                ctypes.c_long,
                [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
                4,
                ctypes.c_void_p(cond),
                ctypes.byref(arr_ptr),
            )
            if hr_f != 0 or not arr_ptr.value:
                return ComputerUseResult(False, "無法列舉目標視窗控制項。", error_code="uia_findall_failed")
            arr = int(arr_ptr.value)

            total_len = ctypes.c_int(0)
            _com_call(arr, 3, ctypes.c_long, [ctypes.POINTER(ctypes.c_int)], ctypes.byref(total_len))
            walk_deadline = time.monotonic() + 5.0
            primary_controls: list[tuple[str, str, str, bool, tuple[int, int, int, int], str]] = []
            edit_controls: list[tuple[str, str, str, bool, tuple[int, int, int, int], str]] = []
            for idx in range(min(int(total_len.value), 400)):
                if time.monotonic() > walk_deadline:
                    break
                el_ptr = ctypes.c_void_p()
                _com_call(arr, 4, ctypes.c_long, [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)], idx, ctypes.byref(el_ptr))
                if not el_ptr.value:
                    continue
                cur = int(el_ptr.value)
                try:
                    name, ctype, auto_id, enabled, offscreen, crc, val_str = self._read_element_info(cur)
                finally:
                    _com_release(cur)
                w = crc[2] - crc[0]
                h = crc[3] - crc[1]
                if offscreen or w <= 0 or h <= 0:
                    continue
                if ctype in ("Button", "MenuItem") and name in _CHROME_NAMES and crc[1] <= rect[1] + 45:
                    continue
                if ctype in _INTERACTIVE_TYPES and (name or auto_id or val_str):
                    if ctype == "Edit":
                        if len(edit_controls) < 10:
                            edit_controls.append((name, ctype, auto_id, enabled, crc, val_str))
                    else:
                        primary_controls.append((name, ctype, auto_id, enabled, crc, val_str))
            for name, ctype, auto_id, enabled, crc, val_str in (primary_controls + edit_controls)[:MAX_OBSERVED_CONTROLS]:
                cid = f"c_{len(observed) + 1}"
                observed.append(ObservedControl(cid, hwnd, name, ctype, auto_id, enabled, crc, val_str))
        except Exception as exc:
            LOGGER.warning("UIA observe_window error: %s", type(exc).__name__)
            return ComputerUseResult(False, "讀取視窗控制項時發生 UI Automation 錯誤。", error_code="uia_error")
        finally:
            _com_release(arr)
            _com_release(cond)
            _com_release(root)
            _com_release(walker)
            _com_release(uia)
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass

        self._active_target_hwnd = hwnd
        self._controls = {c.control_id: c for c in observed}
        screen_hash = compute_screen_hash(hwnd, rect, observed)
        dialog_open = bool(dialogs)
        dialog_title = dialogs[0][1] if dialogs else ""
        data = {
            "window_title": title,
            "hwnd": hwnd,
            "dpi": dpi,
            "rect": [rect[0], rect[1], max(0, rect[2] - rect[0]), max(0, rect[3] - rect[1])],
            "is_foreground": is_fg,
            "native_dialog_open": dialog_open,
            "dialog_title": dialog_title,
            "screen_hash": screen_hash,
            "control_count": len(observed),
            "controls": [c.to_model_dict() for c in observed],
        }
        return ComputerUseResult(
            True,
            f"已觀察視窗「{title}」（共 {len(observed)} 個可視控制項）。",
            data=data,
            screen_hash=screen_hash,
            native_dialog_open=dialog_open,
            dialog_title=dialog_title,
        )

    def _invoke_uia_control(self, ctrl: ObservedControl) -> bool:
        """Activate a UIA control directly via Invoke/SelectionItem/Toggle pattern (works without stealing focus)."""
        uia = walker = root = cond = arr = 0
        try:
            uia, walker = self._create_uia()
            root_ptr = ctypes.c_void_p()
            hr = _com_call(
                uia,
                6,
                ctypes.c_long,
                [wintypes.HWND, ctypes.POINTER(ctypes.c_void_p)],
                wintypes.HWND(ctrl.hwnd),
                ctypes.byref(root_ptr),
            )
            if hr != 0 or not root_ptr.value:
                return False
            root = int(root_ptr.value)
            cond_ptr = ctypes.c_void_p()
            if _com_call(uia, 21, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(cond_ptr)) != 0 or not cond_ptr.value:
                return False
            cond = int(cond_ptr.value)
            arr_ptr = ctypes.c_void_p()
            if (
                _com_call(
                    root,
                    6,
                    ctypes.c_long,
                    [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
                    4,
                    ctypes.c_void_p(cond),
                    ctypes.byref(arr_ptr),
                )
                != 0
                or not arr_ptr.value
            ):
                return False
            arr = int(arr_ptr.value)
            total_len = ctypes.c_int(0)
            _com_call(arr, 3, ctypes.c_long, [ctypes.POINTER(ctypes.c_int)], ctypes.byref(total_len))
            deadline = time.monotonic() + 4.0
            for idx in range(min(int(total_len.value), 400)):
                if time.monotonic() > deadline:
                    break
                el_ptr = ctypes.c_void_p()
                _com_call(arr, 4, ctypes.c_long, [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)], idx, ctypes.byref(el_ptr))
                if not el_ptr.value:
                    continue
                cur = int(el_ptr.value)
                try:
                    name, ctype, auto_id, enabled, offscreen, crc, _val = self._read_element_info(cur)
                    matched = (
                        not offscreen
                        and enabled
                        and ctype == ctrl.control_type
                        and name == ctrl.name
                        and (not ctrl.automation_id or auto_id == ctrl.automation_id)
                        and abs(crc[0] - ctrl.rect[0]) <= 32
                        and abs(crc[1] - ctrl.rect[1]) <= 32
                    )
                    if matched and not is_protected_control(name, auto_id):
                        for pat_id in (_UIA_INVOKE_PATTERN, _UIA_SELECTION_ITEM_PATTERN, _UIA_TOGGLE_PATTERN, _UIA_EXPAND_COLLAPSE_PATTERN):
                            pat = ctypes.c_void_p()
                            hrp = _com_call(
                                cur,
                                16,
                                ctypes.c_long,
                                [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)],
                                pat_id,
                                ctypes.byref(pat),
                            )
                            if hrp == 0 and pat.value:
                                # Invoke() / Select() / Toggle() are all vtable slot 3 on their pattern interfaces.
                                hri = _com_call(pat.value, 3, ctypes.c_long, [])
                                _com_release(pat.value)
                                if hri == 0:
                                    return True
                finally:
                    _com_release(cur)
        except Exception:
            return False
        finally:
            _com_release(arr)
            _com_release(cond)
            _com_release(root)
            _com_release(walker)
            _com_release(uia)
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass
        return False

    def click_control(self, control_id: str) -> ComputerUseResult:
        if sys.platform != "win32":
            return ComputerUseResult(False, "目前僅支援 Windows 桌面操作。", error_code="unsupported_platform")
        ctrl = self._controls.get(control_id)
        if ctrl is None:
            return ComputerUseResult(
                False,
                f"找不到控制項代號 {control_id}，請先重新觀察視窗。",
                error_code="unknown_control_id",
            )
        if not self._is_hwnd_in_scope(ctrl.hwnd):
            return ComputerUseResult(False, "目標視窗已關閉或不在允許操作範圍內。", error_code="window_out_of_scope")
        if is_protected_control(ctrl.name, ctrl.automation_id):
            return ComputerUseResult(
                False,
                f"控制項「{ctrl.name or control_id}」屬於受保護或需使用者確認的操作，不可由通用點擊直接略過確認。",
                error_code="confirmation_required",
            )
        if not ctrl.enabled:
            return ComputerUseResult(False, f"控制項「{ctrl.name or control_id}」目前為停用狀態，無法點擊。", error_code="control_disabled")

        left, top, right, bottom = ctrl.rect
        if right <= left or bottom <= top:
            return ComputerUseResult(False, f"控制項「{ctrl.name or control_id}」無有效可視範圍，請重新觀察。", error_code="invalid_rect")

        dialogs_before = {h for h, _, _ in self._find_owned_native_dialogs()}
        invoked_via_uia = self._invoke_uia_control(ctrl)
        if not invoked_via_uia:
            if not self._bring_to_foreground(ctrl.hwnd):
                return ComputerUseResult(
                    False,
                    "目標視窗未能切換至前景，已中止點擊；請確認視窗焦點後再試。",
                    error_code="focus_changed",
                )
            cx = (left + right) // 2
            cy = (top + bottom) // 2
            self._send_mouse_click(cx, cy)

        # Wait briefly and check whether a native Windows dialog (such as #32770 File Open) opened!
        opened_dialog: tuple[int, str, str] | None = None
        deadline = time.monotonic() + 1.15
        while time.monotonic() < deadline:
            time.sleep(0.06)
            for dh, dtitle, dcls in self._find_owned_native_dialogs():
                if dh not in dialogs_before:
                    opened_dialog = (dh, dtitle, dcls)
                    break
            if opened_dialog is not None:
                break

        if opened_dialog is not None:
            dh, dtitle, dcls = opened_dialog
            return ComputerUseResult(
                True,
                f"已點擊「{ctrl.name or control_id}」，並觀察到原生視窗「{dtitle}」開啟。",
                data={
                    "clicked": ctrl.name or control_id,
                    "native_dialog_open": True,
                    "dialog_title": dtitle,
                    "dialog_class": dcls,
                    "dialog_hwnd": dh,
                },
                native_dialog_open=True,
                dialog_title=dtitle,
            )

        return ComputerUseResult(
            True,
            f"已點擊控制項「{ctrl.name or control_id}」。",
            data={"clicked": ctrl.name or control_id, "native_dialog_open": False},
        )

    def type_text(self, control_id: str, text: str, *, clear_first: bool = False) -> ComputerUseResult:
        if sys.platform != "win32":
            return ComputerUseResult(False, "目前僅支援 Windows 桌面操作。", error_code="unsupported_platform")
        ctrl = self._controls.get(control_id)
        if ctrl is None:
            return ComputerUseResult(False, f"找不到控制項代號 {control_id}，請先重新觀察視窗。", error_code="unknown_control_id")
        if not self._is_hwnd_in_scope(ctrl.hwnd):
            return ComputerUseResult(False, "目標視窗已關閉或不在允許操作範圍內。", error_code="window_out_of_scope")
        if is_protected_control(ctrl.name, ctrl.automation_id):
            return ComputerUseResult(False, "此控制項受保護，不可自動輸入。", error_code="confirmation_required")
        if ctrl.control_type not in ("Edit", "ComboBox", "Spinner", "Document"):
            return ComputerUseResult(
                False,
                f"控制項「{ctrl.name or control_id}」類型為 {ctrl.control_type}，不支援文字輸入。",
                error_code="not_editable",
            )
        if not ctrl.enabled:
            return ComputerUseResult(False, f"控制項「{ctrl.name or control_id}」目前為停用狀態。", error_code="control_disabled")
        if not self._bring_to_foreground(ctrl.hwnd):
            return ComputerUseResult(False, "目標視窗未能切換至前景，已中止輸入。", error_code="focus_changed")

        left, top, right, bottom = ctrl.rect
        self._send_mouse_click((left + right) // 2, (top + bottom) // 2)
        time.sleep(0.05)
        if clear_first:
            self._send_vk_combo("ctrl+a")
            time.sleep(0.03)
            self._send_vk_combo("backspace")
            time.sleep(0.03)
        self._send_unicode_text(text[:MAX_TYPE_TEXT_LEN])
        return ComputerUseResult(
            True,
            f"已在「{ctrl.name or control_id}」輸入文字（{len(text)} 字元）。",
            data={"control": ctrl.name or control_id, "length": len(text)},
        )

    def press_key(self, keys: str) -> ComputerUseResult:
        if sys.platform != "win32":
            return ComputerUseResult(False, "目前僅支援 Windows 桌面操作。", error_code="unsupported_platform")
        try:
            normalized = normalize_key_combo(keys)
        except ValueError as exc:
            return ComputerUseResult(False, str(exc), error_code="key_not_allowed")
        hwnd = self._active_target_hwnd or self._esur_hwnd
        if not self._is_hwnd_in_scope(hwnd):
            return ComputerUseResult(False, "目前沒有有效的目標視窗可接收按鍵。", error_code="window_out_of_scope")
        if self._get_foreground_hwnd() != hwnd:
            return ComputerUseResult(
                False,
                "目標視窗目前不在前景，已中止送出按鍵；請重新觀察視窗。",
                error_code="focus_changed",
            )
        self._send_vk_combo(normalized)
        time.sleep(0.08)
        return ComputerUseResult(True, f"已送出按鍵 {normalized}。", data={"keys": normalized})

    def capture_screenshot(self, target: str = "") -> ComputerUseResult:
        """Capture ONLY the target window bounding box as a local PNG for Ollama vision."""
        if sys.platform != "win32":
            return ComputerUseResult(False, "目前僅支援 Windows 視窗截圖。", error_code="unsupported_platform")
        hwnd, err_code, err_msg = self._resolve_target_hwnd(target)
        if hwnd is None:
            return ComputerUseResult(False, err_msg, error_code=err_code)

        title = self._get_window_title(hwnd)
        rect = self._get_window_rect(hwnd)
        dpi = self._get_window_dpi(hwnd)
        win_w = rect[2] - rect[0]
        win_h = rect[3] - rect[1]
        if win_w <= 0 or win_h <= 0:
            return ComputerUseResult(False, "目標視窗尺寸無效（可能已最小化），無法截圖。", error_code="invalid_window_size")

        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        hwnd_dc = user32.GetWindowDC(wintypes.HWND(hwnd))
        if not hwnd_dc:
            return ComputerUseResult(False, "無法取得目標視窗繪圖裝置。", error_code="capture_failed")
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, win_w, win_h)
        old_obj = gdi32.SelectObject(mem_dc, bmp)
        try:
            # PW_RENDERFULLCONTENT (2) captures modern Qt/DWM windows strictly bounded to hwnd!
            ok_pw = bool(user32.PrintWindow(wintypes.HWND(hwnd), mem_dc, 2))
            if not ok_pw:
                gdi32.BitBlt(mem_dc, 0, 0, win_w, win_h, hwnd_dc, 0, 0, 0x00CC0020)  # SRCCOPY
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = win_w
            bmi.bmiHeader.biHeight = -win_h  # top-down DIB
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = 0  # BI_RGB
            raw = ctypes.create_string_buffer(win_w * win_h * 4)
            lines = gdi32.GetDIBits(mem_dc, bmp, 0, win_h, raw, ctypes.byref(bmi), 0)
            if lines != win_h:
                return ComputerUseResult(False, "擷取目標視窗畫面失敗。", error_code="capture_failed")
            img = Image.frombuffer("RGBA", (win_w, win_h), raw.raw, "raw", "BGRA", 0, 1).convert("RGB")
        finally:
            gdi32.SelectObject(mem_dc, old_obj)
            gdi32.DeleteObject(bmp)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(wintypes.HWND(hwnd), hwnd_dc)

        if img.width > MAX_SCREENSHOT_WIDTH:
            ratio = MAX_SCREENSHOT_WIDTH / float(img.width)
            img = img.resize((MAX_SCREENSHOT_WIDTH, max(1, int(round(img.height * ratio)))), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        self._capture_seq += 1
        cap_id = f"cap_{self._capture_seq}"
        self._active_target_hwnd = hwnd
        self._last_screenshot = ScreenshotSnapshot(
            capture_id=cap_id,
            hwnd=hwnd,
            window_title=title,
            window_rect=rect,
            dpi=dpi,
            img_width=img.width,
            img_height=img.height,
            timestamp=time.monotonic(),
        )
        return ComputerUseResult(
            True,
            f"已擷取目標視窗「{title}」截圖（{img.width}×{img.height}，代號 {cap_id}，僅供本機模型檢視）。",
            data={
                "capture_id": cap_id,
                "window_title": title,
                "hwnd": hwnd,
                "dpi": dpi,
                "window_rect": [rect[0], rect[1], win_w, win_h],
                "image_size": [img.width, img.height],
            },
            image_base64=b64,
        )

    def _check_point_protected(self, screen_x: int, screen_y: int) -> tuple[bool, str]:
        uia = walker = elem = 0
        try:
            uia, walker = self._create_uia()
            elem_ptr = ctypes.c_void_p()
            # ElementFromPoint on IUIAutomation is slot 7
            hr = _com_call(uia, 7, ctypes.c_long, [_POINT, ctypes.POINTER(ctypes.c_void_p)], _POINT(screen_x, screen_y), ctypes.byref(elem_ptr))
            if hr == 0 and elem_ptr.value:
                elem = int(elem_ptr.value)
                name, _ctype, auto_id, _en, _off, _rc, _val = self._read_element_info(elem)
                if is_protected_control(name, auto_id):
                    return True, name or auto_id
        except Exception:
            pass
        finally:
            _com_release(elem)
            _com_release(walker)
            _com_release(uia)
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass
        return False, ""

    def click_coord(self, capture_id: str, x: int, y: int) -> ComputerUseResult:
        if sys.platform != "win32":
            return ComputerUseResult(False, "目前僅支援 Windows 座標點擊。", error_code="unsupported_platform")
        snap = self._last_screenshot
        if snap is None or snap.capture_id != capture_id:
            return ComputerUseResult(
                False,
                "截圖代號無效或已過期，請重新擷取目標視窗截圖。",
                error_code="stale_capture_id",
            )
        if not (0 <= x < snap.img_width and 0 <= y < snap.img_height):
            return ComputerUseResult(
                False,
                f"座標 ({x}, {y}) 超出截圖範圍（{snap.img_width}×{snap.img_height}）。",
                error_code="coord_out_of_bounds",
            )
        if not self._is_hwnd_in_scope(snap.hwnd):
            return ComputerUseResult(False, "目標視窗已關閉或不在允許操作範圍內。", error_code="window_out_of_scope")
        if self._get_foreground_hwnd() != snap.hwnd:
            return ComputerUseResult(
                False,
                "目標視窗目前不在前景（焦點已改變），已中止座標點擊；請先重新觀察視窗。",
                error_code="focus_changed",
            )
        cur_rect = self._get_window_rect(snap.hwnd)
        cur_dpi = self._get_window_dpi(snap.hwnd)
        if cur_rect != snap.window_rect or cur_dpi != snap.dpi:
            return ComputerUseResult(
                False,
                "目標視窗位置、大小或 DPI 已變動，先前的截圖座標已失效；請重新觀察與截圖。",
                error_code="window_geometry_changed",
            )

        screen_x, screen_y = map_screenshot_coord_to_screen(snap, x, y)
        protected, pname = self._check_point_protected(screen_x, screen_y)
        if protected:
            return ComputerUseResult(
                False,
                f"座標位置對應受保護控制項「{pname}」，無法以通用點擊略過確認。",
                error_code="confirmation_required",
            )

        dialogs_before = {h for h, _, _ in self._find_owned_native_dialogs()}
        self._send_mouse_click(screen_x, screen_y)
        opened_dialog: tuple[int, str, str] | None = None
        deadline = time.monotonic() + 0.70
        while time.monotonic() < deadline:
            time.sleep(0.06)
            for dh, dtitle, dcls in self._find_owned_native_dialogs():
                if dh not in dialogs_before:
                    opened_dialog = (dh, dtitle, dcls)
                    break
            if opened_dialog is not None:
                break

        if opened_dialog is not None:
            dh, dtitle, dcls = opened_dialog
            return ComputerUseResult(
                True,
                f"已點擊截圖座標 ({x}, {y})，並觀察到原生視窗「{dtitle}」開啟。",
                data={
                    "capture_id": capture_id,
                    "coord": [x, y],
                    "screen_coord": [screen_x, screen_y],
                    "native_dialog_open": True,
                    "dialog_title": dtitle,
                    "dialog_class": dcls,
                    "dialog_hwnd": dh,
                },
                native_dialog_open=True,
                dialog_title=dtitle,
            )

        return ComputerUseResult(
            True,
            f"已點擊視窗「{snap.window_title}」截圖座標 ({x}, {y})。",
            data={
                "capture_id": capture_id,
                "coord": [x, y],
                "screen_coord": [screen_x, screen_y],
                "native_dialog_open": False,
            },
        )
