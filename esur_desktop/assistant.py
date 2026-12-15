"""Whitelisted action schema validation, privacy filter, and grounded SHAP Q&A."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PureWindowsPath
import re
from typing import Any
from urllib.parse import unquote, urlsplit

from . import chat, computer_use, contract
from .iai import PLAIN_FACTOR_NAMES, render_analysis


ALLOWED_PAGES = ("predict", "train", "models")
APP_STATE_SECTIONS = ("file", "model", "training", "input", "prediction")
FILE_TARGETS = ("prediction", "training")
ALLOWED_DEVICES = ("gpu", "cpu")
ALLOWED_PREDICTION_MODES = ("model", "demo", "testset")
ALLOWED_ROW_DIRECTIONS = ("next", "prev", "first", "last")
FILE_PICKER_FOLDERS = ("downloads", "desktop", "documents")
ALLOWED_GUIDE_TOPICS = ("overview", "import", "example", "predict", "explain", "train", "trial", "compare")
MAX_ANALYSIS_CODE_CHARS = 6000
RANKING_URL = "http://127.0.0.1:8502/"

COMPUTER_USE_ACTIONS = frozenset(
    {
        "cu_observe_window",
        "cu_click_control",
        "cu_type_text",
        "cu_press_key",
        "cu_capture_screenshot",
        "cu_click_coord",
    }
)

ALLOWED_ACTIONS = frozenset(
    {
        "switch_page",
        "show_operation_guide",
        "inspect_selected_data",
        "prepare_synthetic_training_data",
        "start_training",
        "query_training_status",
        "get_local_datetime",
        "query_app_status",
        "read_app_state",
        "import_file",
        "run_data_analysis",
        "check_system_health",
        "cancel_training",
        "list_models",
        "compare_models",
        "trial_model",
        "end_trial",
        "set_default_model",
        "restore_previous_default",
        "set_prediction_mode",
        "navigate_test_file_picker",
        "select_test_row",
        "copy_test_row_to_manual",
        "clear_prediction_inputs",
        "load_artificial_example",
        "run_prediction",
        "predict_all_rows",
        "toggle_shap_details",
        "explain_current_result",
        "open_model_ranking",
        *COMPUTER_USE_ACTIONS,
    }
)

QUICK_COMMANDS = (
    ("檢查資料", "打開訓練頁，檢查目前選的資料。"),
    ("用 GPU 訓練 K4", "用 GPU 開始訓練 K4。"),
    ("查詢進度", "現在跑到哪？有重用幾折？"),
    ("比較預設 K4", "比較這次和預設 K4。"),
    ("跑人工範例", "用剛訓練好的模型跑人工範例。"),
    ("推高特徵與門檻", "哪些特徵把分數推高？最後離門檻多遠？"),
    ("設為預設", "把這個模型設成預設。"),
    ("打開模型排行", "打開模型排行。"),
)

ASSISTANT_HELP = (
    "可以聊天、問時間，也可以操作程式。\n"
    "・現在幾點？／目前在哪一頁？\n"
    "・打開訓練頁，檢查目前選的資料。\n"
    "・用 GPU 開始訓練 K4。\n"
    "・現在跑到哪？有重用幾折？\n"
    "・取消目前的訓練。\n"
    "・比較這次和預設 K4。\n"
    "・用剛訓練好的模型跑人工範例。\n"
    "・哪些特徵把分數推高？最後離門檻多遠？\n"
    "・把這個模型設成預設。\n"
    "・打開模型排行。"
)

_UNSAFE_PARAM_PATTERNS = (
    re.compile(r"https?://", re.IGNORECASE),
    re.compile(r"[A-Za-z]:[\\/]"),
    re.compile(r"\\\\"),
    re.compile(r"\.\.[\\/]"),
    re.compile(r"[;&|`$]"),
)

_LOCAL_ROOT = r"[A-Za-z]:[\\/]"
_FILE_URI_ROOT = r"""(?i:file://)[^/\\\s"'<>]*/(?:[A-Za-z]:/)?"""
_PATH_ROOT = rf"(?:{_FILE_URI_ROOT}|{_LOCAL_ROOT}|\\\\)"
_PATH_TOKEN = re.compile(
    rf"""["'\x60「『“‘](?P<quoted>{_PATH_ROOT}[^"'\x60「」『』“”‘’\r\n]+)["'\x60」』”’]"""
    rf"""|(?<![A-Za-z0-9_/\\])(?P<plain>{_PATH_ROOT}[^<>:"'\x60「」『』“”‘’|?*\r\n,;，。；、！？（()）【】]+?\.[A-Za-z][A-Za-z0-9]{{1,9}}(?: [^\s<>:"'\x60「」『』“”‘’|?*\r\n,;，。；、！？（()）【】]+\.[A-Za-z][A-Za-z0-9]{{1,9}})?)"""
    r"(?=$|[\s,;!?，。；、！？（()）【】])"
)
_FILE_REF = re.compile(r"file_[1-9][0-9]*")
_ANALYSIS_INPUT_REF = re.compile(r"^(?:file_[1-9][0-9]*|current_export)$")
_CU_CONTROL_ID_RE = re.compile(r"^c_[1-9][0-9]*$")
_CU_CAPTURE_ID_RE = re.compile(r"^cap_[1-9][0-9]*$")


def command_file_references(message: str) -> tuple[str, dict[str, PureWindowsPath]]:
    """Replace explicitly typed paths with per-turn references, without opening anything."""
    files: dict[str, PureWindowsPath] = {}
    by_path: dict[PureWindowsPath, str] = {}

    def replace(match: re.Match[str]) -> str:
        raw = match["quoted"] or match["plain"]
        if raw.lower().startswith("file://"):
            try:
                uri = urlsplit(raw)
                query_follows = match["plain"] and message.startswith("?", match.end())
                if uri.netloc.lower() not in ("", "localhost") or "?" in raw or "#" in raw or query_follows:
                    return "[不支援的檔案位置]"
                raw = unquote(uri.path, errors="strict").removeprefix("/")
            except ValueError:
                return "[不支援的檔案位置]"
        if not re.match(_LOCAL_ROOT, raw) or re.search(r'[\x00-\x1f<>:"|?*]', raw[2:]):
            return "[不支援的檔案位置]"
        path = PureWindowsPath(raw)
        if path not in by_path:
            token = f"file_{len(files) + 1}"
            by_path[path] = token
            files[token] = path
        return f"[{by_path[path]}]"

    return _PATH_TOKEN.sub(replace, message), files


def display_file_references(reply: str, command: str) -> str:
    """Keep internal reference labels out of the visible conversation."""
    references = tuple(dict.fromkeys(re.findall(r"\[(file_[1-9][0-9]*)\]", command)))
    for position, ref in enumerate(references, 1):
        label = "你指定的檔案" if len(references) == 1 else f"第 {position} 個指定檔案"
        reply = re.sub(rf"\[{ref}\]|\b{ref}\b", label, reply)
    reply = re.sub(r"\[current_export\]|\bcurrent_export\b", "目前 ESUR 匯出結果", reply)
    return reply


_SENSITIVE_PATTERNS = (
    re.compile(r"[A-Za-z]:[\\/]"),
    re.compile(r"\\\\"),
    re.compile(r"%[A-Za-z0-9_]+%"),
    re.compile(r"(?:appdata|users[\\/]|onedrive|surgeryriskpredictor)", re.IGNORECASE),
    re.compile(r"\.(?:xlsx|xls|pkl|cbm|csv|npz|txt)\b", re.IGNORECASE),
    re.compile(r"\b(?:hisnummark|hcaseno|OPwithin72hr|LAB_[A-Z0-9_]+|VS_[a-z0-9_]+|ER_hicd10_0|TRI_[a-z0-9_]+|IMG_[A-Za-z]+|PROC_[a-z]+)\b"),
    re.compile(r"\b[A-Z][12]\d{8}\b"),  # Taiwan national ID pattern
    re.compile(r"\b\d{7,}\b"),  # Long numeric record / chart ID
    re.compile(r"\b[A-TV-Z][0-9][A-Z0-9](?:\.[A-Z0-9]{1,4})?\b"),  # ICD-10 code
    re.compile(r"(?:病歷號|病歷|身分證|測試集第|這個病人|此病患|真實病例|正式測試)"),
)

_SHAP_CAUSALITY_NOTE = "（註：SHAP 僅說明各項特徵對本次模型分數的推高或拉低貢獻，不代表醫療因果判定。）"


@dataclass(frozen=True)
class ActionStep:
    action: str
    params: dict[str, Any]


def contains_sensitive_text(message: str, *, active_case_is_real: bool = False) -> bool:
    """Return True if raw user text may contain case data, identifiers, or local private paths."""
    if any(pattern.search(message) for pattern in _SENSITIVE_PATTERNS):
        return True
    if active_case_is_real:
        case_words = ("分數", "門檻", "SHAP", "shap", "特徵", "欄位", "診斷", "年齡", "血壓", "白血球", "檢驗", "為什麼", "為何")
        if any(word in message for word in case_words):
            return True
    return False


def _validate_safe_str(value: Any, *, field: str, max_len: int = 160, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"參數 {field} 必須為字串。")
    cleaned = value.strip()
    if not allow_empty and not cleaned:
        raise ValueError(f"參數 {field} 不可為空。")
    if len(cleaned) > max_len:
        raise ValueError(f"參數 {field} 長度超過限制。")
    if any(pattern.search(cleaned) for pattern in _UNSAFE_PARAM_PATTERNS):
        raise ValueError(f"參數 {field} 包含不允許的路徑、網址或命令字元。")
    return cleaned


def validate_action(action: str, params: dict[str, Any]) -> ActionStep:
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"不允許的操作：{action}")
    if not isinstance(params, dict):
        raise ValueError("操作參數必須是物件。")

    if action == "switch_page":
        if set(params) != {"page"}:
            raise ValueError("switch_page 僅接受 page 參數。")
        page = _validate_safe_str(params["page"], field="page", max_len=20)
        if page not in ALLOWED_PAGES:
            raise ValueError(f"無效的頁面：{page}")
        return ActionStep(action, {"page": page})

    if action == "show_operation_guide":
        if set(params) != {"topic"}:
            raise ValueError("show_operation_guide 僅接受 topic 參數。")
        topic = _validate_safe_str(params["topic"], field="topic", max_len=24).lower()
        if topic not in ALLOWED_GUIDE_TOPICS:
            raise ValueError(f"不支援的操作導引主題：{topic}")
        return ActionStep(action, {"topic": topic})

    if action == "read_app_state":
        if set(params) != {"section"} or params["section"] not in APP_STATE_SECTIONS:
            raise ValueError("read_app_state 需指定 file、model、training、input 或 prediction。")
        return ActionStep(action, params)

    if action == "import_file":
        if set(params) != {"file_ref", "target"} or params["target"] not in FILE_TARGETS:
            raise ValueError("import_file 需指定檔案代號與 prediction 或 training。")
        ref = _validate_safe_str(params["file_ref"], field="file_ref", max_len=24)
        if not _FILE_REF.fullmatch(ref):
            raise ValueError("只能使用使用者本次提供的檔案代號。")
        return ActionStep(action, {"file_ref": ref, "target": params["target"]})

    if action == "run_data_analysis":
        if not set(params).issubset({"inputs", "code", "goal"}):
            raise ValueError("run_data_analysis 僅接受 inputs、code 與 goal 參數。")
        raw_inputs = params.get("inputs")
        if not isinstance(raw_inputs, list) or not (1 <= len(raw_inputs) <= 4):
            raise ValueError("run_data_analysis 需指定 1 至 4 個輸入檔案代號。")
        inputs: list[str] = []
        for item in raw_inputs:
            if not isinstance(item, str) or not _ANALYSIS_INPUT_REF.fullmatch(item.strip()):
                raise ValueError("分析輸入只能使用本次指定的檔案代號（file_1…）或 current_export。")
            cleaned_ref = item.strip()
            if cleaned_ref not in inputs:
                inputs.append(cleaned_ref)
        code = params.get("code")
        if not isinstance(code, str) or not code.strip() or len(code) > MAX_ANALYSIS_CODE_CHARS or "\x00" in code:
            raise ValueError("分析腳本必須為非空文字且不可超過長度上限。")
        cleaned: dict[str, Any] = {"inputs": inputs, "code": code}
        if "goal" in params:
            cleaned["goal"] = _validate_safe_str(params["goal"], field="goal", max_len=200)
        return ActionStep(action, cleaned)

    if action in (
        "inspect_selected_data",
        "prepare_synthetic_training_data",
        "query_training_status",
        "get_local_datetime",
        "query_app_status",
        "check_system_health",
        "cancel_training",
        "list_models",
        "end_trial",
        "restore_previous_default",
        "copy_test_row_to_manual",
        "clear_prediction_inputs",
        "open_model_ranking",
    ):
        if params:
            raise ValueError(f"{action} 不接受額外參數。")
        return ActionStep(action, {})

    if action == "run_prediction":
        if params and (set(params) != {"row"} or type(params["row"]) is not int or params["row"] < 1):
            raise ValueError("預測列號必須是從 1 開始的整數。")
        return ActionStep(action, params)

    if action == "predict_all_rows":
        if not set(params).issubset({"start_row", "end_row"}):
            raise ValueError("predict_all_rows 僅接受 start_row 與 end_row 參數。")
        cleaned: dict[str, Any] = {}
        if "start_row" in params:
            if type(params["start_row"]) is not int or params["start_row"] < 1:
                raise ValueError("start_row 必須是從 1 開始的整數。")
            cleaned["start_row"] = params["start_row"]
        if "end_row" in params:
            if type(params["end_row"]) is not int or params["end_row"] < 1:
                raise ValueError("end_row 必須是從 1 開始的整數。")
            cleaned["end_row"] = params["end_row"]
        if "start_row" in cleaned and "end_row" in cleaned and cleaned["end_row"] < cleaned["start_row"]:
            raise ValueError("end_row 不可小於 start_row。")
        return ActionStep(action, cleaned)

    if action == "set_prediction_mode":
        if set(params) != {"mode"}:
            raise ValueError("set_prediction_mode 僅接受 mode 參數。")
        mode = _validate_safe_str(params["mode"], field="mode", max_len=20).lower()
        if mode not in ALLOWED_PREDICTION_MODES:
            raise ValueError(f"不支援的輸入模式：{mode}")
        return ActionStep(action, {"mode": mode})

    if action == "navigate_test_file_picker":
        if set(params) == {"folder"} and params["folder"] in FILE_PICKER_FOLDERS:
            return ActionStep(action, {"folder": params["folder"]})
        if set(params) == {"child"} and isinstance(params["child"], str):
            child = params["child"].strip()
            if 0 < len(child) <= 255 and child not in (".", "..") and not re.search(r'[<>:"/\\|?*\x00-\x1f]', child):
                return ActionStep(action, {"child": child})
        raise ValueError("請指定一個標準資料夾代號（folder）或一個子資料夾名稱（child）。")

    if action == "select_test_row":
        if set(params) == {"row"}:
            if type(params["row"]) is not int or params["row"] < 1:
                raise ValueError("列號必須是從 1 開始的整數。")
            return ActionStep(action, {"row": params["row"]})
        if set(params) == {"direction"}:
            direction = _validate_safe_str(params["direction"], field="direction", max_len=16).lower()
            if direction not in ALLOWED_ROW_DIRECTIONS:
                raise ValueError(f"不支援的跳列方向：{direction}")
            return ActionStep(action, {"direction": direction})
        raise ValueError("select_test_row 需要 row 或 direction 其中一個參數。")

    if action == "toggle_shap_details":
        if set(params) != {"expanded"} or type(params["expanded"]) is not bool:
            raise ValueError("toggle_shap_details 需要布林值 expanded 參數。")
        return ActionStep(action, {"expanded": params["expanded"]})

    if action == "start_training":
        if not set(params).issubset({"device"}):
            raise ValueError("start_training 僅接受 device 參數。")
        device = _validate_safe_str(params.get("device", "gpu"), field="device", max_len=10).lower()
        if device not in ALLOWED_DEVICES:
            raise ValueError(f"不支援的訓練裝置：{device}")
        return ActionStep(action, {"device": device})

    if action == "compare_models":
        if not set(params).issubset({"target", "baseline"}):
            raise ValueError("compare_models 僅接受 target 與 baseline 參數。")
        target = _validate_safe_str(params.get("target", "latest"), field="target", max_len=120)
        baseline = _validate_safe_str(params.get("baseline", "original_default"), field="baseline", max_len=120)
        return ActionStep(action, {"target": target, "baseline": baseline})

    if action in ("trial_model", "set_default_model"):
        if set(params) != {"model"}:
            raise ValueError(f"{action} 需要 model 參數。")
        model = _validate_safe_str(params["model"], field="model", max_len=120)
        return ActionStep(action, {"model": model})

    if action == "load_artificial_example":
        if not set(params).issubset({"use_active_model"}):
            raise ValueError("load_artificial_example 僅接受 use_active_model 參數。")
        use_active = params.get("use_active_model", True)
        if type(use_active) is not bool:
            raise ValueError("use_active_model 必須為布林值。")
        return ActionStep(action, {"use_active_model": use_active})

    if action == "explain_current_result":
        if not set(params).issubset({"question"}):
            raise ValueError("explain_current_result 僅接受 question 參數。")
        question = _validate_safe_str(params.get("question", "整體結果與主要因素"), field="question", max_len=300)
        return ActionStep(action, {"question": question})

    if action in ("cu_observe_window", "cu_capture_screenshot"):
        if not set(params).issubset({"target"}):
            raise ValueError(f"{action} 僅接受可選的 target 參數。")
        if "target" in params:
            target = _validate_safe_str(params["target"], field="target", max_len=80, allow_empty=True)
            return ActionStep(action, {"target": target} if target else {})
        return ActionStep(action, {})

    if action == "cu_click_control":
        if set(params) != {"control_id"}:
            raise ValueError("cu_click_control 需要 control_id 參數。")
        cid = _validate_safe_str(params["control_id"], field="control_id", max_len=24)
        if not _CU_CONTROL_ID_RE.fullmatch(cid):
            raise ValueError("control_id 必須為觀察結果提供的控制項代號（例如 c_1）。")
        return ActionStep(action, {"control_id": cid})

    if action == "cu_type_text":
        if not set(params).issubset({"control_id", "text", "clear_first"}) or "control_id" not in params or "text" not in params:
            raise ValueError("cu_type_text 需要 control_id 與 text 參數。")
        cid = _validate_safe_str(params["control_id"], field="control_id", max_len=24)
        if not _CU_CONTROL_ID_RE.fullmatch(cid):
            raise ValueError("control_id 必須為觀察結果提供的控制項代號（例如 c_1）。")
        raw_text = params["text"]
        if not isinstance(raw_text, str) or len(raw_text) > computer_use.MAX_TYPE_TEXT_LEN or "\x00" in raw_text:
            raise ValueError("輸入文字格式無效或超過長度上限。")
        clear_first = params.get("clear_first", False)
        if type(clear_first) is not bool:
            raise ValueError("clear_first 必須為布林值。")
        return ActionStep(action, {"control_id": cid, "text": raw_text, "clear_first": clear_first})

    if action == "cu_press_key":
        if set(params) != {"keys"}:
            raise ValueError("cu_press_key 需要 keys 參數。")
        keys = _validate_safe_str(params["keys"], field="keys", max_len=32)
        normalized = computer_use.normalize_key_combo(keys)
        return ActionStep(action, {"keys": normalized})

    if action == "cu_click_coord":
        if set(params) != {"capture_id", "x", "y"}:
            raise ValueError("cu_click_coord 需要 capture_id、x 與 y 參數。")
        cap_id = _validate_safe_str(params["capture_id"], field="capture_id", max_len=24)
        if not _CU_CAPTURE_ID_RE.fullmatch(cap_id):
            raise ValueError("capture_id 必須為截圖結果提供的代號（例如 cap_1）。")
        x, y = params["x"], params["y"]
        if type(x) is not int or type(y) is not int or x < 0 or y < 0 or x > 8192 or y > 8192:
            raise ValueError("x 與 y 必須為有效的非負整數座標。")
        return ActionStep(action, {"capture_id": cap_id, "x": x, "y": y})

    raise ValueError(f"未處理的操作：{action}")


def validate_action_list(raw_actions: list[dict[str, Any]]) -> list[ActionStep]:
    if not isinstance(raw_actions, list) or not (1 <= len(raw_actions) <= 6):
        raise ValueError("結構化操作清單必須包含 1 至 6 個步驟。")
    steps = []
    for item in raw_actions:
        if not isinstance(item, dict) or set(item) != {"action", "params"}:
            raise ValueError("每個操作項目必須只包含 action 與 params。")
        steps.append(validate_action(item["action"], item["params"]))
    return steps


def answer_shap_question(question: str, prediction, explanation, analysis) -> str:
    """Answer SHAP, push-up/pull-down feature, and threshold questions strictly from verified local objects."""
    if prediction is None:
        return "目前沒有可用的單筆預測結果。請先執行預測或輸入「用剛訓練好的模型跑人工範例。」"
    if explanation is None or analysis is None:
        return (
            f"本次預測已完成（模型：{prediction.provenance.version}，分數 {prediction.score:.6g}，"
            f"門檻 {prediction.provenance.threshold:.6g}，判定：{'陽性' if prediction.positive else '陰性'}），"
            "但本筆 SHAP 尚未驗證完成，暫無特徵歸因可查詢。"
        )

    compact = re.sub(r"\s+", "", question).casefold()
    asks_push_up = any(k in compact for k in ("推高", "正向", "往陽性", "升高", "拉高"))
    asks_pull_down = any(k in compact for k in ("拉低", "負向", "往陰性", "抵銷", "推低"))
    asks_threshold = any(k in compact for k in ("門檻", "界線", "多遠", "分數差"))
    asks_explain_general = any(k in compact for k in ("解釋", "說明", "原因", "為什麼", "為何")) and not (asks_push_up or asks_pull_down)

    parts: list[str] = []
    verdict = "陽性" if prediction.positive else "陰性"
    parts.append(f"使用模型：{prediction.provenance.version}（判定：{verdict}）。")

    if asks_push_up or asks_pull_down or asks_threshold:
        all_terms = [term for factor in explanation.factors for term in factor.terms]
        if asks_push_up:
            pos_groups = sorted((f for f in explanation.factors if f.value > 0), key=lambda f: -f.value)[:3]
            pos_terms = sorted((t for t in all_terms if t.value > 0), key=lambda t: -t.value)[:5]
            if pos_terms:
                group_txt = "、".join(
                    f"{PLAIN_FACTOR_NAMES.get(k, f.name)}（{f.value:+.4f}）"
                    for f in pos_groups
                    for k in [next((code for code, name in chat.FACTOR_NAMES.items() if name == f.name), "")]
                )
                term_txt = "、".join(f"{contract.field_label(t.feature)}（{t.feature} {t.value:+.4f}）" for t in pos_terms)
                parts.append(f"推高本次模型分數的主要群組：{group_txt}（log-odds）。")
                parts.append(f"推高本次模型分數的前幾項個別特徵：{term_txt}（log-odds）。")
            else:
                parts.append("這筆資料沒有正向推高模型分數的特徵貢獻。")

        if asks_pull_down:
            neg_groups = sorted((f for f in explanation.factors if f.value < 0), key=lambda f: f.value)[:3]
            neg_terms = sorted((t for t in all_terms if t.value < 0), key=lambda t: t.value)[:5]
            if neg_terms:
                group_txt = "、".join(f"{f.name}（{f.value:+.4f}）" for f in neg_groups)
                term_txt = "、".join(f"{contract.field_label(t.feature)}（{t.feature} {t.value:+.4f}）" for t in neg_terms)
                parts.append(f"拉低本次模型分數的主要群組：{group_txt}（log-odds）。")
                parts.append(f"拉低本次模型分數的前幾項個別特徵：{term_txt}（log-odds）。")
            else:
                parts.append("這筆資料沒有負向拉低模型分數的特徵貢獻。")

        if asks_threshold:
            margin = analysis.margin
            if margin == 0:
                dist = "剛好等於門檻（差距 0）"
            elif margin > 0:
                dist = f"超過門檻 +{margin:.6f}"
            else:
                dist = f"低於門檻 {margin:.6f}（差距 {abs(margin):.6f}）"
            parts.append(
                f"最後模型分數為 {analysis.score:.6f}，分類門檻為 {analysis.threshold:.6f}，{dist}，依分數 >= 門檻規則判為{verdict}。"
            )
        parts.append(_SHAP_CAUSALITY_NOTE)
        return "\n".join(parts)

    if asks_explain_general:
        parts.append(render_analysis(analysis))
        parts.append(
            f"模型分數 {analysis.score:.6f}，門檻 {analysis.threshold:.6f}（差距 {analysis.margin:+.6f}）。"
        )
        parts.append(_SHAP_CAUSALITY_NOTE)
        return "\n".join(parts)

    # Delegate detailed field/coverage/diagnosis/vocabulary questions to existing verified local chat module.
    q = chat.interpret_question(question, explanation)
    _, detail, _ = chat.reply_options(q, analysis, explanation)
    parts.append(detail)
    if q.topic not in ("diagnosis_record", "field_value", "field_values", "coverage", "vocabulary"):
        parts.append(_SHAP_CAUSALITY_NOTE)
    return "\n".join(parts)
