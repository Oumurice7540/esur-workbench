"""Unified NKUST iAI school-model client with native OpenAI tool calling, policy config, and outbound guards."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any
from unicodedata import normalize

from . import assistant, iai


SCHOOL_CHAT_ENDPOINT = iai.ENDPOINT  # https://www.iai.nkust.edu.tw/aihub/v1/chat/completions
SCHOOL_MODELS_ENDPOINT = "https://www.iai.nkust.edu.tw/aihub/v1/models"
SCHOOL_MODEL = iai.MODEL  # "Furen-max" (nvidia-nemotron-3-ultra-550b-a55b)
SCHOOL_TOOL_CALLING_MODE = "native_openai_tools"

# Backwards-compatible aliases
CLOUD_CHAT_ENDPOINT = SCHOOL_CHAT_ENDPOINT
CLOUD_TIMEOUT_MS = 60_000
CLOUD_BODY_LIMIT = 512 * 1024
CLOUD_INPUT_LIMIT = 4000
CLOUD_HISTORY_CHARS = 8000
CLOUD_HISTORY_TURNS = 10
MAX_FORMAT_RETRIES = 2

BADGE_SCHOOL = "學校模型"
BADGE_SCHOOL_LOCAL_EXEC = "學校模型規劃 · 本機執行"

SCHOOL_FAILURE_MESSAGES: dict[str, str] = {
    "no_key": "尚未設定高科 iAI API Key（NKUST_IAI_API_KEY），無法連線至學校模型。畫面所有手動匯入、預測與模型操作仍可正常使用。",
    "authentication": "高科 iAI API Key 無效或無權限，無法使用學校模型。已保留輸入草稿，請檢查金鑰設定；手動操作照常可用。",
    "rate_limit": "高科 iAI 目前額度不足或請求過於頻繁。已保留輸入草稿，請稍後重試；手動操作照常可用。",
    "timeout": "學校模型（高科 iAI）回應逾時，未執行任何操作，亦不會自動切換其他模型。已保留輸入草稿，請稍後重試。",
    "redirect_blocked": "高科 iAI 端點發生未預期重新導向，已中止請求並保留輸入草稿（絕不轉送第三方端點）。",
    "network_error": "無法連線至學校模型服務（高科 iAI），未執行任何操作，亦不會改用本機 Qwen 或其他遠端服務。已保留輸入草稿，手動操作仍可正常使用。",
    "http_error": "學校模型服務（高科 iAI）暫時回傳錯誤，未執行任何操作。已保留輸入草稿，請稍後重試。",
    "invalid_response": "學校模型回傳格式異常，已停止執行該動作並保留輸入草稿。",
    "privacy_blocked": "偵測到未核准外送的資料內容（例如本機路徑、未核准截圖、憑證或病患識別），已於本機攔截請求。",
}
CLOUD_FAILURE_MESSAGES = SCHOOL_FAILURE_MESSAGES


@dataclass(frozen=True)
class SchoolModelPolicy:
    """Explicit approved school-model endpoint, model, and data-transmission policy."""

    endpoint: str = SCHOOL_CHAT_ENDPOINT
    models_endpoint: str = SCHOOL_MODELS_ENDPOINT
    model: str = SCHOOL_MODEL
    tool_calling_mode: str = SCHOOL_TOOL_CALLING_MODE
    # Live probe confirmed Furen-max (nvidia-nemotron-3-ultra-550b-a55b) returns HTTP 400 on multimodal images.
    supports_vision: bool = False
    allow_screenshot_upload: bool = False
    allow_case_summary: bool = True
    allow_file_aliases: bool = True
    allow_local_paths: bool = False
    allow_raw_workbook: bool = False
    allow_patient_identifiers: bool = False

    @property
    def vision_fallback_enabled(self) -> bool:
        return bool(self.supports_vision and self.allow_screenshot_upload)

    def approved_data_types(self) -> tuple[str, ...]:
        allowed = [
            "general_chat",
            "esur_desktop_state",
            "uia_window_observation",
        ]
        if self.allow_case_summary:
            allowed.append("case_prediction_and_shap_summary")
        if self.allow_file_aliases:
            allowed.append("local_file_aliases")
        if self.vision_fallback_enabled:
            allowed.append("window_bounded_screenshot")
        return tuple(allowed)

    def disallowed_data_types(self) -> tuple[str, ...]:
        blocked = [
            "api_credentials",
            "clipboard",
            "raw_error_tracebacks",
        ]
        if not self.allow_local_paths:
            blocked.append("local_windows_paths")
        if not self.allow_raw_workbook:
            blocked.append("raw_workbook_rows")
        if not self.allow_patient_identifiers:
            blocked.append("patient_identifiers")
        if not self.vision_fallback_enabled:
            blocked.append("window_screenshots")
        return tuple(blocked)


DEFAULT_SCHOOL_POLICY = SchoolModelPolicy()

SCHOOL_SYSTEM_PROMPT = (
    "你是 ESUR 臨床風險模型桌面程式的統一校內 AI 助理，一律使用簡潔清晰的繁體中文回覆。\n"
    "你可以處理一般概念問答（例如 F1 分數、SHAP、AUC、Python 語法）、ESUR 桌面操作、單筆與批次預測、缺值統計、SHAP 解釋，以及受控的 Windows 介面操作。\n"
    "核心規則：\n"
    "1. 一般聊天、概念說明、否定指令（例如「不要預測第二筆」）或資訊不足需釐清時，請直接以文字回覆，不要呼叫任何工具。\n"
    "2. 需查詢實際狀態、操作 ESUR 介面或取得病例數值時，請使用已註冊的工具完成「觀察 → 操作 → 驗證 → 回覆」，絕不可猜測缺值數、模型分數、門檻或 SHAP 貢獻。\n"
    "3. 既有 ESUR 工具優先：切頁用 switch_page；操作教學／藍框導引用 show_operation_guide；查詢測試檔／模型／訓練／目前單筆缺值（section='input'）／目前預測與 SHAP（section='prediction'）用 read_app_state；選列用 select_test_row；切換模式用 set_prediction_mode；單筆預測用 run_prediction；批次預測用 predict_all_rows；匯入使用者於該則訊息提供的檔案代號用 import_file；模型比較／試用／訓練狀態用對應專用工具。\n"
    "4. 通用 Windows UI Automation 操作（cu_observe_window、cu_click_control、cu_type_text、cu_press_key）：\n"
    "   - 需要點擊按鈕或開啟原生選檔視窗（例如「幫我點開選擇測試檔」）時，若目前不在測試集模式可先呼叫 set_prediction_mode(mode='testset')，再呼叫 cu_observe_window({}) 找出「選擇測試檔」按鈕的暫時 control_id，再用 cu_click_control(control_id) 點擊。\n"
    "   - 若工具回報 native_dialog_open 為 true（例如原生「選擇 ESUR 測試檔」對話框已開啟），且使用者只要求點開選檔視窗，請立即停止後續操作並清楚告知使用者對話框已開啟，由使用者自行選檔或取消。\n"
    "   - 若使用者還指定「點下載」「去桌面」或「到文件」，這是同一個選檔視窗內的資料夾導覽。視窗已開啟時，繼續呼叫 navigate_test_file_picker（folder 為 downloads、desktop 或 documents）並等成功結果，再回覆使用者。若視窗已開啟，不要重複開啟。使用者只要求切換資料夾時，不要替他選檔或匯入。\n"
    "   - 若還要往下一層，繼續呼叫 navigate_test_file_picker 並只傳 child，每次進一層。例如「下載裡的學期專題資料夾」先傳 folder=downloads，再傳 child=學期專題。child 使用者指明的名稱或可辨識部分，省略語句中的「資料夾」等稱呼，勿傳路徑。找不到或有多個符合項目時請使用者補充名稱，不猜測也不重複發送同一動作。\n"
    "   - 若使用者只問「怎麼選測試檔」「怎麼匯入」，只能給操作說明或呼叫 show_operation_guide，絕不可點開選檔視窗。若只要求「切到預測頁」，只能呼叫 switch_page(page='predict')。\n"
    "   - 預設僅可操作 ESUR 主視窗與其原生對話框；外部程式（如檔案總管、記事本、Excel）僅在使用者於本則訊息明確指定時才可操作。\n"
    "   - 絕不可嘗試以通用點擊繞過訓練啟動、取消訓練、設為／回復預設模型、刪除或覆寫等確認流程。\n"
    "   - Computer Use 每次只執行一個動作，根據最新回傳結果決定下一步。目標達成、需要使用者接手或無法繼續時，請停止呼叫工具並回覆。\n"
    "5. 病例與 SHAP 解釋規則：回答「這筆有多少缺值」前務必先呼叫 read_app_state(section='input') 並依實際 missing／filled／invalid 回覆（有效 0 算已填）。解釋預測分數前務必取得 run_prediction 或 read_app_state(section='prediction')／explain_current_result 回傳的真實模型名稱、分數、門檻、分數差與各特徵群組 SHAP 貢獻；說明哪些群組推高或拉低分數、分數如何對照門檻，並註明 SHAP 描述的是模型貢獻，臨床因果與治療決策須由專業醫療團隊依臨床狀況判斷。\n"
    "6. 檔案代號（如 file_1）僅用於工具參數，回覆使用者時請稱「你指定的檔案」。"
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_PATH_LEAK_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'<>]{2,}|\\\\[A-Za-z0-9_.-]+[\\/]|file:///[A-Za-z]:)",
    re.IGNORECASE,
)
# Column names are schema metadata. Screen values written against those names and standalone IDs.
_PATIENT_ID_LEAK_RE = re.compile(
    r"(?<![A-Z0-9_])[A-Z][12][0-9]{8}(?![A-Z0-9_])"
    r"|(?<![A-Z0-9_])(?:hisnummark|hcaseno)(?![A-Z0-9_])[\"'`]?(?:"
    r"[ \t]*[:=][ \t]*\S|[ \t]+[\"']?[A-Z0-9_+./-]*[0-9]|\t+[ \t]*\S)",
    re.IGNORECASE,
)
_PATIENT_ID_TABLE_RE = re.compile(
    r"^(?=[^\r\n]*[,\t])[ \t]*(?:[^,\t\r\n]*[,\t])*[ \t]*[\"']?(?:hisnummark|hcaseno)[\"']?[ \t]*"
    r"(?:[,\t][^\r\n]*)?[ \t]*\r?\n[ \t]*\S",
    re.IGNORECASE | re.MULTILINE,
)
_TRACEBACK_LEAK_RE = re.compile(r"Traceback \(most recent call last\):")


@dataclass(frozen=True)
class ToolCallRequest:
    call_id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str = ""


@dataclass(frozen=True)
class SchoolChatOutcome:
    status: str
    model: str
    elapsed_ms: int
    tool_calls: tuple[ToolCallRequest, ...] = ()
    actions: list[dict[str, Any]] | None = None
    observe: bool = False
    reply: str = ""
    raw_assistant_message: dict[str, Any] | None = None
    http_status: int | None = None
    tokens: tuple[int | None, int | None, int | None] = (None, None, None)


# Backwards-compatible alias
CloudChatOutcome = SchoolChatOutcome


def _tool_def(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required or []),
                "additionalProperties": False,
            },
        },
    }


def build_school_tools(policy: SchoolModelPolicy = DEFAULT_SCHOOL_POLICY) -> list[dict[str, Any]]:
    """Build native OpenAI function-calling tool definitions for ESUR + Windows Computer Use."""
    tools = [
        _tool_def(
            "switch_page",
            "切換 ESUR 桌面分頁（單筆預測 predict、模型訓練 train、模型管理 models）。",
            {"page": {"type": "string", "enum": ["predict", "train", "models"]}},
            ["page"],
        ),
        _tool_def(
            "show_operation_guide",
            "在畫面上以藍框標示操作位置並顯示步驟說明，不會代按執行按鈕。",
            {
                "topic": {
                    "type": "string",
                    "enum": ["overview", "import", "example", "predict", "explain", "train", "trial", "compare"],
                }
            },
            ["topic"],
        ),
        _tool_def(
            "read_app_state",
            "唯讀查詢本機 ESUR 狀態：file（已匯入測試檔資訊）、model（目前使用模型）、training（訓練進度）、input（目前單筆輸入的已填／缺值／格式錯誤統計）、prediction（目前預測分數、門檻、分數差與各群組 SHAP 貢獻）。",
            {"section": {"type": "string", "enum": ["file", "model", "training", "input", "prediction"]}},
            ["section"],
        ),
        _tool_def(
            "set_prediction_mode",
            "切換單筆預測頁的輸入模式：model（手動輸入）、demo（人工範例）、testset（從測試集選一筆，顯示「選擇測試檔」按鈕）。",
            {"mode": {"type": "string", "enum": ["model", "demo", "testset"]}},
            ["mode"],
        ),
        _tool_def(
            "select_test_row",
            "唯讀預覽測試集的指定列號（row，從 1 開始）或相對方向（direction：next/prev/first/last），不會啟動預測。",
            {
                "row": {"type": "integer", "minimum": 1},
                "direction": {"type": "string", "enum": ["next", "prev", "first", "last"]},
            },
        ),
        _tool_def(
            "run_prediction",
            "對目前表單或測試集指定列號（row，可省略）執行 K4 模型推論與 SHAP 驗證計算，完成後回傳真實分數、門檻與 SHAP 群組貢獻。",
            {"row": {"type": "integer", "minimum": 1}},
        ),
        _tool_def(
            "predict_all_rows",
            "對已載入測試集的全部或指定列號區間執行批次預測。",
            {
                "start_row": {"type": "integer", "minimum": 1},
                "end_row": {"type": "integer", "minimum": 1},
            },
        ),
        _tool_def(
            "explain_current_result",
            "針對目前這筆已完成的預測與 SHAP 結果，依核對後的本機數據產生結構化摘要與歸因回答。",
            {"question": {"type": "string"}},
        ),
        _tool_def(
            "import_file",
            "以唯讀方式匯入使用者於本則訊息提供的檔案代號（如 file_1）至預測頁（prediction）或訓練頁（training）。",
            {
                "file_ref": {"type": "string"},
                "target": {"type": "string", "enum": ["prediction", "training"]},
            },
            ["file_ref", "target"],
        ),
        _tool_def("copy_test_row_to_manual", "將目前預覽的測試列複製到手動輸入模式。", {}),
        _tool_def("clear_prediction_inputs", "清空手動輸入模式下的所有表單欄位。", {}),
        _tool_def(
            "load_artificial_example",
            "載入內建 17 欄人工範例至目前模型（use_active_model=true）或展示模式。",
            {"use_active_model": {"type": "boolean"}},
        ),
        _tool_def(
            "toggle_shap_details",
            "展開（true）或收合（false）預測頁的逐欄 SHAP 細節。",
            {"expanded": {"type": "boolean"}},
            ["expanded"],
        ),
        _tool_def("inspect_selected_data", "對訓練頁已選取的開發資料執行契約與參照檔檢查。", {}),
        _tool_def("prepare_synthetic_training_data", "產生並選取本機人工合成驗收資料並切至訓練頁。", {}),
        _tool_def(
            "start_training",
            "發起訓練頁目前選取的 CatBoost 方案。若使用者指定 B、I1 或 K4，先用 read_app_state(section='training') 核對選取的方案，相異時請使用者切換。使用者確認後才啟動。",
            {"device": {"type": "string", "enum": ["gpu", "cpu"]}},
            ["device"],
        ),
        _tool_def("query_training_status", "查詢目前 K4 訓練任務狀態、折數進度與重用快取數。", {}),
        _tool_def("cancel_training", "發起取消執行中的 K4 訓練（會顯示原生確認卡）。", {}),
        _tool_def("list_models", "列出本機所有已驗收的 K4 模型清單、預設與試用狀態。", {}),
        _tool_def(
            "compare_models",
            "比較兩個已驗收模型的指標（可用精確名稱、latest、original_default、default、active）。",
            {"target": {"type": "string"}, "baseline": {"type": "string"}},
            ["target", "baseline"],
        ),
        _tool_def("trial_model", "試用指定的已驗收模型進行單筆預測（不覆寫原預設）。", {"model": {"type": "string"}}, ["model"]),
        _tool_def("end_trial", "結束試用並回復使用目前預設模型。", {}),
        _tool_def(
            "set_default_model",
            "發起將指定模型設為預設（會顯示原生確認卡，不可略過）。",
            {"model": {"type": "string"}},
            ["model"],
        ),
        _tool_def("restore_previous_default", "發起回復上一個預設模型（會顯示原生確認卡）。", {}),
        _tool_def("query_app_status", "查詢目前頁面、使用模型、載入檔案與訓練總覽狀態。", {}),
        _tool_def("check_system_health", "檢查本機 GPU 與系統環境狀態。", {}),
        _tool_def("get_local_datetime", "取得本機日期與時間。", {}),
        _tool_def("open_model_ranking", "在系統瀏覽器開啟本機模型排行頁面（127.0.0.1:8502）。", {}),
        _tool_def(
            "run_data_analysis",
            "在隔離沙箱對本輪指定的檔案代號（file_1…）或目前批次匯出結果（current_export）執行短 Python 統計／繪圖腳本。",
            {
                "inputs": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
                "code": {"type": "string"},
                "goal": {"type": "string"},
            },
            ["inputs", "code"],
        ),
        _tool_def(
            "navigate_test_file_picker",
            "在已開啟的 ESUR 測試檔選擇視窗內導覽。只提供 folder 或 child 其中一項。folder 切換至 Windows 標準資料夾，child 依使用者指定的名稱進入目前位置的一個子資料夾。只導覽，不選檔或匯入。",
            {
                "folder": {"type": "string", "enum": list(assistant.FILE_PICKER_FOLDERS)},
                "child": {"type": "string", "maxLength": 255},
            },
        ),
        # Generic Windows Computer Use tools (UIA-first, single-step)
        _tool_def(
            "cu_observe_window",
            "透過 Windows UI Automation 觀察目標視窗名稱、可視控制項清單（含暫時 id 如 c_1、name、type、enabled、rect）與 native_dialog_open 狀態。操作 ESUR 主視窗或其原生對話框時請傳入空物件 {}。",
            {"target": {"type": "string"}},
        ),
        _tool_def(
            "cu_click_control",
            "依最新 cu_observe_window 回傳的暫時 control_id（如 c_1）啟用或點擊該控制項（不可繞過受保護確認按鈕）。",
            {"control_id": {"type": "string"}},
            ["control_id"],
        ),
        _tool_def(
            "cu_type_text",
            "於指定暫時 control_id 的可編輯控制項輸入文字。",
            {
                "control_id": {"type": "string"},
                "text": {"type": "string"},
                "clear_first": {"type": "boolean"},
            },
            ["control_id", "text"],
        ),
        _tool_def(
            "cu_press_key",
            "對目前目標視窗送出白名單內的安全按鍵或快捷鍵（例如 enter、escape、tab、down、up、space、ctrl+c）。",
            {"keys": {"type": "string"}},
            ["keys"],
        ),
    ]
    if policy.vision_fallback_enabled:
        tools.extend(
            [
                _tool_def(
                    "cu_capture_screenshot",
                    "僅當 UIA 無法辨識目標控制項且已核准截圖傳送時，擷取目標視窗截圖並取得 capture_id。",
                    {"target": {"type": "string"}},
                ),
                _tool_def(
                    "cu_click_coord",
                    "依據最新 cu_capture_screenshot 的 capture_id 與截圖座標 (x, y) 點擊目標視窗（會驗證前景焦點與視窗位置）。",
                    {
                        "capture_id": {"type": "string"},
                        "x": {"type": "integer", "minimum": 0},
                        "y": {"type": "integer", "minimum": 0},
                    },
                    ["capture_id", "x", "y"],
                ),
            ]
        )
    return tools


def _iter_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_strings(val)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_strings(item)


def validate_school_outbound_payload(
    body_obj: dict[str, Any],
    *,
    policy: SchoolModelPolicy = DEFAULT_SCHOOL_POLICY,
    forbidden_strings: tuple[str, ...] = (),
) -> None:
    """Enforce approved data-transmission policy before ANY bytes leave the desktop app."""
    serialized = json.dumps(body_obj, ensure_ascii=False)
    key = iai.api_key()
    if key and key in serialized:
        raise ValueError("credential_leak_blocked")
    if not policy.vision_fallback_enabled and '"image_url"' in serialized:
        raise ValueError("screenshot_not_approved")
    for text in _iter_strings(body_obj.get("messages", [])):
        if _TRACEBACK_LEAK_RE.search(text):
            raise ValueError("traceback_leak_blocked")
        if not policy.allow_local_paths and _PATH_LEAK_RE.search(text):
            raise ValueError("local_path_leak_blocked")
        if not policy.allow_patient_identifiers:
            normalized = normalize("NFKC", text)
            if _PATIENT_ID_LEAK_RE.search(normalized) or _PATIENT_ID_TABLE_RE.search(normalized):
                raise ValueError("patient_identifier_leak_blocked")
        for token in forbidden_strings:
            if token and len(token) >= 3 and token in text:
                raise ValueError("forbidden_context_leak_blocked")


def build_school_turn_request(
    messages: list[dict[str, Any]],
    *,
    policy: SchoolModelPolicy = DEFAULT_SCHOOL_POLICY,
    allow_tools: bool = True,
    forbidden_strings: tuple[str, ...] = (),
) -> bytes:
    """Serialize an OpenAI-compatible NKUST iAI chat/tool-calling request after strict policy checks."""
    if not iai.MODEL_ALIAS.fullmatch(policy.model):
        raise ValueError(f"invalid_school_model:{policy.model}")
    body: dict[str, Any] = {
        "model": policy.model,
        "temperature": 0,
        "messages": messages,
    }
    if allow_tools:
        body["tools"] = build_school_tools(policy)
        body["tool_choice"] = "auto"
    else:
        body["tool_choice"] = "none"
    validate_school_outbound_payload(body, policy=policy, forbidden_strings=forbidden_strings)
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def build_public_chat_request(
    command_text: str,
    *,
    public_history: list[dict[str, str]],
    active_page: str = "",
    model: str = SCHOOL_MODEL,
    forbidden_strings: tuple[str, ...] = (),
) -> bytes:
    """Compatibility helper building a clean general-question request with zero case/local data."""
    _ = active_page
    policy = SchoolModelPolicy(model=model)
    messages: list[dict[str, Any]] = [{"role": "system", "content": SCHOOL_SYSTEM_PROMPT}]
    for item in public_history[-CLOUD_HISTORY_TURNS:]:
        if isinstance(item, dict) and item.get("user") and item.get("assistant"):
            messages.append({"role": "user", "content": str(item["user"])[:1000]})
            messages.append({"role": "assistant", "content": str(item["assistant"])[:1500]})
    messages.append({"role": "user", "content": command_text.strip()[:CLOUD_INPUT_LIMIT]})
    return build_school_turn_request(
        messages,
        policy=policy,
        allow_tools=False,
        forbidden_strings=forbidden_strings,
    )


def parse_school_chat_response(
    raw_body: bytes,
) -> tuple[tuple[ToolCallRequest, ...], list[dict[str, Any]], str, dict[str, Any], tuple[int | None, int | None, int | None]]:
    """Parse NKUST iAI OpenAI response supporting native tool_calls, JSON actions fallback, and Markdown text."""
    if len(raw_body) > CLOUD_BODY_LIMIT:
        raise ValueError("school_body_too_large")
    try:
        envelope = json.loads(raw_body.decode("utf-8"))
        choices = envelope["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError("missing_choices")
        message = choices[0]["message"]
        if not isinstance(message, dict):
            raise ValueError("invalid_message")
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError("invalid_school_envelope") from exc

    usage = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
    tokens = tuple(
        usage.get(k) if type(usage.get(k)) is int and usage.get(k) >= 0 else None
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
    )

    # 1. Native OpenAI tool_calls (preferred, verified supported on Furen-max!)
    raw_tool_calls = message.get("tool_calls")
    if isinstance(raw_tool_calls, list) and raw_tool_calls:
        parsed_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(raw_tool_calls[:6]):
            if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                raise ValueError("invalid_tool_call_item")
            fn = tc["function"]
            name = fn.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("missing_tool_name")
            call_id = str(tc.get("id") or f"call_{idx + 1}")
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, dict):
                parsed_calls.append(ToolCallRequest(call_id, name.strip(), dict(raw_args), json.dumps(raw_args, ensure_ascii=False)))
            elif isinstance(raw_args, str):
                text_args = raw_args.strip() or "{}"
                try:
                    loaded = json.loads(text_args)
                    if not isinstance(loaded, dict):
                        parsed_calls.append(ToolCallRequest(call_id, name.strip(), {}, text_args, "工具參數必須為 JSON 物件。"))
                    else:
                        parsed_calls.append(ToolCallRequest(call_id, name.strip(), loaded, text_args))
                except json.JSONDecodeError:
                    parsed_calls.append(ToolCallRequest(call_id, name.strip(), {}, text_args, "工具參數 JSON 格式無效。"))
            else:
                parsed_calls.append(ToolCallRequest(call_id, name.strip(), {}, str(raw_args), "工具參數型別無效。"))
        return tuple(parsed_calls), [], "", message, tokens

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("empty_school_content")

    candidate = content.strip()
    fence = _CODE_FENCE_RE.match(candidate)
    if fence:
        candidate = fence.group(1).strip()

    # 2. Structured JSON fallback ({"actions": [...], "reply": "..."})
    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and ("actions" in parsed or "reply" in parsed):
            raw_actions = parsed.get("actions", [])
            raw_reply = parsed.get("reply", "")
            if not isinstance(raw_actions, list) or len(raw_actions) > 6:
                raise ValueError("invalid_school_actions")
            if raw_reply is not None and not isinstance(raw_reply, str):
                raise ValueError("invalid_school_reply")
            actions: list[dict[str, Any]] = []
            for item in raw_actions:
                if (
                    not isinstance(item, dict)
                    or set(item) != {"action", "params"}
                    or not isinstance(item["action"], str)
                    or not isinstance(item["params"], dict)
                ):
                    raise ValueError("invalid_school_action_item")
                actions.append({"action": item["action"], "params": item["params"]})
            reply_text = (raw_reply or "").strip()
            if not actions and not reply_text:
                raise ValueError("empty_school_response")
            message_meta = dict(message)
            message_meta["_observe"] = bool(parsed.get("observe") is True)
            return (), actions, reply_text, message_meta, tokens

    # 3. Direct Markdown / prose answer
    return (), [], content.strip(), message, tokens


def parse_public_chat_response(raw_body: bytes) -> tuple[list[dict[str, Any]], str, tuple[int | None, int | None, int | None]]:
    """Backwards-compatible parser wrapper."""
    tool_calls, actions, reply, _msg, tokens = parse_school_chat_response(raw_body)
    if tool_calls:
        converted = [{"action": tc.name, "params": tc.arguments} for tc in tool_calls]
        return converted, "", tokens
    return actions, reply, tokens
