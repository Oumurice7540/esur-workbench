"""Build and validate the minimal factor summary exchanged with NKUST IAI."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re

from surgery_risk.prediction import sigmoid

from .inference import classify, score_matches


MODEL = "Furen-max"
CATALOG_URL = "https://www.iai.nkust.edu.tw/portal/backend/usage/models"
KNOWN_MODELS = (MODEL, "Furen-large", "Furen-std", "Furen-coder", "Furen-omni", "Nkust")
MODEL_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
ENDPOINT = "https://www.iai.nkust.edu.tw/aihub/v1/chat/completions"
KEY_VARIABLE = "NKUST_IAI_API_KEY"
BODY_LIMIT = 64 * 1024
FACTOR_NAMES = {
    "diagnosis": "診斷資訊",
    "vitals": "生命徵象",
    "labs": "檢驗結果",
    "exams": "影像與檢查",
    "procedures": "處置紀錄",
    "consult": "會診紀錄",
    "triage": "基本與檢傷",
    "interaction": "診斷與紀錄交互作用",
}
FACTOR_IDS = {name: code for code, name in FACTOR_NAMES.items()}
PLAIN_FACTOR_NAMES = {**FACTOR_NAMES, "interaction": "診斷搭配就診紀錄的組合", "vitals": "生命徵象紀錄"}
DIRECTIONS = {"up": "推高", "down": "拉低"}
STYLE_CHOICES = ("direct", "model_first")
SYSTEM_MESSAGE = (
    "為人工案例選擇白話結果分析的順序。分析應回答哪些資料主導結果、哪些資料在抵銷、"
    "以及合起來為什麼得到這個判定。程式用已核對的因素和判定組成 2 至 4 句繁體中文，"
    "計算細節另列。direct 先說這筆資料的影響，model_first 先說模型用來比較的起點。"
    "不要推測拿掉資訊會改判，不要加入臨床因果、醫療建議或機率變化。"
    "只回傳一個 JSON 物件，鍵為 style 和 factors。style 只能是 direct 或 model_first。"
    "factors 必須逐項複製輸入的 id 和 direction，保持順序，省略 name。不要加其他鍵、Markdown 或自由文字。"
)


@dataclass(frozen=True)
class SummaryFactor:
    code: str
    direction: str


@dataclass(frozen=True)
class ResultAnalysis:
    score: float
    threshold: float
    margin: float
    positive: bool
    reference: float
    reference_score: float
    net: float
    groups: tuple[tuple[str, float], ...]
    factors: tuple[SummaryFactor, ...]
    remainder: float


@dataclass(frozen=True)
class AiExplanation:
    text: str
    factors: tuple[SummaryFactor, ...]
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


def api_key():
    if os.environ.get("ESUR_WORKBENCH_OFFLINE") == "1":
        return ""
    return os.environ.get(KEY_VARIABLE, "").strip()


def load_startup_key(local_app_data):
    """Load a user's configured key file into this process if needed."""
    if os.environ.get("ESUR_WORKBENCH_OFFLINE") == "1" or api_key() or not local_app_data:
        return
    pointer = Path(local_app_data) / "SurgeryRiskPredictor" / "esur-desktop-iai-key-file.txt"
    try:
        with pointer.open(encoding="utf-8-sig") as source:
            path = Path(source.read(4096).strip())
        if not path.is_absolute() or not path.is_file():
            return
        with path.open(encoding="utf-8-sig") as source:
            key = source.read(4097).strip()
    except (OSError, UnicodeError, ValueError):
        return
    if 0 < len(key) <= 4096 and all(33 <= ord(char) <= 126 for char in key):
        os.environ[KEY_VARIABLE] = key


def analyze_result(prediction, explanation):
    groups = tuple((FACTOR_IDS[factor.name], float(factor.value)) for factor in explanation.factors)
    net = math.fsum(value for _, value in groups)
    reference = explanation.reference
    score, threshold = prediction.score, prediction.provenance.threshold
    if (len(dict(groups)) != len(groups) or not score_matches(net, explanation.total)
            or not score_matches(reference + net, prediction.raw_score)
            or not score_matches(sigmoid(reference + net), score)
            or classify(score, threshold) != prediction.positive):
        raise ValueError("inconsistent SHAP analysis")
    ranked = sorted((item for item in groups if item[1]), key=lambda item: -abs(item[1]))
    selected = []
    if ranked:
        sign_up = (net if net else ranked[0][1]) > 0
        primary = [item for item in ranked if (item[1] > 0) == sign_up]
        opposing = [item for item in ranked if (item[1] > 0) != sign_up]
        selected = primary[:2]
        if opposing and abs(opposing[0][1]) >= 0.1 * math.fsum(abs(value) for _, value in groups):
            selected += opposing[:1]
    factors = tuple(SummaryFactor(code, "up" if value > 0 else "down") for code, value in selected)
    remaining = math.fsum(value for code, value in groups if code not in dict(selected))
    return ResultAnalysis(score, threshold, score - threshold, prediction.positive, reference, sigmoid(reference),
                          net, groups, factors, remaining)


def parse_model_catalog(body):
    entries = json.loads(body)
    if not isinstance(entries, list):
        raise ValueError("invalid model catalog")
    aliases = {
        item["name"] for item in entries
        if isinstance(item, dict) and item.get("type") == "大型語言模型 (LLM)"
        and isinstance(item.get("name"), str) and MODEL_ALIAS.fullmatch(item["name"])
    }
    if not aliases:
        raise ValueError("model catalog has no LLM aliases")
    return tuple(sorted(aliases, key=lambda alias: (alias != MODEL, alias.casefold(), alias)))


def request_body(analysis, model=MODEL, *, limited=False, followup=None):
    if not MODEL_ALIAS.fullmatch(model):
        raise ValueError("invalid model alias")
    summary = {
        "score": analysis.score, "threshold": analysis.threshold, "score_minus_threshold": analysis.margin,
        "classification": "陽性" if analysis.positive else "陰性",
        "shap_reference": analysis.reference, "reference_model_score": analysis.reference_score,
        "reference_meets_threshold": analysis.reference_score >= analysis.threshold,
        "shap_scale": "log-odds", "net_contribution": analysis.net, "remaining_contribution": analysis.remainder,
        "positive_contribution": math.fsum(value for _, value in analysis.groups if value > 0),
        "negative_contribution": math.fsum(value for _, value in analysis.groups if value < 0),
        "groups": [{"id": code, "name": FACTOR_NAMES[code], "contribution": value} for code, value in analysis.groups],
        "factors": [{"id": factor.code, "name": FACTOR_NAMES[factor.code], "direction": DIRECTIONS[factor.direction]}
                    for factor in analysis.factors],
    }
    if limited:
        # Share group direction and relative order only for a formal case.
        summary = {
            "classification": summary["classification"],
            "reference_meets_threshold": summary["reference_meets_threshold"],
            "net_direction": "up" if analysis.net > 0 else "down" if analysis.net < 0 else "flat",
            "groups": [{"id": code, "name": FACTOR_NAMES[code],
                        "direction": "up" if value > 0 else "down" if value < 0 else "flat"}
                       for code, value in sorted(analysis.groups, key=lambda pair: -abs(pair[1]))],
            "factors": summary["factors"],
        }
    prompt = SYSTEM_MESSAGE
    if followup is not None:
        topic, references = followup
        summary["followup"] = {"topic": topic, "references": list(references)}
        prompt = (
            "協助回答 ESUR 使用者的追問。程式已將問題轉成 topic：group 群組方向、balance 抵銷、"
            "threshold 與門檻的距離、baseline 比較起點、overview 判定重點。"
            "選擇 plain（只回答重點）或 detail（重點及驗證過的數值或判定依據），程式會用本機資料組句。"
            "僅回傳 JSON 物件，鍵為 style 和 references。style 只能是 plain 或 detail。"
            "references 須逐項複製 followup.references 並保留順序。不要回傳文字、Markdown 或其他鍵。"
        )
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(summary, ensure_ascii=False)}]
    return json.dumps({"model": model, "messages": messages}, ensure_ascii=False).encode("utf-8")


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return result


def render_analysis(analysis, style="direct"):
    a = analysis
    start_positive = a.reference_score >= a.threshold
    start = "陽性" if start_positive else "陰性"
    final = "陽性" if a.positive else "陰性"
    baseline = f"模型用來比較的起點原本就在{start}一側。"
    factors = []
    if a.factors:
        key = a.factors[0].direction
        main = "、".join(PLAIN_FACTOR_NAMES[factor.code] for factor in a.factors if factor.direction == key)
        counter = [PLAIN_FACTOR_NAMES[factor.code] for factor in a.factors if factor.direction != key]
        direction = "陽性" if key == "up" else "陰性"
        sentence = f"這筆資料中，{main}最明顯地把結果往{direction}方向推"
        if counter:
            sentence += f"，{counter[0]}則抵銷了部分影響"
        factors.append(sentence + "。")
    if a.net == 0:
        balance = "這筆資料的正反影響合起來互相抵銷" if a.factors else "這筆資料的各組資訊都沒有推動結果"
    else:
        movement = "陽性" if a.net > 0 else "陰性"
        balance = f"把所有影響合起來，結果整體往{movement}方向移動"
    if a.margin == 0:
        verdict = "最後剛好達到判陽性的界線，所以判為陽性"
    elif start_positive == a.positive:
        verdict = f"最後仍在{final}一側，所以判為{final}"
    else:
        verdict = f"整體影響足以讓結果從{start}側移到{final}側，所以判為{final}"
    result = f"{balance}，{verdict}。"
    parts = [baseline, *factors] if style == "model_first" else [*factors, baseline]
    return "".join([*parts, result])


def analysis_details(analysis):
    return (f"SHAP 比較基準換算成模型分數 {analysis.reference_score:.10g}。"
            f"分數減門檻 {analysis.margin:+.6g}（模型分數尺度）。"
            f"白話說明未點名的群組合計 {analysis.remainder:+.6g}（log-odds）。")


def _token_count(usage, key):
    value = usage.get(key)
    return value if type(value) is int and value >= 0 else None


def _response_content(body):
    try:
        if len(body) > BODY_LIMIT:
            raise ValueError
        response = json.loads(body, object_pairs_hook=_unique_keys)
        choices = response["choices"]
        if not isinstance(choices, list) or len(choices) != 1 or choices[0].get("finish_reason", "stop") != "stop":
            raise ValueError
        content = choices[0]["message"]["content"]
        if not isinstance(content, str) or len(content) > 4096:
            raise ValueError
        selected = json.loads(content, object_pairs_hook=_unique_keys)
        if not isinstance(selected, dict):
            raise ValueError
        usage = response.get("usage")
        if not isinstance(usage, dict):
            usage = {}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise ValueError("invalid IAI explanation response") from None
    counts = tuple(_token_count(usage, key) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    return selected, counts


def parse_response(body, analysis, *, answers=None):
    """Check the returned template and exact factor references before composing text."""
    selected, counts = _response_content(body)
    if answers is not None:
        plain, detail, references = answers
        style = selected.get("style")
        if (set(selected) != {"style", "references"} or style not in ("plain", "detail")
                or selected["references"] != list(references)):
            raise ValueError("invalid IAI follow-up response")
        return AiExplanation(detail if style == "detail" else plain, (), *counts)
    factors = analysis.factors
    style = selected.get("style")
    expected = [{"id": factor.code, "direction": DIRECTIONS[factor.direction]} for factor in factors]
    if set(selected) != {"style", "factors"} or style not in STYLE_CHOICES or selected["factors"] != expected:
        raise ValueError("invalid IAI explanation response")
    return AiExplanation(render_analysis(analysis, style), factors, *counts)


COMMAND_SYSTEM_MESSAGE = (
    "你是 ESUR 桌面程式的結構化操作指令解析器。只能把使用者的繁體中文指令對應到有限的安全操作清單，"
    "禁止輸出任何系統命令、程式碼、網址、檔案路徑或清單外的動作。"
    "可用 action："
    "switch_page(page: predict|train|models)、"
    "inspect_selected_data()、"
    "start_training(device: gpu|cpu)、"
    "query_training_status()、"
    "cancel_training()、"
    "list_models()、"
    "compare_models(target, baseline)、"
    "trial_model(model)、"
    "end_trial()、"
    "set_default_model(model)、"
    "load_artificial_example(use_active_model: true|false)、"
    "run_prediction()、"
    "explain_current_result(question)、"
    "open_model_ranking()。"
    "只回傳一個 JSON 物件，鍵為 actions（長度 1 至 6 的陣列）。"
    "陣列每項只能有 action（字串）與 params（物件）。若無法對應任何安全操作，回傳 {\"actions\": []}。"
    "不要加其他鍵、Markdown 或自由文字。"
)


def command_request_body(command_text: str, safe_context: dict, model: str = MODEL) -> bytes:
    if not MODEL_ALIAS.fullmatch(model):
        raise ValueError("invalid model alias")
    payload = {
        "command": command_text.strip()[:300],
        "allowed_pages": ["predict", "train", "models"],
        "available_models": list(safe_context.get("available_models", []))[:20],
        "training_active": bool(safe_context.get("training_active", False)),
        "has_prediction": bool(safe_context.get("has_prediction", False)),
    }
    messages = [
        {"role": "system", "content": COMMAND_SYSTEM_MESSAGE},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    return json.dumps({"model": model, "messages": messages}, ensure_ascii=False).encode("utf-8")


def parse_command_response(body: bytes) -> tuple[list[dict], tuple[int | None, int | None, int | None]]:
    selected, counts = _response_content(body)
    if set(selected) != {"actions"} or not isinstance(selected["actions"], list) or len(selected["actions"]) > 6:
        raise ValueError("invalid IAI command response")
    actions: list[dict] = []
    for item in selected["actions"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"action", "params"}
            or not isinstance(item["action"], str)
            or not isinstance(item["params"], dict)
        ):
            raise ValueError("invalid IAI command response")
        actions.append({"action": item["action"], "params": item["params"]})
    return actions, counts
