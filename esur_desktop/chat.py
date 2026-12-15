"""Resolve follow-up questions locally and answer from verified prediction facts."""

from dataclasses import dataclass
import re

from .contract import RAW_ORDER, field_label, parse_field, raw_group
from .diagnosis import describe_recorded_diagnosis
from .iai import FACTOR_NAMES, PLAIN_FACTOR_NAMES, render_analysis


GROUP_WORDS = {
    "diagnosis": ("診斷", "診斷碼"), "vitals": ("生命徵象", "血壓", "心跳", "脈搏", "血氧", "呼吸", "體溫"),
    "labs": ("檢驗", "抽血", "化驗"), "exams": ("影像", "掃描", "檢查", "x光"),
    "procedures": ("處置", "插管", "輸血"), "consult": ("會診",), "triage": ("基本", "年齡", "檢傷", "疼痛"),
    "interaction": ("組合", "交互", "診斷搭配"),
}
SUGGESTIONS = "可查這筆的欄位值、已填與缺失資料、主要推動因素、兩項比較、判定與門檻。"
COMMON_FIELDS = {"年齡": "hage_y", "年龄": "hage_y", "幾歲": "hage_y", "几岁": "hage_y",
                 "白血球": "LAB_WBC", "白血球數": "LAB_WBC", "血紅素": "LAB_HGB", "血小板": "LAB_PLATE",
                 "主診斷": "ER_hicd10_0", "疼痛分數": "TRI_hurt", "收縮壓": "VS_hbp1",
                 "舒張壓": "VS_lbp1", "心跳": "VS_pulse1", "第一筆脈搏": "VS_pulse1",
                 "血氧": "VS_spo21", "呼吸速率": "VS_breathe1", "體溫": "VS_temper1"}
VALUE_WORDS = ("多少", "幾歲", "几岁", "原始值", "實際值", "填了什麼", "填了多少", "數值", "讀值", "值呢")
EFFECT_WORDS = ("影響", "貢獻", "shap", "推高", "拉低", "抵銷", "推向", "作用")
RANK_WORDS = ("最大", "最小", "排序", "排名", "前幾", "前幾名", "前3", "前三", "最重要", "最強", "最明顯")
COMPARE_WORDS = ("比較", "差別", "差異", "差多少", "哪個", "哪一個", "誰比較", "誰影響", "哪項", "比重")
VOCABULARY = (
    ("shap", "SHAP 是這次預測中每個模型欄位相對於比較起點的貢獻。正值把結果推向陽性，負值推向陰性。"),
    ("log-odds", "log-odds 是模型內部可直接加總的尺度。比較起點與所有 SHAP 貢獻在這個尺度相加，再轉成 0 到 1 的模型分數。"),
    ("校準", "校準是核對模型分數與實際發生比例是否一致。這裡的分數用於與門檻比較，尚無法用它直接讀出手術機率。"),
    ("陽性", "陽性表示模型分數達到門檻，因此模型預測急診就診後 72 小時內手術的目標為真。"),
    ("陰性", "陰性表示模型分數低於門檻，因此模型預測急診就診後 72 小時內手術的目標為假。"),
    ("模型分數", "模型分數是 CatBoost 為這筆輸入產生的 0 到 1 數值。分數達到設定門檻時，程式判為陽性。"),
)


@dataclass(frozen=True)
class Question:
    topic: str
    groups: tuple[str, ...] = ()
    field: str = ""
    fields: tuple[str, ...] = ()
    detail: str = ""

    @property
    def can_send(self):
        return self.topic in ("group", "balance", "threshold", "baseline", "overview")


def _compact(message):
    return re.sub(r"\s+", "", message.casefold())


def _mentioned_fields(query, terms):
    aliases = {(field_label(name), name) for name in terms if name in RAW_ORDER}
    aliases.update((word, name) for word, name in COMMON_FIELDS.items() if name in terms)
    aliases.update((name, name) for name in terms)
    hits = []
    for word, name in aliases:
        token = _compact(word)
        boundary = r"(?<![a-z0-9_])" if token.isascii() else ""
        end = r"(?![a-z0-9_])" if token.isascii() else ""
        match = re.search(boundary + re.escape(token) + end, query)
        if match:
            hits.append((match.start(), match.end(), name))
    selected = []
    last_end = 0
    for start, end, name in sorted(hits, key=lambda hit: (hit[0], -hit[1], hit[2])):
        if start >= last_end:
            if name not in selected:
                selected.append(name)
            last_end = end
    return tuple(selected)


def interpret_question(message, explanation, previous=None):
    query = _compact(message)
    if any(word in query for word in ("如果", "假如", "若把", "拿掉", "移除", "少了", "改成", "翻轉", "會不會改判")):
        return Question("counterfactual")
    if not any(word in query for word in (*EFFECT_WORDS, *COMPARE_WORDS)) and any(word in query for word in (
            "診斷", "什麼病", "甚麼病", "哪種病", "什麼疾病", "甚麼疾病", "哪種疾病")):
        return Question("diagnosis_record", field="ER_hicd10_0")
    if any(word in query for word in ("什麼是", "是什麼", "代表什麼", "是甚麼", "代表甚麼", "什麼意思", "怎麼解讀")):
        for term, _ in VOCABULARY:
            if term in query:
                return Question("vocabulary", detail=term)
    if ("門檻" in query or "界線" in query
            or any(word in query for word in ("模型分數多少", "分數是多少", "分數多少", "分數差多少"))):
        return Question("threshold")
    if any(word in query for word in ("基準", "起點", "參考值")):
        return Question("baseline")
    terms = {term.feature: factor.name for factor in explanation.factors for term in factor.terms}
    fields = _mentioned_fields(query, terms)
    exact = fields[0] if fields else ""
    wants_value = any(word in query for word in VALUE_WORDS) and not any(word in query for word in EFFECT_WORDS)
    compares = any(word in query for word in COMPARE_WORDS)
    missing = any(word in query for word in ("缺失", "缺值", "沒填", "未填", "空白", "缺哪些", "缺多少", "漏填", "缺資料"))
    filled = any(word in query for word in ("已填", "有填", "有資料", "有哪些資料", "填了哪些", "輸入了哪些"))
    ranks = any(word in query for word in RANK_WORDS)
    feature_focus = any(word in query for word in ("特徵", "欄位", "變數", "單項", "個別", "項目"))
    if len(fields) > 1:
        named = fields[:4]
        if all(name in RAW_ORDER for name in named) and (missing or wants_value or not compares and not any(word in query for word in EFFECT_WORDS)):
            return Question("field_values", fields=named)
        return Question("field_comparison", fields=named)
    is_field_followup = previous and previous.field and any(word in query for word in ("它", "這項", "這個", "那個", "值呢"))
    if not exact and is_field_followup:
        exact = previous.field
    if exact:
        if (wants_value or missing or filled) and exact in RAW_ORDER:
            return Question("field_value", field=exact)
        if not fields and is_field_followup and not any(word in query for word in EFFECT_WORDS):
            return previous
        code = next((key for key, name in FACTOR_NAMES.items() if name == terms[exact]), "")
        return Question("field", (code,) if code else (), exact)
    # Prefer specific group names over overlapping words such as 診斷 or 檢查.
    matches = [code for code, words in GROUP_WORDS.items() if any(word in query for word in (*words, FACTOR_NAMES[code]))]
    if "interaction" in matches and any(word in query for word in ("診斷搭配", "診斷與紀錄", "診斷和紀錄")):
        matches = [code for code in matches if code != "diagnosis"]
    if missing or filled:
        return Question("coverage", tuple(matches), detail="missing" if missing else "filled")
    if ranks and (feature_focus or matches):
        sign = "down" if any(word in query for word in ("拉低", "負向", "往陰性")) else "up" if any(
            word in query for word in ("推高", "正向", "往陽性")) else "least" if "最小" in query else ""
        return Question("feature_rank", tuple(matches), detail=sign)
    if compares and len(matches) > 1:
        return Question("group_comparison", tuple(matches[:4]))
    if matches:
        return Question("group", tuple(matches[:3]))
    if any(word in query for word in ("抵銷", "反向", "反方向", "拉低", "推高", "正負", "推低")):
        return Question("balance")
    if any(word in query for word in ("主要", "最大", "主導", "最重要", "為什麼陽性", "為什麼陰性", "為何陽性", "為何陰性")):
        return Question("overview")
    if previous and any(word in query for word in ("它", "這項", "這個", "那個", "多少", "細節", "怎麼", "原因", "再說", "詳細")):
        return previous
    if any(word in query for word in ("結果", "這一筆", "預測", "整體", "說明", "分析", "重點", "為什麼", "為何")):
        return Question("overview")
    return Question("help")


def _effect(value):
    return "把判定往陽性一側推" if value > 0 else "把判定往陰性一側推" if value < 0 else "在這筆沒有淨影響"


def _raw_value(term):
    source = dict(term.sources).get(term.feature, "")
    return source.strip() if parse_field(term.feature, source).value is not None else None


def _value_description(term):
    value = _raw_value(term)
    if value is None:
        return "未填"
    return value + (" 歲" if term.feature == "hage_y" else "")


def _compare_contributions(entries):
    descriptions = "、".join(f"{label} {value:+.6g}" for label, value in entries)
    strongest = max(abs(value) for _, value in entries)
    leaders = "、".join(label for label, value in entries if abs(value) == strongest)
    conclusion = f"以影響大小比較，{leaders}並列最大。" if sum(
        abs(value) == strongest for _, value in entries) > 1 else f"以影響大小比較，{leaders}在這筆影響最大。"
    return f"這筆的貢獻為 {descriptions}（log-odds）。{conclusion}正值往陽性推，負值往陰性推。"


def reply_options(question, analysis, explanation):
    """Return two locally grounded ways to answer, plus permitted reference IDs."""
    verdict = "陽性" if analysis.positive else "陰性"
    if question.topic == "counterfactual":
        answer = "要知道刪除或修改欄位後是否改判，需要用修改後的資料重新預測。這次 SHAP 只說明原本這筆結果，還沒有修改後的預測可比較。"
        return answer, answer, ()
    if question.topic == "help":
        answer = "我還沒辨識到你要查的欄位或想比較的內容。" + SUGGESTIONS
        return answer, answer, ()
    if question.topic == "vocabulary":
        answer = dict(VOCABULARY)[question.detail]
        return answer, answer, ()
    if question.topic == "diagnosis_record":
        diagnosis = next((term for factor in explanation.factors for term in factor.terms if term.feature == question.field), None)
        answer = describe_recorded_diagnosis(_raw_value(diagnosis) if diagnosis else None)
        return answer, answer, ()
    if question.topic in ("coverage", "field_values", "field_comparison", "feature_rank", "group_comparison"):
        terms = {term.feature: term for factor in explanation.factors for term in factor.terms}
        if question.topic == "coverage":
            groups = {FACTOR_NAMES[code] for code in question.groups}
            fields = [name for name in RAW_ORDER if name in terms and (not groups or raw_group(name) in groups)]
            selected = [name for name in fields if (_raw_value(terms[name]) is None) == (question.detail == "missing")]
            status = "未填" if question.detail == "missing" else "已填"
            shown = "、".join(field_label(name) for name in selected[:8])
            answer = f"這筆共查到 {len(fields)} 個相關欄位，其中 {len(selected)} 個{status}。"
            if shown:
                answer += f"{status}欄位：{shown}" + ("等。" if len(selected) > 8 else "。")
        elif question.topic == "field_values":
            values = "、".join(f"{field_label(name)}＝{_value_description(terms[name])}" for name in question.fields)
            answer = f"目前這筆的欄位值：{values}。"
        elif question.topic == "field_comparison":
            answer = _compare_contributions([(field_label(name), terms[name].value) for name in question.fields])
        elif question.topic == "group_comparison":
            entries = [(PLAIN_FACTOR_NAMES[code], value) for code, value in analysis.groups if code in question.groups]
            answer = _compare_contributions(entries) if len(entries) > 1 else "這筆資料中找不到兩個可比較的群組。"
        else:
            groups = {FACTOR_NAMES[code] for code in question.groups}
            candidates = [term for factor in explanation.factors if not groups or factor.name in groups for term in factor.terms]
            signs = {"up": lambda value: value > 0, "down": lambda value: value < 0, "least": lambda value: True}
            include = signs.get(question.detail, bool)
            ordered = sorted((term for term in candidates if include(term.value)),
                             key=lambda term: abs(term.value), reverse=question.detail != "least")
            listings = "、".join(f"{field_label(term.feature)} {term.value:+.6g}" for term in ordered[:3])
            order = "由小到大" if question.detail == "least" else "由大到小"
            answer = f"按貢獻絕對值{order}排列，這筆的前 {min(len(ordered), 3)} 項是 {listings}（log-odds）。" if listings else (
                "這筆沒有符合所問方向的欄位貢獻。")
        return answer, answer, ()
    if question.topic == "threshold":
        margin = analysis.margin
        distance = "剛好等於門檻" if margin == 0 else f"{'超過' if margin > 0 else '低於'}門檻 {abs(margin):.6g}"
        answer = f"這筆的模型分數{distance}，所以判為{verdict}。"
        return answer, answer + f"分數是 {analysis.score:.10g}，判陽性的門檻是 {analysis.threshold:.10g}，達到就判陽性。", ()
    if question.topic == "baseline":
        start = "陽性" if analysis.reference_score >= analysis.threshold else "陰性"
        direction = "陽性" if analysis.net > 0 else "陰性"
        movement = f"各組影響合起來，結果往{direction}方向移動。" if analysis.net else "各組影響合起來沒有改變這個起點。"
        answer = f"模型用來比較的起點在{start}側。{movement}"
        return answer, answer + f"比較起點換算的模型分數是 {analysis.reference_score:.8g}，最終判為{verdict}。", ()
    if question.topic in ("field", "field_value"):
        term = next(term for factor in explanation.factors for term in factor.terms if term.feature == question.field)
        if question.topic == "field_value":
            name = field_label(term.feature)
            value = _value_description(term)
            if value == "未填":
                answer = f"目前這筆的{name}未填。"
            else:
                answer = f"目前這筆的{name}是 {value}。"
            return answer, answer, ()
        inputs = "、".join(f"{field_label(name)}＝{value or '未填'}" for name, value in term.sources[:3])
        extra = "等來源欄位" if len(term.sources) > 3 else ""
        answer = f"{field_label(term.feature)}這筆{_effect(term.value)}。"
        return answer, answer + f"來源資料為{inputs}{extra}。這個欄位的 SHAP 貢獻是 {term.value:+.6g}（log-odds）。", ()
    if question.topic == "group":
        groups = dict(analysis.groups)
        selected = tuple(code for code in question.groups if code in groups)
        if not selected:
            answer = "這筆結果沒有找到所問的群組。可以在 SHAP 圖中確認可追問的群組名稱。"
            return answer, answer, ()
        answer = "".join(f"{PLAIN_FACTOR_NAMES[code]}整體{_effect(groups[code])}。" for code in selected)
        contributions = "、".join(f"{PLAIN_FACTOR_NAMES[code]} {groups[code]:+.6g}" for code in selected)
        selected_names = {FACTOR_NAMES[code] for code in selected}
        strongest = max((term for factor in explanation.factors if factor.name in selected_names
                         for term in factor.terms if term.value), key=lambda term: abs(term.value), default=None)
        example = f"其中影響最明顯的模型欄位是 {field_label(strongest.feature)}，它在這筆{_effect(strongest.value)}。" if strongest else ""
        return answer, answer + example + f"各組的 SHAP 淨貢獻是 {contributions}（log-odds）。", selected
    if question.topic == "balance":
        groups = dict(analysis.groups)
        up = max((item for item in groups.items() if item[1] > 0), key=lambda item: item[1], default=None)
        down = min((item for item in groups.items() if item[1] < 0), key=lambda item: item[1], default=None)
        selected = tuple(item[0] for item in (up, down) if item)
        if not selected:
            answer = "這筆資料沒有任何群組推動判定。"
            return answer, answer, ()
        answer = "".join(f"{PLAIN_FACTOR_NAMES[code]}是這筆最明顯{_effect(groups[code])}的資料群組。" for code in selected)
        overall = f"合起來仍往{'陽性' if analysis.net > 0 else '陰性'}方向推。" if analysis.net else "合起來剛好抵銷。"
        return answer, answer + overall + f"最終判為{verdict}。", selected
    answer = render_analysis(analysis)
    return answer, render_analysis(analysis, "model_first"), tuple(factor.code for factor in analysis.factors)
