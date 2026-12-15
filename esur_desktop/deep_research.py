"""Read-only comparison and exploration drafts for the desktop assistant."""

from copy import deepcopy
import math
import secrets

from esur_desktop import auto_explore
from esur_desktop.generic_data_tools import ToolOperationError


_SCORES = {
    "F1": "f1", "AP": "ap", "ROC-AUC": "roc_auc", "Precision": "precision", "Recall": "recall",
    "TP": "tp", "FP": "fp", "FN": "fn", "TN": "tn", "rows": "rows", "positives": "positives",
}
_PHASES = frozenset(("idle", "running", "pausing", "paused", "complete", "failed"))
_ERROR_CHANGES = {"救回漏判": "rescued_positive", "新增漏判": "added_fn", "修正誤報": "corrected_fp", "新增誤報": "added_fp"}


def _numbers(values, keys):
    return {
        key: values[key] for key in keys
        if type(values.get(key)) in (int, float) and math.isfinite(values[key])
    }


def _metric(value):
    return "—" if value is None else f"{value:.5f}"


def _markdown_cell(value):
    return str(value).replace("|", "／").replace("\n", " ").replace("\r", " ")


class ResearchWorkspace:
    def __init__(self, load_catalog, load_explore_info):
        self.load_catalog = load_catalog
        self.load_explore_info = load_explore_info
        self.comparisons = {}
        self.comparison_sources = {}
        self.drafts = {}
        self.exploration = {}

    def find_models(self, query, seed, scope):
        catalog = self.load_catalog()
        if seed not in catalog["seeds"] or scope not in catalog["cohorts"]:
            raise ToolOperationError("INVALID_COMPARISON_SCOPE", "請選擇模型總覽已有的同一分折與族群。")
        matches = [
            row for row in catalog["rows"]
            if row["seed"] == seed and scope in row["scores"] and query.casefold().strip() in row["name"].casefold()
        ]
        matches.sort(key=lambda row: (-(row["scores"][scope].get("F1") or 0), row["name"]))
        return {
            "ok": True, "seed": seed, "scope": scope, "match_count": len(matches),
            "research_models": [self._model(row, scope) for row in matches[:12]],
        }

    @staticmethod
    def _model(row, scope):
        return {
            "name": row["name"], "family": row["family"], "evidence": row["evidence"],
            "scores": {_SCORES[key]: value for key, value in _numbers(row["scores"][scope], _SCORES).items()},
        }

    def compare(self, target, baseline, seed, scope):
        catalog = self.load_catalog()
        if seed not in catalog["seeds"] or scope not in catalog["cohorts"]:
            raise ToolOperationError("INVALID_COMPARISON_SCOPE", "請選擇模型總覽已有的同一分折與族群。")
        eligible = [r for r in catalog["rows"] if r["seed"] == seed and scope in r["scores"]]

        def resolve(name):
            normalized = name.strip().casefold()
            exact = [r for r in eligible if r["name"].casefold() == normalized]
            matches = exact or [r for r in eligible if r["name"].split("｜", 1)[0].casefold() == normalized]
            if len(matches) != 1:
                raise ToolOperationError("MODEL_NOT_UNIQUE", "請先查詢此分折與族群上可用的完整模型名稱。")
            return matches[0]

        target_row, baseline_row = resolve(target), resolve(baseline)
        left, right = self._model(target_row, scope), self._model(baseline_row, scope)
        if left["name"] == right["name"]:
            raise ToolOperationError("SAME_COMPARISON_MODEL", "請選兩個不同方案。")
        ls, rs = left["scores"], right["scores"]
        if any(key not in ls or key not in rs or ls[key] != rs[key] for key in ("rows", "positives")):
            raise ToolOperationError("INCOMPATIBLE_COMPARISON", "兩方案的樣本數或陽性數不一致，無法計算差值。")

        deltas = {key: ls[key] - rs[key] for key in _SCORES.values() if key in ls and key in rs and key not in ("rows", "positives")}
        paired = None
        # The existing catalog's pair records describe the primary development split.
        if seed == auto_explore.PRIMARY_SEED and "f1" in deltas:
            for pair in catalog["pairs"]:
                if pair["scope"].casefold() != scope.casefold():
                    continue
                ordering = (pair["name"], pair["baseline"])
                counts = _numbers(pair["errorChanges"], _ERROR_CHANGES)
                if ordering == (left["name"], right["name"]) and math.isclose(pair["delta"], deltas["f1"], abs_tol=1e-8):
                    paired = {"ci_low": pair["lower"], "ci_high": pair["upper"],
                              **{_ERROR_CHANGES[k]: v for k, v in counts.items()}}
                elif ordering == (right["name"], left["name"]) and math.isclose(-pair["delta"], deltas["f1"], abs_tol=1e-8):
                    swapped = dict(zip(_ERROR_CHANGES, ("added_fn", "rescued_positive", "added_fp", "corrected_fp"), strict=True))
                    paired = {"ci_low": -pair["upper"], "ci_high": -pair["lower"],
                              **{swapped[k]: v for k, v in counts.items()}}
                if paired is not None:
                    break
        ref = f"comparison_{secrets.token_hex(6)}"
        result = {
            "ok": True, "comparison_ref": ref, "seed": seed, "scope": scope,
            "candidate": left, "baseline_model": right, "deltas": deltas, "paired": paired,
            "evidence_level": "reported_pair" if paired else "aggregate_only",
        }
        self.comparisons[ref] = result
        self.comparison_sources[ref] = (target_row.get("source"), baseline_row.get("source"))
        return result

    def draft(self, comparison_ref, goal, max_rounds, max_minutes, max_cloud_requests, model):
        comparison = self.comparisons.get(comparison_ref)
        if comparison is None or comparison["seed"] != auto_explore.PRIMARY_SEED:
            raise ToolOperationError("COMPARISON_NOT_PRIMARY", "請先建立主分折 20260914 上的可比模型比較。")
        for value, limit in ((max_rounds, 50), (max_minutes, 2880), (max_cloud_requests, 200)):
            if type(value) is not int or not 1 <= value <= limit:
                raise ToolOperationError("INVALID_EXPLORATION_BUDGET", "探索預算超出既有工作者的允許範圍。")
        manifest = self.load_explore_info()
        if not manifest["ready"] or manifest.get("retrainingBudget") != 0 or manifest.get("formalTestExcluded") is not True:
            raise ToolOperationError("EXPLORATION_CACHE_UNAVAILABLE", "既有 R1 快取尚未就緒。")
        try:
            validated = auto_explore.validate_structured_goal(
                goal, allowed_scopes=frozenset(scope["id"] for scope in manifest["scopes"]),
            )
        except auto_explore.ExploreError:
            raise ToolOperationError("INVALID_STRUCTURED_GOAL", "請依據可用族群調整結構化探索目標。") from None
        if ("all" in validated["keep_r1_branches"]
                or validated["target_scope"] in validated["keep_r1_branches"]):
            raise ToolOperationError("EXPLORATION_SCOPE_UNCHANGED", "探索目標不可同時鎖定為沿用 R1。")

        draft_ref = f"draft_{secrets.token_hex(6)}"
        draft = {
            "draftRef": draft_ref, "comparisonRef": comparison_ref, "expectedJobId": self.exploration.get("job_id", ""),
            "request": {
                "baseline": "R1", "structuredGoal": validated, "model": model,
                "localNote": f"助手草案 {draft_ref}，依據 {comparison_ref}。",
                "maxRounds": max_rounds, "maxMinutes": max_minutes, "maxCloudRequests": max_cloud_requests,
                "maxConsecutiveFailures": min(2, max_cloud_requests), "autoRecover": False, "maxAutoRecoveries": 0,
            },
        }
        self.drafts[draft_ref] = draft
        return draft

    def status(self, snapshot):
        # Main-process state is authoritative. Project only fixed status fields and aggregate results.
        value = snapshot if isinstance(snapshot, dict) else {}
        phase = value.get("phase", "idle")
        job_id = value.get("id", "")
        if phase not in _PHASES or not isinstance(job_id, str):
            phase, job_id = "idle", ""
        rounds = []
        for row in value.get("rounds", []):
            if row.get("status") != "executed":
                continue
            overall = ((row.get("metrics") or {}).get("pooled") or {}).get("all") or {}
            rounds.append({**_numbers(row, ("round",)), **_numbers(overall, _SCORES.values())})
        self.exploration = {
            "job_id": job_id, "phase": phase, "seed": value.get("seed", "") if job_id else "",
            "resumable": bool(job_id and value.get("resumable")),
            "used": _numbers(value.get("budgetUsed") or {}, ("roundsExecuted", "cloudRequestsUsed", "elapsedSeconds")),
            "budget": _numbers(value, ("maxRounds", "maxCloudRequests", "maxMinutes")),
            "exploration_results": rounds,
        }
        return deepcopy(self.exploration)

    def report(self, comparison_ref, draft_ref, include_exploration):
        draft = self.drafts.get(draft_ref) if draft_ref else None
        if draft_ref and draft is None:
            raise ToolOperationError("DRAFT_NOT_FOUND", "找不到這份探索草案。")
        if draft and comparison_ref and draft["comparisonRef"] != comparison_ref:
            raise ToolOperationError("DRAFT_COMPARISON_MISMATCH", "指定的比較與草案引用的來源不同。")
        comparison_ref = comparison_ref or (draft["comparisonRef"] if draft else "")
        comparison = self.comparisons.get(comparison_ref) if comparison_ref else None
        if comparison_ref and comparison is None:
            raise ToolOperationError("COMPARISON_NOT_FOUND", "找不到這份模型比較。")
        state = self.exploration if include_exploration else {}
        if not comparison and not state.get("job_id"):
            raise ToolOperationError("REPORT_NO_EVIDENCE", "請先指定模型比較、探索草案或有紀錄的探索任務。")

        lines = ["# 模型比較與探索報告"]
        if comparison:
            lines.extend([
                "## 模型比較", f"- 比較代號 {comparison_ref}",
                f'- 分折 {comparison["seed"]} · 族群 {comparison["scope"]}',
                "| 方案 | F1 | AP | Precision | Recall | FP | FN |",
                "|---|---|---|---|---|---|---|",
            ])
            for role in ("candidate", "baseline_model"):
                row = comparison[role]
                scores = row["scores"]
                metrics = [_metric(scores.get(key)) for key in ("f1", "ap", "precision", "recall")]
                cells = [_markdown_cell(row["name"]), *metrics, scores.get("fp", "—"), scores.get("fn", "—")]
                lines.append("| " + " | ".join(map(str, cells)) + " |")
            d = comparison["deltas"]
            lines.append(f'- 候選減基準 · ΔF1 {_metric(d.get("f1"))} · ΔFP {d.get("fp", "—")} · ΔFN {d.get("fn", "—")}')
            if comparison["paired"]:
                p = comparison["paired"]
                lines.append(f'- 已保存的配對 95% CI [{_metric(p["ci_low"])}, {_metric(p["ci_high"])}]')
                for label, key in _ERROR_CHANGES.items():
                    if key in p:
                        lines.append(f"- {label} {p[key]} 筆")
            else:
                lines.append("- 此比較僅有群組彙總，無法從誤報或漏判淨差推算個案互補。")
            for label, source in zip(("候選資料來源", "基準資料來源"), self.comparison_sources[comparison_ref], strict=True):
                if source:
                    lines.append(f"- {label} {_markdown_cell(source)}")
        if draft:
            r = draft["request"]
            g = r["structuredGoal"]
            lines.extend([
                "## 探索草案",
                f'- {draft_ref} · R1 · 分折 {auto_explore.PRIMARY_SEED} · 只用既有快取',
                f'- {g["target_scope"]} · {g["primary_metric"]}／{g["secondary_metric"]} · {g["direction"]}',
                f'- 上限 {r["maxRounds"]} 輪、{r["maxMinutes"]} 分鐘、{r["maxCloudRequests"]} 次規劃請求',
                "- 草案本身沒有執行成績。",
            ])
            for key, value in g["constraints"].items():
                if value is not None:
                    lines.append(f"- {key} · {value}")
        if state.get("job_id"):
            lines.extend([
                "## 目前探索任務的狀態快照",
                f'- {state["job_id"]} · {state["phase"]} · {state["seed"]}',
                "- 此段是目前工作者紀錄，與上方草案分開呈現。外折結果只供探索。",
            ])
            for row in state["exploration_results"]:
                lines.append(f'- 第 {row.get("round", "—")} 輪 · F1 {_metric(row.get("f1"))} · FP {row.get("fp", "—")} · FN {row.get("fn", "—")}')
        return "\n".join(lines) + "\n"
