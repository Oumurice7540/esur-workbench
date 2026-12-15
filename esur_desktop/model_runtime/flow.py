"""Validated, portable decision graphs. Only built-in leaf adapters may execute."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd

from .revision import verified
from .base import ModelAdapter, ModelRuntimeError, PredictionCancelledError
from .loader import build_adapter_for_bundle
from .result import BatchPredictionOutcome, StageDecision, UnifiedPrediction, PredictionExplanation
from .schema import (INTERFACE_VERSION, EnvironmentReport, EnvironmentStatus, ModelCapabilities,
                     ModelMetadata, ModelSource, ModelStatus, RuntimeRequirement, ValidationReport)
from .validation import (align_dataframe_to_schema, detect_bundle_format, read_json_object,
                         sha256_file, validate_unified_manifest, validate_against_schema)

ENGINE = "visual_flow_v1"
LABEL = {"input": "輸入資料", "model": "模型", "blend": "加權融合", "vote": "投票",
         "threshold": "分類門檻", "switch": "條件分流", "rescue": "陰性救援", "output": "最終輸出"}
ARITY = dict(input=0, model=1, blend=2, vote=2, threshold=1, switch=2, rescue=2, output=1)


def require(ok, message):
    if not ok:
        raise ModelRuntimeError(message)


def bounded(value):
    return type(value) in (float, int) and 0 <= value <= 1


def _member_contract(child):
    require(not isinstance(child, FlowAdapter), "目前不支援巢狀流程。")
    report = child.validate_bundle()
    require(report.valid, "子模型驗證失敗：" + "、".join(report.errors))
    # Only the same validated revision can reuse metadata. The entry lives
    # with the adapter, never with a global model ID or an editable graph.
    cached = getattr(child, "_flow_contract", None)
    if cached is not None and cached[0] is report:
        return cached[1]
    meta = child.get_model_info()
    fields = child.get_input_schema()
    codes = None
    if meta.engine.startswith("tabular") and meta.bundle_format == "legacy_tabular":
        spec = read_json_object(Path(meta.bundle_path) / "bundle.json").get("mapping") or {}
        codes = tuple(str(spec.get(k, "")) for k in ("positive", "negative"))
    result = meta, fields, codes
    child._flow_contract = report, result
    return result


def check_graph(graph, resolve):
    """Return normalized nodes and adapters after checking topology and score semantics."""
    require(isinstance(graph, dict) and isinstance(graph.get("nodes"), list), "流程格式錯誤。")
    raw = graph["nodes"]
    require(3 <= len(raw) <= 40, "流程需要 3 至 40 個節點。")
    nodes, children = {}, {}
    for item in raw:
        require(isinstance(item, dict), "節點格式錯誤。")
        key, kind = item.get("id"), item.get("type")
        require(isinstance(key, str) and re.fullmatch(r"n[0-9]{1,6}", key) and key not in nodes,
                "節點識別碼重複或無效。")
        require(isinstance(kind, str) and kind in ARITY, "不支援的節點類型。")
        links = item.get("inputs")
        require(isinstance(links, list) and len(links) == ARITY[kind] and all(isinstance(s, str) and s for s in links),
                f"{LABEL[kind]} {key} 尚未接好輸入。")
        require(len(set(links)) == len(links), f"{LABEL[kind]} 的兩個輸入不可相同。")
        node = nodes[key] = dict(id=key, type=kind, inputs=links)
        for axis in ("x", "y"):
            v = item.get(axis)
            require(type(v) in (int, float) and 0 <= v <= 5000, "節點位置超出範圍。")
            node[axis] = round(v)
        if kind in ("blend", "threshold", "vote"):
            attr = "weight" if kind == "blend" else "threshold"
            require(bounded(item.get(attr)), f"{LABEL[kind]} 的數值必須介於 0 和 1。")
            node[attr] = item[attr]
        if kind == "switch":
            op = item.get("op")
            require(op in ("lab", "present", "eq", "gte", "lt", "in"), "請選擇分流條件。")
            node["op"] = op
            for attr in ("field", "value"):
                value = item.get(attr, "")
                require(isinstance(value, str) and len(value) <= 512, "分流設定無效。")
                node[attr] = value.strip()
            if op not in ("lab", "present"):
                require(node["value"], "請填寫分流比較值。")
            if op in ("gte", "lt"):
                require(number(node["value"]) is not None, "分流比較值必須是有限數字。")
        if kind == "model":
            ref = item.get("modelId")
            require(isinstance(ref, str) and ref and len(ref) <= 200, f"請為 {key} 選取本機模型。")
            node["modelId"] = ref

    counts = Counter(n["type"] for n in nodes.values())
    require(counts["input"] == counts["output"] == 1 and 1 <= counts["model"] <= 8,
            "流程須有一個輸入、一個輸出及 1 至 8 個模型。")
    visiting, order = set(), []
    def visit(key):
        require(key in nodes, f"找不到連線來源 {key}。")
        require(key not in visiting, "流程包含循環連線。")
        if key in order:
            return
        visiting.add(key)
        for src in nodes[key]["inputs"]:
            visit(src)
        visiting.remove(key)
        order.append(key)
    visit(next(k for k, n in nodes.items() if n["type"] == "output"))
    require(len(order) == len(nodes), "有節點未連至最終輸出，請接線或刪除。")

    schema, target = None, None
    mapping = None
    members, engines = {}, {}
    for key, node in nodes.items():
        if node["type"] != "model":
            continue
        require(nodes[node["inputs"][0]]["type"] == "input", "模型節點只能連接輸入資料。")
        ref = node["modelId"]
        if ref not in members:
            child = resolve(ref)
            members[ref] = child, _member_contract(child)
        child, (meta, fields, codes) = members[ref]
        engines[key] = meta.engine
        require(meta.engine in ("k4_catboost", "r4_a1_optimized", "tabular_bundle") or meta.engine.startswith("tabular:"),
                "目前只支援一般表格、K4 和 R4 子模型。")
        if codes is not None:
            require(mapping is None or mapping == codes, "模型的陽性與陰性標籤定義不一致。")
            mapping = codes
        require(meta.bundle_path and meta.capabilities.single_prediction and meta.capabilities.batch_prediction,
                "請選擇可封裝且支援單筆和批次預測的模型。")
        if schema is None:
            schema, target = fields, meta.target_name
        require(target == meta.target_name, f"{meta.name} 的預測目標不同。")
        require({f.name: (f.type, f.unit) for f in fields.fields} ==
                {f.name: (f.type, f.unit) for f in schema.fields}, f"{meta.name} 的輸入欄位、型態或單位不相容。")
        node["name"] = meta.name
        children[key] = child

    # A routed decision (e.g. R4 rescue) must never be treated as a common probability.
    types = {}
    for key in order:
        n = nodes[key]
        kind = n["type"]
        args = [types[i] for i in n["inputs"]]
        if kind == "model":
            caps = children[key].get_capabilities()
            single = caps.probability and not caps.multiple_thresholds and engines[key] != "r4_a1_optimized"
            types[key] = "both" if single else "decision"
        elif kind in ("blend", "threshold"):
            require(all(a in ("both", "score") for a in args),
                    f"{LABEL[kind]} 需要可比較的單一機率分數，多門檻模型請使用投票或分流。")
            types[key] = "score" if kind == "blend" else "decision"
        elif kind == "input":
            types[key] = "data"
        else:
            require(all(a in ("both", "decision") for a in args),
                    f"{LABEL[kind]} 需要分類結果，請在融合後加入分類門檻。")
            if kind == "switch":
                if n["op"] == "lab":
                    require(any(f.startswith("LAB_") for f in schema.field_names), "這個模型沒有 LAB_ 欄位。")
                else:
                    require(n["field"] in schema.field_names, "請選擇模型中存在的分流欄位。")
                    if n["op"] in ("gte", "lt"):
                        require(schema.by_name()[n["field"]].type in ("numeric", "binary", "mixed"), "數值比較需要數值欄位。")
            types[key] = "decision"
    return list(nodes.values()), children, schema, target


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def matches(node, record):
    op = node["op"]
    if op == "lab":
        return any(k.startswith("LAB_") and number(v) is not None for k, v in record.items())
    value = str(record.get(node["field"], "")).strip()
    if not value:
        return False
    if op == "present":
        return True
    if op == "eq":
        return value == node["value"]
    if op == "in":
        return value in [v.strip() for v in node["value"].split(",")]
    v = number(value)
    return v is not None and (v >= float(node["value"]) if op == "gte" else v < float(node["value"]))


class FlowReplay:
    """Per-development-session DAG. Only descendants of changed controls are dirty."""
    def __init__(self, nodes, cache):
        self.nodes = {n["id"]: n for n in nodes}
        self.end = next(k for k,n in self.nodes.items() if n["type"] == "output")
        self.raw = cache
        self.saved = {}
        self.counts = Counter()
        self.dependencies = {}

        def compile_node(key):
            if key not in self.dependencies:
                n = self.nodes[key]
                deps = {key} if n["type"] in ("blend","threshold","vote") else set()
                for src in n["inputs"]:
                    deps.update(compile_node(src))
                self.dependencies[key] = tuple(sorted(deps))
            return self.dependencies[key]
        compile_node(self.end)

    def run(self, limits, weights, *, probe=False):
        controls = {**limits, **weights}
        # Endpoint probes must not evict the slider's last displayed values.
        memo = self.saved.copy() if probe else self.saved
        candidates = {}
        def visit(k):
            n = self.nodes[k]
            kind, src = n["type"], n["inputs"]
            if kind == "model":
                return self.raw[k]
            signature = tuple(controls[key] for key in self.dependencies[k])
            if k in memo and memo[k][0] == signature:
                return memo[k][1]
            a, pa = visit(src[0])
            if len(src) == 2:
                b, pb = visit(src[1])
            if kind == "blend":
                w = weights[k]
                result = (w*a+(1-w)*b, None)
            elif kind in ("threshold", "vote"):
                v = a if kind == "threshold" else (pa.astype(float)+pb)/2
                require(np.all(np.isfinite(v) & (v >= 0) & (v <= 1)), "流程缺少有效的機率分數。")
                result = (v, v >= limits[k])
            elif kind == "switch":
                result = (None, np.where(self.raw[k],pa,pb))
            elif kind == "rescue":
                result = (None,pa | pb)
            else:
                result = (None,pa)
            self.counts[k] += 1
            memo[k] = signature, result
            return result
        pred = visit(self.end)[1]
        for key in limits:
            candidates[key] = memo[key][1][0]
        return pred, candidates


def compose(manager, graph, save):
    from .archive import export_archive, unpack_archive
    def resolve(ref):
        if ref.startswith("@"):
            origin = manager.get_adapter(graph.get("sourceId") or "missing", include_demo=False)
            require(isinstance(origin, FlowAdapter) and ref[1:] in origin.children, "找不到原流程的子模型。")
            return origin.children[ref[1:]]
        return manager.get_adapter(ref, include_demo=False)

    nodes, children, schema, target = check_graph(graph, resolve)
    summary = {"fields": len(schema.fields), "models": len(children), "target": target}
    if not save:
        return summary
    name = graph.get("name")
    require(isinstance(name, str) and 0 < len(name.strip()) <= 80, "請輸入 1 至 80 字的流程名稱。")
    with TemporaryDirectory(dir=manager.private_base, prefix="compose-") as tmp:
        root = Path(tmp) / "flow"
        for node in nodes:
            key = node["id"]
            if key not in children:
                continue
            dest = root / "members" / key
            dest.mkdir(parents=True)
            archive = Path(tmp) / "member.esurmodel"
            export_archive(children[key].get_model_info(), archive)
            unpack_archive(archive, dest)
            archive.unlink()
            node["modelId"] = "@" + key
        manifest = dict(interface_version=INTERFACE_VERSION, model_id=uuid4().hex, name=name.strip(),
                        version="1.0", engine=ENGINE, model_type="composite", input_schema=schema.to_dict(),
                        target={"name": target}, flow={"nodes": nodes},
                        sha256={p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*") if p.is_file()})
        (root / "model_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        summary["id"] = manager.import_model(root, activate=False)
    return summary


@dataclass(frozen=True)
class Decision:
    score: float | None = None
    prediction: int | None = None
    threshold: float | None = None
    score_type: str | None = "probability"


class FlowAdapter(ModelAdapter):
    def __init__(self, model_id, bundle_root, source, manifest, **kwargs):
        super().__init__()
        self.mid, self.root, self.source, self.manifest = model_id, bundle_root, source, manifest
        self.children, self.nodes, self.error = {}, [], ""
        self.target = ""
        self.schema = None
        try:
            nodes, self.children, self.schema, self.target = check_graph(manifest.get("flow"), self._child)
            require(all(n["modelId"] == "@" + n["id"] for n in nodes if n["type"] == "model"), "嵌入模型識別碼不符。")
            self.nodes = nodes
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.error = str(exc) or "流程格式錯誤。"

    def _child(self, ref):
        require(re.fullmatch(r"@n[0-9]{1,6}", ref), "流程只允許使用內嵌模型。")
        root = self.root / "members" / ref[1:]
        kind, effective = detect_bundle_format(root)
        require(kind != "unknown", "流程缺少內嵌模型。")
        if kind == "unified_v1":
            engine = read_json_object(effective / "model_manifest.json").get("engine")
            require(engine in ("k4_catboost", "tabular_bundle", "r4_a1_optimized"), "不支援此內嵌模型引擎。")
        meta = read_json_object(root / "meta.json") if kind == "legacy_tabular" and (root / "meta.json").is_file() else {}
        return build_adapter_for_bundle(self.mid, root, source=ModelSource.IMPORTED, extra_meta=meta)

    def get_capabilities(self):
        return ModelCapabilities(explanation=True, explanation_kind="decision", routing=True,
                                 ensemble=True, multiple_thresholds=True, probability=False)

    def get_model_info(self):
        context = any(c.get_model_info().runtime.context_required for c in self.children.values())
        return ModelMetadata(model_id=self.mid, name=self.manifest["name"], version=self.manifest["version"],
                             source=self.source, model_type="composite", engine=ENGINE, bundle_format="unified_v1",
                             bundle_path=str(self.root), target_name=self.target, capabilities=self.get_capabilities(),
                             runtime=RuntimeRequirement(context_required=context), protocol="自訂推論流程",
                             feature_count=len(self.schema.fields) if self.schema else 0,
                             inference_structure={"kind": ENGINE, "nodes": self.nodes})

    @verified
    def validate_bundle(self):
        if self.error:
            return ValidationReport(False, ModelStatus.VALIDATION_FAILED, "unified_v1", errors=(self.error,))
        return validate_unified_manifest(self.root)[0]

    def get_input_schema(self):
        return self.schema

    def validate_input(self, data, *, strict=False):
        return validate_against_schema(self.schema, data, strict_options=strict)

    def check_context(self, context=None):
        last = None
        for child in self.children.values():
            if child.get_model_info().runtime.context_required:
                report = child.check_context(context)
                if not report.ready:
                    return report
                last = report
        return last or super().check_context(context)

    def check_environment(self):
        if self.error:
            return EnvironmentReport(False, EnvironmentStatus.CHECK_FAILED, issues=(self.error,))
        for child in self.children.values():
            env = child.check_environment()
            if not env.ready or not env.execution_supported:
                return env
        return EnvironmentReport(True, context=self.check_context())

    def load_model(self):
        # Materialize weights only on the selected branch.
        self._set_status(ModelStatus.READY)

    def unload_model(self):
        for child in self.children.values():
            child.unload_model()
        self._set_status(ModelStatus.UNLOADED)

    def predict(self, record, *, row_id=0, include_explanation=True, context=None):
        aliases = {alias: f.name for f in self.schema.fields for alias in f.aliases}
        normalized = {aliases.get(k, k): v for k, v in record.items()}
        require(not set(normalized).difference(self.schema.field_names), "手動輸入含未定義欄位。")
        checked = self.validate_input(normalized)
        if not checked.ok:
            raise ModelRuntimeError(checked.errors[0].message if checked.errors else "輸入欄位驗證失敗。")
        frame = pd.DataFrame([{k: normalized.get(k, "") for k in self.schema.field_names}])
        item = self.predict_batch(frame, context=context).predictions[0]
        return replace(item, row_id=row_id, manual=bool((context or {}).get("manual")),
                       source_label=(context or {}).get("source_label"))

    def predict_batch(self, frame, *, start_row_id=1, on_progress=None, cancel_event=None, context=None):
        self.ensure_loaded(context=context)
        require(not frame.empty, "預測資料沒有資料列。")
        aligned = align_dataframe_to_schema(self.schema, frame).fillna("")
        predictions = []
        with self._lock:
            for offset in range(0, len(frame), 256):
                chunk = aligned.iloc[offset:offset + 256].reset_index(drop=True)
                predictions.extend(self._run(chunk, start_row_id + offset, cancel_event))
                if on_progress:
                    on_progress(len(predictions), len(frame))
        return BatchPredictionOutcome(self.mid, self.manifest["name"], self.manifest["version"], tuple(predictions),
                                      multiple_thresholds=True, supports_probability=False,
                                      metadata={"routeCounts": dict(Counter(p.route for p in predictions))})

    def _run(self, frame, start, cancel):
        nodes = {n["id"]: n for n in self.nodes}
        records = frame.to_dict("records")
        cache = {k: {} for k in nodes}
        traces = [[] for _ in records]
        routes = [[] for _ in records]

        def run(key, rows):
            if cancel and cancel.is_set():
                raise PredictionCancelledError("已取消多筆預測。")
            values = cache[key]
            rows = [i for i in rows if i not in values]
            if not rows:
                return values
            n = nodes[key]
            kind, links = n["type"], n["inputs"]
            reasons = {}
            branch = {}
            if kind == "model":
                run(links[0], rows)
                batch = self.children[key].predict_batch(frame.iloc[rows].reset_index(drop=True), cancel_event=cancel)
                require(len(batch.predictions) == len(rows), "子模型回傳筆數不符。")
                for i, p in zip(rows, batch.predictions):
                    require(p.prediction in (0, 1) and not p.errors, "子模型未提供有效的二元分類。")
                    values[i] = Decision(p.score, p.prediction, p.threshold, p.score_type)
                    reasons[i] = p.decision_reason
            elif kind == "switch":
                yes = {i for i in rows if matches(n, records[i])}
                for idx, src in enumerate(links):
                    subset = [i for i in rows if (i in yes) == (idx == 0)]
                    chosen = run(src, subset)
                    for i in subset:
                        values[i] = chosen[i]
                        branch[i] = src
                        reasons[i] = "符合條件" if idx == 0 else "不符合條件"
                        routes[i].append(key + ("-Y" if idx == 0 else "-N"))
            elif kind == "input":
                values.update((i, Decision(score_type=None)) for i in rows)
            else:
                a = run(links[0], rows)
                if kind == "rescue":
                    b = run(links[1], [i for i in rows if a[i].prediction == 0])
                elif len(links) == 2:
                    b = run(links[1], rows)
                for i in rows:
                    if kind == "output":
                        values[i] = a[i]
                    elif kind == "rescue":
                        rescued = a[i].prediction == 0 and b[i].prediction == 1
                        values[i] = b[i] if rescued else a[i]
                        branch[i] = "both" if a[i].prediction == 0 else links[0]
                        reasons[i] = "救援改判陽性" if rescued else ("原為陽性，略過救援" if a[i].prediction else "救援後維持陰性")
                        routes[i].append(key + ("-R" if rescued else "-B"))
                    elif kind == "vote":
                        share = (a[i].prediction + b[i].prediction) / 2
                        values[i] = Decision(share, int(share >= n["threshold"]), n["threshold"], "vote_share")
                    elif kind == "threshold":
                        score = a[i].score
                        require(a[i].score_type == "probability" and bounded(score), "門檻節點缺少有效機率。")
                        values[i] = Decision(score, int(score >= n["threshold"]), n["threshold"])
                    elif kind == "blend":
                        w = n["weight"]
                        require(a[i].score_type == b[i].score_type == "probability" and
                                bounded(a[i].score) and bounded(b[i].score), "融合節點缺少有效機率。")
                        values[i] = Decision(w * a[i].score + (1 - w) * b[i].score)
                        reasons[i] = f"第一路 {w:.2%}，第二路 {1-w:.2%}"
            for i in rows:
                d = values[i]
                traces[i].append(StageDecision(name=n.get("name", LABEL[kind]), stage_id=key,
                    score=d.score, score_type=d.score_type, prediction=d.prediction, threshold=d.threshold,
                    route=branch.get(i), reason=reasons.get(i, ""), selected_engine=n.get("name")))
            return values

        end = next(k for k, n in nodes.items() if n["type"] == "output")
        results = run(end, list(range(len(records))))
        for i, trace in enumerate(traces):
            d = results[i]
            route = "/".join(routes[i]) or "FLOW"
            reason = " → ".join(s.name + (f"（{s.reason}）" if s.reason else "") for s in trace)
            yield UnifiedPrediction(start + i, self.mid, self.manifest["name"], self.manifest["version"],
                                    d.prediction, score=d.score, score_type=d.score_type, threshold=d.threshold,
                                    route=route, decision_method=ENGINE, decision_reason=reason, final_stage=end,
                                    selected_engines=tuple(s.selected_engine for s in trace if s.selected_engine),
                                    stages=tuple(trace), explanation=PredictionExplanation("decision", reason))

