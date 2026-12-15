"""In-memory development-set threshold replay. Never mutate installed models."""
from collections import OrderedDict
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .archive import export_archive, unpack_archive
from .base import ModelRuntimeError
from .flow import FlowAdapter, FlowReplay, bounded, matches, require
from .portable import fingerprints
from .schema import INTERFACE_VERSION
from .validation import align_dataframe_to_schema, read_json_object, sha256_file


def metrics(y, pred):
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/max(1,tp+fp), recall=tp/(tp+fn),
                specificity=tn/(tn+fp), f1=2*tp/(2*tp+fp+fn), f2=5*tp/(5*tp+fp+4*fn),
                balanced=(tp/(tp+fn)+tn/(tn+fp))/2)


def scores(outcome, size):
    require(len(outcome.predictions) == size and all(not p.errors for p in outcome.predictions),
            "模型未完整回傳每筆預測。")
    return np.array([p.score for p in outcome.predictions], dtype=float)


def finite_probability(values):
    require(np.all(np.isfinite(values) & (values >= 0) & (values <= 1)), "模型未提供可調整的機率分數。")
    return values


class Calibration:
    def __init__(self, manager, model_id, frame, label, positive, negative):
        require(label in frame and positive and negative and positive != negative, "請指定標籤欄、不同的陽性值與陰性值。")
        truth = frame[label].astype(str).str.strip()
        require(set(truth.unique()) == {positive, negative}, "標籤必須同時含陽性和陰性，且不能有空白或其他類別。")
        self.y = (truth == positive).to_numpy(dtype=bool)
        self.token = uuid4().hex
        self.mid = model_id
        adapter = manager.get_adapter(model_id, include_demo=False)
        meta = adapter.get_model_info()
        schema = adapter.get_input_schema()
        require(label not in schema.field_names, "標籤欄不可同時是輸入特徵。")
        frame = align_dataframe_to_schema(schema, frame.drop(columns=[label])).fillna("")
        self.fingerprint = fingerprints(meta)[0]
        self.original, self.labels = {}, {}
        self.original_weights = {}
        self.weights = {}
        self.kind = "simple"
        if isinstance(adapter, FlowAdapter):
            self.kind = "flow"
            self.nodes = adapter.nodes
            self.cache = {}
            for n in self.nodes:
                if n["type"] in ("threshold", "vote"):
                    self.original[n["id"]] = n["threshold"]
                    self.labels[n["id"]] = n["id"] + (" · 分類門檻" if n["type"] == "threshold" else " · 陽性票占比")
                elif n["type"] == "blend":
                    self.original_weights[n["id"]] = n["weight"]
            self.weights = self.original_weights.copy()
            require(self.original, "此流程沒有可調整的門檻或投票節點，請先在流程編輯器新增。")
            manager._ensure_adapter_loaded(adapter)
            records = frame.to_dict("records") if any(n["type"] == "switch" for n in self.nodes) else []
            # All rows that could become rescue candidates need a score even
            # if the original branch did not execute. Scope it to this token.
            members = {}
            for n in self.nodes:
                k = n["id"]
                if n["type"] == "model":
                    child = adapter.children[k]
                    child_meta = child.get_model_info()
                    signature = k if child_meta.runtime.context_required else fingerprints(child_meta)[0]
                    if signature not in members:
                        batch = child.predict_batch(frame)
                        members[signature] = (scores(batch, len(frame)), np.array([p.positive for p in batch.predictions]))
                    self.cache[k] = members[signature]
                if n["type"] == "switch":
                    self.cache[k] = np.array([matches(n, row) for row in records])
            self.replay = FlowReplay(self.nodes, self.cache)
        elif meta.engine == "r4_a1_optimized":
            self.kind = "r4"
            self.original = dict(meta.thresholds)
            self.labels = {"l2":"LAB+ · L2 融合", "lab_minus_causilo":"LAB− · Causilo", "rescue_causilo":"第二階段 · 救援"}
            batch = manager.predict_batch(frame, model_id=model_id, context={"calibration":True})
            scores(batch, len(frame))
            stages = [{s.stage_id:s.score for s in p.stages if s.score is not None} for p in batch.predictions]
            self.cache = {k:np.array([row.get(s, -1.) for row in stages]) for k,s in
                          [("l2","stage1_l2_blend"),("lab_minus_causilo","lab_minus_causilo"),("rescue_causilo","stage2_rescue")]}
            require(np.all((self.cache["l2"] >= 0) ^ (self.cache["lab_minus_causilo"] >= 0)), "分流紀錄不完整。")
        else:
            require((meta.engine.startswith("tabular") or meta.engine == "k4_catboost") and bounded(meta.threshold)
                    and not meta.capabilities.multiple_thresholds, "此模型尚未支援門檻重播。")
            self.original = {"default":meta.threshold}
            self.labels = {"default":"分類門檻"}
            batch = manager.predict_batch(frame, model_id=model_id)
            self.cache = {"default":finite_probability(scores(batch,len(frame)))}
            require(np.array_equal(self.evaluate(self.original)[0], [p.positive for p in batch.predictions]),
                    "原模型的判定規則不適用單一門檻。")
        self.baseline = metrics(self.y, self.evaluate(self.original)[0])
        self._source = adapter
        self._contexts = self._context_versions(adapter)

    @staticmethod
    def _context_versions(adapter):
        versions = []
        for child in getattr(adapter, "children", {"root":adapter}).values():
            if getattr(child, "_context_cache", None):
                if not child.check_context().ready or not child._context_cache:
                    raise ModelRuntimeError("上下文已變更，請重新計算分數。")
                versions.append(child._context_cache[0])
        return versions

    def check_source(self, manager):
        adapter = manager.get_adapter(self.mid, include_demo=False)
        require(adapter is self._source and adapter.validate_bundle().valid
                and self._context_versions(adapter) == self._contexts,
                "模型或上下文已變更，請重新計算分數。")

    def evaluate(self, limits, *, probe=False):
        if self.kind == "simple":
            return self.cache["default"] >= limits["default"], self.cache
        if self.kind == "r4":
            pred = self.cache["l2"] >= limits["l2"]
            pred |= self.cache["lab_minus_causilo"] >= limits["lab_minus_causilo"]
            if "rescue_causilo" in limits:
                pred |= self.cache["rescue_causilo"] >= limits["rescue_causilo"]
            return pred, self.cache
        return self.replay.run(limits, self.weights, probe=probe)

    def sweep(self, limits, key, points):
        # The transition distribution is invariant to the selected threshold.
        # Sort once per combination of other controls. Ties stay positive at >=.
        if not hasattr(self, "_scans"):
            self._scans = OrderedDict()
            self._scan_bytes = 0
        signature = (tuple((k,v) for k,v in limits.items() if k != key),
                     tuple(getattr(self, "weights", {}).items()))
        scan_key = key, signature
        cached = self._scans.get(scan_key)
        if cached is None:
            low, values = self.evaluate({**limits, key:0.}, probe=True)
            high, _ = self.evaluate({**limits, key:1.}, probe=True)
            changed = low & ~high
            def prepare(mask):
                v = np.sort(values[key][changed & mask])
                return (high & mask).sum()+len(v), v
            cached = signature, prepare(self.y), prepare(~self.y)
            self._scans[scan_key] = cached
            self._scan_bytes += cached[1][1].nbytes + cached[2][1].nbytes
            while len(self._scans) > 24 or self._scan_bytes > 32*1024**2:
                _, old = self._scans.popitem(last=False)
                self._scan_bytes -= old[1][1].nbytes + old[2][1].nbytes
        else:
            self._scans.move_to_end(scan_key)
        def count(pair):
            base, v = pair
            return base - np.searchsorted(v, points, side="left")
        tp, fp = count(cached[1]), count(cached[2])
        positives = self.y.sum()
        negative = len(self.y)-positives
        return dict(f1=2*tp/(positives+tp+fp), f2=5*tp/(4*positives+tp+fp),
                    precision=tp/np.maximum(1,tp+fp), recall=tp/positives,
                    balanced=(tp/positives+1-fp/negative)/2, fp=fp, fn=positives-tp)

    def _cutpoints(self, key, values, current):
        if not hasattr(self, "_points"):
            self._points = {}
        saved = self._points.get(key)
        if saved is None or saved[0] is not values:
            points = np.unique(np.r_[values[values >= 0], 0., 1.])
            if points.nbytes + values.nbytes <= 16*1024**2 // len(self.original):
                self._points[key] = values, points
        else:
            points = saved[1]
        idx = np.searchsorted(points, current)
        return points if points[idx] == current else np.insert(points, idx, current)

    def update(self, params):
        limits = dict(params.get("limits") or self.original)
        require(limits.keys() == self.original.keys() and all(bounded(v) for v in limits.values()), "門檻須為 0 至 1。")
        selected = params.get("selected") or next(iter(limits))
        require(selected in limits, "門檻節點不存在。")
        objective = params.get("objective", "f1")
        require(objective in ("precision","recall","f1","f2","balanced","cost","minRecall","minPrecision"), "目標無效。")
        floor = params.get("minimum",.9)
        fp, fn = params.get("fpCost",1), params.get("fnCost",1)
        require(bounded(floor) and all(type(c) in (float,int) and 0 <= c <= 1e6 for c in (fp,fn))
                and fp+fn>0, "限制或錯誤成本無效。")
        weights = params.get("weights", getattr(self, "weights", {}))
        require(isinstance(weights,dict) and weights.keys() == getattr(self,"original_weights",{}).keys()
                and all(bounded(v) for v in weights.values()), "融合權重須為 0 至 1。")
        self.weights = dict(weights)
        optimize = params.get("optimize")
        if optimize:
            keys = list(limits) if optimize=="all" else [selected]
            for _ in range(8 if len(keys)>1 else 1):
                previous = limits.copy()
                for k in keys:
                    values = self.evaluate(limits)[1][k]
                    points = self._cutpoints(k, values, limits[k])
                    table = self.sweep(limits,k,points)
                    if objective == "cost":
                        quality = -(fp*table["fp"] + fn*table["fn"])
                    elif objective in ("minRecall","minPrecision"):
                        constraint, target = ("recall","precision") if objective=="minRecall" else ("precision","recall")
                        quality = np.where(table[constraint]>=floor,table[target],table[constraint]-2)
                    else:
                        quality = table[objective]
                    best = points[quality == quality.max()]
                    limits[k] = float(best[np.argmin(abs(best-limits[k]))])
                if previous == limits:
                    break
        pred, _ = self.evaluate(limits)
        current = metrics(self.y,pred)
        if optimize and objective in ("minRecall","minPrecision"):
            key = "recall" if objective=="minRecall" else "precision"
            require(current[key] >= floor, "本次搜尋沒有找到符合限制的組合，請放寬限制或改用全部門檻搜尋。")
        points = np.linspace(0,1,101)
        curve = self.sweep(limits,selected,points)
        return dict(token=self.token, rows=len(self.y), original=self.original, labels=self.labels,
                    limits=limits, selected=selected, baseline=self.baseline, current=current,
                    weights=self.weights, originalWeights=getattr(self,"original_weights",{}),
                    curve={k:curve[k].tolist() for k in ("precision","recall","f1")})

    def save(self, manager, params):
        self.check_source(manager)
        state = self.update({**params,"optimize":None})
        limits = state["limits"]
        name = params.get("name","").strip()
        require(0<len(name)<=100, "請填寫新模型名稱。")
        adapter = manager.get_adapter(self.mid, include_demo=False)
        meta = adapter.get_model_info()
        require(adapter.validate_bundle().valid and fingerprints(meta)[0] == self.fingerprint, "來源模型已變更，請重新校正。")
        with TemporaryDirectory(dir=manager.private_base,prefix="calibrate-") as temp:
            archive = Path(temp)/"base.esurmodel"
            root = Path(temp)/"copy"
            root.mkdir()
            export_archive(meta,archive)
            unpack_archive(archive,root)
            archive.unlink()
            def write(path, data):
                path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf-8")
            manifest_file = root/"model_manifest.json"
            if manifest_file.exists():
                manifest = read_json_object(manifest_file)
            else:
                manifest = dict(interface_version=INTERFACE_VERSION, target={"name":meta.target_name},
                                input_schema=adapter.get_input_schema().to_dict(), model_type=meta.model_type,
                                engine="k4_catboost" if meta.engine=="k4_catboost" else "tabular_bundle")
            if self.kind == "r4":
                ref = manifest["thresholds"]
                if isinstance(ref,str):
                    write(root/ref,{**read_json_object(root/ref),**limits})
                else:
                    manifest["thresholds"] = {**ref,**limits}
            elif self.kind == "flow":
                for n in manifest["flow"]["nodes"]:
                    if n["id"] in limits:
                        n["threshold"] = limits[n["id"]]
                    elif n["id"] in self.weights:
                        n["weight"] = self.weights[n["id"]]
            elif meta.engine == "k4_catboost":
                base = root/"k4" if (root/"k4/manifest.json").is_file() else root
                rule = base/"threshold.json"
                write(rule,{**read_json_object(rule),"threshold":limits["default"],"source":"開發資料門檻調整"})
                receipt = read_json_object(base/"manifest.json")
                receipt["sha256"]["threshold.json"] = sha256_file(rule)
                write(base/"manifest.json",receipt)
                manifest["thresholds"] = limits
            else:
                spec = root / adapter._tabular_dir().relative_to(Path(meta.bundle_path)) / "bundle.json"
                write(spec,{**read_json_object(spec),"threshold":limits["default"]})
                (root/"meta.json").unlink(missing_ok=True)
                manifest["weights"] = {"bundle":spec.relative_to(root).as_posix()}
                manifest["thresholds"] = limits
            # Keep components, but never attach a parent's performance to a new decision rule.
            new_metrics = {"protocol":"開發資料調整門檻，尚未獨立評估"}
            if isinstance(meta.metrics,dict) and "components" in meta.metrics:
                new_metrics["components"] = meta.metrics["components"]
            if isinstance(manifest.get("metrics"),str):
                write(root/manifest["metrics"],new_metrics)
            else:
                manifest["metrics"] = new_metrics
            created = datetime.now(timezone.utc).isoformat()
            origin = dict(parent=meta.name,parentVersion=meta.version,parentFingerprint=self.fingerprint,created=created,
                          method="development_threshold",original=self.original,limits=limits,
                          originalWeights=self.original_weights,weights=self.weights)
            manifest.update(name=name,version="cal-"+uuid4().hex[:8],model_id=uuid4().hex,
                            created_at=created,calibration=origin,
                            sha256={p.relative_to(root).as_posix():sha256_file(p)
                                    for p in root.rglob("*") if p.is_file() and p != manifest_file})
            write(manifest_file,manifest)
            return manager.import_model(root,activate=False)

