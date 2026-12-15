"""R4-A1-Optimized model executor: Real CatBoost K4 + TabPFN-3.5-Fast K2 + Causilo 1.5.1 K2 & Synthetic Surrogate."""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
from pathlib import Path
import sys
import threading
from time import perf_counter
from typing import Any, Callable

import catboost
import numpy as np
import pandas as pd

from .... import contract, inference as k4_inference
from ...r4_diagnostics import stage
from .attention_experiment import bounded_turing_attention
from .features import (
    K2_CATEGORICAL,
    K2_CATEGORICAL_INDICES,
    K2_ORDER,
    load_safe_k2_context,
    parse_raw_records,
    prepare_r4_panels,
)
from .routing import R4RowDecision, compute_r4_routing_plan, evaluate_r4_decisions
from .validation import ValidatedR4Bundle


ProgressFn = Callable[[int, int], None]


def _validate_binary_probs(raw: np.ndarray, expected_rows: int, engine_label: str) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (expected_rows, 2):
        if (
            not np.isfinite(arr).all()
            or np.any((arr < 0.0) | (arr > 1.0))
            or not np.allclose(arr.sum(axis=1), 1.0, atol=1e-5, rtol=0.0)
        ):
            raise ValueError(f"{engine_label} 輸出的二元機率無效。")
        return arr[:, 1].copy()
    if arr.ndim == 1 and arr.shape == (expected_rows,):
        if not np.isfinite(arr).all() or np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError(f"{engine_label} 輸出的正類機率無效。")
        return arr.copy()
    raise ValueError(f"{engine_label} 輸出形狀不符（收到：{arr.shape}，預期：({expected_rows}, 2)）。")


@dataclass
class LoadedR4Runtime:
    """In-memory loaded base models for R4-A1-Optimized."""

    validated: ValidatedR4Bundle
    backend_mode: str
    effective_device: str
    catboost_k4: k4_inference.LoadedModel
    tabpfn_model: Any | None = None
    tabpfn_prepare: Callable[[], Any] | None = None
    causilo_model: Any | None = None
    causilo_prepare: Callable[[], Any] | None = None
    synthetic_tabpfn: catboost.CatBoostClassifier | None = None
    synthetic_causilo: catboost.CatBoostClassifier | None = None
    context_dir: Path | None = None
    context_rows: int = 0
    last_panel: tuple | None = None
    load_seconds: float = 0.0
    component_versions: dict[str, str] | None = None
    bounded_attention: bool = False
    release_cache_under_pressure: bool = False
    tabpfn_since_causilo: bool = False

    def release_unused_cuda_cache(self) -> None:
        """Benchmark-only: return unused allocator blocks before Causilo under pressure.

        Live tensors and model weights remain resident. Do not enable for production
        without comparing scores and resource use on the formal context.
        """
        torch = sys.modules.get("torch")
        if not self.release_cache_under_pressure or not self.tabpfn_since_causilo:
            return
        self.tabpfn_since_causilo = False
        if self.effective_device != "gpu" or torch is None:
            return
        if not torch.cuda.is_initialized():
            return
        free, _ = torch.cuda.mem_get_info()
        unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if free < 1024**3 and unused >= 512 * 1024**2:
            with stage("cuda_cache_release", cuda=True):
                torch.cuda.empty_cache()

    def prepare_tabpfn(self) -> Any:
        if self.tabpfn_model is None:
            assert self.tabpfn_prepare is not None
            self.tabpfn_model = self.tabpfn_prepare()
            self.tabpfn_prepare = None
        return self.tabpfn_model

    def prepare_causilo(self) -> Any:
        if self.causilo_model is None:
            assert self.causilo_prepare is not None
            self.causilo_model = self.causilo_prepare()
            self.causilo_prepare = None
        return self.causilo_model

    def warm(self) -> None:
        if self.backend_mode == "real_r4":
            self.prepare_tabpfn()
            self.prepare_causilo()

    def release(self) -> None:
        self.last_panel = None
        self.tabpfn_prepare = None
        self.causilo_prepare = None
        self.tabpfn_model = None
        self.causilo_model = None
        self.synthetic_tabpfn = None
        self.synthetic_causilo = None
        gc.collect()
        torch = sys.modules.get("torch")
        if self.effective_device == "gpu" and torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def load_r4_models(
    validated: ValidatedR4Bundle,
    *,
    effective_device: str,
    context_dir: Path | None = None,
    execution_profile: str = "baseline",
) -> LoadedR4Runtime:
    """Load CatBoost K4 plus either real TabPFN+Causilo (with verified NPZ context) or synthetic surrogates."""
    started = perf_counter()
    with stage("catboost_load"):
        cat_loaded = k4_inference.load_bundle(validated.catboost_k4_dir)

    if validated.backend_mode == "synthetic_r4":
        tp_path = validated.synthetic_surrogates["synthetic_tabpfn_k2"]
        ca_path = validated.synthetic_surrogates["synthetic_causilo_k2"]
        syn_tp = catboost.CatBoostClassifier()
        syn_tp.load_model(str(tp_path))
        syn_ca = catboost.CatBoostClassifier()
        syn_ca.load_model(str(ca_path))
        ctx_rows = 0
        if context_dir is not None and (context_dir / "context_manifest.json").is_file():
            _, _, y_ctx, _ = load_safe_k2_context(context_dir)
            ctx_rows = int(len(y_ctx))
        return LoadedR4Runtime(
            validated=validated,
            backend_mode="synthetic_r4",
            effective_device="cpu",
            catboost_k4=cat_loaded,
            synthetic_tabpfn=syn_tp,
            synthetic_causilo=syn_ca,
            context_dir=context_dir,
            context_rows=ctx_rows,
            load_seconds=perf_counter() - started,
            component_versions={"catboost": catboost.__version__, "mode": "synthetic_r4"},
        )

    # Real R4-A1-Optimized: CatBoost K4 (CPU) + TabPFN-3.5-Fast K2 (CUDA/device) + Causilo 1.5.1 K2 (CUDA/device)
    if context_dir is None:
        raise ValueError("正式 R4-A1-Optimized 推論必須提供經驗證的 K2 上下文資料夾。")
    if validated.tabpfn_checkpoint is None or validated.causilo_dir is None:
        raise ValueError("正式 R4-A1-Optimized 套件缺少 TabPFN 或 Causilo 權重檔。")

    import importlib.metadata as md
    with stage("framework_import"):
        import torch  # type: ignore[import-not-found]
        from causilo import CausiloClassifier  # type: ignore[import-not-found]
        from tabpfn import TabPFNClassifier  # type: ignore[import-not-found]
        from tabpfn.constants import ModelVersion  # type: ignore[import-not-found]
    torch_device = "cuda:0" if effective_device == "gpu" else "cpu"
    if torch_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("模型要求 CUDA GPU 推論，但目標執行環境中 torch.cuda 不可用。")

    with stage("k2_context_load"):
        k2_tabpfn_ctx, k2_causilo_ctx, y_ctx, _ctx_manifest = load_safe_k2_context(
            context_dir, expected_hash=validated.expected_context_sha256,
            expected_rows=validated.expected_context_rows,
            expected_positives=validated.expected_context_positives,
        )

    bounded = execution_profile in {"tabpfn-bounded", "tabpfn-bounded-host"}
    host_cache = execution_profile in {"tabpfn-host-cache", "tabpfn-bounded-host"}
    needs_memory_saving = host_cache or bounded or execution_profile == "tabpfn-memory"

    def prepare_tabpfn():
        tp_cfg = validated.tabpfn_settings
        with stage("tabpfn_create"):
            tabpfn_model = TabPFNClassifier.create_default_for_version(
                ModelVersion.V3_5_FAST,
                model_path=validated.tabpfn_checkpoint,
                device=torch_device,
                random_state=int(tp_cfg.get("random_state", validated.model_seed)),
                categorical_features_indices=list(K2_CATEGORICAL_INDICES),
                n_estimators=int(tp_cfg.get("estimators", 4)),
                memory_saving_mode=True if needs_memory_saving else tp_cfg.get("memory_saving", "auto"),
                keep_cache_on_device=not (host_cache or bool(tp_cfg.get("cache_on_host", False))),
                kv_cache_on_host=host_cache or bool(tp_cfg.get("cache_on_host", False)),
                kv_cache_precision="auto" if host_cache else None,
                fit_mode="fit_with_cache" if host_cache else str(tp_cfg.get("fit_mode", "fit_preprocessors")),
            )
        with stage("tabpfn_fit", cuda=True), bounded_turing_attention(bounded):
            tabpfn_model.fit(k2_tabpfn_ctx, y_ctx)
        if list(tabpfn_model.classes_) != [0, 1]:
            raise ValueError("TabPFN-3.5-Fast K2 正負類別順序不符（預期 [0, 1]）。")
        return tabpfn_model

    def prepare_causilo():
        ca_cfg = validated.causilo_settings
        budget_mib = int(ca_cfg.get("budget_mib", 0) or 0)
        if execution_profile in {"causilo-budget", "causilo-cache-budget"}:
            free, _total = torch.cuda.mem_get_info()
            # The library expects an absolute allocation ceiling, including weights.
            budget_mib = (free + torch.cuda.memory_allocated()) // (2**20) - 384
            if budget_mib <= 0:
                raise MemoryError("GPU workspace budget is exhausted")
        with stage("causilo_create"):
            causilo_model = CausiloClassifier(
                mode=str(ca_cfg.get("mode", "default")),
                checkpoint_path=str(validated.causilo_dir),
                device=torch_device,
                random_state=int(ca_cfg.get("random_state", validated.model_seed)),
                max_context=ca_cfg.get("max_context", None),
                use_kv_cache=execution_profile in {"causilo-cache", "causilo-cache-budget"}
                or bool(ca_cfg.get("use_kv_cache", False)),
                device_memory_budget_bytes={torch_device: budget_mib * (2**20)} if budget_mib > 0 else None,
            )
        with stage("causilo_fit", cuda=True):
            causilo_model.fit(k2_causilo_ctx, y_ctx)
        if list(causilo_model.classes_) != [0, 1]:
            raise ValueError("Causilo 1.5.1 K2 正負類別順序不符（預期 [0, 1]）。")
        return causilo_model

    versions = {
        "catboost": catboost.__version__,
        "torch": torch.__version__,
        "tabpfn": md.version("tabpfn"),
        "causilo": md.version("causilo"),
        "device": torch_device,
    }
    runtime = LoadedR4Runtime(
        validated=validated,
        backend_mode="real_r4",
        effective_device=effective_device,
        catboost_k4=cat_loaded,
        tabpfn_prepare=prepare_tabpfn,
        causilo_prepare=prepare_causilo,
        context_dir=context_dir,
        context_rows=int(len(y_ctx)),
        component_versions=versions,
        bounded_attention=bounded,
        release_cache_under_pressure=execution_profile == "release-cache",
    )
    if execution_profile in {"baseline", "release-cache"}:
        runtime.warm()
        if torch_device.startswith("cuda"):
            torch.cuda.synchronize()
    runtime.load_seconds = perf_counter() - started
    return runtime


def score_r4_records(
    runtime: LoadedR4Runtime,
    raw_records: list[dict[str, Any]],
    *,
    chunk_size: int = 256,
    calibration: bool = False,
    on_progress: ProgressFn | None = None,
    cancel_event: threading.Event | None = None,
) -> list[R4RowDecision]:
    """Run exact R4-A1-Optimized routing, selective base-model evaluation, fusion, and Stage-2 rescue."""
    total = len(raw_records)
    if total == 0:
        raise ValueError("沒有可預測的資料列。")

    validated = runtime.validated
    thresholds = validated.thresholds
    # A row with L2 == 1 can never require rescue at a legal threshold.
    # Score every other potentially eligible row only for the calibration session.
    if calibration:
        thresholds = replace(thresholds, l2=1.0)
    all_decisions: list[R4RowDecision] = []

    for offset in range(0, total, max(1, int(chunk_size))):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("R4_PREDICTION_CANCELLED")
        end = min(offset + max(1, int(chunk_size)), total)
        chunk_records = raw_records[offset:end]
        n = len(chunk_records)

        key = tuple(chunk_records[0].items()) if total == 1 else None
        if key and runtime.last_panel and runtime.last_panel[0] == key:
            panels = runtime.last_panel[1]
        else:
            with stage("input_panels"):
                parsed = parse_raw_records(chunk_records)
                panels = prepare_r4_panels(parsed, validated.known_icd_levels,
                                           reference_dir=validated.reference_dir, routed=True)
            if key and len(repr(key)) <= 65536:
                runtime.last_panel = key, panels
        with stage("lab_routing"):
            lab_plus_mask, lab_minus_mask, lab_plus_target_mask = compute_r4_routing_plan(
                panels.has_lab,
                panels.icd_blocks,
                rescue_blocks=thresholds.rescue_blocks,
            )

        cat_scores: list[float | None] = [None] * n
        tp_scores: list[float | None] = [None] * n
        ca_scores: list[float | None] = [None] * n

        # Step 1: Run CatBoost K4 + TabPFN-3.5-Fast K2 ONLY on LAB+ rows
        plus_indices = np.flatnonzero(lab_plus_mask)
        l2_negative_plus = np.zeros(n, dtype=bool)
        if len(plus_indices) > 0:
            with stage("catboost_predict"):
                k4_sub = panels.k4_panel.iloc[plus_indices].loc[:, list(runtime.catboost_k4.feature_order)]
                cb_pool = catboost.Pool(
                    k4_sub,
                    cat_features=list(contract.selected_categories(runtime.catboost_k4.feature_order)),
                    thread_count=2,
                )
                cb_probs = _validate_binary_probs(
                    runtime.catboost_k4.model.predict_proba(cb_pool, thread_count=2, task_type="CPU"),
                    len(plus_indices),
                    "CatBoost K4",
                )

            if runtime.backend_mode == "real_r4":
                tabpfn_model = runtime.prepare_tabpfn()
                with stage("tabpfn_predict", cuda=True), bounded_turing_attention(runtime.bounded_attention):
                    tp_raw = tabpfn_model.predict_proba(panels.k2(plus_indices, engine="tabpfn"))
                    tp_probs = _validate_binary_probs(tp_raw, len(plus_indices), "TabPFN-3.5-Fast K2")
                if runtime.release_cache_under_pressure:
                    runtime.tabpfn_since_causilo = True
            else:
                assert runtime.synthetic_tabpfn is not None
                syn_k2 = panels.k2(plus_indices, engine="synthetic")
                tp_pool = catboost.Pool(syn_k2, cat_features=list(K2_CATEGORICAL), thread_count=2)
                tp_probs = _validate_binary_probs(
                    runtime.synthetic_tabpfn.predict_proba(tp_pool, thread_count=2, task_type="CPU"),
                    len(plus_indices),
                    "Synthetic TabPFN K2",
                )

            with stage("l2_blend"):
                for local_i, row_i in enumerate(plus_indices.tolist()):
                    cb_v = float(cb_probs[local_i])
                    tp_v = float(tp_probs[local_i])
                    cat_scores[row_i] = cb_v
                    tp_scores[row_i] = tp_v
                    l2_v = thresholds.l2_weight_catboost * cb_v + thresholds.l2_weight_tabpfn * tp_v
                    if l2_v < thresholds.l2:
                        l2_negative_plus[row_i] = True
        # Step 2: Run Causilo 1.5.1 K2 ONLY on LAB− rows AND eligible Stage-2 rescue rows
        with stage("rescue_eligibility"):
            rescue_eligible_mask = (
                lab_plus_target_mask & l2_negative_plus
                if thresholds.rescue_causilo is not None
                else np.zeros(n, dtype=bool)
            )
            need_causilo_mask = lab_minus_mask | rescue_eligible_mask
            causilo_indices = np.flatnonzero(need_causilo_mask)

        if len(causilo_indices) > 0:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("R4_PREDICTION_CANCELLED")
            if runtime.backend_mode == "real_r4":
                runtime.release_unused_cuda_cache()
                causilo_model = runtime.prepare_causilo()
                with stage("causilo_predict", cuda=True):
                    ca_raw = causilo_model.predict_proba(panels.k2(causilo_indices, engine="causilo"))
                    ca_probs = _validate_binary_probs(ca_raw, len(causilo_indices), "Causilo 1.5.1 K2")
            else:
                assert runtime.synthetic_causilo is not None
                syn_k2_c = panels.k2(causilo_indices, engine="synthetic")
                ca_pool = catboost.Pool(syn_k2_c, cat_features=list(K2_CATEGORICAL), thread_count=2)
                ca_probs = _validate_binary_probs(
                    runtime.synthetic_causilo.predict_proba(ca_pool, thread_count=2, task_type="CPU"),
                    len(causilo_indices),
                    "Synthetic Causilo K2",
                )
            for local_i, row_i in enumerate(causilo_indices.tolist()):
                ca_scores[row_i] = float(ca_probs[local_i])

        with stage("threshold_decision"):
            chunk_decisions = evaluate_r4_decisions(
                has_lab=panels.has_lab,
                icd_blocks=panels.icd_blocks,
                catboost_scores=cat_scores,
                tabpfn_scores=tp_scores,
                causilo_scores=ca_scores,
                thresholds=thresholds,
            )
        all_decisions.extend(chunk_decisions)
        if on_progress is not None:
            on_progress(end, total)

    return all_decisions
