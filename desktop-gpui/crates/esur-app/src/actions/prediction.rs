//! Single-record prediction actions (Phase 4 P0-3 & P0-5):
//! - Manual form (143-col K4 OR dynamic schema): NEVER silently falls back to synthetic demo A01!
//!   Blank forms are blocked client-side (zero Python RPC) unless user explicitly enters valid data
//!   OR explicitly checks the all-missing submission flag when supported.
//! - Selected DatasetStore row (ALWAYS sending live edited values + StableRowId + dataset_id/revision).
//! - Explicit synthetic demo cases A01–A03 ONLY via explicit user Demo Strip click.
//! - Unified `TaskCoordinator` lifecycle: stale/superseded callbacks NEVER wedge busy flags or
//!   overwrite newer predictions!

use crate::state::WorkbenchApp;
use esur_core::{
    PredictionSource, StructuredTaskError, TaskCompletionDisposition, TaskContextCheck, TaskKind,
    ToastLevel, demo_manual_sample, validate_manual_prediction_request,
};
use gpui::{AppContext, Context};
use std::time::Duration;

impl WorkbenchApp {
    pub fn select_case(&mut self, id: u8, cx: &mut Context<Self>) {
        if self.predict_busy {
            return;
        }
        if self.selected_case_id != id {
            self.tasks.invalidate_kind(TaskKind::SinglePredict);
            self.predict_seq += 1;
            self.selected_case_id = id;
            self.single_result = None;
            self.predict_error = None;
            self.sync_busy_from_tasks();
            cx.notify();
        }
    }

    pub fn set_manual_field_value(
        &mut self,
        field_name: String,
        value: String,
        sync_input: bool,
        cx: &mut Context<Self>,
    ) {
        if value.is_empty() {
            self.manual_fields.remove(&field_name);
        } else {
            self.manual_fields.insert(field_name.clone(), value.clone());
            self.manual_allow_all_missing = false;
        }
        if sync_input && let Some(inp) = self.manual_field_inputs.get(&field_name) {
            let cur = inp.read(cx).text().to_owned();
            if cur != value {
                inp.update(cx, |i, cx| i.set_text(value, cx));
            }
        }
        self.manual_dirty = self.manual_fields != self.manual_initial_fields;
        // Immediately invalidate any in-flight or displayed prediction when manual form changes!
        self.tasks.invalidate_kind(TaskKind::SinglePredict);
        self.predict_seq += 1;
        self.single_result = None;
        self.predict_error = None;
        self.sync_busy_from_tasks();
        cx.notify();
    }

    pub fn fill_demo_manual_sample(&mut self, cx: &mut Context<Self>) {
        let sample = demo_manual_sample();
        let count = sample.len();
        self.manual_fields = sample.clone();
        self.manual_initial_fields = sample;
        self.manual_dirty = false;
        self.manual_source_label = Some("人工範例欄位（使用者主動帶入）".into());
        self.manual_source_stable_row_id = None;
        self.manual_source_is_demo_sample = true;
        self.manual_allow_all_missing = false;
        self.tasks.invalidate_kind(TaskKind::SinglePredict);
        self.predict_seq += 1;
        self.single_result = None;
        self.predict_error = None;
        self.sync_busy_from_tasks();
        self.sync_all_manual_field_inputs(cx);
        self.push_toast(
            ToastLevel::Info,
            "已帶入人工範例欄位",
            format!("已於表單填入 {count} 個人工範例欄位，請檢視內容後按「執行預測」。"),
        );
        cx.notify();
    }

    pub fn load_selected_dataset_row_into_manual_form(&mut self, cx: &mut Context<Self>) {
        let Some((rid, map)) = self.dataset.as_ref().and_then(|d| d.selected_row_map()) else {
            self.push_toast(
                ToastLevel::Warning,
                "尚未選取資料列",
                "請先載入資料並選取一筆資料列。",
            );
            return;
        };
        let label = self
            .dataset
            .as_ref()
            .map(|d| {
                if d.is_dirty() {
                    format!("{} · 資料列 #{rid}（含編輯值）", d.source.label)
                } else {
                    format!("{} · 資料列 #{rid}", d.source.label)
                }
            })
            .unwrap_or_else(|| format!("資料列 #{rid}"));

        self.manual_fields = map.clone();
        self.manual_initial_fields = map;
        self.manual_dirty = false;
        self.manual_source_label = Some(label);
        self.manual_source_stable_row_id = Some(rid);
        self.manual_source_is_demo_sample = false;
        self.manual_allow_all_missing = false;
        self.tasks.invalidate_kind(TaskKind::SinglePredict);
        self.predict_seq += 1;
        self.single_result = None;
        self.predict_error = None;
        self.sync_busy_from_tasks();
        self.sync_all_manual_field_inputs(cx);
        cx.notify();
    }

    pub fn clear_manual_form(&mut self, cx: &mut Context<Self>) {
        self.manual_fields.clear();
        self.manual_initial_fields.clear();
        self.manual_dirty = false;
        self.manual_source_label = None;
        self.manual_source_stable_row_id = None;
        self.manual_source_is_demo_sample = false;
        self.manual_allow_all_missing = false;
        self.tasks.invalidate_kind(TaskKind::SinglePredict);
        self.predict_seq += 1;
        self.single_result = None;
        self.predict_error = None;
        self.sync_busy_from_tasks();
        self.sync_all_manual_field_inputs(cx);
        cx.notify();
    }

    /// Runs single prediction strictly from the currently entered manual form.
    /// P0-3 GUARANTEE:
    /// - Blank form (0 non-whitespace fields, unless user explicitly opts into all-missing) is
    ///   BLOCKED BEFORE spawning any Python worker or sending any RPC!
    /// - NEVER silently substitutes synthetic demo case A01 or previous cases!
    pub fn run_single_prediction(&mut self, cx: &mut Context<Self>) {
        if self.prediction_worker_busy() {
            self.push_toast(
                ToastLevel::Warning,
                "批次預測執行中",
                "請等待目前批次預測完成或取消後再執行單筆推論。",
            );
            return;
        }
        let Some(active_model) = self.active_model().cloned() else {
            self.predict_error =
                Some("目前沒有已選用的預測模型，請先於「本機模型」選擇模型。".into());
            cx.notify();
            return;
        };
        if !active_model.usable {
            self.predict_error = Some(format!(
                "目前模型「{}」不可用於推論（狀態：{}），請檢查模型上下文或執行環境。",
                active_model.name, active_model.status_label
            ));
            cx.notify();
            return;
        }

        // Strict P0-3 preflight validation (ZERO Python RPC on blank / whitespace / NaN / Inf / invalid!)
        let eval = match validate_manual_prediction_request(
            &active_model,
            &self.manual_fields,
            self.manual_allow_all_missing,
        ) {
            Ok(ev) => ev,
            Err(err) => {
                let reason = err.message_zh();
                self.single_result = None;
                self.predict_error = Some(reason.clone());
                self.push_toast(ToastLevel::Warning, "無法執行預測", reason);
                cx.notify();
                return;
            }
        };

        let active_id = self.active_model_id.clone();
        // R4 starts a CUDA worker, fits the private context and then scores the row.
        let timeout = if self.active_model().is_some_and(|m| m.engine == "r4_a1_optimized") {
            Duration::from_secs(60 + 600 + 1800 + 60)
        } else {
            Duration::from_secs(120)
        };
        let manual = self.manual_fields.clone();
        let source_rid = self.manual_source_stable_row_id;
        let explicit_all_missing = self.manual_allow_all_missing && eval.filled_count == 0;
        let synthetic_authorized = self.manual_source_is_demo_sample
            || self.synthetic_demo_test_authorized
            || self
                .dataset
                .as_ref()
                .is_some_and(|d| source_rid.is_some() && d.source.kind.is_synthetic());

        // Built-in demo model requires explicit synthetic authorization for imported dataset rows
        if self.active_model_id == "demo" && source_rid.is_some() && !synthetic_authorized {
            let msg = "目前使用中模型為「人工示範模型」，不可直接對外部匯入資料列執行推論。請切換至正式模型，或明確啟用人工驗收模式。";
            self.single_result = None;
            self.predict_error = Some(msg.into());
            self.push_toast(ToastLevel::Warning, "示範模型資料隔離保護", msg);
            cx.notify();
            return;
        }

        let src = if let Some(rid) = source_rid {
            PredictionSource::DatasetRow { stable_row_id: rid }
        } else if self.manual_source_is_demo_sample && !self.manual_dirty {
            PredictionSource::SyntheticFixture {
                fixture_name: "人工範例欄位（使用者主動帶入）".into(),
            }
        } else {
            PredictionSource::ManualForm
        };
        let source_label = self
            .manual_source_label
            .clone()
            .unwrap_or_else(|| src.label_zh());
        let ds_id = source_rid.and_then(|_| self.dataset.as_ref().map(|d| d.dataset_id.clone()));
        let ds_rev = source_rid.and_then(|_| self.dataset.as_ref().map(|d| d.revision));
        let worker = self.worker.clone();

        self.predict_seq += 1;
        let handle = self.tasks.start_task(
            TaskKind::SinglePredict,
            "Python 推論執行中…",
            self.current_task_context(),
        );
        self.single_result = None;
        self.predict_error = None;
        self.sync_busy_from_tasks();
        self.refresh_prediction_progress(cx);
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.predict_dataset_row_with_options(
                &manual,
                source_rid,
                ds_id,
                ds_rev,
                Some(active_id),
                synthetic_authorized || active_model.demo,
                explicit_all_missing,
                false,
                src,
                Some(source_label),
                timeout,
            )
        });

        let check = if source_rid.is_some() {
            TaskContextCheck::DATASET_AND_MODEL
        } else {
            TaskContextCheck::MODEL_ONLY
        };

        cx.spawn(async move |this, cx| {
            let outcome = task.await;
            let _ = this.update(cx, |app, cx| {
                app.worker_status = app.worker.status();
                let err_obj = outcome
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("SINGLE_PREDICT_ERR", e.to_string(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    check,
                    err_obj,
                    false,
                );
                // ALWAYS sync busy flags from TaskCoordinator so stale/superseded completions
                // NEVER wedge predict_busy OR prematurely clear a newer prediction's busy state!
                app.sync_busy_from_tasks();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                match outcome {
                    Ok(res) => {
                        app.single_result = Some(res);
                        app.predict_error = None;
                    }
                    Err(e) => {
                        app.predict_error = Some(e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Predicts a specific `StableRowId` directly from `DatasetStore` (ALWAYS using live edited cells!).
    pub fn predict_dataset_stable_row(
        &mut self,
        stable_row_id: u64,
        from_assistant: bool,
        cx: &mut Context<Self>,
    ) {
        if self.prediction_worker_busy() {
            return;
        }
        let Some(ds) = &self.dataset else {
            self.push_toast(
                ToastLevel::Warning,
                "尚未載入資料集",
                "請先載入 CSV 或 Excel 資料。",
            );
            return;
        };
        let Some(fields) = ds.row_as_map_by_stable_id(stable_row_id) else {
            self.push_toast(
                ToastLevel::Error,
                "找不到指定資料列",
                format!("目前資料集中不存在 StableRowId #{stable_row_id}。"),
            );
            return;
        };
        let ds_id = ds.dataset_id.clone();
        let ds_rev = ds.revision;
        let is_synth = ds.source.kind.is_synthetic();
        let active_is_builtin_demo = self.active_model_id == "demo";
        let synthetic_authorized = is_synth || self.synthetic_demo_test_authorized;

        if active_is_builtin_demo && !synthetic_authorized {
            let msg = "目前為人工示範模型，不可對未授權外部資料列執行推論；請切換至正式模型或明確啟用人工驗收模式。";
            self.predict_error = Some(msg.into());
            self.push_toast(ToastLevel::Warning, "模型相容性攔截", msg);
            cx.notify();
            return;
        }

        let label = format!(
            "{} · 資料列 #{stable_row_id}{}",
            ds.source.label,
            if ds.is_dirty() {
                "（含已編輯數值）"
            } else {
                ""
            }
        );

        let active_id = self.active_model_id.clone();
        // R4 starts a CUDA worker, fits the private context and then scores the row.
        let timeout = if self.active_model().is_some_and(|m| m.engine == "r4_a1_optimized") {
            Duration::from_secs(60 + 600 + 1800 + 60)
        } else {
            Duration::from_secs(120)
        };
        let worker = self.worker.clone();
        let src = if from_assistant {
            PredictionSource::AssistantConfirmedSelection {
                target_label: format!("資料列 #{stable_row_id}"),
                stable_row_id: Some(stable_row_id),
            }
        } else {
            PredictionSource::DatasetSelection {
                stable_row_ids: vec![stable_row_id],
            }
        };

        self.predict_seq += 1;
        let handle = self.tasks.start_task(
            TaskKind::SinglePredict,
            format!("正在預測資料列 #{stable_row_id}…"),
            self.current_task_context(),
        );
        self.single_result = None;
        self.predict_error = None;
        self.sync_busy_from_tasks();
        self.refresh_prediction_progress(cx);
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.predict_dataset_row_with_options(
                &fields,
                Some(stable_row_id),
                Some(ds_id),
                Some(ds_rev),
                Some(active_id),
                synthetic_authorized,
                false,
                false,
                src,
                Some(label),
                timeout,
            )
        });

        cx.spawn(async move |this, cx| {
            let outcome = task.await;
            let _ = this.update(cx, |app, cx| {
                app.worker_status = app.worker.status();
                let err_obj = outcome
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("ROW_PREDICT_ERR", e.to_string(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::DATASET_AND_MODEL,
                    err_obj,
                    false,
                );
                app.sync_busy_from_tasks();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                match outcome {
                    Ok(res) => {
                        app.single_result = Some(res);
                        app.predict_error = None;
                    }
                    Err(e) => {
                        app.predict_error = Some(e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Runs an EXPLICIT synthetic demo case (A01..=A03) ONLY when the user explicitly clicks a
    /// demo case button in the Synthetic Demo Strip (or explicit benchmark script).
    /// NEVER called implicitly from blank formal manual forms!
    pub fn run_demo_case_prediction(&mut self, case_id: u8, cx: &mut Context<Self>) {
        if self.prediction_worker_busy() {
            return;
        }
        self.selected_case_id = case_id;
        let worker = self.worker.clone();
        self.predict_seq += 1;
        let handle = self.tasks.start_task(
            TaskKind::SinglePredict,
            format!("正在執行人工示範案例 A0{case_id} 推論…"),
            self.current_task_context(),
        );
        self.single_result = None;
        self.predict_error = None;
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.predict_demo_case(case_id, false, Duration::from_secs(90))
        });

        cx.spawn(async move |this, cx| {
            let outcome = task.await;
            let _ = this.update(cx, |app, cx| {
                app.worker_status = app.worker.status();
                let err_obj = outcome
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("DEMO_PREDICT_ERR", e.to_string(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::MODEL_ONLY,
                    err_obj,
                    false,
                );
                app.sync_busy_from_tasks();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                match outcome {
                    Ok(res) => {
                        app.single_result = Some(res);
                        app.predict_error = None;
                    }
                    Err(e) => {
                        app.predict_error = Some(e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn cancel_prediction(&mut self, cx: &mut Context<Self>) {
        if !self.prediction_worker_busy() || self.cancelling_worker {
            return;
        }
        self.cancelling_worker = true;
        self.predict_seq += 1;
        self.tasks.cancel_kind(TaskKind::SinglePredict);
        self.tasks.cancel_kind(TaskKind::BatchPredict);
        self.tasks.cancel_kind(TaskKind::ModelWarmUnload);
        self.batch_progress = None;
        self.sync_busy_from_tasks();
        let worker = self.worker.clone();
        let cleanup = cx.background_spawn(async move { worker.cancel_active() });
        cx.spawn(async move |this, cx| {
            cleanup.await;
            let _ = this.update(cx, |app, cx| {
                app.cancelling_worker = false;
                app.predict_error = Some("已取消本次模型作業。".into());
                app.worker_status = app.worker.status();
                for model in &mut app.models {
                    model.loaded = false;
                }
                app.push_toast(ToastLevel::Warning, "已取消模型作業", "推論程序已結束，可以重新執行。");
                cx.notify();
            });
        }).detach();
        cx.notify();
    }
}
