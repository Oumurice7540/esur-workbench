//! Authoritative batch prediction & full-dataset CSV export actions (Phase 4 P0-4 & P0-5).
//!
//! Guarantees:
//! - Enforces unified `PredictionEligibility` checked by the Python backend BEFORE running batch
//!   prediction (NEVER shows "missing required columns" and "prediction succeeded" simultaneously!).
//! - Uses `DatasetStore::prepare_managed_batch_snapshot` so live cell edits & active filters
//!   ALWAYS enter Python batch inference (NEVER silently re-opening stale raw CSV!).
//! - Uses `WorkerManager::predict_snapshot_batch` + `parse_batch_prediction_result` so
//!   authoritative full totals (`total`, `positives`, `negatives`, `shown`, `truncated`) are
//!   NEVER recomputed from 2,000-row preview slices.
//! - Uses `TaskCoordinator` (`TaskContextCheck::MODEL_AND_DATASET`) so stale/superseded callbacks
//!   NEVER overwrite results or wedge `batch_busy`!

use crate::state::WorkbenchApp;
use esur_core::{
    EligibilityStatus, PredictionEligibility, StructuredTaskError, TaskCompletionDisposition,
    TaskContextCheck, TaskKind, ToastLevel, WorkspacePage,
};
use esur_platform::dialogs::{FileFilter, pick_save_file};
use gpui::{AppContext, Context};
use std::time::Duration;

// Match the R4 external Worker's per-chunk budget. Both branches may run in a chunk.
fn r4_batch_rpc_budget(rows: usize) -> u64 {
    let chunks = rows.saturating_add(63) / 64;
    (chunks as u64).saturating_mul(3720).clamp(3600, 604800)
}

impl WorkbenchApp {
    /// Queries the Python backend for the single authoritative `PredictionEligibility` status
    /// for `(active_model_id, current dataset columns, synthetic authorization)`.
    /// NEVER silently defaults to `compatible = true` on validation failure!
    pub fn refresh_batch_eligibility(&mut self, cx: &mut Context<Self>) {
        let Some(ds) = &self.dataset else {
            self.tasks.invalidate_kind(TaskKind::EligibilityCheck);
            self.batch_eligibility = None;
            self.sync_busy_from_tasks();
            cx.notify();
            return;
        };

        let model_id = self.active_model_id.clone();
        let csv_path = ds.source.path.clone();
        let synthetic_authorized =
            ds.source.kind.is_synthetic() || self.synthetic_demo_test_authorized;
        let worker = self.worker.clone();

        let handle = self.tasks.start_task(
            TaskKind::EligibilityCheck,
            "正在驗證模型與資料集相容性…",
            self.current_task_context(),
        );
        self.batch_eligibility = Some(PredictionEligibility::pending(model_id.clone()));
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.check_prediction_eligibility(
                Some(model_id),
                "batch_dataset",
                csv_path.as_deref(),
                synthetic_authorized,
                Duration::from_secs(45),
            )
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.worker_status = app.worker.status();
                let err_obj = res.as_ref().err().map(|e| {
                    StructuredTaskError::new("ELIGIBILITY_CHECK_ERR", e.to_string(), true)
                });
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
                match res {
                    Ok(elig) => {
                        app.batch_eligibility = Some(elig);
                    }
                    Err(e) => {
                        // NEVER silently mark compatible=true when validation fails!
                        app.batch_eligibility = Some(PredictionEligibility::validation_failed(
                            app.active_model_id.clone(),
                            e.to_string(),
                        ));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn authorize_synthetic_demo_testing(&mut self, enabled: bool, cx: &mut Context<Self>) {
        self.synthetic_demo_test_authorized = enabled;
        self.batch_result = None;
        self.refresh_batch_eligibility(cx);
    }

    pub fn run_batch_prediction(&mut self, filtered_only: bool, cx: &mut Context<Self>) {
        if self.prediction_worker_busy() {
            return;
        }
        let Some(ds) = &self.dataset else {
            self.push_toast(
                ToastLevel::Warning,
                "尚未載入批次資料",
                "請先匯入 CSV 或 Excel 檔案。",
            );
            return;
        };

        // P0-4 Unified Eligibility Gate (identical rule across button, shortcut, assistant & backend!)
        if let Some(elig) = &self.batch_eligibility
            && !elig.can_predict
        {
            self.push_toast(
                ToastLevel::Warning,
                format!("批次預測已攔截（{}）", elig.status.label_zh()),
                elig.summary_banner(),
            );
            cx.notify();
            return;
        }

        // Strict built-in demo-model isolation: NEVER auto-bypass solely because active_model == "demo"!
        let synthetic_authorized =
            ds.source.kind.is_synthetic() || self.synthetic_demo_test_authorized;
        if self.active_model_id == "demo" && !synthetic_authorized {
            let msg =
                "目前使用中模型為「人工示範模型」，未經明確授權不可對外部匯入資料執行批次推論。";
            self.batch_eligibility = Some(PredictionEligibility {
                status: EligibilityStatus::DemoOnly,
                can_predict: false,
                compatible: false,
                model_id: self.active_model_id.clone(),
                total_rows: ds.row_count(),
                missing_required_fields: Vec::new(),
                missing_optional_fields: Vec::new(),
                invalid_type_fields: Vec::new(),
                warnings: Vec::new(),
                errors: vec![msg.into()],
                reason: msg.into(),
                synthetic_authorized: false,
            });
            self.push_toast(ToastLevel::Warning, "示範模型阻擋外部資料", msg);
            cx.notify();
            return;
        }

        let snap_dir = self.paths.sessions_dir.join("batch-snapshots");
        let snapshot = match ds.prepare_managed_batch_snapshot(&snap_dir, filtered_only) {
            Ok(s) => s,
            Err(e) => {
                self.push_toast(ToastLevel::Error, "建立批次資料快照失敗", e);
                return;
            }
        };

        let expected_model_id = self.active_model_id.clone();
        let row_count = snapshot.stable_row_ids.len();
        let timeout = if self.active_model().is_some_and(|m| m.engine == "r4_a1_optimized") {
            Duration::from_secs(60 + 600 + r4_batch_rpc_budget(row_count) + 60)
        } else {
            Duration::from_secs(600)
        };
        let worker = self.worker.clone();

        self.predict_seq += 1;
        let handle = self.tasks.start_task(
            TaskKind::BatchPredict,
            format!("正在執行批次模型推論（{row_count} 筆）…"),
            self.current_task_context(),
        );
        self.batch_result = None;
        self.inspected_batch_row_idx = None;
        self.batch_progress = Some((0, row_count));
        self.sync_busy_from_tasks();
        self.refresh_prediction_progress(cx);
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.predict_snapshot_batch(
                &snapshot.csv_path,
                snapshot.temporary,
                &snapshot.filename,
                Some(&snapshot.stable_row_ids),
                Some(snapshot.dataset_id),
                Some(snapshot.dataset_revision),
                Some(expected_model_id),
                synthetic_authorized,
                timeout,
            )
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.worker_status = app.worker.status();
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("BATCH_PREDICT_ERR", e.to_string(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::DATASET_AND_MODEL,
                    err_obj,
                    false,
                );
                app.batch_progress = None;
                app.sync_busy_from_tasks();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                match res {
                    Ok(batch) => {
                        if let Some(ds) = app.dataset.as_mut() {
                            ds.record_prediction_snapshot(
                                batch.model_id.clone(),
                                batch.model_version.clone().unwrap_or_default(),
                                batch.total_rows,
                                batch.positive_count,
                                batch.negative_count,
                            );
                        }
                        let trunc_note = if batch.truncated {
                            format!("（表格預覽前 {} 筆，完整結果可匯出 CSV）", batch.shown_rows)
                        } else {
                            String::new()
                        };
                        app.push_toast(
                            ToastLevel::Success,
                            "批次預測完成",
                            format!(
                                "共 {} 筆 · 陽性 {} · 陰性 {}{}",
                                batch.total_rows,
                                batch.positive_count,
                                batch.negative_count,
                                trunc_note
                            ),
                        );
                        app.batch_result = Some(batch);
                    }
                    Err(e) => {
                        app.push_toast(ToastLevel::Error, "批次預測失敗", e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn inspect_batch_row(&mut self, row_idx: usize, cx: &mut Context<Self>) {
        let Some(batch) = &self.batch_result else {
            return;
        };
        let Some(row) = batch.rows.get(row_idx).cloned() else {
            return;
        };
        self.inspected_batch_row_idx = Some(row_idx);
        if let Some(rid) = row.stable_row_id {
            if let Some(ds) = self.dataset.as_mut() {
                ds.select_stable_row(Some(rid));
            }
            self.predict_dataset_stable_row(rid, false, cx);
        }
        cx.notify();
    }

    pub fn export_batch_results_csv(&mut self, cx: &mut Context<Self>) {
        let default_name = self
            .batch_result
            .as_ref()
            .map(|b| {
                let stem = b
                    .filename
                    .trim_end_matches(".csv")
                    .trim_end_matches(".xlsx");
                format!("{stem}_predictions.csv")
            })
            .unwrap_or_else(|| "esur_batch_predictions.csv".into());

        let Some(dest) = pick_save_file(
            "匯出完整批次預測結果 CSV",
            &default_name,
            &[FileFilter {
                label: "CSV 檔案 (*.csv)",
                pattern: "*.csv",
            }],
        ) else {
            return;
        };
        self.export_batch_results_to_path(dest, cx);
    }

    pub fn export_batch_results_to_path(
        &mut self,
        dest: std::path::PathBuf,
        cx: &mut Context<Self>,
    ) {
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::BatchPredict,
            "正在匯出完整批次預測結果 CSV…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();
        let task = cx.background_spawn(async move {
            worker.export_batch_prediction(&dest, Duration::from_secs(120))
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("BATCH_EXPORT_ERR", e.to_string(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::NONE,
                    err_obj,
                    false,
                );
                app.sync_busy_from_tasks();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                match res {
                    Ok(v) => app.push_toast(
                        ToastLevel::Success,
                        "批次預測匯出完成",
                        format!(
                            "已寫入 {} 筆完整預測結果。",
                            v.get("rows").and_then(|x| x.as_u64()).unwrap_or(0)
                        ),
                    ),
                    Err(e) => app.push_toast(ToastLevel::Error, "批次結果匯出失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn open_batch_mode_with_current_dataset(&mut self, cx: &mut Context<Self>) {
        self.navigate(WorkspacePage::Predict, cx);
        self.predict_mode = crate::state::PredictMode::Batch;
        if self.dataset.is_some() && self.batch_eligibility.is_none() {
            self.refresh_batch_eligibility(cx);
        }
        cx.notify();
    }
}
