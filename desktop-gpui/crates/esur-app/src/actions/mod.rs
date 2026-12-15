//! Modular async & resource-safe actions for `esur-app`.
//!
//! Strictly split by domain responsibility (zero blocking I/O or Python calls on UI thread).

pub mod assistant;
pub mod automation;
pub mod batch;
pub mod data;
pub mod flow;
pub mod models;
pub mod prediction;
pub mod settings;
pub mod thresholds;
pub mod training;

use crate::state::{ActiveModal, PendingProtectedAction, WorkbenchApp};
use esur_core::{
    StructuredTaskError, TaskCompletionDisposition, TaskContextCheck, TaskContextSnapshot,
    TaskKind, ToastLevel, WorkspacePage,
};
use esur_flow::FlowTemplate;
use gpui::{AppContext, Context};

pub fn log_automation_event(event: &str) {
    if let Ok(path) = std::env::var("ESUR_GPUI_LOG")
        && (path.contains("gpui-phase4")
            || path.contains("gpui-phase3")
            || path.contains("gpui-phase2")
            || path.contains("native-lab")
            || path.contains("formal-r4-performance"))
    {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0);
            let _ = writeln!(f, "{ms}\t{event}");
        }
    }
}

pub fn has_automation_signal(signal: &str) -> bool {
    if let Ok(path) = std::env::var("ESUR_GPUI_LOG")
        && (path.contains("gpui-phase4")
            || path.contains("gpui-phase3")
            || path.contains("gpui-phase2")
            || path.contains("native-lab")
            || path.contains("formal-r4-performance"))
    {
        return std::path::Path::new(&format!("{path}.{signal}")).exists();
    }
    false
}

impl WorkbenchApp {
    pub fn prediction_worker_busy(&self) -> bool {
        self.predict_busy || self.batch_busy || self.cancelling_worker
            || self.tasks.is_kind_busy(TaskKind::ModelWarmUnload)
    }

    pub fn refresh_prediction_progress(&self, cx: &mut Context<Self>) {
        use std::time::Duration;
        cx.spawn(async move |this, cx| {
            let timer = cx.background_executor().clone();
            loop {
                timer.timer(Duration::from_secs(1)).await;
                if !this.update(cx, |app, cx| {
                    if app.prediction_worker_busy() {
                        cx.notify();
                        true
                    } else {
                        false
                    }
                }).unwrap_or(false) {
                    break;
                }
            }
        }).detach();
    }

    pub fn current_task_context(&self) -> TaskContextSnapshot {
        let model_ver = self
            .active_model()
            .map(|m| m.version.clone())
            .unwrap_or_default();
        TaskContextSnapshot {
            dataset_id: self.dataset.as_ref().map(|d| d.dataset_id.clone()),
            dataset_revision: self.dataset.as_ref().map(|d| d.revision),
            model_id: self.active_model_id.clone(),
            model_version: model_ver,
        }
    }

    /// Synchronizes convenience busy flags from the authoritative `TaskCoordinator`
    /// so no single stale task can ever wedge or prematurely clear another task's busy state!
    pub fn sync_busy_from_tasks(&mut self) {
        self.predict_busy = self.tasks.is_kind_busy(TaskKind::SinglePredict);
        self.batch_busy = self.tasks.is_kind_busy(TaskKind::BatchPredict);
        self.table_loading = self.tasks.is_kind_busy(TaskKind::DatasetLoad);
        self.train_busy = self.tasks.is_kind_busy(TaskKind::ManualTrain)
            || self.tasks.is_kind_busy(TaskKind::AutonomousTrain);
        self.assistant_busy = self.tasks.is_kind_busy(TaskKind::AssistantStream);
        self.busy_message = self.tasks.primary_busy_message();
    }

    /// Summarizes all unsaved user modifications across Dataset, Flow Editor, Thresholds, and Manual Form.
    pub fn dirty_items(&self, cx: &Context<Self>) -> Vec<String> {
        let mut items = Vec::new();
        if let Some(ds) = &self.dataset
            && ds.is_dirty()
        {
            items.push(format!(
                "資料表「{}」有 {} 筆未儲存儲存格修改",
                ds.source.label,
                ds.edited_cell_count()
            ));
        }
        if self.flow_canvas.read(cx).is_dirty() {
            items.push("流程編輯器有尚未儲存的節點或連線修改".into());
        }
        if self.cal_dirty {
            items.push("門檻最佳化有尚未另存的新門檻設定".into());
        }
        if self.manual_dirty {
            items.push("手動預測表單有尚未預測或清空的輸入修改".into());
        }
        if self.manual_train.train_f1.is_some() && self.manual_train.saved_model_id.is_none() {
            items.push("手動訓練有尚未儲存的新模型".into());
        }
        items
    }

    pub fn has_unsaved_dataset(&self) -> bool {
        self.dataset.as_ref().is_some_and(|d| d.is_dirty())
    }

    pub fn has_unsaved_flow(&self, cx: &Context<Self>) -> bool {
        self.flow_canvas.read(cx).is_dirty()
    }

    // -------------------------------------------------------------------------
    // Non-destructive Cache Releases (NEVER destroy user data, edits, or saved flow documents!)
    // -------------------------------------------------------------------------

    /// 1. Release Render Cache (canvas frame timing & edge geometry caches only).
    pub fn release_render_cache(&mut self, cx: &mut Context<Self>) {
        self.flow_canvas.update(cx, |fc, cx| {
            fc.reset_frame_stats();
            cx.notify();
        });
        self.push_toast(
            ToastLevel::Info,
            "已釋放畫面快取",
            "僅清除渲染與效能統計快取，未變更您的資料集、編輯內容或已儲存流程文件。",
        );
        cx.notify();
    }

    /// 2. Release Model Cache (async `unload_models` on Python worker; zero UI freeze, zero data loss).
    pub fn release_model_cache(&mut self, cx: &mut Context<Self>) {
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::CacheRelease,
            "正在背景釋放模型快取…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();
        let task = cx.background_spawn(async move { worker.unload_models() });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("CACHE_RELEASE_ERR", e.to_string(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::NONE,
                    err_obj,
                    false,
                );
                app.sync_busy_from_tasks();
                app.worker_status = app.worker.status();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                for m in &mut app.models {
                    m.loaded = false;
                }
                match res {
                    Ok(n) => app.push_toast(
                        ToastLevel::Info,
                        "已釋放模型快取",
                        format!("已卸載 {n} 個模型權重，您的資料與已儲存流程完整保留。"),
                    ),
                    Err(e) => {
                        app.push_toast(ToastLevel::Warning, "釋放模型快取提示", e.to_string())
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// 3. Unload Python Worker (async graceful shutdown; zero data loss).
    pub fn unload_python_worker(&mut self, cx: &mut Context<Self>) {
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::CacheRelease,
            "正在結束常駐 Python Worker…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();
        let task = cx.background_spawn(async move { worker.shutdown() });
        cx.spawn(async move |this, cx| {
            let _ = task.await;
            let _ = this.update(cx, |app, cx| {
                let _ = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::NONE,
                    None,
                    false,
                );
                app.sync_busy_from_tasks();
                app.worker_status = app.worker.status();
                for m in &mut app.models {
                    m.loaded = false;
                }
                app.push_toast(
                    ToastLevel::Info,
                    "已卸載 Python Worker",
                    "下次執行預測或模型操作時將自動重啟並同步選用模型。",
                );
                cx.notify();
            });
        })
        .detach();
    }

    /// 4. Release Derived Data Cache (clears synthetic benchmark score buffers without touching user dataset!).
    pub fn release_derived_data_cache(&mut self, cx: &mut Context<Self>) {
        if self.threshold_synthetic_mode {
            self.threshold_engine = None;
            self.threshold_eval = None;
            self.threshold_base_eval = None;
            self.threshold_synthetic_mode = false;
        }
        self.batch_progress = None;
        self.push_toast(
            ToastLevel::Info,
            "已釋放衍生運算快取",
            "已回收暫時運算快取，未影響您已載入的資料集、修改或流程文件。",
        );
        cx.notify();
    }

    /// Async Worker Health Check (NEVER blocks the GPUI UI thread!).
    pub fn run_worker_health_check(&mut self, cx: &mut Context<Self>) {
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::HealthCheck,
            "正在執行 Worker 健康檢查…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();
        let task = cx.background_spawn(async move { worker.health_check() });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("HEALTH_CHECK_ERR", e.to_string(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::NONE,
                    err_obj,
                    false,
                );
                app.sync_busy_from_tasks();
                app.worker_status = app.worker.status();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                match res {
                    Ok(h) => app.push_toast(
                        ToastLevel::Success,
                        "Worker 健康檢查通過",
                        format!(
                            "PID {} · Python {} · 已載入 {:?}",
                            h.pid, h.python_version, h.loaded_models
                        ),
                    ),
                    Err(e) => {
                        app.push_toast(ToastLevel::Error, "Worker 健康檢查失敗", e.to_string())
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    // -------------------------------------------------------------------------
    // User-Confirmed Destructive Operations (ALWAYS guarded by UnsavedChanges modal!)
    // -------------------------------------------------------------------------

    pub fn request_close_dataset(&mut self, cx: &mut Context<Self>) {
        self.request_protected_action(PendingProtectedAction::CloseDataset, cx);
    }

    pub fn request_reset_analysis(&mut self, cx: &mut Context<Self>) {
        self.request_protected_action(PendingProtectedAction::ResetAnalysis, cx);
    }

    pub fn request_reset_flow_draft(&mut self, cx: &mut Context<Self>) {
        self.request_protected_action(PendingProtectedAction::ResetFlowDraft, cx);
    }

    pub fn request_reset_workspace(&mut self, cx: &mut Context<Self>) {
        self.request_protected_action(PendingProtectedAction::ResetWorkspace, cx);
    }

    pub fn request_protected_action(
        &mut self,
        action: PendingProtectedAction,
        cx: &mut Context<Self>,
    ) {
        let relevant_dirty: Vec<String> = match &action {
            PendingProtectedAction::CloseDataset | PendingProtectedAction::LoadNewDataset(_) => {
                if let Some(ds) = &self.dataset {
                    if ds.is_dirty() {
                        vec![format!(
                            "資料表「{}」有 {} 筆未儲存修改",
                            ds.source.label,
                            ds.edited_cell_count()
                        )]
                    } else {
                        vec![]
                    }
                } else {
                    vec![]
                }
            }
            PendingProtectedAction::ResetFlowDraft
            | PendingProtectedAction::LoadTemplateFlow(_)
            | PendingProtectedAction::OpenFlowDocument(_) => {
                if self.has_unsaved_flow(cx) {
                    vec!["流程編輯器有未儲存的節點或連線修改".into()]
                } else {
                    vec![]
                }
            }
            PendingProtectedAction::ResetAnalysis => {
                if self.cal_dirty {
                    vec!["門檻最佳化有尚未另存的調整值".into()]
                } else {
                    vec![]
                }
            }
            PendingProtectedAction::SwitchModel(_) => {
                if self.cal_dirty {
                    vec!["切換模型將清除目前尚未另存的門檻校正調整".into()]
                } else {
                    vec![]
                }
            }
            PendingProtectedAction::ResetWorkspace => self.dirty_items(cx),
        };

        if relevant_dirty.is_empty() {
            self.execute_protected_action(action, cx);
        } else {
            self.active_modal = Some(ActiveModal::UnsavedChanges {
                action,
                summary: relevant_dirty.join("；"),
                can_save_dataset: self.has_unsaved_dataset(),
                can_save_flow: self.has_unsaved_flow(cx),
            });
            cx.notify();
        }
    }

    pub fn execute_protected_action(
        &mut self,
        action: PendingProtectedAction,
        cx: &mut Context<Self>,
    ) {
        self.active_modal = None;
        match action {
            PendingProtectedAction::CloseDataset => {
                self.tasks.invalidate_kind(TaskKind::BatchPredict);
                self.tasks.invalidate_kind(TaskKind::EligibilityCheck);
                self.dataset = None;
                self.batch_result = None;
                self.batch_eligibility = None;
                self.settings.preview_open = false;
                self.sync_busy_from_tasks();
                self.push_toast(
                    ToastLevel::Info,
                    "已關閉資料集",
                    "資料表與暫存篩選狀態已釋放。",
                );
            }
            PendingProtectedAction::ResetAnalysis => {
                self.tasks.invalidate_kind(TaskKind::SinglePredict);
                self.tasks.invalidate_kind(TaskKind::BatchPredict);
                self.tasks.invalidate_kind(TaskKind::Calibration);
                self.predict_seq += 1;
                self.single_result = None;
                self.batch_result = None;
                self.predict_error = None;
                self.inspected_batch_row_idx = None;
                self.threshold_engine = None;
                self.threshold_eval = None;
                self.threshold_base_eval = None;
                self.cal_backend_state = None;
                self.cal_token = None;
                self.cal_dirty = false;
                self.threshold_synthetic_mode = false;
                self.sync_busy_from_tasks();
                self.push_toast(
                    ToastLevel::Info,
                    "已重設分析結果",
                    "預測結果與門檻評估已清除。",
                );
            }
            PendingProtectedAction::ResetFlowDraft => {
                // P0-1 FIX: Creates a brand-new working FlowDocument; NEVER deletes any User Saved Document!
                self.reset_working_flow_to_template(FlowTemplate::DualBlend, cx);
                self.push_toast(
                    ToastLevel::Info,
                    "已重設流程草稿",
                    "目前工作畫布已還原為預設範本（先前已儲存的流程文件完整保留於最近流程）。",
                );
            }
            PendingProtectedAction::LoadTemplateFlow(tpl) => {
                self.reset_working_flow_to_template(tpl, cx);
            }
            PendingProtectedAction::OpenFlowDocument(path) => {
                self.open_flow_document_unchecked(path, cx);
            }
            PendingProtectedAction::ResetWorkspace => {
                self.tasks.cancel_all();
                self.dataset = None;
                self.predict_seq += 1;
                self.single_result = None;
                self.batch_result = None;
                self.batch_eligibility = None;
                self.predict_error = None;
                self.clear_manual_form(cx);
                self.threshold_engine = None;
                self.threshold_eval = None;
                self.threshold_base_eval = None;
                self.cal_backend_state = None;
                self.cal_token = None;
                self.cal_dirty = false;
                self.threshold_synthetic_mode = false;
                self.settings.preview_open = false;
                // Reset working flow without deleting any user-saved flow documents!
                self.reset_working_flow_to_template(FlowTemplate::DualBlend, cx);
                self.sync_busy_from_tasks();
                self.unload_python_worker(cx);
                self.navigate(WorkspacePage::Predict, cx);
                self.push_toast(
                    ToastLevel::Info,
                    "工作區已重設",
                    "工作狀態與 Worker 均已安全釋放，已儲存之流程與資料檔案完整保留。",
                );
            }
            PendingProtectedAction::LoadNewDataset(path) => {
                self.load_data_file_path_unchecked(path, cx);
            }
            PendingProtectedAction::SwitchModel(model_id) => {
                self.select_active_model_unchecked(model_id, cx);
            }
        }
        cx.notify();
    }
}
