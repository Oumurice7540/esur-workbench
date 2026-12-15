//! Model Catalog, `.esurmodel` preflight/import/export, context binding, warm/unload, and delete actions.

use crate::state::{ActiveModal, PendingProtectedAction, WorkbenchApp};
use esur_core::{
    ModelSummary, StructuredTaskError, TaskCompletionDisposition, TaskContextCheck, TaskKind,
    ToastLevel, parse_backend_model_summary,
};
use esur_model::inspect_esurmodel_archive;
use esur_platform::dialogs::{FileFilter, pick_folder, pick_open_file, pick_save_file};
use esur_training::AutonomousGoalSummary;
use gpui::{AppContext, Context};
use serde_json::json;
use std::{path::PathBuf, time::Duration};

impl WorkbenchApp {
    pub fn refresh_backend_models(&mut self, cx: &mut Context<Self>) {
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::ModelSync,
            "同步本機模型目錄中…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();
        let task = cx.background_spawn(async move {
            let info = worker.rpc("refresh", json!({}), Duration::from_secs(60))?;
            let catalog = worker
                .rpc("report_catalog", json!({}), Duration::from_secs(30))
                .ok();
            let goals = worker
                .rpc("autonomous_goals", json!({}), Duration::from_secs(30))
                .ok();
            Ok::<_, esur_runtime::WorkerError>((info, catalog, goals))
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("MODEL_REFRESH_ERR", e.to_string(), true));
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
                    Ok((info, catalog, goals)) => {
                        let active_hint = info
                            .get("activeModel")
                            .and_then(|v| v.as_str())
                            .map(ToOwned::to_owned);
                        if let Some(arr) = info.get("models").and_then(|v| v.as_array()) {
                            let parsed: Vec<ModelSummary> = arr
                                .iter()
                                .filter_map(|m| {
                                    parse_backend_model_summary(m, active_hint.as_deref())
                                })
                                .collect();
                            if !parsed.is_empty() {
                                if let Some(act) = parsed.iter().find(|m| m.active) {
                                    app.active_model_id = act.id.clone();
                                    app.worker.set_desired_model_id(Some(act.id.clone()));
                                }
                                app.models = parsed;
                            }
                        }
                        if let Some(cat) = catalog
                            && let Some(rows) = cat
                                .get("models")
                                .or_else(|| cat.get("entries"))
                                .and_then(|v| v.as_array())
                        {
                            app.rankings_rows = rows.clone();
                        }
                        if let Some(g) = goals.and_then(|v| v.as_array().cloned()) {
                            app.autonomous_goals = g
                                .into_iter()
                                .filter_map(|v| {
                                    serde_json::from_value::<AutonomousGoalSummary>(v).ok()
                                })
                                .collect();
                        }
                        app.push_toast(
                            ToastLevel::Success,
                            "已同步本機模型與後端目錄",
                            format!("共 {} 個可用模型。", app.models.len()),
                        );
                        if app.dataset.is_some() {
                            app.refresh_batch_eligibility(cx);
                        }
                    }
                    Err(e) => {
                        app.push_toast(ToastLevel::Error, "同步本機模型失敗", e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn select_active_model(&mut self, model_id: String, cx: &mut Context<Self>) {
        if model_id == self.active_model_id {
            self.model_picker_open = false;
            cx.notify();
            return;
        }
        self.request_protected_action(PendingProtectedAction::SwitchModel(model_id), cx);
    }

    pub fn select_active_model_unchecked(&mut self, model_id: String, cx: &mut Context<Self>) {
        self.model_picker_open = false;
        // Clear previous prediction highlight / stale scores / calibration / eligibility immediately on model switch!
        self.tasks.invalidate_kind(TaskKind::SinglePredict);
        self.tasks.invalidate_kind(TaskKind::BatchPredict);
        self.tasks.invalidate_kind(TaskKind::EligibilityCheck);
        self.tasks.invalidate_kind(TaskKind::Calibration);
        self.predict_seq += 1;
        self.single_result = None;
        self.batch_result = None;
        self.batch_eligibility = None;
        self.inspected_batch_row_idx = None;
        self.predict_error = None;
        self.cal_backend_state = None;
        self.cal_token = None;
        self.cal_dirty = false;
        self.active_model_id = model_id.clone();
        self.worker.set_desired_model_id(Some(model_id.clone()));

        if let Some(m) = self.models.iter().find(|m| m.id == model_id)
            && let Some(th) = m.threshold
        {
            self.threshold_baseline = th;
            self.threshold_value = th;
        }
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::ModelSwitch,
            "正在切換預測模型…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.rpc("model", json!({ "id": model_id }), Duration::from_secs(30))
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("MODEL_SWITCH_ERR", e.to_string(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::MODEL_ONLY,
                    err_obj,
                    false,
                );
                app.sync_busy_from_tasks();
                app.worker_status = app.worker.status();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                if let Err(e) = res {
                    app.push_toast(ToastLevel::Error, "切換模型失敗", e.to_string());
                } else {
                    for m in &mut app.models {
                        m.active = m.id == app.active_model_id;
                    }
                    app.push_toast(
                        ToastLevel::Success,
                        "已切換預測模型",
                        "已清除上一筆推論路徑與舊預測結果。",
                    );
                    if app.dataset.is_some() {
                        app.refresh_batch_eligibility(cx);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn warm_or_unload_model(&mut self, model_id: String, warm: bool, cx: &mut Context<Self>) {
        if self.prediction_worker_busy() {
            return;
        }
        let worker = self.worker.clone();
        let target_id = model_id.clone();
        let is_r4 = self.models.iter().any(|m| m.id == target_id && m.engine == "r4_a1_optimized");
        // Worker startup, model loading, warm references, and cleanup each have a budget.
        let timeout = if is_r4 { 60 + 600 + 60 + 60 } else { 180 };
        let handle = self.tasks.start_task(TaskKind::ModelWarmUnload, if warm {
            "正在預熱模型權重…"
        } else {
            "正在卸載模型釋放記憶體…"
        }, self.current_task_context());
        self.sync_busy_from_tasks();
        self.refresh_prediction_progress(cx);
        cx.notify();

        let task = cx.background_spawn(async move {
            if warm {
                worker.rpc(
                    "model_warm",
                    json!({ "id": model_id }),
                    Duration::from_secs(timeout),
                )
            } else {
                worker.rpc(
                    "model_unload",
                    json!({ "id": model_id }),
                    Duration::from_secs(30),
                )
            }
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let error = res.as_ref().err().map(|e| StructuredTaskError::new(
                    "MODEL_WARM_UNLOAD", e.to_string(), true));
                let disposition = app.tasks.finish_task(handle.task_id, &app.current_task_context(),
                    TaskContextCheck::MODEL_ONLY, error, false);
                app.sync_busy_from_tasks();
                app.worker_status = app.worker.status();
                if disposition != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                match res {
                    Ok(_) => {
                        for m in &mut app.models {
                            if m.id == target_id {
                                m.loaded = warm;
                            }
                        }
                        app.push_toast(
                            ToastLevel::Success,
                            if warm {
                                "模型預熱完成"
                            } else {
                                "已釋放模型記憶體"
                            },
                            if warm && is_r4 {
                                "已完成權重、K2 上下文與前處理初始化。首次推論仍須執行模型運算。"
                            } else if warm {
                                "重複推論將直接重用記憶體中模型。"
                            } else {
                                "模型權重已安全卸載。"
                            },
                        );
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "模型狀態操作失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn run_environment_check(&mut self, model_id: String, cx: &mut Context<Self>) {
        let worker = self.worker.clone();
        self.busy_message = Some("正在檢查 Python 執行環境與套件…".into());
        cx.notify();
        let task = cx.background_spawn(async move {
            worker.rpc(
                "model_check_env",
                json!({ "id": model_id }),
                Duration::from_secs(60),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.busy_message = None;
                app.worker_status = app.worker.status();
                match res {
                    Ok(v) => {
                        let ready = v.get("ready").and_then(|x| x.as_bool()).unwrap_or(false);
                        let py = v
                            .get("pythonVersion")
                            .and_then(|x| x.as_str())
                            .unwrap_or("—");
                        let dev = v
                            .get("effectiveDevice")
                            .and_then(|x| x.as_str())
                            .unwrap_or("cpu");
                        let lbl = v.get("statusLabel").and_then(|x| x.as_str()).unwrap_or("");
                        app.env_check_summary = Some(format!(
                            "{} · Python {} · 裝置 {} · {}",
                            if ready { "就緒" } else { "未就緒" },
                            py,
                            dev,
                            lbl
                        ));
                        app.push_toast(
                            if ready {
                                ToastLevel::Success
                            } else {
                                ToastLevel::Warning
                            },
                            "環境檢查完成",
                            app.env_check_summary.clone().unwrap_or_default(),
                        );
                    }
                    Err(e) => {
                        app.env_check_summary = Some(format!("檢查失敗：{e}"));
                        app.push_toast(ToastLevel::Error, "環境檢查失敗", e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Secure `.esurmodel` preflight (Rust ZIP/SHA-256 verification FIRST -> zero code execution ->
    /// backend `preview_archive` for matching fingerprints -> modal preview before `confirm_archive`).
    pub fn start_esurmodel_import(
        &mut self,
        explicit_path: Option<PathBuf>,
        cx: &mut Context<Self>,
    ) {
        let Some(path) = explicit_path.or_else(|| {
            pick_open_file(
                "選擇 .esurmodel 模型套件",
                &[FileFilter {
                    label: "ESUR 模型套件 (*.esurmodel)",
                    pattern: "*.esurmodel",
                }],
            )
        }) else {
            return;
        };

        let worker = self.worker.clone();
        self.busy_message = Some("正在執行 .esurmodel 安全預檢與 SHA-256 驗證…".into());
        cx.notify();

        let task = cx.background_spawn(async move {
            let report = inspect_esurmodel_archive(&path).map_err(|e| e.to_string())?;
            let path_str = path.to_string_lossy().into_owned();
            let preview = worker
                .rpc(
                    "preview_archive",
                    json!({ "path": path_str }),
                    Duration::from_secs(90),
                )
                .map_err(|e| e.to_string())?;
            let token = preview
                .get("token")
                .and_then(|v| v.as_str())
                .map(ToOwned::to_owned);
            let matches: Vec<String> = preview
                .get("matches")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .map(|m| {
                            let nm = m.get("name").and_then(|x| x.as_str()).unwrap_or("既有模型");
                            if m.get("exact").and_then(|x| x.as_bool()).unwrap_or(false) {
                                format!("與「{nm}」內容完全相同（重複套件）")
                            } else {
                                format!("與「{nm}」權重相同但門檻／設定不同")
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            Ok::<_, String>((path, report, token, matches))
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.busy_message = None;
                app.worker_status = app.worker.status();
                match res {
                    Ok((file_path, report, backend_token, matches_info)) => {
                        app.active_modal = Some(ActiveModal::ArchivePreflight {
                            file_path,
                            report,
                            backend_token,
                            matches_info,
                        });
                    }
                    Err(e) => {
                        app.push_toast(ToastLevel::Error, ".esurmodel 預檢攔截", e);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn import_model_folder(&mut self, cx: &mut Context<Self>) {
        let Some(folder) = pick_folder("選擇模型資料夾") else {
            return;
        };
        let worker = self.worker.clone();
        self.busy_message = Some("正在驗證並匯入模型資料夾…".into());
        cx.notify();
        let task = cx.background_spawn(async move {
            worker.rpc(
                "import_model",
                json!({ "path": folder.to_string_lossy() }),
                Duration::from_secs(180),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.busy_message = None;
                match res {
                    Ok(_) => {
                        app.push_toast(
                            ToastLevel::Success,
                            "模型資料夾匯入成功",
                            "已加入本機模型目錄。",
                        );
                        app.refresh_backend_models(cx);
                    }
                    Err(e) => {
                        app.push_toast(ToastLevel::Error, "匯入模型資料夾失敗", e.to_string())
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn confirm_esurmodel_import(&mut self, token: String, cx: &mut Context<Self>) {
        let worker = self.worker.clone();
        self.active_modal = None;
        self.busy_message = Some("正在匯入並註冊 .esurmodel 套件…".into());
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.rpc(
                "confirm_archive",
                json!({ "token": token }),
                Duration::from_secs(180),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.busy_message = None;
                match res {
                    Ok(_) => {
                        app.push_toast(
                            ToastLevel::Success,
                            "模型套件匯入成功",
                            "已安全驗證並安裝至本機工作區。",
                        );
                        app.refresh_backend_models(cx);
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "模型套件匯入失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn export_esurmodel(
        &mut self,
        model_id: String,
        model_name: String,
        cx: &mut Context<Self>,
    ) {
        let default_name = format!(
            "{}.esurmodel",
            model_name.replace(['/', '\\', ':', ' '], "_")
        );
        let Some(dest) = pick_save_file(
            "匯出 .esurmodel 模型套件",
            &default_name,
            &[FileFilter {
                label: "ESUR 模型套件 (*.esurmodel)",
                pattern: "*.esurmodel",
            }],
        ) else {
            return;
        };
        let worker = self.worker.clone();
        self.busy_message = Some("正在封裝並計算 SHA-256 匯出 .esurmodel…".into());
        cx.notify();
        let task = cx.background_spawn(async move {
            worker.rpc(
                "export_model",
                json!({ "id": model_id, "path": dest.to_string_lossy() }),
                Duration::from_secs(180),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.busy_message = None;
                match res {
                    Ok(v) => app.push_toast(
                        ToastLevel::Success,
                        "匯出 .esurmodel 完成",
                        v.get("path")
                            .and_then(|x| x.as_str())
                            .unwrap_or("已寫入目標路徑")
                            .to_owned(),
                    ),
                    Err(e) => app.push_toast(ToastLevel::Error, "匯出失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn bind_model_context(&mut self, model_id: String, clear: bool, cx: &mut Context<Self>) {
        let ctx_path = if clear {
            String::new()
        } else {
            let Some(folder) = pick_folder("選擇本機受控推論上下文資料夾") else {
                return;
            };
            folder.to_string_lossy().into_owned()
        };
        let worker = self.worker.clone();
        self.busy_message = Some("正在驗證並更新推論上下文…".into());
        cx.notify();
        let task = cx.background_spawn(async move {
            worker.rpc(
                "model_set_context",
                json!({ "id": model_id, "path": ctx_path }),
                Duration::from_secs(60),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.busy_message = None;
                match res {
                    Ok(_) => {
                        app.push_toast(
                            ToastLevel::Success,
                            "已更新推論上下文",
                            "模型狀態已重新驗證。",
                        );
                        app.refresh_backend_models(cx);
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "上下文驗證失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn delete_model_confirmed(&mut self, model_id: String, cx: &mut Context<Self>) {
        self.active_modal = None;
        let worker = self.worker.clone();
        self.busy_message = Some("正在刪除本機模型…".into());
        cx.notify();
        let task = cx.background_spawn(async move {
            worker.rpc(
                "delete_model",
                json!({ "id": model_id }),
                Duration::from_secs(30),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.busy_message = None;
                match res {
                    Ok(_) => {
                        app.push_toast(
                            ToastLevel::Success,
                            "已刪除本機模型",
                            "已清除模型與關聯快取。",
                        );
                        app.refresh_backend_models(cx);
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "刪除模型失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }
}
