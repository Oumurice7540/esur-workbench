//! Threshold optimization & calibration actions.
//!
//! Strictly separates:
//! 1. Real model calibration via backend `calibration_file` + `calibration(start/update/save)`
//!    requiring explicit developer confirmation (`我確認使用開發或校正資料，未使用正式測試集`),
//!    NEVER modifying formal model default thresholds without user confirmation.
//! 2. Explicit opt-in 100k synthetic benchmark (`load_synthetic_threshold_benchmark`),
//!    NEVER silently masquerading as formal model evaluation.

use crate::state::{ActiveModal, WorkbenchApp};
use esur_core::{
    StructuredTaskError, TaskCompletionDisposition, TaskContextCheck, TaskKind, ToastLevel,
};
use esur_platform::dialogs::{FileFilter, pick_open_file, pick_save_file};
use gpui::{AppContext, Context};
use serde_json::json;
use std::{path::PathBuf, time::Duration};

impl WorkbenchApp {
    /// Step 1 of Electron threshold calibration: pick development/calibration CSV/XLSX and inspect columns.
    pub fn pick_calibration_file(
        &mut self,
        explicit_path: Option<PathBuf>,
        cx: &mut Context<Self>,
    ) {
        let Some(path) = explicit_path.or_else(|| {
            pick_open_file(
                "選擇開發／校正資料檔 (CSV / XLSX)",
                &[FileFilter {
                    label: "開發資料 (*.csv;*.xlsx)",
                    pattern: "*.csv;*.xlsx",
                }],
            )
        }) else {
            return;
        };
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::Calibration,
            "正在檢查開發／校正資料欄位…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.rpc(
                "calibration_file",
                json!({ "path": path.to_string_lossy() }),
                Duration::from_secs(60),
            )
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("CAL_FILE_ERR", e.to_string(), true));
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
                match res {
                    Ok(info) => {
                        let token = info
                            .get("token")
                            .and_then(|v| v.as_str())
                            .map(ToOwned::to_owned);
                        let fname = info
                            .get("filename")
                            .and_then(|v| v.as_str())
                            .unwrap_or("calibration.csv")
                            .to_owned();
                        let rows = info.get("rows").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let cols: Vec<String> = info
                            .get("columns")
                            .and_then(|v| v.as_array())
                            .map(|a| {
                                a.iter()
                                    .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                                    .collect()
                            })
                            .unwrap_or_default();
                        if let Some(lbl) = cols.iter().find(|c| {
                            c.eq_ignore_ascii_case("OPwithin72hr")
                                || c.to_lowercase().contains("outcome")
                                || c.to_lowercase().contains("label")
                        }) {
                            let lbl_c = lbl.clone();
                            app.cal_label_col_input
                                .update(cx, |i, cx| i.set_text(lbl_c, cx));
                        }
                        app.cal_file_token = token;
                        app.cal_file_label = Some(fname.clone());
                        app.cal_file_columns = cols;
                        app.cal_file_rows = rows;
                        app.cal_backend_state = None;
                        app.cal_token = None;
                        app.threshold_synthetic_mode = false;
                        app.push_toast(
                            ToastLevel::Success,
                            "已選擇開發／校正資料",
                            format!(
                                "{fname}（共 {rows} 列）。請勾選開發資料確認後按「計算分數」。"
                            ),
                        );
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "讀取校正資料失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Step 2 of Electron threshold calibration: start real backend scoring (enforces dev-data checkbox!).
    pub fn start_backend_calibration(&mut self, cx: &mut Context<Self>) {
        if !self.cal_dev_confirmed {
            self.push_toast(
                ToastLevel::Warning,
                "需先確認研究資料隔離",
                "請先勾選「我確認使用開發或校正資料，未使用正式測試集」，再計算模型分數。",
            );
            return;
        }
        let Some(file_tok) = self.cal_file_token.clone() else {
            self.push_toast(
                ToastLevel::Warning,
                "尚未選擇開發資料",
                "請先點選「選擇開發資料」載入 CSV 或 XLSX。",
            );
            return;
        };
        let model_id = self.active_model_id.clone();
        let label_col = self.cal_label_col_input.read(cx).text().trim().to_owned();
        let pos_val = self.cal_pos_val_input.read(cx).text().trim().to_owned();
        let neg_val = self.cal_neg_val_input.read(cx).text().trim().to_owned();
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::Calibration,
            "正在計算模型開發集分數與門檻曲線…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.rpc(
                "calibration",
                json!({
                    "action": "start",
                    "id": model_id,
                    "file": file_tok,
                    "development": true,
                    "label": if label_col.is_empty() { "OPwithin72hr" } else { label_col.as_str() },
                    "positive": if pos_val.is_empty() { "1" } else { pos_val.as_str() },
                    "negative": if neg_val.is_empty() { "0" } else { neg_val.as_str() },
                }),
                Duration::from_secs(180),
            )
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("CAL_START_ERR", e.to_string(), true));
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
                match res {
                    Ok(cal) => {
                        app.cal_token = cal
                            .get("token")
                            .and_then(|v| v.as_str())
                            .map(ToOwned::to_owned);
                        if let Some(th) = cal
                            .get("thresholds")
                            .and_then(|v| v.as_object())
                            .and_then(|m| m.values().next())
                            .and_then(|v| v.as_f64())
                        {
                            app.threshold_baseline = th;
                            app.threshold_value = th;
                            app.threshold_input
                                .update(cx, |i, cx| i.set_text(format!("{th:.4}"), cx));
                        }
                        app.cal_backend_state = Some(cal);
                        app.cal_dirty = false;
                        app.threshold_synthetic_mode = false;
                        app.push_toast(
                            ToastLevel::Success,
                            "開發資料分數計算完成",
                            "可拖曳門檻或套用最佳化目標；預設不會變更原正式模型。",
                        );
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "計算分數失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn update_backend_calibration(
        &mut self,
        extra_params: serde_json::Value,
        cx: &mut Context<Self>,
    ) {
        let Some(token) = self.cal_token.clone() else {
            return;
        };
        let worker = self.worker.clone();
        let mut payload = extra_params;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("token".into(), json!(token));
            if !obj.contains_key("action") {
                obj.insert("action".into(), json!("update"));
            }
        }
        let handle = self.tasks.start_task(
            TaskKind::Calibration,
            "正在更新門檻校正指標…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        let task = cx.background_spawn(async move {
            worker.rpc("calibration", payload, Duration::from_secs(60))
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("CAL_UPDATE_ERR", e.to_string(), true));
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
                match res {
                    Ok(cal) => {
                        app.cal_backend_state = Some(cal);
                        app.cal_dirty = true;
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "更新校正指標失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Commits current slider value to active backend calibration session (latest-wins, zero duplicate heavy calls during drag).
    pub fn sync_threshold_to_backend_calibration(&mut self, cx: &mut Context<Self>) {
        if self.cal_token.is_none() || self.threshold_synthetic_mode {
            return;
        }
        let Some(cal) = &self.cal_backend_state else {
            return;
        };
        // Only single-threshold models update a single scalar threshold; multi-branch models preserve per-branch keys
        let first_key = cal
            .get("thresholds")
            .and_then(|v| v.as_object())
            .and_then(|m| {
                if m.len() == 1 {
                    m.keys().next().cloned()
                } else {
                    None
                }
            });
        if let Some(key) = first_key {
            let mut th_obj = serde_json::Map::new();
            th_obj.insert(key, json!(self.threshold_value));
            self.update_backend_calibration(
                json!({ "action": "update", "thresholds": th_obj }),
                cx,
            );
        }
    }

    pub fn request_save_calibrated_model(&mut self, cx: &mut Context<Self>) {
        if self.cal_token.is_none() {
            self.push_toast(
                ToastLevel::Warning,
                "尚無已計算的校正狀態",
                "請先載入開發資料並計算分數。",
            );
            return;
        }
        let model_name = self
            .active_model()
            .map(|m| m.name.clone())
            .unwrap_or_else(|| self.active_model_id.clone());
        self.active_modal = Some(ActiveModal::ConfirmSaveThreshold {
            model_name,
            baseline: self.threshold_baseline,
            current: self.threshold_value,
        });
        cx.notify();
    }

    pub fn export_threshold_analysis_csv(&mut self, cx: &mut Context<Self>) {
        let Some(dest) = pick_save_file(
            "匯出門檻分析與評估曲線 CSV",
            "esur_threshold_analysis.csv",
            &[FileFilter {
                label: "CSV 檔案 (*.csv)",
                pattern: "*.csv",
            }],
        ) else {
            return;
        };

        let mut out = String::from(
            "threshold,precision,recall,specificity,f1,f2,balanced_accuracy,tp,fp,fn,tn\n",
        );
        if let Some(eng) = &self.threshold_engine {
            for step in 0..=100 {
                let ev = eng.evaluate(step as f64 / 100.0);
                out.push_str(&format!(
                    "{:.3},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{}\n",
                    ev.threshold,
                    ev.metrics.precision,
                    ev.metrics.recall,
                    ev.metrics.specificity,
                    ev.metrics.f1,
                    ev.metrics.f2,
                    ev.metrics.balanced_accuracy,
                    ev.matrix.tp,
                    ev.matrix.fp,
                    ev.matrix.fn_count,
                    ev.matrix.tn
                ));
            }
        } else if let Some(cal) = &self.cal_backend_state {
            let cur = cal.get("current").or_else(|| cal.get("metrics"));
            let get_f = |k: &str| {
                cur.and_then(|o| o.get(k))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0)
            };
            let get_u = |k: &str| {
                cur.and_then(|o| o.get(k))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0)
            };
            out.push_str(&format!(
                "{:.4},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{}\n",
                self.threshold_value,
                get_f("precision"),
                get_f("recall"),
                get_f("specificity"),
                get_f("f1"),
                get_f("f2"),
                get_f("balanced_accuracy"),
                get_u("tp"),
                get_u("fp"),
                get_u("fn"),
                get_u("tn")
            ));
        } else {
            self.push_toast(
                ToastLevel::Warning,
                "尚無門檻分析結果",
                "請先計算開發資料分數或載入分析資料。",
            );
            return;
        }

        match std::fs::write(&dest, format!("\u{feff}{out}")) {
            Ok(()) => self.push_toast(
                ToastLevel::Success,
                "門檻分析匯出完成",
                format!("已寫入 {}", dest.display()),
            ),
            Err(e) => self.push_toast(ToastLevel::Error, "匯出失敗", e.to_string()),
        }
        cx.notify();
    }

    pub fn save_calibrated_model_version(&mut self, cx: &mut Context<Self>) {
        let Some(token) = self.cal_token.clone() else {
            self.push_toast(
                ToastLevel::Warning,
                "尚無已計算的校正狀態",
                "請先載入開發資料並計算分數。",
            );
            return;
        };
        let custom_name = self.cal_save_name_input.read(cx).text().trim().to_owned();
        let name = if custom_name.is_empty() {
            let base = self
                .active_model()
                .map(|m| m.name.clone())
                .unwrap_or_else(|| "模型".into());
            format!("{base}（門檻校正版）")
        } else {
            custom_name
        };
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::Calibration,
            "正在另存校正後新版本模型（保留原正式模型不動）…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.rpc(
                "calibration",
                json!({
                    "action": "save",
                    "token": token,
                    "name": name,
                }),
                Duration::from_secs(90),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("CAL_SAVE_ERR", e.to_string(), true));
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
                match res {
                    Ok(v) => {
                        app.cal_dirty = false;
                        app.push_toast(
                            ToastLevel::Success,
                            "已另存新門檻版本",
                            format!(
                                "新模型 ID：{}（原始正式模型權重與預設門檻完整保留）",
                                v.get("id").and_then(|x| x.as_str()).unwrap_or("OK")
                            ),
                        );
                        app.refresh_backend_models(cx);
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "另存新版本失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn optimize_current_threshold(&mut self, cx: &mut Context<Self>) {
        if self.cal_token.is_some() && !self.threshold_synthetic_mode {
            let obj_key = match self.threshold_objective {
                esur_charts::OptimizeObjective::F1 => "f1",
                esur_charts::OptimizeObjective::F2 => "f2",
                esur_charts::OptimizeObjective::Precision => "precision",
                esur_charts::OptimizeObjective::Recall => "recall",
                esur_charts::OptimizeObjective::MinPrecision => "recall_at_precision",
                esur_charts::OptimizeObjective::MinRecall => "precision_at_recall",
                esur_charts::OptimizeObjective::Balanced => "balanced_accuracy",
                esur_charts::OptimizeObjective::Cost => "cost",
            };
            self.update_backend_calibration(
                json!({
                    "action": "optimize",
                    "objective": obj_key,
                    "fpCost": self.threshold_fp_cost,
                    "fnCost": self.threshold_fn_cost,
                    "floor": self.threshold_min_floor,
                }),
                cx,
            );
            return;
        }
        if let Some(eng) = &self.threshold_engine {
            match eng.optimize(
                self.threshold_objective,
                self.threshold_fp_cost,
                self.threshold_fn_cost,
                self.threshold_min_floor,
                self.threshold_baseline,
            ) {
                Ok(best) => {
                    self.threshold_value = best.threshold;
                    self.cal_dirty = (best.threshold - self.threshold_baseline).abs() > 1e-6;
                    let txt = format!("{:.3}", best.threshold);
                    self.threshold_input.update(cx, |i, cx| i.set_text(txt, cx));
                    self.threshold_notice = Some(format!(
                        "最佳化完成（{}）→ 建議門檻 {:.3}（F1 {:.4}）",
                        self.threshold_objective.label_zh(),
                        best.threshold,
                        best.metrics.f1
                    ));
                    self.threshold_eval = Some(best);
                }
                Err(e) => {
                    self.threshold_notice = Some(e.clone());
                    self.push_toast(ToastLevel::Warning, "門檻搜尋限制", e);
                }
            }
        }
        cx.notify();
    }
}
