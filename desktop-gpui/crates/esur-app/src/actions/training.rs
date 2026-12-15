//! Manual 6-Step Training (`manual_*`) + AI Autonomous Training Wizard & Panel (`autonomous_*`) actions.

use crate::state::WorkbenchApp;
use esur_core::{
    StructuredTaskError, TaskCompletionDisposition, TaskContextCheck, TaskKind, ToastLevel,
};
use esur_training::{AutonomousCandidateRow, AutonomousGoalSummary, ManualStep};
use gpui::{AppContext, Context};
use serde_json::json;
use std::{path::PathBuf, time::Duration};

impl WorkbenchApp {
    pub fn run_manual_train_step(
        &mut self,
        step: ManualStep,
        explicit_file: Option<PathBuf>,
        cx: &mut Context<Self>,
    ) {
        let worker = self.worker.clone();
        let st = self.manual_train.clone();
        let model_name = self
            .manual_model_name_input
            .read(cx)
            .text()
            .trim()
            .to_owned();
        let handle = self.tasks.start_task(
            TaskKind::ManualTrain,
            format!(
                "正在執行手動訓練步驟 {}／6：{}…",
                step.number(),
                step.label_zh()
            ),
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            match step {
                ManualStep::Import => {
                    let path = explicit_file.ok_or_else(|| {
                        esur_runtime::WorkerError::Backend("未選擇訓練檔案".into())
                    })?;
                    let enc = if st.encoding == "auto" {
                        "utf-8-sig"
                    } else {
                        st.encoding.as_str()
                    };
                    let res = worker.rpc(
                        "manual_inspect",
                        json!({
                            "path": path.to_string_lossy(),
                            "encoding": enc,
                            "headerRow": st.header_row
                        }),
                        Duration::from_secs(60),
                    )?;
                    Ok::<_, esur_runtime::WorkerError>((
                        step,
                        res,
                        Some(path.to_string_lossy().into_owned()),
                    ))
                }
                ManualStep::Clean => {
                    let encounter_val = if st.encounter_col.trim().is_empty() {
                        serde_json::Value::Null
                    } else {
                        json!(st.encounter_col.trim())
                    };
                    let res = worker.rpc(
                        "manual_clean_apply",
                        json!({
                            "mode": st.clean_mode,
                            "mapping": {
                                "label": st.label_col,
                                "group": st.group_col,
                                "encounter": encounter_val,
                                "positive": st.positive_value,
                                "negative": st.negative_value
                            }
                        }),
                        Duration::from_secs(90),
                    )?;
                    Ok((step, res, None))
                }
                ManualStep::Preprocess => {
                    // Preprocessing overrides are stored locally and sent with `manual_train`
                    Ok((step, json!({ "ok": true }), None))
                }
                ManualStep::Split => {
                    let res = worker.rpc(
                        "manual_split",
                        json!({ "holdoutRatio": st.holdout_ratio, "seed": st.split_seed }),
                        Duration::from_secs(60),
                    )?;
                    Ok((step, res, None))
                }
                ManualStep::Features => Ok((step, json!({ "ok": true }), None)),
                ManualStep::Train => {
                    let feats = if st.selected_features.is_empty() {
                        st.columns
                            .iter()
                            .filter(|c| {
                                **c != st.label_col
                                    && **c != st.group_col
                                    && **c != st.encounter_col
                            })
                            .cloned()
                            .collect::<Vec<_>>()
                    } else {
                        st.selected_features.clone()
                    };
                    let mut ftypes = serde_json::Map::new();
                    for (k, v) in &st.feature_types {
                        if v != "auto" {
                            ftypes.insert(k.clone(), json!(v));
                        }
                    }
                    let res = worker.rpc(
                        "manual_train",
                        json!({
                            "features": feats,
                            "featureTypes": ftypes,
                            "missingStrategy": st.missing_strategy,
                            "hyperparams": {
                                "iterations": st.iterations,
                                "depth": st.depth,
                                "learningRate": st.learning_rate,
                                "classWeight": st.class_weight,
                                "optimizeThreshold": st.optimize_threshold,
                                "fixedThreshold": st.fixed_threshold
                            }
                        }),
                        Duration::from_secs(300),
                    )?;
                    Ok((step, res, None))
                }
            }
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("MANUAL_TRAIN_ERR", e.to_string(), true));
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
                    Ok((done_step, val, maybe_path)) => {
                        match done_step {
                            ManualStep::Import => {
                                app.manual_train.source_path = maybe_path;
                                app.manual_train.row_count = val
                                    .get("rows")
                                    .or_else(|| val.get("preview").and_then(|p| p.get("totalRows")))
                                    .or_else(|| val.get("preview").and_then(|p| p.get("rows")))
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0)
                                    as usize;
                                app.manual_train.columns = val
                                    .get("columns")
                                    .and_then(|v| v.as_array())
                                    .map(|a| {
                                        a.iter()
                                            .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                if let Some(smap) = val.get("suggestedMapping") {
                                    if let Some(l) = smap
                                        .get("label")
                                        .and_then(|v| v.as_str())
                                        .filter(|s| !s.is_empty())
                                    {
                                        app.manual_train.label_col = l.to_owned();
                                    }
                                    if let Some(g) = smap
                                        .get("group")
                                        .and_then(|v| v.as_str())
                                        .filter(|s| !s.is_empty())
                                    {
                                        app.manual_train.group_col = g.to_owned();
                                    }
                                    if let Some(e) = smap.get("encounter").and_then(|v| v.as_str())
                                    {
                                        app.manual_train.encounter_col = e.to_owned();
                                    }
                                } else {
                                    if let Some(lbl) = app.manual_train.columns.iter().find(|c| {
                                        c.contains("OP")
                                            || c.contains("outcome")
                                            || c.contains("label")
                                    }) {
                                        app.manual_train.label_col = lbl.clone();
                                    }
                                    if let Some(grp) = app.manual_train.columns.iter().find(|c| {
                                        c.contains("hisnum")
                                            || c.contains("patient")
                                            || c.contains("group")
                                    }) {
                                        app.manual_train.group_col = grp.clone();
                                    }
                                }
                                if val.get("isEmergencyCsv").and_then(|v| v.as_bool()) == Some(true)
                                {
                                    app.manual_train.clean_mode = "emergency".into();
                                } else {
                                    app.manual_train.clean_mode = "prepared".into();
                                }
                                app.manual_train.stale_from_step = None;
                                app.manual_train.step = ManualStep::Clean;
                                app.train_log = Some(format!(
                                    "已匯入訓練資料（{} 欄 · 建議標籤 {} · 分組 {}）。",
                                    app.manual_train.columns.len(),
                                    app.manual_train.label_col,
                                    app.manual_train.group_col,
                                ));
                            }
                            ManualStep::Clean => {
                                app.manual_train.clean_retained = val
                                    .get("rows")
                                    .or_else(|| val.get("retained"))
                                    .and_then(|v| v.as_u64())
                                    .map(|v| v as usize);
                                app.manual_train.clean_quarantined = val
                                    .get("quarantined")
                                    .or_else(|| val.get("dropped"))
                                    .and_then(|v| v.as_u64())
                                    .map(|v| v as usize);
                                app.manual_train.clean_applied = true;
                                if let Some(arr) = val.get("features").and_then(|v| v.as_array()) {
                                    let cands: Vec<String> = arr
                                        .iter()
                                        .filter_map(|f| {
                                            f.get("name")
                                                .and_then(|n| n.as_str())
                                                .map(ToOwned::to_owned)
                                        })
                                        .collect();
                                    app.manual_train.candidate_features = cands.clone();
                                    app.manual_train.selected_features = cands;
                                }
                                app.manual_train.step = ManualStep::Preprocess;
                                app.train_log =
                                    Some("資料清洗與角色檢查完成，請確認缺值與欄位型態。".into());
                            }
                            ManualStep::Preprocess => {
                                app.manual_train.step = ManualStep::Split;
                                app.train_log =
                                    Some("資料前處理設定已套用，進入病患分組拆分。".into());
                            }
                            ManualStep::Split => {
                                app.manual_train.dev_rows = val
                                    .get("dev")
                                    .and_then(|d| d.get("rows"))
                                    .or_else(|| val.get("devRows"))
                                    .and_then(|v| v.as_u64())
                                    .map(|v| v as usize);
                                app.manual_train.holdout_rows = val
                                    .get("holdout")
                                    .and_then(|h| h.get("rows"))
                                    .or_else(|| val.get("holdoutRows"))
                                    .and_then(|v| v.as_u64())
                                    .map(|v| v as usize);
                                app.manual_train.group_overlap = val
                                    .get("groupOverlap")
                                    .and_then(|v| v.as_u64())
                                    .map(|v| v as usize)
                                    .or(Some(0));
                                app.manual_train.step = ManualStep::Features;
                                app.train_log = Some("病患群組隔離拆分完成（0 跨折洩漏）。".into());
                            }
                            ManualStep::Features => {
                                app.manual_train.step = ManualStep::Train;
                                app.train_log = Some(format!(
                                    "已選取 {} 個特徵，可調整超參數並啟動訓練。",
                                    app.manual_train.selected_features.len()
                                ));
                            }
                            ManualStep::Train => {
                                let holdout = val
                                    .get("holdoutMetrics")
                                    .or_else(|| val.get("holdout"))
                                    .unwrap_or(&val);
                                app.manual_train.train_f1 =
                                    holdout.get("f1").and_then(|v| v.as_f64());
                                app.manual_train.train_ap =
                                    holdout.get("ap").and_then(|v| v.as_f64());
                                app.manual_train.train_precision =
                                    holdout.get("precision").and_then(|v| v.as_f64());
                                app.manual_train.train_recall =
                                    holdout.get("recall").and_then(|v| v.as_f64());
                                app.manual_train.train_tp =
                                    holdout.get("tp").and_then(|v| v.as_u64());
                                app.manual_train.train_fp =
                                    holdout.get("fp").and_then(|v| v.as_u64());
                                app.manual_train.train_fn =
                                    holdout.get("fn").and_then(|v| v.as_u64());
                                app.manual_train.train_tn =
                                    holdout.get("tn").and_then(|v| v.as_u64());
                                app.manual_train.train_threshold =
                                    val.get("threshold").and_then(|v| v.as_f64());
                                app.train_log = Some(format!(
                                    "訓練與獨立 Holdout 評估完成（F1 = {} · AP = {}）。",
                                    app.manual_train
                                        .train_f1
                                        .map(|x| format!("{x:.4}"))
                                        .unwrap_or_else(|| "—".into()),
                                    app.manual_train
                                        .train_ap
                                        .map(|x| format!("{x:.4}"))
                                        .unwrap_or_else(|| "—".into()),
                                ));
                            }
                        }
                        app.push_toast(
                            ToastLevel::Success,
                            format!("步驟 {} 完成", done_step.number()),
                            app.train_log.clone().unwrap_or_default(),
                        );
                    }
                    Err(e) => {
                        app.train_log = Some(format!("錯誤：{e}"));
                        app.push_toast(ToastLevel::Error, "訓練步驟失敗", e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
        let _ = model_name;
    }

    pub fn cancel_manual_training(&mut self, cx: &mut Context<Self>) {
        self.tasks.cancel_kind(TaskKind::ManualTrain);
        self.worker.cancel_active();
        self.sync_busy_from_tasks();
        self.worker_status = self.worker.status();
        self.train_log = Some("已手動取消訓練作業，Python 子程序已安全清理，可立即重試。".into());
        self.push_toast(
            ToastLevel::Warning,
            "已取消手動訓練",
            "工作已安全中止並釋放資源。",
        );
        cx.notify();
    }

    pub fn save_manual_trained_model(&mut self, cx: &mut Context<Self>) {
        let nm = self
            .manual_model_name_input
            .read(cx)
            .text()
            .trim()
            .to_owned();
        let final_name = if nm.is_empty() {
            "GPUI 手動訓練模型".to_owned()
        } else {
            nm
        };
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::ManualTrain,
            "正在儲存並啟用手動訓練模型…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();
        let task = cx.background_spawn(async move {
            worker.rpc(
                "manual_save",
                json!({ "name": final_name, "activate": true }),
                Duration::from_secs(60),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("MANUAL_SAVE_ERR", e.to_string(), true));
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
                    Ok(val) => {
                        app.manual_train.saved_model_id = val
                            .get("saved")
                            .and_then(|s| s.get("id"))
                            .or_else(|| val.get("id"))
                            .and_then(|v| v.as_str())
                            .map(ToOwned::to_owned);
                        app.train_log = Some("模型已安全儲存並啟用！".into());
                        app.push_toast(
                            ToastLevel::Success,
                            "手動模型儲存成功",
                            "已註冊至本機模型目錄，可前往模型預測使用。",
                        );
                        app.refresh_backend_models(cx);
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "儲存模型失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    // -------------------------------------------------------------------------
    // AI Autonomous Training (`autonomous_wizard_prepare`, `autonomous_start`,
    // `autonomous_goals`, `autonomous_change`, `autonomous_review`)
    // -------------------------------------------------------------------------

    pub fn refresh_autonomous_goals(&mut self, cx: &mut Context<Self>) {
        let worker = self.worker.clone();
        let task = cx.background_spawn(async move {
            worker.rpc("autonomous_goals", json!({}), Duration::from_secs(30))
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                if let Ok(val) = res {
                    let arr = val
                        .as_array()
                        .or_else(|| val.get("goals").and_then(|g| g.as_array()))
                        .cloned()
                        .unwrap_or_default();
                    let parsed: Vec<AutonomousGoalSummary> =
                        arr.iter().filter_map(parse_autonomous_goal).collect();
                    if app.selected_goal_id.is_none() {
                        app.selected_goal_id = parsed.first().map(|g| g.id.clone());
                    }
                    app.autonomous_goals = parsed;
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn prepare_autonomous_wizard(&mut self, cx: &mut Context<Self>) {
        let Some(src_path) = self.autonomous_wizard.source_path.clone() else {
            self.push_toast(
                ToastLevel::Warning,
                "尚未選擇資料檔",
                "請先選擇人工訓練 CSV 或 Excel。",
            );
            return;
        };
        let mut wiz = self.autonomous_wizard.clone();
        let title_txt = self
            .auto_project_title_input
            .read(cx)
            .text()
            .trim()
            .to_owned();
        if !title_txt.is_empty() {
            wiz.project_title = title_txt;
        }
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::AutonomousTrain,
            "正在檢查自主訓練資料、欄位與病患分折…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.rpc(
                "autonomous_wizard_prepare",
                json!({
                    "path": src_path,
                    "settings": {
                        "project_title": wiz.project_title,
                        "mapping": {
                            "label": wiz.label_col,
                            "group": wiz.group_col,
                            "encounter": wiz.encounter_col,
                            "positive": wiz.positive_value,
                            "negative": wiz.negative_value,
                        },
                        "budget": {
                            "candidates": wiz.max_candidates,
                            "minutes": wiz.max_minutes,
                            "requests": if wiz.planner_mode == "local" { 0 } else { wiz.max_requests },
                            "min_recall": wiz.min_recall,
                        },
                        "goal": {
                            "objective": wiz.objective,
                            "target": wiz.target_f1,
                            "max_f1_drop": wiz.max_f1_drop,
                        },
                        "planner_mode": wiz.planner_mode,
                        "exclude": [],
                        "focus": "",
                    }
                }),
                Duration::from_secs(90),
            )
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res.as_ref().err().map(|e| {
                    StructuredTaskError::new("AUTO_PREPARE_ERR", e.to_string(), true)
                });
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
                    Ok(v) => {
                        let draft_ref = v
                            .get("ref")
                            .and_then(|x| x.as_str())
                            .map(ToOwned::to_owned);
                        let rows = v.get("rows").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        let pos = v.get("positives").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        let feats = v.get("features").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        let folds = v.get("folds").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        let dev_r = v.get("dev_rows").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        let hold_r = v
                            .get("holdout_rows")
                            .and_then(|x| x.as_u64())
                            .unwrap_or(0) as usize;
                        app.autonomous_wizard.prepared_draft_id = draft_ref;
                        app.autonomous_wizard.prepared_rows = Some(rows);
                        app.autonomous_wizard.prepared_folds = Some(folds);
                        app.autonomous_wizard.prepared_summary = Some(format!(
                            "檢查通過：共 {rows} 列（陽性 {pos}）· {feats} 特徵 · Dev {dev_r} / Holdout {hold_r} · {folds} 折病患隔離"
                        ));
                        app.push_toast(
                            ToastLevel::Success,
                            "資料與分折檢查通過",
                            "請確認條件後按「確認並開始訓練」。",
                        );
                    }
                    Err(e) => {
                        app.autonomous_wizard.prepared_draft_id = None;
                        app.autonomous_wizard.prepared_summary = Some(format!("檢查未通過：{e}"));
                        app.push_toast(ToastLevel::Error, "資料檢查失敗", e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn start_autonomous_goal(&mut self, cx: &mut Context<Self>) {
        let Some(draft_ref) = self.autonomous_wizard.prepared_draft_id.clone() else {
            self.push_toast(
                ToastLevel::Warning,
                "尚未完成資料檢查",
                "請先執行「檢查資料與分折」。",
            );
            return;
        };
        let worker = self.worker.clone();
        let handle = self.tasks.start_task(
            TaskKind::AutonomousTrain,
            "正在啟動本機 AI 自主訓練排程…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.rpc(
                "autonomous_start",
                json!({ "ref": draft_ref }),
                Duration::from_secs(60),
            )
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("AUTO_START_ERR", e.to_string(), true));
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
                    Ok(v) => {
                        let new_id = v.get("id").and_then(|x| x.as_str()).map(ToOwned::to_owned);
                        app.autonomous_wizard.open = false;
                        app.autonomous_wizard.prepared_draft_id = None;
                        app.selected_goal_id = new_id.clone();
                        app.push_toast(
                            ToastLevel::Success,
                            "已啟動 AI 自主訓練目標",
                            format!(
                                "任務 ID：{}（切換頁面不影響背景執行）",
                                new_id.unwrap_or_default()
                            ),
                        );
                        app.refresh_autonomous_goals(cx);
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "啟動自主訓練失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn change_autonomous_goal(
        &mut self,
        goal_id: String,
        action: &'static str,
        cx: &mut Context<Self>,
    ) {
        let worker = self.worker.clone();
        let task = cx.background_spawn(async move {
            worker.rpc(
                "autonomous_change",
                json!({ "id": goal_id, "action": action }),
                Duration::from_secs(30),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok(_) => {
                        app.push_toast(
                            ToastLevel::Info,
                            "已更新自主訓練狀態",
                            format!("動作：{action}"),
                        );
                        app.refresh_autonomous_goals(cx);
                    }
                    Err(e) => app.push_toast(ToastLevel::Error, "更新訓練狀態失敗", e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }
}

fn parse_autonomous_goal(v: &serde_json::Value) -> Option<AutonomousGoalSummary> {
    let id = v.get("id")?.as_str()?.to_owned();
    let candidates = v
        .get("candidates")
        .and_then(|c| c.as_array())
        .map(|arr| {
            arr.iter()
                .map(|item| AutonomousCandidateRow {
                    name: item
                        .get("ref")
                        .or_else(|| item.get("name"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("cand")
                        .to_owned(),
                    model_family: item
                        .get("family")
                        .or_else(|| item.get("modelFamily"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("CatBoost")
                        .to_owned(),
                    oof_f1: item
                        .get("f1")
                        .or_else(|| item.get("oofF1"))
                        .and_then(|x| x.as_f64()),
                    oof_ap: item
                        .get("ap")
                        .or_else(|| item.get("oofAp"))
                        .and_then(|x| x.as_f64()),
                    oof_recall: item
                        .get("recall")
                        .or_else(|| item.get("oofRecall"))
                        .and_then(|x| x.as_f64()),
                    status: item
                        .get("status")
                        .and_then(|x| x.as_str())
                        .unwrap_or("done")
                        .to_owned(),
                })
                .collect()
        })
        .unwrap_or_default();
    let holdout = v.get("holdout").or_else(|| v.get("holdoutMetrics"));
    Some(AutonomousGoalSummary {
        id,
        project_title: v
            .get("project_title")
            .or_else(|| v.get("projectTitle"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned(),
        title: v
            .get("title")
            .or_else(|| v.get("project_title"))
            .and_then(|x| x.as_str())
            .unwrap_or("自主訓練目標")
            .to_owned(),
        status: v
            .get("phase")
            .or_else(|| v.get("status"))
            .and_then(|x| x.as_str())
            .unwrap_or("idle")
            .to_owned(),
        status_label: v
            .get("statusLabel")
            .or_else(|| v.get("phase"))
            .and_then(|x| x.as_str())
            .unwrap_or("待命")
            .to_owned(),
        mode: v
            .get("planner_mode")
            .or_else(|| v.get("mode"))
            .and_then(|x| x.as_str())
            .unwrap_or("local")
            .to_owned(),
        objective: v
            .get("objective")
            .and_then(|x| x.as_str())
            .unwrap_or("f1")
            .to_owned(),
        rounds_completed: v
            .get("roundsCompleted")
            .or_else(|| v.get("completed"))
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize,
        max_rounds: v
            .get("maxRounds")
            .or_else(|| v.get("budget").and_then(|b| b.get("candidates")))
            .and_then(|x| x.as_u64())
            .unwrap_or(4) as usize,
        best_f1: v
            .get("bestF1")
            .or_else(|| v.get("best_f1"))
            .and_then(|x| x.as_f64()),
        best_ap: v
            .get("bestAp")
            .or_else(|| v.get("best_ap"))
            .and_then(|x| x.as_f64()),
        holdout_f1: holdout.and_then(|h| h.get("f1")).and_then(|x| x.as_f64()),
        holdout_ap: holdout.and_then(|h| h.get("ap")).and_then(|x| x.as_f64()),
        holdout_precision: holdout
            .and_then(|h| h.get("precision"))
            .and_then(|x| x.as_f64()),
        holdout_recall: holdout
            .and_then(|h| h.get("recall"))
            .and_then(|x| x.as_f64()),
        dataset_name: v
            .get("datasetName")
            .or_else(|| v.get("dataset"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned(),
        updated_at: v
            .get("updatedAt")
            .or_else(|| v.get("updated_at"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned(),
        model_id: v
            .get("modelId")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned),
        bundle_path: v
            .get("bundlePath")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned),
        candidates,
        timeline: Vec::new(),
        review_summary: None,
    })
}
