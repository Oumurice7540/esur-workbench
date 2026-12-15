//! Unified Single AI Assistant actions:
//! - Strictly whitelisted structured desktop commands across all pages
//! - Confirmation modal for state-changing operations (predict, switch model)
//! - Conversation create / search / rename / delete-with-confirm / attachment staging / retry
//! - Zero external network transmission during offline & test modes.

use crate::state::{ActiveModal, WorkbenchApp};
use esur_assistant::{
    AssistantCommand, CommandParseOutcome, ToolExecutionLog, parse_safe_assistant_command,
    provider::{
        build_chat_completion_body, extract_model_ids, extract_non_streaming_text,
        extract_sse_delta_text,
    },
};
use esur_core::{
    StructuredTaskError, TaskCompletionDisposition, TaskContextCheck, TaskKind, ToastLevel,
    WorkspacePage,
};
use esur_platform::{
    credentials::{
        delete_secret, has_secret, load_secret, provider_credential_target, store_secret,
    },
    dialogs::{FileFilter, pick_open_file},
    http_client::{HttpRequestSpec, ParsedUrl, execute_http_stream},
};
use gpui::{AppContext, Context};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

impl WorkbenchApp {
    pub fn pick_assistant_attachment(&mut self, cx: &mut Context<Self>) {
        let Some(path) = pick_open_file(
            "附加本機資料檔至對話",
            &[FileFilter {
                label: "資料或文字檔 (*.csv;*.xlsx;*.json;*.txt)",
                pattern: "*.csv;*.xlsx;*.json;*.txt",
            }],
        ) else {
            return;
        };
        if !self.assistant_attachments.contains(&path) {
            self.assistant_attachments.push(path);
        }
        cx.notify();
    }

    pub fn remove_assistant_attachment(&mut self, idx: usize, cx: &mut Context<Self>) {
        if idx < self.assistant_attachments.len() {
            self.assistant_attachments.remove(idx);
            cx.notify();
        }
    }

    pub fn start_rename_thread(
        &mut self,
        thread_id: String,
        current_title: String,
        cx: &mut Context<Self>,
    ) {
        self.renaming_thread_id = Some(thread_id);
        self.rename_thread_input
            .update(cx, |i, cx| i.set_text(current_title, cx));
        cx.notify();
    }

    pub fn request_delete_thread(
        &mut self,
        thread_id: String,
        title: String,
        cx: &mut Context<Self>,
    ) {
        self.active_modal = Some(ActiveModal::ConfirmDeleteThread { thread_id, title });
        cx.notify();
    }

    pub fn delete_thread_confirmed(&mut self, thread_id: String, cx: &mut Context<Self>) {
        self.active_modal = None;
        self.assistant_store.delete_thread(&thread_id);
        let _ = self.assistant_store.save(&self.assistant_store_path);
        cx.notify();
    }

    pub fn save_ai_connection_settings(&mut self, cx: &mut Context<Self>) {
        self.settings.model_connection.base_url =
            self.ai_base_url_input.read(cx).text().trim().to_owned();
        self.settings.model_connection.model_name =
            self.ai_model_name_input.read(cx).text().trim().to_owned();
        let target = provider_credential_target(&self.settings.model_connection.provider);
        self.settings.model_connection.has_api_key = has_secret(&target);
        self.save_settings();
        self.push_toast(
            ToastLevel::Success,
            "已儲存模型連線設定",
            "端點設定已保存（API Key 僅保存於系統憑證管理員，絕不明文寫入設定檔）。",
        );
        cx.notify();
    }

    pub fn save_ai_api_key_securely(&mut self, cx: &mut Context<Self>) {
        let raw = self.ai_api_key_input.read(cx).text().trim().to_owned();
        let target = provider_credential_target(&self.settings.model_connection.provider);
        match store_secret(&target, &raw) {
            Ok(()) => {
                self.ai_api_key_input.update(cx, |i, cx| i.set_text("", cx));
                self.settings.model_connection.has_api_key = has_secret(&target);
                self.save_settings();
                self.push_toast(
                    ToastLevel::Success,
                    "API Key 已安全加密保存",
                    "金鑰已寫入 Windows 認證管理員（Credential Manager），未儲存任何明文於設定檔。",
                );
            }
            Err(e) => {
                self.push_toast(ToastLevel::Error, "保存 API Key 失敗", e);
            }
        }
        cx.notify();
    }

    pub fn clear_ai_api_key_securely(&mut self, cx: &mut Context<Self>) {
        let target = provider_credential_target(&self.settings.model_connection.provider);
        match delete_secret(&target) {
            Ok(()) => {
                self.ai_api_key_input.update(cx, |i, cx| i.set_text("", cx));
                self.settings.model_connection.has_api_key = false;
                self.save_settings();
                self.push_toast(
                    ToastLevel::Info,
                    "已清除儲存的 API Key",
                    "已從 Windows 認證管理員移除對應金鑰。",
                );
            }
            Err(e) => {
                self.push_toast(ToastLevel::Error, "清除 API Key 失敗", e);
            }
        }
        cx.notify();
    }

    pub fn test_ai_connection(&mut self, cx: &mut Context<Self>) {
        let base_url = self.ai_base_url_input.read(cx).text().trim().to_owned();
        self.settings.model_connection.base_url = base_url.clone();
        self.settings.model_connection.model_name =
            self.ai_model_name_input.read(cx).text().trim().to_owned();
        self.save_settings();

        let target = provider_credential_target(&self.settings.model_connection.provider);
        let api_key = load_secret(&target).ok().flatten();
        let url = format!("{}/models", base_url.trim_end_matches('/'));
        let offline_mode = self.settings.offline_mode;
        let cloud_allowed = self.settings.model_connection.cloud_allowed;

        let handle = self.tasks.start_task(
            TaskKind::HealthCheck,
            "正在測試 AI 端點連線與模型清單…",
            self.current_task_context(),
        );
        self.ai_connection_status = Some("連線測試中…".into());
        self.sync_busy_from_tasks();
        cx.notify();

        let cancel = Arc::new(AtomicBool::new(false));
        let task = cx.background_spawn(async move {
            let t0 = std::time::Instant::now();
            let spec = HttpRequestSpec {
                method: "GET".into(),
                url,
                bearer_token: api_key,
                body: None,
                timeout_ms: 8000,
                max_retries: 1,
                offline_mode,
                cloud_allowed,
            };
            let res = execute_http_stream(&spec, &cancel, |_| {});
            (res, t0.elapsed().as_millis())
        });

        cx.spawn(async move |this, cx| {
            let (res, elapsed_ms) = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("AI_CONN_TEST_ERR", e.to_string(), true));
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
                    Ok(resp) => {
                        let models = extract_model_ids(&resp.body);
                        let msg = format!(
                            "連線成功（HTTP {} · {} ms · 偵測到 {} 個模型）",
                            resp.status_code,
                            elapsed_ms,
                            models.len()
                        );
                        app.ai_discovered_models = models;
                        app.ai_connection_status = Some(msg.clone());
                        app.push_toast(ToastLevel::Success, "AI 端點連線測試通過", msg);
                    }
                    Err(e) => {
                        let msg = format!("連線失敗：{e}");
                        app.ai_connection_status = Some(msg.clone());
                        app.push_toast(ToastLevel::Warning, "AI 端點測試未通過", msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn stop_assistant_generation(&mut self, cx: &mut Context<Self>) {
        if let Some(flag) = self.assistant_cancel_flag.take() {
            flag.store(true, Ordering::SeqCst);
        }
        self.tasks.cancel_kind(TaskKind::AssistantStream);
        self.sync_busy_from_tasks();
        self.assistant_store.append_message_rich(
            "assistant",
            "已中止目前的助理作業。",
            None,
            vec![ToolExecutionLog {
                tool: "assistant_cancel".into(),
                summary: "使用者中止生成".into(),
                ok: false,
            }],
            Vec::new(),
            false,
        );
        let _ = self.assistant_store.save(&self.assistant_store_path);
        cx.notify();
    }

    pub fn retry_last_assistant_message(&mut self, cx: &mut Context<Self>) {
        if let Some(last) = self.assistant_store.last_user_message() {
            self.submit_assistant_message(last, cx);
        }
    }

    pub fn submit_assistant_message(&mut self, text: String, cx: &mut Context<Self>) {
        let attached_names: Vec<String> = self
            .assistant_attachments
            .drain(..)
            .filter_map(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(ToOwned::to_owned)
            })
            .collect();

        self.assistant_store.append_message_rich(
            "user",
            text.clone(),
            None,
            Vec::new(),
            attached_names,
            false,
        );

        match parse_safe_assistant_command(&text) {
            CommandParseOutcome::RejectedUnsafe(reason) => {
                self.assistant_store.append_message_rich(
                    "assistant",
                    reason,
                    None,
                    vec![ToolExecutionLog {
                        tool: "security_guard".into(),
                        summary: "已依安全白名單原則攔截未授權操作".into(),
                        ok: false,
                    }],
                    Vec::new(),
                    true,
                );
            }
            CommandParseOutcome::Allowed(cmd) => {
                if cmd.requires_confirmation() {
                    let desc = cmd.description_zh();
                    self.assistant_store.append_message(
                        "assistant",
                        format!("此操作需要您的確認：{desc}。請於對話框確認後執行。"),
                        Some(cmd.clone()),
                    );
                    self.active_modal = Some(ActiveModal::ConfirmAssistantCommand { command: cmd });
                } else {
                    self.execute_assistant_command(cmd, cx);
                }
            }
            CommandParseOutcome::PlainChat => {
                // Check whether a real OpenAI-compatible / loopback / NKUST iAI endpoint is active
                let base_url = self.settings.model_connection.base_url.trim().to_owned();
                let provider = self.settings.model_connection.provider.clone();
                let is_loopback = ParsedUrl::parse(&base_url).is_ok_and(|u| u.is_loopback());
                let use_live_provider = provider != "offline"
                    && !base_url.is_empty()
                    && (is_loopback
                        || (!self.settings.offline_mode
                            && self.settings.model_connection.cloud_allowed));

                if use_live_provider {
                    self.stream_assistant_from_provider(cx);
                } else {
                    let active_m = self
                        .active_model()
                        .map(|m| format!("{}（{} 欄）", m.name, m.features))
                        .unwrap_or_else(|| "無".into());
                    let ds_note = self
                        .dataset
                        .as_ref()
                        .map(|d| {
                            format!(
                                "{}（{} 列 × {} 欄）",
                                d.source.label,
                                d.row_count(),
                                d.col_count()
                            )
                        })
                        .unwrap_or_else(|| "尚未載入".into());
                    let reply = format!(
                        "（本機離線安全助理）目前頁面：**{}** · 使用模型：`{}` · 目前資料：{}\n\n您可以直接告訴我：\n- 「前往流程編輯器」／「前往門檻最佳化」／「前往本機模型」\n- 「查看目前資料摘要」／「查看欄位清單」／「選取第 80 筆資料」\n- 「查看推論結構」／「查看上次預測結果」／「執行預測」\n- 「檢查環境」／「訓練狀態」／「Worker 狀態」",
                        self.page.section_title(),
                        active_m,
                        ds_note
                    );
                    self.assistant_store
                        .append_message("assistant", reply, None);
                }
            }
        }
        let _ = self.assistant_store.save(&self.assistant_store_path);
        cx.notify();
    }

    pub fn execute_assistant_command(&mut self, cmd: AssistantCommand, cx: &mut Context<Self>) {
        self.active_modal = None;
        let desc = cmd.description_zh();
        match cmd {
            AssistantCommand::Navigate { page } => {
                self.navigate(page, cx);
                self.assistant_store.append_message_rich(
                    "assistant",
                    format!("已完成：{desc}。"),
                    None,
                    vec![ToolExecutionLog {
                        tool: "navigate".into(),
                        summary: page.section_title().into(),
                        ok: true,
                    }],
                    Vec::new(),
                    false,
                );
            }
            AssistantCommand::SelectCase { id } => {
                self.navigate(WorkspacePage::Predict, cx);
                self.demo_strip_open = true;
                self.select_case(id, cx);
                self.assistant_store.append_message_rich(
                    "assistant",
                    format!("已選取人工示範案例 A0{id}（已清除舊預測結果）。"),
                    None,
                    vec![ToolExecutionLog {
                        tool: "select_demo_case".into(),
                        summary: format!("A0{id}"),
                        ok: true,
                    }],
                    Vec::new(),
                    false,
                );
            }
            AssistantCommand::SelectDatasetRow { stable_row_id } => {
                if let Some(ds) = self.dataset.as_mut() {
                    if ds.select_stable_row(Some(stable_row_id)) {
                        self.select_dataset_row_and_sync_editor(stable_row_id, cx);
                        self.settings.preview_open = true;
                        self.assistant_store.append_message_rich(
                            "assistant",
                            format!("已選取目前資料集的第 **#{stable_row_id}** 列（StableRowId），並同步開啟資料預覽。"),
                            None,
                            vec![ToolExecutionLog {
                                tool: "select_dataset_row".into(),
                                summary: format!("StableRowId #{stable_row_id}"),
                                ok: true,
                            }],
                            Vec::new(),
                            false,
                        );
                    } else {
                        self.assistant_store.append_message_rich(
                            "assistant",
                            format!(
                                "找不到資料列 #{stable_row_id}（目前資料共有 {} 列）。",
                                ds.row_count()
                            ),
                            None,
                            vec![ToolExecutionLog {
                                tool: "select_dataset_row".into(),
                                summary: "超出範圍".into(),
                                ok: false,
                            }],
                            Vec::new(),
                            true,
                        );
                    }
                } else {
                    self.assistant_store.append_message(
                        "assistant",
                        "目前尚未載入資料集。請先透過「檔案 → 開啟資料或文件」載入 CSV／Excel。",
                        None,
                    );
                }
            }
            AssistantCommand::SummarizeDataset => {
                let msg = if let Some(ds) = &self.dataset {
                    format!(
                        "**目前資料摘要**\n- 來源：{}（{}）\n- 規模：{} 列 × {} 欄（符合篩選：{} 列）\n- 版本：rev {}（未儲存修改：{} 格）\n- 選取列：{}\n- 缺值格數：{} · 異常數值：{}",
                        ds.source.label,
                        ds.source.kind.label_zh(),
                        ds.row_count(),
                        ds.col_count(),
                        ds.filtered_indices().len(),
                        ds.revision,
                        ds.edited_cell_count(),
                        ds.selected_stable_row_id()
                            .map(|r| format!("#{r}"))
                            .unwrap_or_else(|| "無".into()),
                        ds.diagnostics().total_missing_cells,
                        ds.diagnostics().nan_or_inf_cells + ds.diagnostics().malformed_cells,
                    )
                } else {
                    "目前尚未載入資料集。".into()
                };
                self.assistant_store.append_message_rich(
                    "assistant",
                    msg,
                    None,
                    vec![ToolExecutionLog {
                        tool: "summarize_dataset".into(),
                        summary: "讀取資料集摘要".into(),
                        ok: true,
                    }],
                    Vec::new(),
                    false,
                );
            }
            AssistantCommand::ListColumns => {
                let msg = if let Some(ds) = &self.dataset {
                    let preview: Vec<String> = ds
                        .schemas()
                        .iter()
                        .take(24)
                        .map(|s| format!("`{}`（{}）", s.name, s.kind.label_zh()))
                        .collect();
                    let extra = ds.col_count().saturating_sub(24);
                    format!(
                        "目前資料共有 **{} 欄**：\n{}{}",
                        ds.col_count(),
                        preview.join("、"),
                        if extra > 0 {
                            format!("\n…尚有 {extra} 欄。")
                        } else {
                            String::new()
                        }
                    )
                } else {
                    "目前尚未載入資料集，無法列出欄位。".into()
                };
                self.assistant_store.append_message_rich(
                    "assistant",
                    msg,
                    None,
                    vec![ToolExecutionLog {
                        tool: "list_columns".into(),
                        summary: "檢視資料集欄位".into(),
                        ok: true,
                    }],
                    Vec::new(),
                    false,
                );
            }
            AssistantCommand::SwitchModel { query } => {
                let q_low = query.to_lowercase();
                if let Some(found) = self
                    .models
                    .iter()
                    .find(|m| {
                        m.id.to_lowercase().contains(&q_low)
                            || m.name.to_lowercase().contains(&q_low)
                    })
                    .cloned()
                {
                    let name = found.name.clone();
                    self.select_active_model_unchecked(found.id, cx);
                    self.assistant_store.append_message_rich(
                        "assistant",
                        format!("已切換使用中模型為：**{name}**。"),
                        None,
                        vec![ToolExecutionLog {
                            tool: "switch_model".into(),
                            summary: name,
                            ok: true,
                        }],
                        Vec::new(),
                        false,
                    );
                } else {
                    self.assistant_store.append_message(
                        "assistant",
                        format!(
                            "找不到符合「{query}」的本機模型，請至「模型總覽 → 本機模型」查看清單。"
                        ),
                        None,
                    );
                }
            }
            AssistantCommand::RunPredict => {
                self.navigate(WorkspacePage::Predict, cx);
                if let Some(rid) = self
                    .dataset
                    .as_ref()
                    .and_then(|d| d.selected_stable_row_id())
                {
                    self.predict_dataset_stable_row(rid, true, cx);
                    self.assistant_store.append_message_rich(
                        "assistant",
                        format!(
                            "已啟動本機 Python Worker 預測資料列 **#{rid}**（使用最新編輯內容）。"
                        ),
                        None,
                        vec![ToolExecutionLog {
                            tool: "predict_dataset_row".into(),
                            summary: format!("StableRowId #{rid}"),
                            ok: true,
                        }],
                        Vec::new(),
                        false,
                    );
                } else if let Some(active_m) = self.active_model().cloned() {
                    match esur_core::validate_manual_prediction_request(
                        &active_m,
                        &self.manual_fields,
                        self.manual_allow_all_missing,
                    ) {
                        Ok(_) => {
                            self.run_single_prediction(cx);
                            self.assistant_store.append_message_rich(
                                "assistant",
                                "已啟動本機 Python Worker 執行目前手動表單單筆預測。",
                                None,
                                vec![ToolExecutionLog {
                                    tool: "predict_single".into(),
                                    summary: "手動表單單筆預測".into(),
                                    ok: true,
                                }],
                                Vec::new(),
                                false,
                            );
                        }
                        Err(err) => {
                            let reason = err.message_zh();
                            self.assistant_store.append_message_rich(
                                "assistant",
                                format!(
                                    "無法直接執行預測：{reason}\n\n（系統不會對空白表單自動套用示範案例；請先輸入欄位、帶入人工範例或選取一筆資料列。）"
                                ),
                                None,
                                vec![ToolExecutionLog {
                                    tool: "predict_guard".into(),
                                    summary: "空白或無效輸入已攔截（未呼叫 Python）".into(),
                                    ok: false,
                                }],
                                Vec::new(),
                                true,
                            );
                        }
                    }
                } else {
                    self.assistant_store.append_message_rich(
                        "assistant",
                        "目前尚未選用預測模型，無法執行預測。",
                        None,
                        vec![ToolExecutionLog {
                            tool: "predict_guard".into(),
                            summary: "無使用中模型".into(),
                            ok: false,
                        }],
                        Vec::new(),
                        true,
                    );
                }
            }
            AssistantCommand::ShowLastPrediction => {
                let msg = if let Some(p) = &self.single_result {
                    format!(
                        "**最近一次單筆預測結果**\n- 模型：`{}`\n- 來源：{}\n- 分數：{}\n- 門檻：{}\n- 判定：**{}**",
                        p.model_name,
                        p.provenance.source.label_zh(),
                        p.score
                            .map(|v| format!("{v:.6}"))
                            .unwrap_or_else(|| "不適用".into()),
                        p.threshold
                            .map(|v| format!("{v:.6}"))
                            .unwrap_or_else(|| "不適用".into()),
                        if p.label.is_empty() {
                            if p.positive { "陽性" } else { "陰性" }
                        } else {
                            p.label.as_str()
                        }
                    )
                } else if let Some(b) = &self.batch_result {
                    format!(
                        "**最近一次批次預測結果**\n- 模型：`{}` · 檔案：`{}`\n- 總筆數：{} · 陽性：{} · 陰性：{}",
                        b.model_name, b.filename, b.total_rows, b.positive_count, b.negative_count
                    )
                } else {
                    "目前尚無預測結果。".into()
                };
                self.assistant_store.append_message("assistant", msg, None);
            }
            AssistantCommand::ShowModelInfo => {
                let info = self
                    .active_model()
                    .map(|m| {
                        format!(
                            "目前模型：**{}**（ID: `{}`、引擎 `{}`、{} 特徵、門檻 {}、狀態 {}）",
                            m.name,
                            m.id,
                            m.engine,
                            m.features,
                            m.threshold
                                .map(|v| format!("{v:.4}"))
                                .unwrap_or_else(|| "多組門檻".into()),
                            m.status_label
                        )
                    })
                    .unwrap_or_else(|| "目前無已載入模型。".into());
                self.assistant_store.append_message("assistant", info, None);
            }
            AssistantCommand::ShowModelStructure => {
                if let Some(m) = self.active_model().cloned() {
                    let pred = self.single_result.clone().filter(|p| p.model_id == m.id);
                    self.active_modal = Some(ActiveModal::R4Structure {
                        model: m.clone(),
                        prediction: pred,
                    });
                    self.assistant_store.append_message_rich(
                        "assistant",
                        format!("已開啟「{}」的推論結構視窗（未載入模型權重）。", m.name),
                        None,
                        vec![ToolExecutionLog {
                            tool: "open_inference_structure".into(),
                            summary: m.name,
                            ok: true,
                        }],
                        Vec::new(),
                        false,
                    );
                }
            }
            AssistantCommand::CheckEnvironment => {
                let mid = self.active_model_id.clone();
                self.run_environment_check(mid, cx);
                self.assistant_store.append_message(
                    "assistant",
                    "已於背景啟動本機 Python 環境檢查。",
                    None,
                );
            }
            AssistantCommand::LoadSyntheticData { rows } => {
                self.navigate(WorkspacePage::Data, cx);
                self.load_synthetic_table_rows(rows, false, cx);
                self.assistant_store.append_message(
                    "assistant",
                    format!("正在載入 {rows} 列人工示範資料至資料表。"),
                    None,
                );
            }
            AssistantCommand::FilterTable { query } => {
                self.navigate(WorkspacePage::Data, cx);
                let q = query.clone();
                self.table_search_input
                    .update(cx, |i, cx| i.set_text(q.clone(), cx));
                if let Some(ds) = self.dataset.as_mut() {
                    ds.set_search(q);
                    self.assistant_store.append_message(
                        "assistant",
                        format!(
                            "已於資料表套用篩選「{query}」，符合 {} 列。",
                            ds.filtered_indices().len()
                        ),
                        None,
                    );
                } else {
                    self.assistant_store.append_message(
                        "assistant",
                        "請先載入資料表再套用篩選。",
                        None,
                    );
                }
            }
            AssistantCommand::GetTrainingStatus => {
                let msg = format!(
                    "手動訓練目前位於步驟 {}／6（{}）；AI 自主訓練紀錄共 {} 筆。",
                    self.manual_train.step.number(),
                    self.manual_train.step.label_zh(),
                    self.autonomous_goals.len()
                );
                self.assistant_store.append_message("assistant", msg, None);
            }
            AssistantCommand::ShowWorkerStatus => {
                self.worker_status = self.worker.status();
                let s = &self.worker_status;
                let msg = format!(
                    "Worker 狀態：{} · PID {:?} · 已處理 {} 筆請求 · 閒置 {} 秒（模式 {}）",
                    s.state_label,
                    s.pid,
                    s.request_count,
                    s.idle_seconds,
                    s.mode.label_zh()
                );
                self.assistant_store.append_message("assistant", msg, None);
            }
        }
        let _ = self.assistant_store.save(&self.assistant_store_path);
        cx.notify();
    }

    pub fn stream_assistant_from_provider(&mut self, cx: &mut Context<Self>) {
        let base_url = self.settings.model_connection.base_url.trim().to_owned();
        let model_name = self.settings.model_connection.model_name.trim().to_owned();
        let provider = self.settings.model_connection.provider.clone();
        let offline_mode = self.settings.offline_mode;
        let cloud_allowed = self.settings.model_connection.cloud_allowed;
        let target = provider_credential_target(&provider);
        let api_key = load_secret(&target).ok().flatten();

        let history: Vec<(String, String)> = self
            .assistant_store
            .active_thread()
            .map(|th| {
                th.messages
                    .iter()
                    .rev()
                    .take(12)
                    .rev()
                    .map(|m| (m.role.clone(), m.text.clone()))
                    .collect()
            })
            .unwrap_or_default();

        let Some((tid, msg_id)) = self
            .assistant_store
            .append_streaming_placeholder("正在串流接收模型回應…")
        else {
            return;
        };
        let _ = self.assistant_store.save(&self.assistant_store_path);

        let cancel = Arc::new(AtomicBool::new(false));
        self.assistant_cancel_flag = Some(cancel.clone());
        let handle = self.tasks.start_task(
            TaskKind::AssistantStream,
            "AI 助理正在串流生成回應…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();

        let system_prompt = format!(
            "你是 ESUR Workbench 研究桌面助理。目前頁面：{}；目前模型：{}。請以繁體中文簡明回答。",
            self.page.section_title(),
            self.active_model()
                .map(|m| m.name.as_str())
                .unwrap_or("未選用")
        );
        let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
        let body = build_chat_completion_body(&model_name, &system_prompt, &history, true);

        let task = cx.background_spawn(async move {
            let mut acc = String::new();
            let spec = HttpRequestSpec {
                method: "POST".into(),
                url,
                bearer_token: api_key,
                body: Some(body),
                timeout_ms: 45_000,
                max_retries: 1,
                offline_mode,
                cloud_allowed,
            };
            let res = execute_http_stream(&spec, &cancel, |ev| {
                if let Some(delta) = extract_sse_delta_text(ev) {
                    acc.push_str(&delta);
                }
            });
            match res {
                Ok(resp) => {
                    if resp.was_sse {
                        Ok(if acc.is_empty() {
                            "（模型未回傳文字內容）".into()
                        } else {
                            acc
                        })
                    } else {
                        Ok(extract_non_streaming_text(&resp.body).unwrap_or(resp.body))
                    }
                }
                Err(e) => Err((e.to_string(), acc)),
            }
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.assistant_cancel_flag = None;
                let err_obj = res.as_ref().err().map(|(msg, _)| {
                    StructuredTaskError::new("ASSISTANT_STREAM_ERR", msg.clone(), true)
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
                    Ok(reply) => {
                        app.assistant_store.update_message_by_id(
                            &tid,
                            &msg_id,
                            reply,
                            Some(vec![ToolExecutionLog {
                                tool: "llm_stream".into(),
                                summary: format!("provider={provider}"),
                                ok: true,
                            }]),
                            false,
                        );
                    }
                    Err((err_msg, partial)) => {
                        let text = if partial.is_empty() {
                            format!("端點連線失敗：{err_msg}")
                        } else {
                            format!("{partial}\n\n（連線中斷：{err_msg}）")
                        };
                        app.assistant_store.update_message_by_id(
                            &tid,
                            &msg_id,
                            text,
                            Some(vec![ToolExecutionLog {
                                tool: "llm_stream".into(),
                                summary: "請求失敗或中止".into(),
                                ok: false,
                            }]),
                            true,
                        );
                    }
                }
                let _ = app.assistant_store.save(&app.assistant_store_path);
                cx.notify();
            });
        })
        .detach();
    }

    pub fn copy_text_to_clipboard(&mut self, text: String, cx: &mut Context<Self>) {
        cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
        self.push_toast(ToastLevel::Info, "已複製到剪貼簿", "文字內容已複製。");
        cx.notify();
    }
}
