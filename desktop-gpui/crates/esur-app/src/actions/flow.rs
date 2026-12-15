//! Flow Editor actions (Phase 4 P0-1):
//! - Strictly separated FlowDocument lifecycle (Working Draft / User Saved Document / Auto-Recovery Snapshot)
//! - Atomic write (same-dir temp file + sync_all + atomic replace) with zero data loss on failure
//! - Save, Save As, Open, Recent Flows, Rename, Crash Recovery Restore/Dismiss
//! - Backend `compose_flow` validation & Save As `.esurmodel` via `TaskCoordinator` (P0-5).

use crate::state::{PendingProtectedAction, WorkbenchApp};
use esur_core::{StructuredTaskError, TaskContextCheck, TaskKind, ToastLevel};
use esur_flow::{FlowDocument, FlowTemplate};
use esur_platform::dialogs::{FileFilter, pick_open_file, pick_save_file};
use gpui::{AppContext, Context};
use serde_json::json;
use std::{path::PathBuf, time::Duration};

impl WorkbenchApp {
    pub fn request_flow_template(&mut self, tpl: FlowTemplate, cx: &mut Context<Self>) {
        self.request_protected_action(PendingProtectedAction::LoadTemplateFlow(tpl), cx);
    }

    pub fn request_open_flow_document(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.request_protected_action(PendingProtectedAction::OpenFlowDocument(path), cx);
    }

    /// Writes ONLY the transient crash-recovery snapshot (`flows/recovery/autosave-recovery.json`).
    /// NEVER modifies or deletes any User Saved Document!
    pub fn write_flow_recovery_snapshot(&mut self, cx: &mut Context<Self>) {
        let mut doc = self.flow_canvas.update(cx, |fc, _| fc.snapshot_document());
        if !doc.is_dirty() {
            return;
        }
        let _ = self.flow_store.write_recovery_snapshot(&mut doc);
    }

    /// Saves the current `FlowDocument` atomically as a permanent User Saved Document
    /// (`workspace/flows/documents/<id>.esurflow.json` or explicit Save As path).
    /// Returns `true` ONLY when atomic disk persistence actually succeeded!
    pub fn save_flow_document(&mut self, save_as: bool, cx: &mut Context<Self>) -> bool {
        let input_name = self.flow_name_input.read(cx).text().trim().to_owned();
        let mut doc = self.flow_canvas.update(cx, |fc, _| {
            if !input_name.is_empty() {
                fc.draft.name = input_name.clone();
                fc.document.name = input_name.clone();
            }
            fc.snapshot_document()
        });

        let explicit_path = if save_as {
            let safe_stem: String = doc
                .name
                .chars()
                .map(|c| {
                    if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
                        '_'
                    } else {
                        c
                    }
                })
                .collect();
            let suggested = format!(
                "{}.esurflow.json",
                if safe_stem.is_empty() {
                    "flow"
                } else {
                    safe_stem.as_str()
                }
            );
            let Some(chosen) = pick_save_file(
                "另存流程文件 (.esurflow.json)",
                &suggested,
                &[FileFilter {
                    label: "ESUR 流程文件 (*.esurflow.json;*.json)",
                    pattern: "*.esurflow.json;*.json",
                }],
            ) else {
                return false;
            };
            Some(chosen)
        } else {
            None
        };

        match self.flow_store.save_document(&mut doc, explicit_path) {
            Ok(saved_path) => {
                let node_count = doc.graph.nodes.len();
                let doc_name = doc.name.clone();
                self.flow_canvas.update(cx, |fc, cx| {
                    fc.document = doc.clone();
                    fc.mark_saved();
                    cx.notify();
                });
                self.recent_flows = self.flow_store.load_index().recent;
                self.pending_flow_recovery = None;
                self.push_toast(
                    ToastLevel::Success,
                    "已儲存流程文件",
                    format!(
                        "「{doc_name}」（{node_count} 節點）已原子寫入 {}，不受重設草稿或清除快取影響。",
                        saved_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("流程檔")
                    ),
                );
                cx.notify();
                true
            }
            Err(e) => {
                // Save failed -> preserve original file, in-memory edits, and dirty state!
                self.push_toast(ToastLevel::Error, "儲存流程文件失敗", e);
                cx.notify();
                false
            }
        }
    }

    /// Backwards-compatible alias used by shortcut/modal call sites.
    pub fn save_flow_draft_local(&mut self, cx: &mut Context<Self>) -> bool {
        self.save_flow_document(false, cx)
    }

    pub fn pick_and_open_flow_document(&mut self, cx: &mut Context<Self>) {
        let Some(path) = pick_open_file(
            "開啟既有流程文件 (.esurflow.json)",
            &[FileFilter {
                label: "ESUR 流程文件 (*.esurflow.json;*.json)",
                pattern: "*.esurflow.json;*.json",
            }],
        ) else {
            return;
        };
        self.request_open_flow_document(path, cx);
    }

    pub fn open_flow_document_unchecked(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        match self.flow_store.load_document(&path) {
            Ok(doc) => {
                let name = doc.name.clone();
                let n_nodes = doc.graph.nodes.len();
                let _ = self.flow_store.record_recent(&doc, &path);
                let _ = self.flow_store.clear_recovery_snapshot();
                self.recent_flows = self.flow_store.load_index().recent;
                self.pending_flow_recovery = None;
                self.flow_name_input
                    .update(cx, |inp, cx| inp.set_text(name.clone(), cx));
                self.flow_canvas.update(cx, |fc, cx| {
                    fc.load_document(doc, false, cx);
                });
                self.flow_validation = None;
                self.flow_backend_msg = None;
                self.push_toast(
                    ToastLevel::Success,
                    "已開啟流程文件",
                    format!("已載入「{name}」（{n_nodes} 個節點）。"),
                );
                cx.notify();
            }
            Err(e) => {
                self.push_toast(ToastLevel::Error, "讀取流程文件失敗", e);
                cx.notify();
            }
        }
    }

    pub fn restore_pending_flow_recovery(&mut self, cx: &mut Context<Self>) {
        let Some(doc) = self.pending_flow_recovery.take() else {
            return;
        };
        let name = doc.name.clone();
        let n_nodes = doc.graph.nodes.len();
        self.flow_name_input
            .update(cx, |inp, cx| inp.set_text(name.clone(), cx));
        self.flow_canvas.update(cx, |fc, cx| {
            fc.load_document(doc, false, cx);
        });
        self.push_toast(
            ToastLevel::Info,
            "已恢復異常結束前的流程草稿",
            format!("已恢復「{name}」（{n_nodes} 個節點），請確認後儲存。"),
        );
        cx.notify();
    }

    pub fn dismiss_pending_flow_recovery(&mut self, cx: &mut Context<Self>) {
        self.pending_flow_recovery = None;
        let _ = self.flow_store.clear_recovery_snapshot();
        self.push_toast(
            ToastLevel::Info,
            "已忽略自動復原草稿",
            "僅清除暫存復原檔，先前已儲存的流程文件均完整保留。",
        );
        cx.notify();
    }

    pub fn reset_working_flow_to_template(&mut self, tpl: FlowTemplate, cx: &mut Context<Self>) {
        // Create a BRAND-NEW working document (fresh document_id, saved_path = None).
        // ONLY clear transient recovery snapshot — NEVER delete any User Saved Document!
        let fresh = FlowDocument::new_from_template(tpl);
        let name = fresh.name.clone();
        let _ = self.flow_store.clear_recovery_snapshot();
        let _ = self.flow_store.clear_last_opened();
        self.pending_flow_recovery = None;
        self.flow_name_input
            .update(cx, |inp, cx| inp.set_text(name, cx));
        self.flow_canvas.update(cx, |fc, cx| {
            fc.load_document(fresh, true, cx);
        });
        self.flow_validation = None;
        self.flow_backend_msg = None;
    }

    pub fn validate_or_save_flow(&mut self, save: bool, cx: &mut Context<Self>) {
        let name = self.flow_name_input.read(cx).text().trim().to_owned();
        let (local_report, graph_json) = self.flow_canvas.update(cx, |fc, _| {
            if !name.is_empty() {
                fc.draft.name = name.clone();
                fc.document.name = name.clone();
            }
            (fc.draft.validate(), fc.draft.to_backend_graph_json())
        });
        self.flow_validation = Some(local_report.clone());
        if !local_report.valid {
            self.flow_backend_msg = Some(format!(
                "本機 DAG 檢查發現 {} 項錯誤。",
                local_report.errors.len()
            ));
            cx.notify();
            return;
        }
        let worker = self.worker.clone();
        let label = if save {
            "正在驗證並另存流程模型…"
        } else {
            "正在呼叫後端 compose_flow 驗證流程合法性…"
        };
        let handle =
            self.tasks
                .start_task(TaskKind::FlowCompose, label, self.current_task_context());
        self.sync_busy_from_tasks();
        cx.notify();

        let task = cx.background_spawn(async move {
            worker.rpc(
                "compose_flow",
                json!({ "graph": graph_json, "save": save }),
                Duration::from_secs(120),
            )
        });
        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                app.worker_status = app.worker.status();
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("FLOW_COMPOSE_ERROR", e.to_string(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::NONE,
                    err_obj,
                    false,
                );
                app.sync_busy_from_tasks();
                if disp != esur_core::TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                match res {
                    Ok(v) => {
                        let msg = if save {
                            // Also save local flow document so saved state matches exported model
                            let _ = app.save_flow_document(false, cx);
                            format!(
                                "已另存為本機流程模型（ID: {}）",
                                v.get("id").and_then(|x| x.as_str()).unwrap_or("OK")
                            )
                        } else {
                            format!(
                                "後端 compose_flow 驗證通過：{} 個模型 · {} 個共同欄位",
                                v.get("models").and_then(|x| x.as_u64()).unwrap_or(0),
                                v.get("fields").and_then(|x| x.as_u64()).unwrap_or(0)
                            )
                        };
                        app.flow_backend_msg = Some(msg.clone());
                        app.push_toast(
                            ToastLevel::Success,
                            if save {
                                "流程另存成功"
                            } else {
                                "流程驗證通過"
                            },
                            msg,
                        );
                        if save {
                            app.refresh_backend_models(cx);
                        }
                    }
                    Err(e) => {
                        app.flow_backend_msg = Some(format!("後端驗證未通過：{e}"));
                        app.push_toast(ToastLevel::Error, "流程驗證未通過", e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
}
