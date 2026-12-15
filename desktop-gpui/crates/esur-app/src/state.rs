//! Central modular application state for ESUR Workbench GPUI (`esur-app`).
//!
//! Architecture guarantees:
//! - Single source of truth for tabular data via `DatasetStore` (copy-on-write edits,
//!   immutable `Arc<DataTable>`, `StableRowId` bindings, revision & dirty tracking).
//! - Single unified AI Assistant pane & conversation store across all pages.
//! - Unsaved-changes protection before any destructive close/reset/switch operation.
//! - Electron 1:1 layout shell with draggable split-pane dividers & persisted widths.

use crate::views;
use esur_assistant::{AssistantCommand, AssistantStore};
use esur_charts::{
    OptimizeObjective, PresortedThresholdEngine, ThresholdEvaluation,
    generate_synthetic_scores_100k,
};
use esur_core::{
    AppSettings, BatchPredictionResult, GOLDEN_SEED, ModelSummary, PredictionEligibility,
    PredictionResult, SyntheticCase, TaskCoordinator, ThemeMode, ToastLevel, ToastMessage,
    WorkspacePage, demo_model_snapshot, synthetic_cases,
};
use esur_data::DatasetStore;
use esur_flow::{
    FlowCanvasEvent, FlowCanvasView, FlowDocument, FlowDocumentStore, FlowTemplate,
    FlowValidationReport, RecentFlowEntry,
};
use esur_model::ArchivePreflightReport;
use esur_platform::{diagnostics::SystemDiagnostics, paths::RuntimePaths};
use esur_runtime::{WorkerConfig, WorkerManager, WorkerStatusSnapshot};
use esur_training::{AutonomousGoalSummary, AutonomousWizardState, ManualTrainingState};
use esur_ui::{
    InputMode, TextInput, TextInputEvent,
    theme::{ThemeTokens, spx as px},
};
use gpui::{
    App, Bounds, Context, Entity, FocusHandle, Focusable, KeyDownEvent, MouseButton,
    MouseMoveEvent, MouseUpEvent, Pixels, Render, ScrollStrategy, Subscription,
    UniformListScrollHandle, Window, div, prelude::*,
};
use std::{
    cell::Cell,
    collections::BTreeMap,
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredictMode {
    Manual,
    Batch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManualFormTab {
    Basic,
    Diag,
    Vitals,
    Lab,
}

impl ManualFormTab {
    pub const ALL: [Self; 4] = [Self::Basic, Self::Diag, Self::Vitals, Self::Lab];
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Basic => "基本與檢傷",
            Self::Diag => "診斷與檢查",
            Self::Vitals => "生命徵象",
            Self::Lab => "檢驗",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankSubView {
    Rank,
    Seeds,
    Pairs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsTab {
    General,
    Appearance,
    Shortcuts,
    Assistant,
    ModelConnection,
    TrainingDefaults,
    Workspace,
    SystemInfo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaneDragTarget {
    Sidebar,
    Assistant,
    Preview,
    FlowInspector,
}

#[derive(Clone, Copy, Debug)]
pub struct ThresholdDragState {
    pub track_left_x: f32,
    pub track_width: f32,
    pub pre_drag_value: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct PaneDragState {
    pub target: PaneDragTarget,
    pub start_x: f32,
    pub orig_width: f32,
}

#[derive(Clone, Debug)]
pub enum PendingProtectedAction {
    CloseDataset,
    ResetAnalysis,
    ResetFlowDraft,
    ResetWorkspace,
    LoadNewDataset(PathBuf),
    LoadTemplateFlow(FlowTemplate),
    OpenFlowDocument(PathBuf),
    SwitchModel(String),
}

impl PendingProtectedAction {
    pub fn label_zh(&self) -> &'static str {
        match self {
            Self::CloseDataset => "關閉目前資料集",
            Self::ResetAnalysis => "重設分析結果",
            Self::ResetFlowDraft => "重設流程草稿",
            Self::ResetWorkspace => "重設整個工作區",
            Self::LoadNewDataset(_) => "載入新的資料集",
            Self::LoadTemplateFlow(_) => "切換流程範本",
            Self::OpenFlowDocument(_) => "開啟既有流程文件",
            Self::SwitchModel(_) => "切換預測模型",
        }
    }
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum ActiveModal {
    R4Structure {
        model: ModelSummary,
        prediction: Option<PredictionResult>,
    },
    ArchivePreflight {
        file_path: PathBuf,
        report: ArchivePreflightReport,
        backend_token: Option<String>,
        matches_info: Vec<String>,
    },
    ConfirmDeleteModel {
        model_id: String,
        model_name: String,
    },
    ConfirmDeleteThread {
        thread_id: String,
        title: String,
    },
    ConfirmAssistantCommand {
        command: AssistantCommand,
    },
    UnsavedChanges {
        action: PendingProtectedAction,
        summary: String,
        can_save_dataset: bool,
        can_save_flow: bool,
    },
    ShutdownGuard {
        dirty_items: Vec<String>,
        active_jobs: Vec<String>,
        has_dirty_dataset: bool,
        has_dirty_flow: bool,
        save_dataset: bool,
        save_flow: bool,
    },
    ConfirmSaveThreshold {
        model_name: String,
        baseline: f64,
        current: f64,
    },
    About,
}

pub struct WorkbenchApp {
    #[cfg(windows)]
    mica_theme: Option<(bool, gpui::WindowAppearance)>,
    pub focus_handle: FocusHandle,
    pub paths: RuntimePaths,
    pub diagnostics: SystemDiagnostics,
    pub settings: AppSettings,
    pub worker: Arc<WorkerManager>,

    // Navigation & Chrome
    pub page: WorkspacePage,
    pub train_nav_expanded: bool,
    pub models_nav_expanded: bool,
    pub open_menu: Option<&'static str>,
    pub active_modal: Option<ActiveModal>,
    pub toasts: Vec<ToastMessage>,
    pub next_toast_id: AtomicU64,
    pub busy_message: Option<String>,
    pub cancelling_worker: bool,
    pub worker_status: WorkerStatusSnapshot,
    pub tasks: TaskCoordinator,
    pub shutdown_prompt_open: bool,
    pub shutdown_confirmed: bool,
    pub pane_drag: Option<PaneDragState>,
    pub dev_diagnostics_expanded: bool,

    // Predict state
    pub predict_mode: PredictMode,
    pub model_picker_open: bool,
    pub demo_strip_open: bool,
    pub cases: Vec<SyntheticCase>,
    pub selected_case_id: u8,
    pub manual_tab: ManualFormTab,
    pub manual_fields: BTreeMap<String, String>,
    pub manual_initial_fields: BTreeMap<String, String>,
    pub manual_dirty: bool,
    pub manual_source_label: Option<String>,
    pub manual_source_stable_row_id: Option<u64>,
    pub manual_source_is_demo_sample: bool,
    pub manual_allow_all_missing: bool,
    pub synthetic_demo_test_authorized: bool,
    /// Direct per-field inline input pool (Phase 4.2: restores Electron 1:1 per-field editing).
    /// Lazily populated per visible field, backed by `manual_fields` so switching tabs or scrolling
    /// NEVER loses input values or rebuilds active inputs.
    pub manual_field_inputs: BTreeMap<String, Entity<TextInput>>,
    pub manual_field_subs: BTreeMap<String, Subscription>,
    pub manual_search_input: Entity<TextInput>,
    pub manual_search_query: String,
    pub predict_busy: bool,
    pub predict_seq: u64,
    pub single_result: Option<PredictionResult>,
    pub predict_error: Option<String>,
    pub batch_eligibility: Option<PredictionEligibility>,
    pub batch_busy: bool,
    pub batch_progress: Option<(usize, usize)>,
    pub batch_filter: Option<bool>, // None=all, Some(true)=pos, Some(false)=neg
    pub batch_result: Option<BatchPredictionResult>,
    pub batch_scroll: UniformListScrollHandle,
    pub inspected_batch_row_idx: Option<usize>,

    // Unified Dataset Engine (`DatasetStore` single source of truth!)
    pub dataset: Option<DatasetStore>,
    pub table_loading: bool,
    pub table_search_input: Entity<TextInput>,
    pub table_edit_input: Entity<TextInput>,
    pub table_edit_col: usize,
    pub table_scroll: UniformListScrollHandle,
    pub preview_scroll: UniformListScrollHandle,

    // Models & Rankings state
    pub models: Vec<ModelSummary>,
    pub active_model_id: String,
    pub expanded_model_id: Option<String>,
    pub schema_search_input: Entity<TextInput>,
    pub schema_query: String,
    pub schema_scroll: UniformListScrollHandle,
    pub env_check_summary: Option<String>,
    pub rank_sub: RankSubView,
    pub rank_search_input: Entity<TextInput>,
    pub rank_search_query: String,
    pub rank_metric: String,
    pub rankings_rows: Vec<serde_json::Value>,

    // Flow editor state (P0-1: separated FlowDocumentStore, recent flows & crash recovery)
    pub flow_canvas: Entity<FlowCanvasView>,
    pub flow_store: FlowDocumentStore,
    pub recent_flows: Vec<RecentFlowEntry>,
    pub pending_flow_recovery: Option<FlowDocument>,
    pub flow_validation: Option<FlowValidationReport>,
    pub flow_backend_msg: Option<String>,
    pub flow_name_input: Entity<TextInput>,
    pub flow_search_input: Entity<TextInput>,
    pub flow_dev_bench_open: bool,
    pub flow_inspector_open: bool,
    pub flow_inspector_width: f32,
    pub flow_toolbox_open: bool,
    pub flow_focus_mode: bool,
    pub flow_canvas_maximized: bool,
    pub flow_overflow_open: bool,

    // Threshold optimization state (Phase 4.3 continuous mouse-capture slider)
    pub threshold_engine: Option<Arc<PresortedThresholdEngine>>,
    pub threshold_synthetic_mode: bool,
    pub threshold_value: f64,
    pub threshold_baseline: f64,
    pub threshold_drag: Option<ThresholdDragState>,
    pub threshold_track_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub threshold_eval: Option<ThresholdEvaluation>,
    pub threshold_base_eval: Option<ThresholdEvaluation>,
    pub threshold_objective: OptimizeObjective,
    pub threshold_fp_cost: f64,
    pub threshold_fn_cost: f64,
    pub threshold_min_floor: f64,
    pub threshold_notice: Option<String>,
    pub threshold_input: Entity<TextInput>,
    pub cal_dev_confirmed: bool,
    pub cal_file_token: Option<String>,
    pub cal_token: Option<String>,
    pub cal_file_label: Option<String>,
    pub cal_file_columns: Vec<String>,
    pub cal_file_rows: usize,
    pub cal_label_col_input: Entity<TextInput>,
    pub cal_pos_val_input: Entity<TextInput>,
    pub cal_neg_val_input: Entity<TextInput>,
    pub cal_save_name_input: Entity<TextInput>,
    pub cal_backend_state: Option<serde_json::Value>,
    pub cal_dirty: bool,

    // Training state
    pub manual_train: ManualTrainingState,
    pub manual_model_name_input: Entity<TextInput>,
    pub manual_feat_search_input: Entity<TextInput>,
    pub autonomous_wizard: AutonomousWizardState,
    pub auto_project_title_input: Entity<TextInput>,
    pub autonomous_goals: Vec<AutonomousGoalSummary>,
    pub selected_goal_id: Option<String>,
    pub train_busy: bool,
    pub train_log: Option<String>,

    // Unified AI Assistant state (single pane + sidebar conversations)
    pub assistant_store: AssistantStore,
    pub assistant_store_path: PathBuf,
    pub assistant_input: Entity<TextInput>,
    pub conv_search_input: Entity<TextInput>,
    pub conv_search_query: String,
    pub renaming_thread_id: Option<String>,
    pub rename_thread_input: Entity<TextInput>,
    pub assistant_attachments: Vec<PathBuf>,
    pub assistant_busy: bool,
    pub assistant_cancel_flag: Option<Arc<AtomicBool>>,
    pub ai_base_url_input: Entity<TextInput>,
    pub ai_model_name_input: Entity<TextInput>,
    pub ai_api_key_input: Entity<TextInput>,
    pub ai_discovered_models: Vec<String>,
    pub ai_connection_status: Option<String>,

    // Settings state
    pub settings_tab: SettingsTab,
    pub last_non_settings_page: WorkspacePage,
    pub settings_search_input: Entity<TextInput>,
    pub settings_search_query: String,

    pub _subs: Vec<Subscription>,
}

impl Focusable for WorkbenchApp {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl WorkbenchApp {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let paths = RuntimePaths::discover();
        let _ = paths.ensure_dirs();
        let diagnostics = SystemDiagnostics::collect(&paths);
        let mut settings = AppSettings::load_or_default(&paths.settings_file);

        // Optional automation env overrides (used strictly for deterministic same-state comparisons;
        // never persisted over user settings unless explicitly saved!)
        if let Ok(th) = std::env::var("ESUR_GPUI_THEME") {
            match th.to_lowercase().as_str() {
                "light" => settings.theme = ThemeMode::Light,
                "dark" => settings.theme = ThemeMode::Dark,
                "system" => settings.theme = ThemeMode::System,
                _ => {}
            }
        }
        if let Ok(asst) = std::env::var("ESUR_GPUI_ASSISTANT") {
            match asst.as_str() {
                "0" | "false" => settings.assistant_open = false,
                "1" | "true" => settings.assistant_open = true,
                _ => {}
            }
        }
        if let Ok(zoom_str) = std::env::var("ESUR_GPUI_ZOOM")
            && let Ok(z) = zoom_str.trim().parse::<u32>()
        {
            settings.ui_zoom_percent = z.clamp(80, 150);
        }

        let init_scale = (settings.ui_zoom_percent.clamp(80, 150) as f32) / 100.0;
        esur_ui::theme::set_ui_scale(init_scale);
        window.set_rem_size(gpui::px(16.0 * init_scale));

        let worker_cfg = WorkerConfig {
            mode: settings.worker_mode,
            idle_timeout_sec: settings.effective_idle_timeout_sec(),
            offline_mode: settings.offline_mode,
            test_isolated_workspace: std::env::var("ESUR_GPUI_ISOLATED_TEST").as_deref() == Ok("1"),
            memory_limit_mib: None,
        };
        let worker = WorkerManager::new(paths.clone(), worker_cfg);
        let worker_status = worker.status();

        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);

        let tokens = ThemeTokens::for_mode(settings.theme);

        let mk_input = |id: &'static str,
                        placeholder: &'static str,
                        mode: InputMode,
                        initial: &'static str,
                        cx: &mut Context<Self>| {
            cx.new(|cx| {
                let mut i = TextInput::new(id, placeholder, mode, cx);
                if !initial.is_empty() {
                    i.set_text(initial, cx);
                }
                i.set_tokens(tokens);
                i
            })
        };

        let table_search_input = mk_input(
            "data-table-search",
            "搜尋代號、繁中診斷、分組、數值或陽性／陰性",
            InputMode::Search,
            "",
            cx,
        );
        let table_edit_input = mk_input(
            "data-cell-edit",
            "編輯選取列儲存格內容（按 Enter 套用）",
            InputMode::Text,
            "",
            cx,
        );
        let manual_search_input = mk_input(
            "manual-field-search",
            "搜尋欄位代碼或名稱...",
            InputMode::Search,
            "",
            cx,
        );
        let schema_search_input = mk_input(
            "model-schema-search",
            "搜尋欄位代碼、中文名稱或群組",
            InputMode::Search,
            "",
            cx,
        );
        let rank_search_input = mk_input(
            "rank-model-search",
            "搜尋模型名稱或家族",
            InputMode::Search,
            "",
            cx,
        );
        let flow_name_input = mk_input(
            "flow-name-input",
            "輸入新模型名稱",
            InputMode::Text,
            "自訂雙模型加權流程",
            cx,
        );
        let flow_search_input = mk_input(
            "flow-node-search",
            "搜尋節點 ID 或類型",
            InputMode::Search,
            "",
            cx,
        );
        let threshold_input = mk_input(
            "threshold-num-input",
            "0.550",
            InputMode::Numeric,
            "0.550",
            cx,
        );
        let cal_label_col_input = mk_input(
            "cal-label-col",
            "OPwithin72hr",
            InputMode::Text,
            "OPwithin72hr",
            cx,
        );
        let cal_pos_val_input = mk_input("cal-pos-val", "1", InputMode::Text, "1", cx);
        let cal_neg_val_input = mk_input("cal-neg-val", "0", InputMode::Text, "0", cx);
        let cal_save_name_input = mk_input(
            "cal-save-name",
            "輸入另存門檻版本名稱",
            InputMode::Text,
            "",
            cx,
        );
        let manual_model_name_input = mk_input(
            "manual-model-name",
            "輸入新模型名稱",
            InputMode::Text,
            "GPUI 手動訓練模型",
            cx,
        );
        let manual_feat_search_input = mk_input(
            "manual-feat-search",
            "搜尋特徵欄位名稱",
            InputMode::Search,
            "",
            cx,
        );
        let auto_project_title_input = mk_input(
            "auto-project-title",
            "輸入自主訓練專案名稱",
            InputMode::Text,
            "人工合成自主訓練目標",
            cx,
        );
        let assistant_input = mk_input(
            "assistant-chat-input",
            "輸入訊息或貼上本機檔案路徑…",
            InputMode::Multiline,
            "",
            cx,
        );
        let conv_search_input =
            mk_input("sidebar-conv-search", "搜尋對話", InputMode::Search, "", cx);
        let settings_search_input = mk_input("settings-search", "搜尋", InputMode::Search, "", cx);
        let rename_thread_input = mk_input(
            "sidebar-conv-rename",
            "重新命名對話（Enter 確認）",
            InputMode::Text,
            "",
            cx,
        );
        let init_base_url = settings.model_connection.base_url.clone();
        let init_model_name = settings.model_connection.model_name.clone();
        let ai_base_url_input = cx.new(|cx| {
            let mut i = TextInput::new(
                "ai-base-url",
                "http://127.0.0.1:11434/v1",
                InputMode::Text,
                cx,
            );
            i.set_text(init_base_url, cx);
            i.set_tokens(tokens);
            i
        });
        let ai_model_name_input = cx.new(|cx| {
            let mut i = TextInput::new(
                "ai-model-name",
                "例如 llama3.1 / gpt-4o-mini",
                InputMode::Text,
                cx,
            );
            i.set_text(init_model_name, cx);
            i.set_tokens(tokens);
            i
        });
        let ai_api_key_input = cx.new(|cx| {
            let mut i = TextInput::new(
                "ai-api-key",
                "輸入 API Key（加密保存於 Windows 認證管理員）",
                InputMode::Text,
                cx,
            );
            i.set_masked(true);
            i.set_tokens(tokens);
            i
        });
        // Synchronize credential existence flag without ever reading plaintext into settings
        let cred_target = esur_platform::credentials::provider_credential_target(
            &settings.model_connection.provider,
        );
        settings.model_connection.has_api_key =
            esur_platform::credentials::has_secret(&cred_target);

        let flow_store = FlowDocumentStore::new(&paths.workspace_dir);
        let _ = flow_store.ensure_dirs();
        let pending_flow_recovery = flow_store.load_pending_recovery();
        let recent_flows = flow_store.load_index().recent;
        let initial_doc = flow_store
            .load_last_opened_document()
            .unwrap_or_else(|| FlowDocument::new_from_template(FlowTemplate::DualBlend));
        let initial_flow_name = initial_doc.name.clone();
        flow_name_input.update(cx, |inp, cx| inp.set_text(initial_flow_name, cx));
        let flow_canvas = cx.new(|_| FlowCanvasView::from_document(initial_doc, tokens));

        let sub_flow_modified = cx.subscribe(&flow_canvas, |this, _, ev: &FlowCanvasEvent, cx| {
            if matches!(ev, FlowCanvasEvent::GraphModified) {
                this.write_flow_recovery_snapshot(cx);
                cx.notify();
            }
        });

        let sub_table_search =
            cx.subscribe(&table_search_input, |this, _, ev: &TextInputEvent, cx| {
                if let TextInputEvent::Changed(q) | TextInputEvent::Submit(q) = ev {
                    if let Some(ds) = this.dataset.as_mut() {
                        ds.set_search(q.clone());
                        this.table_scroll.scroll_to_item(0, ScrollStrategy::Top);
                    }
                    cx.notify();
                }
            });
        let sub_table_edit = cx.subscribe(&table_edit_input, |this, _, ev: &TextInputEvent, cx| {
            if let TextInputEvent::Submit(val) = ev {
                this.apply_selected_cell_edit(val.clone(), cx);
            }
        });
        let sub_manual_search =
            cx.subscribe(&manual_search_input, |this, _, ev: &TextInputEvent, cx| {
                if let TextInputEvent::Changed(q) | TextInputEvent::Submit(q) = ev {
                    this.manual_search_query = q.clone();
                    cx.notify();
                }
            });
        let sub_schema_search =
            cx.subscribe(&schema_search_input, |this, _, ev: &TextInputEvent, cx| {
                if let TextInputEvent::Changed(q) | TextInputEvent::Submit(q) = ev {
                    this.schema_query = q.clone();
                    cx.notify();
                }
            });
        let sub_rank_search =
            cx.subscribe(&rank_search_input, |this, _, ev: &TextInputEvent, cx| {
                if let TextInputEvent::Changed(q) | TextInputEvent::Submit(q) = ev {
                    this.rank_search_query = q.clone();
                    cx.notify();
                }
            });
        let sub_flow_search =
            cx.subscribe(&flow_search_input, |this, _, ev: &TextInputEvent, cx| {
                if let TextInputEvent::Changed(q) | TextInputEvent::Submit(q) = ev {
                    let q_owned = q.clone();
                    this.flow_canvas.update(cx, |fc, cx| {
                        fc.search_highlight = q_owned.clone();
                        if let Some(hit) = fc.draft.nodes.iter().find(|n| {
                            !q_owned.is_empty()
                                && (n.id.eq_ignore_ascii_case(&q_owned)
                                    || n.kind.label_zh().contains(&q_owned))
                        }) {
                            let id = hit.id.clone();
                            fc.focus_node(&id, cx);
                        }
                        cx.notify();
                    });
                }
            });
        let sub_thresh_input =
            cx.subscribe(&threshold_input, |this, _, ev: &TextInputEvent, cx| {
                if let TextInputEvent::Submit(s) | TextInputEvent::Changed(s) = ev
                    && let Ok(v) = s.trim().parse::<f64>()
                    && v.is_finite()
                {
                    this.set_threshold_value(v, cx);
                }
            });
        let sub_manual_feat_search = cx.subscribe(
            &manual_feat_search_input,
            |this, _, ev: &TextInputEvent, cx| {
                if let TextInputEvent::Changed(q) | TextInputEvent::Submit(q) = ev {
                    this.manual_train.feature_search = q.clone();
                    cx.notify();
                }
            },
        );
        let sub_assistant_input = cx.subscribe(
            &assistant_input,
            |this, _, ev: &TextInputEvent, cx| match ev {
                TextInputEvent::Changed(draft) => {
                    this.assistant_store.set_active_draft(draft.clone());
                }
                TextInputEvent::Submit(text) => {
                    let msg = text.clone();
                    if !msg.trim().is_empty() {
                        this.assistant_store.set_active_draft(String::new());
                        this.assistant_input.update(cx, |i, cx| i.set_text("", cx));
                        this.submit_assistant_message(msg, cx);
                    }
                }
                TextInputEvent::Escape => {}
            },
        );
        let sub_conv_search =
            cx.subscribe(&conv_search_input, |this, _, ev: &TextInputEvent, cx| {
                if let TextInputEvent::Changed(q) | TextInputEvent::Submit(q) = ev {
                    this.conv_search_query = q.clone();
                    cx.notify();
                }
            });
        let sub_settings_search = cx.subscribe(
            &settings_search_input,
            |this, _, ev: &TextInputEvent, cx| {
                if let TextInputEvent::Changed(q) | TextInputEvent::Submit(q) = ev {
                    this.settings_search_query = q.clone();
                    cx.notify();
                }
            },
        );
        let sub_conv_rename = cx.subscribe(
            &rename_thread_input,
            |this, _, ev: &TextInputEvent, cx| match ev {
                TextInputEvent::Submit(new_title) => {
                    if let Some(tid) = this.renaming_thread_id.take()
                        && this.assistant_store.rename_thread(&tid, new_title.clone())
                    {
                        let _ = this.assistant_store.save(&this.assistant_store_path);
                    }
                    cx.notify();
                }
                TextInputEvent::Escape => {
                    this.renaming_thread_id = None;
                    cx.notify();
                }
                TextInputEvent::Changed(_) => {}
            },
        );

        let assistant_store_path = paths.workspace_dir.join("assistant-conversations.json");
        let assistant_store = AssistantStore::load_or_init(&assistant_store_path);

        let demo_model = demo_model_snapshot();
        let initial_page = match std::env::var("ESUR_GPUI_VIEW").ok().as_deref() {
            Some("data") => WorkspacePage::Data,
            Some("models") | Some("models-installed") => WorkspacePage::ModelsInstalled,
            Some("models-rank") | Some("ranking") => WorkspacePage::ModelsRank,
            Some("flow") | Some("models-flow") => WorkspacePage::ModelsFlow,
            Some("thresholds") | Some("models-thresholds") => WorkspacePage::ModelsThresholds,
            Some("train-manual") | Some("training") | Some("manual") => WorkspacePage::TrainManual,
            Some("train-ai") | Some("autonomous") => WorkspacePage::TrainAi,
            Some("settings") => WorkspacePage::Settings,
            _ => WorkspacePage::Predict,
        };

        let mut app = Self {
            focus_handle,
            #[cfg(windows)]
            mica_theme: None,
            paths,
            diagnostics,
            settings,
            worker,
            page: initial_page,
            train_nav_expanded: true,
            models_nav_expanded: true,
            open_menu: None,
            active_modal: None,
            toasts: Vec::new(),
            next_toast_id: AtomicU64::new(1),
            busy_message: None,
            cancelling_worker: false,
            worker_status,
            tasks: TaskCoordinator::new(),
            shutdown_prompt_open: false,
            shutdown_confirmed: false,
            pane_drag: None,
            dev_diagnostics_expanded: false,
            predict_mode: PredictMode::Manual,
            model_picker_open: false,
            demo_strip_open: false,
            cases: synthetic_cases(),
            selected_case_id: 1,
            manual_tab: ManualFormTab::Basic,
            manual_fields: BTreeMap::new(),
            manual_initial_fields: BTreeMap::new(),
            manual_dirty: false,
            manual_source_label: None,
            manual_source_stable_row_id: None,
            manual_source_is_demo_sample: false,
            manual_allow_all_missing: false,
            synthetic_demo_test_authorized: false,
            manual_field_inputs: BTreeMap::new(),
            manual_field_subs: BTreeMap::new(),
            manual_search_input,
            manual_search_query: String::new(),
            predict_busy: false,
            predict_seq: 0,
            single_result: None,
            predict_error: None,
            batch_eligibility: None,
            batch_busy: false,
            batch_progress: None,
            batch_filter: None,
            batch_result: None,
            batch_scroll: UniformListScrollHandle::new(),
            inspected_batch_row_idx: None,
            dataset: None,
            table_loading: false,
            table_search_input,
            table_edit_input,
            table_edit_col: 0,
            table_scroll: UniformListScrollHandle::new(),
            preview_scroll: UniformListScrollHandle::new(),
            models: vec![demo_model],
            active_model_id: "demo".into(),
            expanded_model_id: None,
            schema_search_input,
            schema_query: String::new(),
            schema_scroll: UniformListScrollHandle::new(),
            env_check_summary: None,
            rank_sub: RankSubView::Rank,
            rank_search_input,
            rank_search_query: String::new(),
            rank_metric: "f1".into(),
            rankings_rows: Vec::new(),
            flow_canvas,
            flow_store,
            recent_flows,
            pending_flow_recovery,
            flow_validation: None,
            flow_backend_msg: None,
            flow_name_input,
            flow_search_input,
            flow_dev_bench_open: false,
            flow_inspector_open: true,
            flow_inspector_width: 250.0,
            flow_toolbox_open: true,
            flow_focus_mode: false,
            flow_canvas_maximized: false,
            flow_overflow_open: false,
            threshold_engine: None,
            threshold_synthetic_mode: false,
            threshold_value: 0.55,
            threshold_baseline: 0.55,
            threshold_drag: None,
            threshold_track_bounds: Rc::new(Cell::new(Bounds::default())),
            threshold_eval: None,
            threshold_base_eval: None,
            threshold_objective: OptimizeObjective::F1,
            threshold_fp_cost: 1.0,
            threshold_fn_cost: 2.0,
            threshold_min_floor: 0.90,
            threshold_notice: None,
            threshold_input,
            cal_dev_confirmed: false,
            cal_file_token: None,
            cal_token: None,
            cal_file_label: None,
            cal_file_columns: Vec::new(),
            cal_file_rows: 0,
            cal_label_col_input,
            cal_pos_val_input,
            cal_neg_val_input,
            cal_save_name_input,
            cal_backend_state: None,
            cal_dirty: false,
            manual_train: ManualTrainingState::default(),
            manual_model_name_input,
            manual_feat_search_input,
            autonomous_wizard: AutonomousWizardState::default(),
            auto_project_title_input,
            autonomous_goals: Vec::new(),
            selected_goal_id: None,
            train_busy: false,
            train_log: None,
            assistant_store,
            assistant_store_path,
            assistant_input,
            conv_search_input,
            conv_search_query: String::new(),
            renaming_thread_id: None,
            rename_thread_input,
            assistant_attachments: Vec::new(),
            assistant_busy: false,
            assistant_cancel_flag: None,
            ai_base_url_input,
            ai_model_name_input,
            ai_api_key_input,
            ai_discovered_models: Vec::new(),
            ai_connection_status: None,
            settings_tab: SettingsTab::General,
            last_non_settings_page: WorkspacePage::Predict,
            settings_search_input,
            settings_search_query: String::new(),
            _subs: vec![
                sub_table_search,
                sub_table_edit,
                sub_manual_search,
                sub_schema_search,
                sub_rank_search,
                sub_flow_search,
                sub_thresh_input,
                sub_manual_feat_search,
                sub_assistant_input,
                sub_conv_search,
                sub_settings_search,
                sub_conv_rename,
                sub_flow_modified,
            ],
        };

        // Expand parent sidebar group if started directly on a nested page
        if matches!(
            app.page,
            WorkspacePage::TrainManual | WorkspacePage::TrainAi
        ) {
            app.train_nav_expanded = true;
        }
        if matches!(
            app.page,
            WorkspacePage::ModelsRank
                | WorkspacePage::ModelsInstalled
                | WorkspacePage::ModelsFlow
                | WorkspacePage::ModelsThresholds
        ) {
            app.models_nav_expanded = true;
        }

        let automation_script = std::env::var("ESUR_GPUI_SCRIPT")
            .ok()
            .filter(|script| !script.trim().is_empty());
        if let Some(script) = automation_script {
            app.start_automation_script(script, cx);
        } else {
            // Restore the backend's persisted active model on normal startup.
            // Keep automation in control of its own model-sync timing.
            app.refresh_backend_models(cx);
        }

        app
    }

    pub fn tokens(&self) -> ThemeTokens {
        ThemeTokens::for_mode(self.settings.theme)
    }

    pub fn set_ui_zoom(&mut self, percent: u32, window: &mut Window, cx: &mut Context<Self>) {
        let clamped = percent.clamp(80, 150);
        self.settings.ui_zoom_percent = clamped;
        let scale = (clamped as f32) / 100.0;
        esur_ui::theme::set_ui_scale(scale);
        window.set_rem_size(gpui::px(16.0 * scale));
        self.save_settings();
        window.refresh();
        cx.notify();
    }

    pub fn active_model(&self) -> Option<&ModelSummary> {
        self.models
            .iter()
            .find(|m| m.id == self.active_model_id)
            .or_else(|| self.models.first())
    }

    pub fn push_toast(
        &mut self,
        level: ToastLevel,
        title: impl Into<String>,
        detail: impl Into<String>,
    ) {
        let id = self
            .next_toast_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.toasts.push(ToastMessage {
            id,
            level,
            title: title.into(),
            detail: detail.into(),
        });
        if self.toasts.len() > 2 {
            self.toasts.remove(0);
        }
    }

    pub fn dismiss_toast(&mut self, id: u64, cx: &mut Context<Self>) {
        self.toasts.retain(|t| t.id != id);
        cx.notify();
    }

    /// Ensures a persistent direct inline `TextInput` entity exists for `field_name`,
    /// reusing existing entities without rebuilding on redraw and preserving values across tab switches.
    pub fn ensure_manual_field_input(
        &mut self,
        field_name: &str,
        has_error: bool,
        disabled: bool,
        cx: &mut Context<Self>,
    ) -> Entity<TextInput> {
        let t = self.tokens();
        if let Some(existing) = self.manual_field_inputs.get(field_name) {
            existing.update(cx, |inp, _| {
                inp.set_tokens(t);
                inp.set_has_error(has_error);
            });
            return existing.clone();
        }
        let initial = self
            .manual_fields
            .get(field_name)
            .cloned()
            .unwrap_or_default();
        let id_str = format!("mf-in-{field_name}");
        let inp = cx.new(|cx| {
            let mut i = TextInput::new(id_str, "空白（缺失）", InputMode::Text, cx);
            i.set_compact(true);
            i.set_tokens(t);
            i.set_has_error(has_error);
            if !initial.is_empty() {
                i.set_text(initial, cx);
            }
            if disabled {
                i.set_disabled(true, cx);
            }
            i
        });
        let fname_owned = field_name.to_owned();
        let sub = cx.subscribe(&inp, move |this, _, ev: &TextInputEvent, cx| {
            if let TextInputEvent::Changed(val) | TextInputEvent::Submit(val) = ev {
                this.set_manual_field_value(fname_owned.clone(), val.clone(), false, cx);
            }
        });
        self.manual_field_inputs
            .insert(field_name.to_owned(), inp.clone());
        self.manual_field_subs.insert(field_name.to_owned(), sub);
        inp
    }

    /// Synchronizes all instantiated inline field inputs from `self.manual_fields`
    /// (called after Fill Demo Sample, Load Dataset Row, Clear Form, or quick-option click).
    pub fn sync_all_manual_field_inputs(&self, cx: &mut Context<Self>) {
        for (fname, inp) in &self.manual_field_inputs {
            let target = self
                .manual_fields
                .get(fname)
                .map(String::as_str)
                .unwrap_or("");
            let cur = inp.read(cx).text().to_owned();
            if cur != target {
                let target_owned = target.to_owned();
                inp.update(cx, |i, cx| i.set_text(target_owned, cx));
            }
        }
    }

    pub fn sync_theme_to_children(&self, cx: &mut Context<Self>) {
        let t = self.tokens();
        for inp in [
            &self.table_search_input,
            &self.table_edit_input,
            &self.manual_search_input,
            &self.schema_search_input,
            &self.rank_search_input,
            &self.flow_name_input,
            &self.flow_search_input,
            &self.threshold_input,
            &self.cal_label_col_input,
            &self.cal_pos_val_input,
            &self.cal_neg_val_input,
            &self.cal_save_name_input,
            &self.manual_model_name_input,
            &self.manual_feat_search_input,
            &self.auto_project_title_input,
            &self.assistant_input,
            &self.conv_search_input,
            &self.settings_search_input,
            &self.rename_thread_input,
            &self.ai_base_url_input,
            &self.ai_model_name_input,
            &self.ai_api_key_input,
        ] {
            inp.update(cx, |i, cx| {
                i.set_tokens(t);
                cx.notify();
            });
        }
        for inp in self.manual_field_inputs.values() {
            inp.update(cx, |i, cx| {
                i.set_tokens(t);
                cx.notify();
            });
        }
        self.flow_canvas.update(cx, |fc, cx| {
            fc.set_tokens(t);
            cx.notify();
        });
    }

    pub fn save_settings(&mut self) {
        self.settings.sanitize();
        let _ = self.settings.save_atomic(&self.paths.settings_file);
        self.worker.update_config(WorkerConfig {
            mode: self.settings.worker_mode,
            idle_timeout_sec: self.settings.effective_idle_timeout_sec(),
            offline_mode: self.settings.offline_mode,
            test_isolated_workspace: std::env::var("ESUR_GPUI_ISOLATED_TEST").as_deref() == Ok("1"),
            memory_limit_mib: None,
        });
    }

    pub fn navigate(&mut self, page: WorkspacePage, cx: &mut Context<Self>) {
        if self.page != page {
            if self.page != WorkspacePage::Settings && page == WorkspacePage::Settings {
                self.last_non_settings_page = self.page;
            }
            self.toasts
                .retain(|t| matches!(t.level, ToastLevel::Error | ToastLevel::Warning));
        }
        self.page = page;
        self.open_menu = None;
        self.model_picker_open = false;
        if matches!(page, WorkspacePage::TrainManual | WorkspacePage::TrainAi) {
            self.train_nav_expanded = true;
        }
        if matches!(
            page,
            WorkspacePage::ModelsRank
                | WorkspacePage::ModelsInstalled
                | WorkspacePage::ModelsFlow
                | WorkspacePage::ModelsThresholds
        ) {
            self.models_nav_expanded = true;
        }
        self.worker_status = self.worker.status();
        cx.notify();
    }

    /// Explicitly loads 100,000-row synthetic stress scores ONLY when the user or benchmark opts in.
    /// Formal model threshold optimization ALWAYS uses real backend `calibration` data instead!
    pub fn load_synthetic_threshold_benchmark(&mut self, cx: &mut Context<Self>) {
        let eng = Arc::new(generate_synthetic_scores_100k(GOLDEN_SEED));
        let base = eng.evaluate(0.55);
        self.threshold_synthetic_mode = true;
        self.threshold_baseline = 0.55;
        self.threshold_value = 0.55;
        self.threshold_base_eval = Some(base.clone());
        self.threshold_eval = Some(base);
        self.threshold_engine = Some(eng);
        self.threshold_input
            .update(cx, |i, cx| i.set_text("0.550", cx));
        cx.notify();
    }

    pub fn set_threshold_value(&mut self, val: f64, cx: &mut Context<Self>) {
        let clamped = (val.clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
        self.threshold_value = clamped;
        self.cal_dirty = (clamped - self.threshold_baseline).abs() > 1e-6;
        self.threshold_notice = None;
        if let Some(eng) = &self.threshold_engine {
            self.threshold_eval = Some(eng.evaluate(clamped));
        }
        cx.notify();
    }

    pub fn any_input_focused_or_composing(&self, window: &Window, cx: &App) -> (bool, bool) {
        let inputs = [
            &self.table_search_input,
            &self.table_edit_input,
            &self.manual_search_input,
            &self.schema_search_input,
            &self.rank_search_input,
            &self.flow_name_input,
            &self.flow_search_input,
            &self.threshold_input,
            &self.cal_label_col_input,
            &self.cal_pos_val_input,
            &self.cal_neg_val_input,
            &self.cal_save_name_input,
            &self.manual_model_name_input,
            &self.manual_feat_search_input,
            &self.auto_project_title_input,
            &self.assistant_input,
            &self.conv_search_input,
            &self.settings_search_input,
            &self.rename_thread_input,
            &self.ai_base_url_input,
            &self.ai_model_name_input,
            &self.ai_api_key_input,
        ];
        let mut focused = false;
        let mut composing = false;
        for inp in inputs.into_iter().chain(self.manual_field_inputs.values()) {
            if inp.read(cx).focus_handle(cx).is_focused(window) {
                focused = true;
            }
            if inp.read(cx).is_composing() {
                composing = true;
            }
        }
        (focused, composing)
    }

    pub fn on_root_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(td) = self.threshold_drag {
            let x = f32::from(event.position.x);
            let ratio = ((x - td.track_left_x) / td.track_width.max(1.0)).clamp(0.0, 1.0) as f64;
            self.set_threshold_value(ratio, cx);
            let txt = format!("{:.3}", self.threshold_value);
            self.threshold_input.update(cx, |i, cx| i.set_text(txt, cx));
            return;
        }
        let Some(drag) = self.pane_drag else {
            return;
        };
        let scale = esur_ui::theme::ui_scale();
        let dx = (f32::from(event.position.x) - drag.start_x) / scale;
        let win_w = (f32::from(window.viewport_size().width) / scale).max(880.0);
        match drag.target {
            PaneDragTarget::Sidebar => {
                let max_w = (win_w * 0.30).min(320.0);
                let w = (drag.orig_width + dx).clamp(125.0, max_w);
                self.settings.sidebar_width = w;
                self.settings.sidebar_width_override = Some(w);
            }
            PaneDragTarget::Assistant => {
                let left_w = self.settings.effective_sidebar_width(win_w);
                let max_w = (win_w - left_w - 380.0).clamp(240.0, 560.0);
                let w = (drag.orig_width + dx).clamp(220.0, max_w);
                self.settings.assistant_width = w;
                self.settings.assistant_width_override = Some(w);
            }
            PaneDragTarget::Preview => {
                let left_w = self.settings.effective_sidebar_width(win_w);
                let max_w = (win_w - left_w - 340.0).clamp(260.0, 560.0);
                let w = (drag.orig_width - dx).clamp(230.0, max_w);
                self.settings.preview_width = w;
                self.settings.preview_width_override = Some(w);
            }
            PaneDragTarget::FlowInspector => {
                self.flow_inspector_width = (drag.orig_width - dx).clamp(200.0, 420.0);
            }
        }
        cx.notify();
    }

    pub fn on_root_mouse_up(
        &mut self,
        _event: &MouseUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.threshold_drag.take().is_some() {
            self.sync_threshold_to_backend_calibration(cx);
            cx.notify();
        }
        if self.pane_drag.take().is_some() {
            self.save_settings();
            cx.notify();
        }
    }

    pub fn on_root_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        let mods = event.keystroke.modifiers;
        let (input_focused, input_composing) = self.any_input_focused_or_composing(window, cx);

        if input_composing {
            return;
        }
        if key == "tab" {
            if mods.shift {
                window.focus_prev(cx);
            } else {
                window.focus_next(cx);
            }
            return;
        }
        if key == "escape" {
            if let Some(td) = self.threshold_drag.take() {
                self.set_threshold_value(td.pre_drag_value, cx);
                let txt = format!("{:.3}", self.threshold_value);
                self.threshold_input.update(cx, |i, cx| i.set_text(txt, cx));
                cx.notify();
                return;
            }
            if matches!(self.active_modal, Some(ActiveModal::ShutdownGuard { .. })) {
                self.cancel_shutdown_prompt(cx);
                return;
            }
            if self.active_modal.is_some() {
                self.active_modal = None;
                cx.notify();
                return;
            }
            if self.model_picker_open {
                self.model_picker_open = false;
                cx.notify();
                return;
            }
            if self.open_menu.is_some() {
                self.open_menu = None;
                cx.notify();
                return;
            }
            if self.settings.preview_open {
                self.settings.preview_open = false;
                cx.notify();
                return;
            }
            if self.predict_busy || self.batch_busy {
                self.cancel_prediction(cx);
                return;
            }
            window.focus(&self.focus_handle, cx);
            cx.notify();
            return;
        }

        if mods.alt && !mods.control && !mods.shift && key == "f4" {
            self.request_application_exit(window, cx);
            return;
        }

        if mods.control && !mods.alt && !mods.shift {
            match key {
                "q" => {
                    self.request_application_exit(window, cx);
                    return;
                }
                "1" => {
                    self.navigate(WorkspacePage::Predict, cx);
                    return;
                }
                "2" => {
                    self.navigate(WorkspacePage::TrainManual, cx);
                    return;
                }
                "3" => {
                    self.navigate(WorkspacePage::ModelsInstalled, cx);
                    return;
                }
                "4" => {
                    self.navigate(WorkspacePage::ModelsFlow, cx);
                    return;
                }
                "5" => {
                    self.navigate(WorkspacePage::ModelsThresholds, cx);
                    return;
                }
                "b" => {
                    self.settings.assistant_open = !self.settings.assistant_open;
                    self.save_settings();
                    cx.notify();
                    return;
                }
                "0" => {
                    self.set_ui_zoom(100, window, cx);
                    return;
                }
                "=" | "+" => {
                    let next = (self.settings.ui_zoom_percent + 10).min(150);
                    self.set_ui_zoom(next, window, cx);
                    return;
                }
                "-" | "_" => {
                    let next = self.settings.ui_zoom_percent.saturating_sub(10).max(80);
                    self.set_ui_zoom(next, window, cx);
                    return;
                }
                "o" => {
                    self.pick_and_import_data_file(cx);
                    return;
                }
                "s" => {
                    if self.page == WorkspacePage::Data
                        || self.dataset.as_ref().is_some_and(|d| d.is_dirty())
                    {
                        self.save_dataset_as_csv(cx);
                        return;
                    }
                    if self.page == WorkspacePage::ModelsFlow {
                        self.save_flow_draft_local(cx);
                        return;
                    }
                }
                "enter" if self.page == WorkspacePage::Predict && !input_focused => {
                    self.run_single_prediction(cx);
                    return;
                }
                "z" if !input_focused => {
                    if self.page == WorkspacePage::ModelsFlow {
                        self.flow_canvas.update(cx, |fc, cx| {
                            if fc.draft.undo() {
                                fc.mark_dirty_and_emit(cx);
                            }
                        });
                        return;
                    }
                    if self.page == WorkspacePage::Data {
                        self.undo_dataset_edit(cx);
                        return;
                    }
                }
                "y" if !input_focused => {
                    if self.page == WorkspacePage::ModelsFlow {
                        self.flow_canvas.update(cx, |fc, cx| {
                            if fc.draft.redo() {
                                fc.mark_dirty_and_emit(cx);
                            }
                        });
                        return;
                    }
                    if self.page == WorkspacePage::Data {
                        self.redo_dataset_edit(cx);
                        return;
                    }
                }
                "c" if !input_focused && self.page == WorkspacePage::ModelsFlow => {
                    self.flow_canvas.update(cx, |fc, _| {
                        let sel = fc.selected_ids.clone();
                        if !sel.is_empty() {
                            fc.draft.copy_selected(&sel);
                        }
                    });
                    return;
                }
                "v" if !input_focused && self.page == WorkspacePage::ModelsFlow => {
                    self.flow_canvas.update(cx, |fc, cx| {
                        let pasted = fc.draft.paste();
                        if !pasted.is_empty() {
                            fc.selected_ids.clear();
                            for id in &pasted {
                                fc.selected_ids.insert(id.clone());
                            }
                            fc.primary_selected = pasted.into_iter().next();
                            fc.mark_dirty_and_emit(cx);
                        }
                    });
                    return;
                }
                _ => {}
            }
        }

        if mods.control && mods.shift && !mods.alt && (key == "=" || key == "+") {
            let next = (self.settings.ui_zoom_percent + 10).min(150);
            self.set_ui_zoom(next, window, cx);
            return;
        }

        if input_focused {
            return;
        }

        // Keyboard fine-control for Threshold Optimization slider (Arrow ±0.001, Shift ±0.01, Home/End)
        if self.page == WorkspacePage::ModelsThresholds && !mods.control && !mods.alt {
            let step = if mods.shift { 0.01 } else { 0.001 };
            let next_val = match key {
                "left" => Some((self.threshold_value - step).clamp(0.0, 1.0)),
                "right" => Some((self.threshold_value + step).clamp(0.0, 1.0)),
                "home" => Some(0.0),
                "end" => Some(1.0),
                _ => None,
            };
            if let Some(v) = next_val {
                self.set_threshold_value(v, cx);
                let txt = format!("{:.3}", self.threshold_value);
                self.threshold_input.update(cx, |i, cx| i.set_text(txt, cx));
                self.sync_threshold_to_backend_calibration(cx);
                return;
            }
        }

        // Flow Editor keyboard shortcuts (Delete selected nodes, +/- zoom)
        if self.page == WorkspacePage::ModelsFlow && !mods.control && !mods.alt {
            match key {
                "delete" | "backspace" => {
                    self.flow_canvas.update(cx, |fc, cx| {
                        let sel = fc.selected_ids.clone();
                        if !sel.is_empty() {
                            fc.draft.delete_nodes(&sel);
                            fc.selected_ids.clear();
                            fc.primary_selected = fc.draft.nodes.first().map(|n| n.id.clone());
                            fc.mark_dirty_and_emit(cx);
                        }
                    });
                    return;
                }
                "=" | "+" => {
                    self.flow_canvas.update(cx, |fc, cx| fc.zoom_by(1.12, cx));
                    return;
                }
                "-" => {
                    self.flow_canvas.update(cx, |fc, cx| fc.zoom_by(0.89, cx));
                    return;
                }
                _ => {}
            }
        }

        if mods.alt && !mods.control && !mods.shift && self.page == WorkspacePage::Predict {
            match key {
                "1" => self.select_case(1, cx),
                "2" => self.select_case(2, cx),
                "3" => self.select_case(3, cx),
                _ => {}
            }
        }
    }
}

impl Render for WorkbenchApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let scale = (self.settings.ui_zoom_percent.clamp(80, 150) as f32) / 100.0;
        esur_ui::theme::set_ui_scale(scale);
        let t = self.tokens();
        #[cfg(windows)]
        if crate::mica_supported() && self.mica_theme != Some((t.dark, window.appearance())) {
            crate::sync_mica_theme(window, t.dark);
            self.mica_theme = Some((t.dark, window.appearance()));
        }
        let win_w = f32::from(window.viewport_size().width) / scale;
        let compact_bp = win_w <= 1200.0;
        let overlay_bp = win_w <= 1000.0;
        let in_flow_focus = self.page == WorkspacePage::ModelsFlow && self.flow_focus_mode;
        let assistant_open = self.settings.assistant_open && !in_flow_focus;
        let preview_open = self.settings.preview_open && !in_flow_focus;

        // Exact Electron responsive widths (desktop-electron/src/styles.css):
        // >1200px: left=192, assistant=clamp(255,24vw,410)
        // <=1200px (incl. 1040x700): left=169, assistant=290 -> workspace starts at 459px (<=1px delta vs Electron!)
        // <=1000px: left=143, assistant floats as overlay drawer protecting main workspace!
        let sidebar_w = self.settings.effective_sidebar_width(win_w);
        let asst_w = self.settings.effective_assistant_width(win_w);
        let prev_w = self.settings.effective_preview_width(win_w);

        let content_px = if overlay_bp {
            13.0
        } else if compact_bp {
            18.0
        } else {
            30.0
        };
        let content_py = if overlay_bp {
            14.0
        } else if compact_bp {
            20.0
        } else {
            24.0
        };
        let workspace_w = (win_w
            - sidebar_w
            - if assistant_open && !overlay_bp {
                asst_w
            } else {
                0.0
            }
            - if preview_open { prev_w } else { 0.0 }
            - 8.0)
            .max(320.0);
        let content_inner_w = (workspace_w - content_px * 2.0).max(260.0);

        let main_body = match self.page {
            WorkspacePage::Predict => {
                views::predict::render_predict(self, content_inner_w, cx).into_any_element()
            }
            WorkspacePage::Data => views::data::render_data(self, cx).into_any_element(),
            WorkspacePage::ModelsInstalled => {
                views::models::render_models_installed(self, cx).into_any_element()
            }
            WorkspacePage::ModelsRank => {
                views::models::render_models_rank(self, cx).into_any_element()
            }
            WorkspacePage::ModelsFlow => views::flow::render_flow(self, cx).into_any_element(),
            WorkspacePage::ModelsThresholds => {
                views::thresholds::render_thresholds(self, cx).into_any_element()
            }
            WorkspacePage::TrainManual => {
                views::training::render_train_manual(self, cx).into_any_element()
            }
            WorkspacePage::TrainAi => views::training::render_train_ai(self, cx).into_any_element(),
            WorkspacePage::Settings => {
                views::settings::render_settings(self, cx).into_any_element()
            }
        };

        /// 0px-layout-footprint overlay divider (1:1 Electron `.pane-divider` positioned on the pane seam).
        /// Supports drag-to-resize AND double-click to reset to Electron responsive default width!
        fn render_overlay_divider(
            id: &'static str,
            target: PaneDragTarget,
            orig_width: f32,
            active: bool,
            on_left_edge: bool,
            t: ThemeTokens,
            cx: &mut Context<WorkbenchApp>,
        ) -> impl IntoElement {
            let mut handle = div()
                .id(id)
                .absolute()
                .top_0()
                .bottom_0()
                .w(px(8.0))
                .cursor_col_resize()
                .flex()
                .items_center()
                .justify_center()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, e: &gpui::MouseDownEvent, _, cx| {
                        if e.click_count >= 2 {
                            match target {
                                PaneDragTarget::Sidebar => {
                                    this.settings.sidebar_width_override = None;
                                }
                                PaneDragTarget::Assistant => {
                                    this.settings.assistant_width_override = None;
                                }
                                PaneDragTarget::Preview => {
                                    this.settings.preview_width_override = None;
                                }
                                PaneDragTarget::FlowInspector => {
                                    this.flow_inspector_width = 250.0;
                                }
                            }
                            this.pane_drag = None;
                            this.save_settings();
                            cx.notify();
                            return;
                        }
                        this.pane_drag = Some(PaneDragState {
                            target,
                            start_x: f32::from(e.position.x),
                            orig_width,
                        });
                        cx.notify();
                    }),
                )
                .child(div().w(px(2.0)).h_full().bg(if active {
                    esur_ui::theme::c(t.brand)
                } else {
                    gpui::rgba(0x00000000)
                }));
            if on_left_edge {
                handle = handle.left(px(-4.0));
            } else {
                handle = handle.right(px(-4.0));
            }
            handle
        }

        // Match Electron's exact seamless Assistant + WorkspaceFrame rounded corners!
        let docked_assistant = assistant_open && !overlay_bp;
        let mut workspace_frame = div()
            .flex_1()
            .h_full()
            .min_w_0()
            .flex()
            .flex_col()
            .border_1()
            .border_color(esur_ui::theme::c(t.line))
            .bg(esur_ui::theme::c(t.surface))
            .overflow_hidden();

        workspace_frame = match (docked_assistant, preview_open) {
            (true, true) => workspace_frame.rounded(px(0.0)),
            (true, false) => workspace_frame.rounded_r(px(10.0)),
            (false, true) => workspace_frame.rounded_l(px(10.0)),
            (false, false) => workspace_frame.rounded(px(10.0)),
        };

        workspace_frame = workspace_frame
            .child(
                div()
                    .id("esur-main-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(
                        div()
                            .w_full()
                            .max_w(px(match self.page {
                                WorkspacePage::ModelsFlow | WorkspacePage::Data => 1440.0,
                                WorkspacePage::ModelsThresholds => 1160.0,
                                _ => 1040.0,
                            }))
                            .mx_auto()
                            .px(px(content_px))
                            .py(px(content_py))
                            .child(main_body),
                    ),
            )
            .child(crate::chrome::render_status_bar(self, cx));

        let drag_target = self.pane_drag.map(|d| d.target);
        let mut row_body = div()
            .relative()
            .flex_1()
            .min_h_0()
            .w_full()
            .flex()
            .flex_row()
            .pr(px(8.0))
            .pb(px(8.0));

        if !in_flow_focus {
            row_body = row_body.child(
                div()
                    .relative()
                    .h_full()
                    .flex_shrink_0()
                    .child(crate::chrome::render_sidebar(
                        self, sidebar_w, compact_bp, cx,
                    ))
                    .child(render_overlay_divider(
                        "split-sidebar",
                        PaneDragTarget::Sidebar,
                        sidebar_w,
                        drag_target == Some(PaneDragTarget::Sidebar),
                        false,
                        t,
                        cx,
                    )),
            );
        }

        if docked_assistant {
            row_body = row_body.child(
                div()
                    .relative()
                    .h_full()
                    .flex_shrink_0()
                    .child(views::assistant::render_assistant_pane(
                        self, asst_w, false, cx,
                    ))
                    .child(render_overlay_divider(
                        "split-assistant",
                        PaneDragTarget::Assistant,
                        asst_w,
                        drag_target == Some(PaneDragTarget::Assistant),
                        false,
                        t,
                        cx,
                    )),
            );
        }

        row_body = row_body.child(workspace_frame);

        if preview_open {
            row_body = row_body.child(
                div()
                    .relative()
                    .h_full()
                    .flex_shrink_0()
                    .child(views::preview_drawer::render_preview_drawer(self, cx))
                    .child(render_overlay_divider(
                        "split-preview",
                        PaneDragTarget::Preview,
                        prev_w,
                        drag_target == Some(PaneDragTarget::Preview),
                        true,
                        t,
                        cx,
                    )),
            );
        }

        // Small-window overlay assistant drawer (<= 1000px): protects main workspace width!
        if assistant_open && overlay_bp {
            row_body = row_body.child(
                div()
                    .absolute()
                    .left(px(sidebar_w))
                    .top_0()
                    .bottom(px(8.0))
                    .child(views::assistant::render_assistant_pane(
                        self, asst_w, true, cx,
                    )),
            );
        }

        let mut shell = div()
            .id("esur-workbench-gpui-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_root_key_down))
            .on_mouse_move(cx.listener(Self::on_root_mouse_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_root_mouse_up))
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .font_family(esur_ui::theme::FONT_UI)
            .bg(
                esur_ui::theme::c(t.chrome).opacity(if crate::mica_supported() {
                    if t.dark { 0.58 } else { 0.50 }
                } else {
                    1.0
                }),
            )
            .text_color(esur_ui::theme::c(t.ink))
            .child(crate::chrome::render_menu_bar(
                self,
                window.is_maximized(),
                cx,
            ))
            .child(if self.page == WorkspacePage::Settings {
                views::settings::render_settings_shell(self, cx).into_any_element()
            } else {
                row_body.into_any_element()
            });

        if let Some(menu_el) = crate::chrome::render_menu_popup(self, cx) {
            shell = shell.child(menu_el);
        }
        if let Some(modal_el) = crate::chrome::render_active_modal(self, cx) {
            shell = shell.child(modal_el);
        }
        if !self.toasts.is_empty() {
            shell = shell.child(crate::chrome::render_toast_stack(self, cx));
        }

        shell
    }
}
