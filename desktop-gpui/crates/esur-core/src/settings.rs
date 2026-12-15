//! Persistent desktop settings and runtime preferences for ESUR Workbench GPUI.
//! Mirrors `desktop-electron/shared/preferences.ts` + GPUI Worker / Developer diagnostics settings.

use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ThemeMode {
    #[default]
    System,
    Light,
    Dark,
}

impl ThemeMode {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::System => "跟隨系統",
            Self::Light => "淺色",
            Self::Dark => "暗色",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum WorkerPerformanceMode {
    /// On-demand worker, unloads rapidly after work to minimize RAM.
    LowMemory,
    /// Keeps worker alive after first use, auto-unloads after configured idle timeout.
    #[default]
    Balanced,
    /// Keeps initialized worker and valid model caches warm for minimal repeat inference latency.
    Performance,
}

impl WorkerPerformanceMode {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::LowMemory => "低記憶體模式",
            Self::Balanced => "平衡模式",
            Self::Performance => "效能優先模式",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ComputeDevicePreference {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ModelConnectionConfig {
    /// "school" | "local" | "cloud"
    pub provider: String,
    pub base_url: String,
    pub model_name: String,
    pub has_api_key: bool,
    pub cloud_allowed: bool,
}

impl Default for ModelConnectionConfig {
    fn default() -> Self {
        Self {
            provider: "school".into(),
            base_url: "http://127.0.0.1:11434/v1".into(),
            model_name: String::new(),
            has_api_key: false,
            cloud_allowed: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AppSettings {
    pub theme: ThemeMode,
    pub ui_zoom_percent: u32,
    pub sidebar_width: f32,
    pub assistant_width: f32,
    pub preview_width: f32,
    pub sidebar_width_override: Option<f32>,
    pub assistant_width_override: Option<f32>,
    pub preview_width_override: Option<f32>,
    pub assistant_open: bool,
    pub preview_open: bool,
    pub chat_font_size: f32,
    pub show_pointer_guide: bool,
    pub startup_conversation: String, // "restore" | "new"
    pub default_text_model: String,
    pub default_image_model: String,
    pub worker_mode: WorkerPerformanceMode,
    pub worker_idle_timeout_sec: u64,
    pub worker_memory_limit_mib: Option<usize>,
    pub compute_device: ComputeDevicePreference,
    pub offline_mode: bool,
    pub custom_python_path: String,
    pub custom_models_dir: String,
    pub custom_report_dir: String,
    pub default_holdout_ratio: f64,
    pub default_train_seed: u64,
    pub default_train_iterations: u32,
    pub default_train_depth: u32,
    pub default_learning_rate: f64,
    // Autonomous training defaults matching Electron settings-panel.tsx
    pub training_planner_mode: String, // "local" | "hybrid"
    pub training_objective: String,    // "f1" | "recall"
    pub training_candidates: u32,
    pub training_minutes: u32,
    pub training_requests: u32,
    pub training_max_f1_drop: f64,
    pub show_developer_diagnostics: bool,
    pub model_connection: ModelConnectionConfig,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            theme: ThemeMode::System,
            ui_zoom_percent: 100,
            sidebar_width: 192.0,
            assistant_width: 328.0,
            preview_width: 420.0,
            sidebar_width_override: None,
            assistant_width_override: None,
            preview_width_override: None,
            assistant_open: true,
            preview_open: false,
            chat_font_size: 15.0,
            show_pointer_guide: true,
            startup_conversation: "restore".into(),
            default_text_model: "gpt-4o-mini".into(),
            default_image_model: "gpt-4o".into(),
            worker_mode: WorkerPerformanceMode::Balanced,
            worker_idle_timeout_sec: 180,
            worker_memory_limit_mib: None,
            compute_device: ComputeDevicePreference::Auto,
            offline_mode: true,
            custom_python_path: String::new(),
            custom_models_dir: String::new(),
            custom_report_dir: String::new(),
            default_holdout_ratio: 0.2,
            default_train_seed: 20260914,
            default_train_iterations: 100,
            default_train_depth: 5,
            default_learning_rate: 0.05,
            training_planner_mode: "local".into(),
            training_objective: "f1".into(),
            training_candidates: 8,
            training_minutes: 30,
            training_requests: 12,
            training_max_f1_drop: 0.02,
            show_developer_diagnostics: false,
            model_connection: ModelConnectionConfig::default(),
        }
    }
}

impl AppSettings {
    pub fn load_or_default(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        let mut parsed: Self = serde_json::from_str(&raw).unwrap_or_default();
        parsed.sanitize();
        parsed
    }

    pub fn sanitize(&mut self) {
        self.ui_zoom_percent = self.ui_zoom_percent.clamp(80, 150);
        self.sidebar_width = self.sidebar_width.clamp(125.0, 320.0);
        self.assistant_width = self.assistant_width.clamp(220.0, 600.0);
        self.preview_width = self.preview_width.clamp(230.0, 760.0);
        if let Some(w) = self.sidebar_width_override {
            self.sidebar_width_override = Some(w.clamp(125.0, 320.0));
        }
        if let Some(w) = self.assistant_width_override {
            self.assistant_width_override = Some(w.clamp(220.0, 560.0));
        }
        if let Some(w) = self.preview_width_override {
            self.preview_width_override = Some(w.clamp(230.0, 680.0));
        }
        self.chat_font_size = self.chat_font_size.clamp(12.0, 24.0);
        self.worker_idle_timeout_sec = self.worker_idle_timeout_sec.clamp(15, 3600);
        self.default_holdout_ratio = self.default_holdout_ratio.clamp(0.05, 0.50);
        self.default_train_iterations = self.default_train_iterations.clamp(10, 5000);
        self.default_train_depth = self.default_train_depth.clamp(2, 12);
        self.default_learning_rate = self.default_learning_rate.clamp(0.001, 0.5);
        self.training_candidates = self.training_candidates.clamp(3, 20);
        self.training_minutes = self.training_minutes.clamp(1, 1440);
        self.training_requests = self.training_requests.clamp(1, 40);
        self.training_max_f1_drop = self.training_max_f1_drop.clamp(0.0, 1.0);
    }

    pub fn reset_pane_widths(&mut self) {
        self.sidebar_width = 192.0;
        self.assistant_width = 328.0;
        self.preview_width = 420.0;
        self.sidebar_width_override = None;
        self.assistant_width_override = None;
        self.preview_width_override = None;
    }

    /// Exact Electron responsive CSS sidebar width (`desktop-electron/src/styles.css`).
    pub fn effective_sidebar_width(&self, win_w: f32) -> f32 {
        if let Some(ov) = self.sidebar_width_override {
            let max_w = (win_w * 0.30).clamp(140.0, 320.0);
            return ov.clamp(125.0, max_w);
        }
        if win_w <= 1000.0 {
            143.0
        } else if win_w <= 1200.0 {
            169.0
        } else {
            192.0
        }
    }

    /// Exact Electron responsive CSS assistant width (`desktop-electron/src/styles.css`).
    pub fn effective_assistant_width(&self, win_w: f32) -> f32 {
        let left_w = self.effective_sidebar_width(win_w);
        if win_w <= 1000.0 {
            // Overlay drawer mode on small screens to protect main workspace width
            return (win_w - left_w - 16.0).clamp(240.0, 350.0);
        }
        let max_w = (win_w - left_w - 380.0).clamp(240.0, 560.0);
        if let Some(ov) = self.assistant_width_override {
            return ov.clamp(220.0, max_w);
        }
        if win_w <= 1200.0 {
            290.0f32.min(max_w)
        } else {
            (win_w * 0.24).clamp(255.0, 410.0).min(max_w)
        }
    }

    pub fn effective_preview_width(&self, win_w: f32) -> f32 {
        let left_w = self.effective_sidebar_width(win_w);
        let max_w = (win_w - left_w - 340.0).clamp(240.0, 560.0);
        self.preview_width_override
            .unwrap_or(self.preview_width)
            .clamp(230.0, max_w)
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("建立設定目錄失敗: {e}"))?;
        }
        let body =
            serde_json::to_string_pretty(self).map_err(|e| format!("序列化設定失敗: {e}"))?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, body).map_err(|e| format!("寫入暫存設定失敗: {e}"))?;
        fs::rename(&tmp, path)
            .or_else(|_| {
                let _ = fs::remove_file(path);
                fs::rename(&tmp, path)
            })
            .map_err(|e| format!("套用設定檔失敗: {e}"))
    }

    pub fn effective_idle_timeout_sec(&self) -> u64 {
        match self.worker_mode {
            WorkerPerformanceMode::LowMemory => self.worker_idle_timeout_sec.min(30),
            WorkerPerformanceMode::Balanced => self.worker_idle_timeout_sec.clamp(60, 600),
            WorkerPerformanceMode::Performance => self.worker_idle_timeout_sec.max(300),
        }
    }
}
