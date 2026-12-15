//! Shared domain types mirrored faithfully against `desktop-electron/shared/api.ts` and `backend.py`.
//!
//! Strict data-integrity contract:
//! - Optional numerical quantities (`score`, `threshold`) are represented as `Option<f64>`,
//!   NEVER silently coerced to `0.0` or `0.5`.
//! - Batch prediction statistics distinguish authoritative full-dataset totals (`total_rows`,
//!   `positive_count`, `negative_count`, `shown_rows`, `truncated`) from preview-subset counts.
//! - Every prediction carries explicit `PredictionProvenance` (request_id, dataset_id,
//!   dataset_revision, model_id, model_version, stable_row_id, source, timestamp).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum WorkspacePage {
    Predict,
    /// Full-screen dataset table view (opened via right preview drawer expand or File menu,
    /// NOT added as an extra top-level Electron sidebar category).
    Data,
    TrainManual,
    TrainAi,
    ModelsRank,
    ModelsInstalled,
    ModelsFlow,
    ModelsThresholds,
    Settings,
}

impl WorkspacePage {
    pub fn title(self) -> &'static str {
        match self {
            Self::Predict => "模型預測",
            Self::Data => "資料預覽與編輯",
            Self::TrainManual | Self::TrainAi => "訓練方案",
            Self::ModelsRank
            | Self::ModelsInstalled
            | Self::ModelsFlow
            | Self::ModelsThresholds => "模型總覽",
            Self::Settings => "設定",
        }
    }

    pub fn section_title(self) -> &'static str {
        match self {
            Self::Predict => "模型預測",
            Self::Data => "資料預覽與編輯",
            Self::TrainManual => "手動訓練",
            Self::TrainAi => "AI 自主訓練",
            Self::ModelsRank => "指標排行",
            Self::ModelsInstalled => "本機模型",
            Self::ModelsFlow => "流程編輯器",
            Self::ModelsThresholds => "門檻最佳化",
            Self::Settings => "設定",
        }
    }

    pub fn parent_group(self) -> &'static str {
        match self {
            Self::Predict => "predict",
            Self::Data => "predict",
            Self::TrainManual | Self::TrainAi => "train",
            Self::ModelsRank
            | Self::ModelsInstalled
            | Self::ModelsFlow
            | Self::ModelsThresholds => "models",
            Self::Settings => "settings",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SyntheticCase {
    pub id: u8,
    pub label: String,
    pub age: String,
    pub triage: String,
    pub wbc: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PredictionSource {
    #[default]
    ManualForm,
    DatasetRow {
        stable_row_id: u64,
    },
    DatasetSelection {
        stable_row_ids: Vec<u64>,
    },
    BatchDataset {
        filtered_only: bool,
    },
    DemoCase {
        case_id: u8,
    },
    SyntheticFixture {
        fixture_name: String,
    },
    AssistantConfirmedSelection {
        target_label: String,
        stable_row_id: Option<u64>,
    },
}

impl PredictionSource {
    pub fn label_zh(&self) -> String {
        match self {
            Self::ManualForm => "手動輸入表單".into(),
            Self::DatasetRow { stable_row_id } => format!("資料列 #{stable_row_id}"),
            Self::DatasetSelection { stable_row_ids } => {
                format!("已選取資料列（{} 筆）", stable_row_ids.len())
            }
            Self::BatchDataset { filtered_only } => {
                if *filtered_only {
                    "批次資料集（目前篩選列）".into()
                } else {
                    "批次資料集（全量）".into()
                }
            }
            Self::DemoCase { case_id } => format!("人工示範案例 A0{case_id}"),
            Self::SyntheticFixture { fixture_name } => format!("人工範例欄位（{fixture_name}）"),
            Self::AssistantConfirmedSelection {
                target_label,
                stable_row_id,
            } => match stable_row_id {
                Some(rid) => format!("助理確認選取：{target_label}（#{rid}）"),
                None => format!("助理確認選取：{target_label}"),
            },
        }
    }

    pub fn is_demo_or_synthetic(&self) -> bool {
        matches!(self, Self::DemoCase { .. } | Self::SyntheticFixture { .. })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PredictionProvenance {
    #[serde(default)]
    pub request_id: String,
    #[serde(default)]
    pub dataset_id: Option<String>,
    #[serde(default)]
    pub dataset_revision: Option<u64>,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub model_version: String,
    #[serde(default)]
    pub stable_row_id: Option<u64>,
    #[serde(default)]
    pub source: PredictionSource,
    #[serde(default)]
    pub timestamp: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FieldSchema {
    pub name: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(rename = "type", default = "default_text_type")]
    pub field_type: String,
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub required: bool,
    #[serde(default = "default_true")]
    pub allow_missing: bool,
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default)]
    pub group: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub min_value: Option<f64>,
    #[serde(default)]
    pub max_value: Option<f64>,
}

fn default_text_type() -> String {
    "text".into()
}
fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCapabilities {
    #[serde(default)]
    pub single_prediction: bool,
    #[serde(default)]
    pub batch_prediction: bool,
    #[serde(default)]
    pub probability: bool,
    #[serde(default)]
    pub explanation: bool,
    #[serde(default)]
    pub explanation_kind: String,
    #[serde(default)]
    pub routing: bool,
    #[serde(default)]
    pub ensemble: bool,
    #[serde(default)]
    pub multiple_thresholds: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelComponent {
    pub name: String,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub panel: String,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub role: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StageDecision {
    #[serde(default)]
    pub stage_id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub stage_name: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub status_label: String,
    #[serde(default)]
    pub route: Option<String>,
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub score_type: Option<String>,
    #[serde(default)]
    pub score_type_label: Option<String>,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub prediction: Option<i32>,
    #[serde(default)]
    pub selected_engine: Option<String>,
    #[serde(default)]
    pub weight: Option<f64>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShapGroup {
    pub name: String,
    pub value: f64,
    #[serde(default)]
    pub terms: Vec<ShapTerm>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShapTerm {
    pub feature: String,
    #[serde(default)]
    pub display_name: String,
    pub value: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PredictionTiming {
    pub wall_total_ms: f64,
    pub ipc_ms: f64,
    pub python_preprocess_ms: f64,
    pub python_inference_ms: f64,
    pub serialize_ms: f64,
    pub ui_update_ms: f64,
    pub worker_reused: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PredictionResult {
    #[serde(default)]
    pub position: Option<usize>,
    #[serde(default)]
    pub row_id: Option<String>,
    #[serde(default)]
    pub manual: bool,
    #[serde(default)]
    pub source_label: Option<String>,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub model_version: String,
    /// `None` when the model does not support a numeric probability/score (`scoreType == "none"` or `null`).
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub score_type: String,
    #[serde(default)]
    pub score_type_label: String,
    /// `None` when the model has no single scalar threshold.
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub prediction: Option<i32>,
    pub positive: bool,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub route: Option<String>,
    #[serde(default)]
    pub route_label: Option<String>,
    #[serde(default)]
    pub decision_method: Option<String>,
    #[serde(default)]
    pub decision_reason: Option<String>,
    #[serde(default)]
    pub final_stage: Option<String>,
    #[serde(default)]
    pub selected_engines: Vec<String>,
    #[serde(default)]
    pub stages: Vec<StageDecision>,
    #[serde(default)]
    pub groups: Vec<ShapGroup>,
    #[serde(default)]
    pub base_value: Option<f64>,
    #[serde(default)]
    pub reconstructed: Option<f64>,
    #[serde(default)]
    pub narrative: Option<String>,
    #[serde(default)]
    pub explanation_token: Option<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub elapsed_ms: f64,
    #[serde(default)]
    pub timing: PredictionTiming,
    #[serde(default)]
    pub provenance: PredictionProvenance,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSummary {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub source_label: String,
    #[serde(default)]
    pub engine: String,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub bundle_format: String,
    #[serde(default)]
    pub interface_version: String,
    #[serde(default)]
    pub target_name: String,
    #[serde(default)]
    pub target_description: String,
    #[serde(default)]
    pub protocol: String,
    #[serde(default)]
    pub features: u32,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub thresholds: BTreeMap<String, f64>,
    #[serde(default)]
    pub is_default: bool,
    #[serde(default)]
    pub demo: bool,
    #[serde(default)]
    pub active: bool,
    #[serde(default = "default_true")]
    pub usable: bool,
    #[serde(default = "default_true")]
    pub deletable: bool,
    #[serde(default)]
    pub loaded: bool,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub status_label: String,
    #[serde(default)]
    pub status_detail: String,
    #[serde(default)]
    pub environment_status: String,
    #[serde(default)]
    pub environment_status_label: String,
    #[serde(default)]
    pub effective_device: Option<String>,
    #[serde(default)]
    pub gpu_name: Option<String>,
    #[serde(default)]
    pub python_version: Option<String>,
    #[serde(default = "default_true")]
    pub validation_valid: bool,
    #[serde(default)]
    pub f1: Option<f64>,
    #[serde(default)]
    pub ap: Option<f64>,
    #[serde(default)]
    pub precision: Option<f64>,
    #[serde(default)]
    pub recall: Option<f64>,
    #[serde(default)]
    pub capabilities: ModelCapabilities,
    #[serde(default)]
    pub components: Vec<ModelComponent>,
    #[serde(default)]
    pub context_required: bool,
    #[serde(default)]
    pub context_bound: bool,
    #[serde(default)]
    pub context_path: Option<String>,
    #[serde(default)]
    pub context_status_label: String,
    #[serde(default)]
    pub context_detail: String,
    #[serde(default)]
    pub gpu_required: bool,
    #[serde(default)]
    pub gpu_reason: String,
    #[serde(default)]
    pub runtime_id: String,
    #[serde(default)]
    pub python_packages: Vec<String>,
    #[serde(default)]
    pub calibration_parent: Option<String>,
    #[serde(default)]
    pub calibration_parent_version: Option<String>,
    #[serde(default)]
    pub calibration_created: Option<String>,
    #[serde(default)]
    pub inference_structure: Option<serde_json::Value>,
    #[serde(default)]
    pub uses_legacy_k4_form: bool,
    #[serde(default)]
    pub fields: Vec<FieldSchema>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchPredictionRow {
    pub position: usize,
    #[serde(default)]
    pub row_id: Option<String>,
    #[serde(default)]
    pub stable_row_id: Option<u64>,
    /// `None` if model does not emit a scalar probability/score for this row.
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub score_type: Option<String>,
    #[serde(default)]
    pub score_type_label: Option<String>,
    /// `None` if model does not use a single scalar threshold for this row.
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub prediction: Option<i32>,
    #[serde(default)]
    pub label: Option<String>,
    pub positive: bool,
    #[serde(default)]
    pub route: Option<String>,
    #[serde(default)]
    pub route_label: Option<String>,
    #[serde(default)]
    pub decision_method: Option<String>,
    #[serde(default)]
    pub decision_reason: Option<String>,
    #[serde(default)]
    pub final_stage: Option<String>,
    #[serde(default)]
    pub selected_engines: Vec<String>,
    #[serde(default)]
    pub stages: Vec<StageDecision>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub preview: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchPredictionResult {
    #[serde(default)]
    pub job_id: Option<String>,
    pub model_id: String,
    pub model_name: String,
    #[serde(default)]
    pub model_version: Option<String>,
    #[serde(default)]
    pub filename: String,
    /// Authoritative full-dataset row count from backend `total`.
    pub total_rows: usize,
    /// Authoritative full-dataset positive count from backend `positives`.
    pub positive_count: usize,
    /// Authoritative full-dataset negative count from backend `negatives`.
    pub negative_count: usize,
    /// Number of rows actually returned in the `rows` preview array (`shown`).
    pub shown_rows: usize,
    /// True when backend truncated `rows` preview (`total > shown`).
    pub truncated: bool,
    /// Single scalar threshold when applicable; `None` for multi-threshold or thresholdless models.
    pub threshold: Option<f64>,
    #[serde(default)]
    pub multiple_thresholds: bool,
    #[serde(default)]
    pub supports_probability: Option<bool>,
    #[serde(default)]
    pub supports_shap: bool,
    #[serde(default)]
    pub preview_columns: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub route_counts: BTreeMap<String, usize>,
    #[serde(default)]
    pub rescue_triggered_count: Option<usize>,
    #[serde(default)]
    pub rescue_eligible_count: Option<usize>,
    #[serde(default)]
    pub elapsed_ms: f64,
    #[serde(default)]
    pub request_id: String,
    #[serde(default)]
    pub dataset_id: Option<String>,
    #[serde(default)]
    pub dataset_revision: Option<u64>,
    #[serde(default)]
    pub rows: Vec<BatchPredictionRow>,
}

impl BatchPredictionResult {
    /// Positive count strictly within the preview `rows` slice (may differ from full `positive_count` when `truncated`).
    pub fn preview_positive_count(&self) -> usize {
        self.rows.iter().filter(|r| r.positive).count()
    }

    /// Negative count strictly within the preview `rows` slice (may differ from full `negative_count` when `truncated`).
    pub fn preview_negative_count(&self) -> usize {
        self.rows.iter().filter(|r| !r.positive).count()
    }

    /// Verifies internal mathematical invariants of authoritative totals vs preview slice.
    pub fn is_consistent(&self) -> bool {
        self.positive_count.checked_add(self.negative_count) == Some(self.total_rows)
            && self.shown_rows == self.rows.len()
            && self.shown_rows <= self.total_rows
            && (self.truncated == (self.total_rows > self.shown_rows))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToastMessage {
    pub id: u64,
    pub level: ToastLevel,
    pub title: String,
    pub detail: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ToastLevel {
    #[default]
    Info,
    Success,
    Warning,
    Error,
}
