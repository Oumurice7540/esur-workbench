//! Training Domain: Electron-faithful 6-Step Manual Training Pipeline + AI Autonomous Training Wizard & Panel State.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Exact 6 Electron Manual Training Steps (`desktop-electron/src/manual-training-panel.tsx`):
/// 1. 匯入訓練資料  2. 資料清洗  3. 資料前處理  4. 資料拆分  5. 特徵選取  6. 訓練模型
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ManualStep {
    Import = 1,
    Clean = 2,
    Preprocess = 3,
    Split = 4,
    Features = 5,
    Train = 6,
}

impl ManualStep {
    pub const ALL: [Self; 6] = [
        Self::Import,
        Self::Clean,
        Self::Preprocess,
        Self::Split,
        Self::Features,
        Self::Train,
    ];

    pub fn number(self) -> usize {
        self as usize
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Import => "匯入訓練資料",
            Self::Clean => "資料清洗",
            Self::Preprocess => "資料前處理",
            Self::Split => "資料拆分",
            Self::Features => "特徵選取",
            Self::Train => "訓練模型",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ManualTrainingState {
    pub step: ManualStep,
    pub source_path: Option<String>,
    pub encoding: String,  // "auto" | "utf-8-sig" | "cp950" | "latin-1"
    pub header_row: usize, // 1 or 2
    pub row_count: usize,
    pub columns: Vec<String>,
    pub label_col: String,
    pub group_col: String,
    pub encounter_col: String,
    pub positive_value: String,
    pub negative_value: String,
    pub clean_mode: String, // "prepared" | "emergency"
    pub clean_retained: Option<usize>,
    pub clean_quarantined: Option<usize>,
    pub clean_applied: bool,
    pub clean_summary: Option<String>,
    pub missing_strategy: String,                // "native" | "median"
    pub feature_types: BTreeMap<String, String>, // col -> "auto" | "numeric" | "categorical"
    pub holdout_ratio: f64,
    pub split_seed: u64,
    pub dev_rows: Option<usize>,
    pub holdout_rows: Option<usize>,
    pub group_overlap: Option<usize>,
    pub candidate_features: Vec<String>,
    pub selected_features: Vec<String>,
    pub feature_search: String,
    pub iterations: u32,
    pub depth: u32,
    pub learning_rate: f64,
    pub class_weight: f64,
    pub optimize_threshold: bool,
    pub fixed_threshold: f64,
    pub train_f1: Option<f64>,
    pub train_ap: Option<f64>,
    pub train_precision: Option<f64>,
    pub train_recall: Option<f64>,
    pub train_threshold: Option<f64>,
    pub train_tp: Option<u64>,
    pub train_fp: Option<u64>,
    pub train_fn: Option<u64>,
    pub train_tn: Option<u64>,
    pub saved_model_id: Option<String>,
    pub stale_from_step: Option<usize>,
}

impl Default for ManualTrainingState {
    fn default() -> Self {
        Self {
            step: ManualStep::Import,
            source_path: None,
            encoding: "auto".into(),
            header_row: 1,
            row_count: 0,
            columns: Vec::new(),
            label_col: "OPwithin72hr".into(),
            group_col: "hisnummark".into(),
            encounter_col: String::new(),
            positive_value: "1".into(),
            negative_value: "0".into(),
            clean_mode: "prepared".into(),
            clean_retained: None,
            clean_quarantined: None,
            clean_applied: false,
            clean_summary: None,
            missing_strategy: "native".into(),
            feature_types: BTreeMap::new(),
            holdout_ratio: 0.2,
            split_seed: 20260914,
            dev_rows: None,
            holdout_rows: None,
            group_overlap: None,
            candidate_features: Vec::new(),
            selected_features: Vec::new(),
            feature_search: String::new(),
            iterations: 180,
            depth: 6,
            learning_rate: 0.05,
            class_weight: 2.0,
            optimize_threshold: true,
            fixed_threshold: 0.5,
            train_f1: None,
            train_ap: None,
            train_precision: None,
            train_recall: None,
            train_threshold: None,
            train_tp: None,
            train_fp: None,
            train_fn: None,
            train_tn: None,
            saved_model_id: None,
            stale_from_step: None,
        }
    }
}

impl ManualTrainingState {
    pub fn mark_upstream_changed(&mut self, changed_step: ManualStep) {
        self.stale_from_step = Some(changed_step.number() + 1);
    }

    pub fn is_step_stale(&self, s: ManualStep) -> bool {
        self.stale_from_step.is_some_and(|from| s.number() >= from)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutonomousWizardState {
    pub open: bool,
    pub source_path: Option<String>,
    pub project_title: String,
    pub label_col: String,
    pub group_col: String,
    pub encounter_col: String,
    pub positive_value: String,
    pub negative_value: String,
    pub planner_mode: String, // "local" | "hybrid"
    pub objective: String,    // "f1" | "recall"
    pub target_f1: f64,
    pub max_f1_drop: f64,
    pub min_recall: f64,
    pub max_candidates: u32,
    pub max_minutes: u32,
    pub max_requests: u32,
    pub prepared_draft_id: Option<String>,
    pub prepared_summary: Option<String>,
    pub prepared_rows: Option<usize>,
    pub prepared_folds: Option<usize>,
    pub prepared_warnings: Vec<String>,
}

impl Default for AutonomousWizardState {
    fn default() -> Self {
        Self {
            open: false,
            source_path: None,
            project_title: "人工合成自主訓練目標".into(),
            label_col: "OPwithin72hr".into(),
            group_col: "hisnummark".into(),
            encounter_col: String::new(),
            positive_value: "1".into(),
            negative_value: "0".into(),
            planner_mode: "local".into(),
            objective: "f1".into(),
            target_f1: 0.72,
            max_f1_drop: 0.015,
            min_recall: 0.65,
            max_candidates: 4,
            max_minutes: 5,
            max_requests: 12,
            prepared_draft_id: None,
            prepared_summary: None,
            prepared_rows: None,
            prepared_folds: None,
            prepared_warnings: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutonomousCandidateRow {
    pub name: String,
    pub model_family: String,
    pub oof_f1: Option<f64>,
    pub oof_ap: Option<f64>,
    pub oof_recall: Option<f64>,
    pub status: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutonomousGoalSummary {
    pub id: String,
    #[serde(default)]
    pub project_title: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub status_label: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub objective: String,
    #[serde(default)]
    pub rounds_completed: usize,
    #[serde(default)]
    pub max_rounds: usize,
    #[serde(default)]
    pub best_f1: Option<f64>,
    #[serde(default)]
    pub best_ap: Option<f64>,
    #[serde(default)]
    pub holdout_f1: Option<f64>,
    #[serde(default)]
    pub holdout_ap: Option<f64>,
    #[serde(default)]
    pub holdout_precision: Option<f64>,
    #[serde(default)]
    pub holdout_recall: Option<f64>,
    #[serde(default)]
    pub dataset_name: String,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub bundle_path: Option<String>,
    #[serde(default)]
    pub candidates: Vec<AutonomousCandidateRow>,
    #[serde(default)]
    pub timeline: Vec<String>,
    #[serde(default)]
    pub review_summary: Option<String>,
}
