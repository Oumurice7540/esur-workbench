//! Unified Async Task Lifecycle & Concurrency Coordinator (Phase 4 P0-5).
//!
//! Guarantees:
//! 1. Every background operation has an owned `TaskId`, `request_id`, `generation`,
//!    `dataset_id`, `dataset_revision`, `model_id`, `model_version`, and `cancellation_token`.
//! 2. Each task ONLY releases its own ownership slot — an older superseded task finishing
//!    NEVER clears a newer task's busy state and NEVER overwrites newer UI results.
//! 3. Conversely, when a task becomes stale due to user editing data or switching models
//!    without launching a replacement task, finishing STILL removes its own active record
//!    so buttons NEVER remain permanently disabled / stuck in loading state!
//! 4. Two datasets with identical `dataset_revision` (e.g. rev 1) but different `dataset_id`
//!    are strictly treated as DIFFERENT datasets.

use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TaskKind {
    SinglePredict,
    BatchPredict,
    EligibilityCheck,
    DatasetLoad,
    ModelSync,
    ModelSwitch,
    ModelWarmUnload,
    ModelArchive,
    FlowCompose,
    Calibration,
    ManualTrain,
    AutonomousTrain,
    AssistantStream,
    CacheRelease,
    HealthCheck,
}

impl TaskKind {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::SinglePredict => "單筆模型推論",
            Self::BatchPredict => "批次模型推論",
            Self::EligibilityCheck => "相容性與推論資格驗證",
            Self::DatasetLoad => "資料檔載入",
            Self::ModelSync => "本機模型目錄同步",
            Self::ModelSwitch => "切換預測模型",
            Self::ModelWarmUnload => "模型預熱／卸載",
            Self::ModelArchive => "模型封裝／匯入",
            Self::FlowCompose => "流程驗證／另存",
            Self::Calibration => "門檻校正計算",
            Self::ManualTrain => "手動模型訓練",
            Self::AutonomousTrain => "AI 自主訓練",
            Self::AssistantStream => "AI 助理回應串流",
            Self::CacheRelease => "背景快取釋放",
            Self::HealthCheck => "Worker 健康檢查",
        }
    }

    /// Whether starting a new task of this kind supersedes earlier running tasks of the same kind.
    pub fn is_exclusive_latest_wins(self) -> bool {
        matches!(
            self,
            Self::SinglePredict
                | Self::BatchPredict
                | Self::EligibilityCheck
                | Self::DatasetLoad
                | Self::ModelSwitch
                | Self::Calibration
                | Self::AssistantStream
        )
    }

    /// Whether an active task of this kind should warn/guard on window close.
    pub fn blocks_clean_shutdown(self) -> bool {
        matches!(
            self,
            Self::SinglePredict
                | Self::BatchPredict
                | Self::ManualTrain
                | Self::AutonomousTrain
                | Self::ModelArchive
                | Self::FlowCompose
                | Self::Calibration
                | Self::AssistantStream
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TaskStatus {
    Queued,
    Starting,
    Running,
    Cancelling,
    Cancelled,
    Completed,
    Failed,
    TimedOut,
    Superseded,
}

impl TaskStatus {
    pub fn is_active(self) -> bool {
        matches!(
            self,
            Self::Queued | Self::Starting | Self::Running | Self::Cancelling
        )
    }

    pub fn is_terminal(self) -> bool {
        !self.is_active()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskContextSnapshot {
    pub dataset_id: Option<String>,
    pub dataset_revision: Option<u64>,
    pub model_id: String,
    pub model_version: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StructuredTaskError {
    pub code: String,
    pub message: String,
    pub retryable: bool,
}

impl StructuredTaskError {
    pub fn new(code: impl Into<String>, message: impl Into<String>, retryable: bool) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TaskHandle {
    pub task_id: u64,
    pub request_id: String,
    pub generation: u64,
    pub kind: TaskKind,
    pub context: TaskContextSnapshot,
    pub cancellation_token: Arc<AtomicBool>,
    pub started_at_ms: u64,
    pub completed_at_ms: Option<u64>,
    pub status: TaskStatus,
    pub label: String,
    pub structured_error: Option<StructuredTaskError>,
}

impl TaskHandle {
    pub fn is_cancelled(&self) -> bool {
        self.cancellation_token.load(Ordering::SeqCst)
            || matches!(self.status, TaskStatus::Cancelled | TaskStatus::Superseded)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskCompletionDisposition {
    /// Task matches current context, generation, and was not cancelled/superseded: apply result!
    Accept,
    /// Task was cancelled, superseded, or context (dataset_id / dataset_revision / model_id) drifted:
    /// discard result, while its own busy ownership HAS been released cleanly.
    DiscardStale { reason: &'static str },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskContextCheck {
    pub require_dataset_match: bool,
    pub require_model_match: bool,
}

impl TaskContextCheck {
    pub const NONE: Self = Self {
        require_dataset_match: false,
        require_model_match: false,
    };
    pub const MODEL_ONLY: Self = Self {
        require_dataset_match: false,
        require_model_match: true,
    };
    pub const DATASET_AND_MODEL: Self = Self {
        require_dataset_match: true,
        require_model_match: true,
    };
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub struct TaskCoordinator {
    next_task_id: AtomicU64,
    generation_by_kind: BTreeMap<TaskKind, u64>,
    active: BTreeMap<u64, TaskHandle>,
    history: Vec<TaskHandle>,
    max_history: usize,
}

impl Default for TaskCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskCoordinator {
    pub fn new() -> Self {
        Self {
            next_task_id: AtomicU64::new(1),
            generation_by_kind: BTreeMap::new(),
            active: BTreeMap::new(),
            history: Vec::new(),
            max_history: 64,
        }
    }

    pub fn current_generation(&self, kind: TaskKind) -> u64 {
        self.generation_by_kind.get(&kind).copied().unwrap_or(0)
    }

    /// Starts a new tracked background task. If `kind.is_exclusive_latest_wins()`, marks all prior
    /// active tasks of that same kind as `Superseded` and signals their cancellation tokens.
    pub fn start_task(
        &mut self,
        kind: TaskKind,
        label: impl Into<String>,
        context: TaskContextSnapshot,
    ) -> TaskHandle {
        let task_id = self.next_task_id.fetch_add(1, Ordering::SeqCst);
        let gen_entry = self.generation_by_kind.entry(kind).or_insert(0);
        *gen_entry += 1;
        let generation = *gen_entry;

        if kind.is_exclusive_latest_wins() {
            let superseded_ids: Vec<u64> = self
                .active
                .iter()
                .filter(|(_, t)| t.kind == kind && t.status.is_active())
                .map(|(id, _)| *id)
                .collect();
            for old_id in superseded_ids {
                if let Some(old) = self.active.get_mut(&old_id) {
                    old.cancellation_token.store(true, Ordering::SeqCst);
                    old.status = TaskStatus::Superseded;
                    old.completed_at_ms = Some(now_epoch_ms());
                }
            }
        }

        let request_id = format!("{:?}-{}-g{}", kind, task_id, generation);
        let handle = TaskHandle {
            task_id,
            request_id,
            generation,
            kind,
            context,
            cancellation_token: Arc::new(AtomicBool::new(false)),
            started_at_ms: now_epoch_ms(),
            completed_at_ms: None,
            status: TaskStatus::Running,
            label: label.into(),
            structured_error: None,
        };
        self.active.insert(task_id, handle.clone());
        handle
    }

    /// Invalidates all running tasks of a kind (e.g. when model switched or dataset edited),
    /// marking them `Superseded` without leaving any busy state orphaned.
    pub fn invalidate_kind(&mut self, kind: TaskKind) {
        let gen_entry = self.generation_by_kind.entry(kind).or_insert(0);
        *gen_entry += 1;
        for task in self.active.values_mut() {
            if task.kind == kind && task.status.is_active() {
                task.cancellation_token.store(true, Ordering::SeqCst);
                task.status = TaskStatus::Superseded;
            }
        }
    }

    /// Explicitly cancels all active tasks of `kind` so the user can retry immediately.
    pub fn cancel_kind(&mut self, kind: TaskKind) -> usize {
        let gen_entry = self.generation_by_kind.entry(kind).or_insert(0);
        *gen_entry += 1;
        let now = now_epoch_ms();
        let ids: Vec<u64> = self
            .active
            .iter()
            .filter(|(_, t)| t.kind == kind)
            .map(|(id, _)| *id)
            .collect();
        let mut count = 0usize;
        for id in ids {
            if let Some(mut task) = self.active.remove(&id) {
                task.cancellation_token.store(true, Ordering::SeqCst);
                task.status = TaskStatus::Cancelled;
                task.completed_at_ms = Some(now);
                self.push_history(task);
                count += 1;
            }
        }
        count
    }

    pub fn cancel_all(&mut self) -> usize {
        let kinds: Vec<TaskKind> = self.active.values().map(|t| t.kind).collect();
        let mut total = 0usize;
        for k in kinds {
            total += self.cancel_kind(k);
        }
        total
    }

    /// Completes a specific task by `task_id`.
    /// ALWAYS removes `task_id` from active ownership so busy flags can NEVER leak,
    /// while returning `DiscardStale` if superseded, cancelled, or context drifted!
    pub fn finish_task(
        &mut self,
        task_id: u64,
        current_ctx: &TaskContextSnapshot,
        check: TaskContextCheck,
        outcome_error: Option<StructuredTaskError>,
        timed_out: bool,
    ) -> TaskCompletionDisposition {
        let now = now_epoch_ms();
        let Some(mut task) = self.active.remove(&task_id) else {
            return TaskCompletionDisposition::DiscardStale {
                reason: "工作已取消或已結束",
            };
        };

        task.completed_at_ms = Some(now);
        let latest_gen = self.current_generation(task.kind);

        if task.status == TaskStatus::Superseded || task.generation != latest_gen {
            task.status = TaskStatus::Superseded;
            self.push_history(task);
            return TaskCompletionDisposition::DiscardStale {
                reason: "已有更新的請求取代此工作",
            };
        }

        if task.cancellation_token.load(Ordering::SeqCst) || task.status == TaskStatus::Cancelled {
            task.status = TaskStatus::Cancelled;
            self.push_history(task);
            return TaskCompletionDisposition::DiscardStale {
                reason: "工作已由使用者取消",
            };
        }

        if check.require_model_match
            && (task.context.model_id != current_ctx.model_id
                || (!task.context.model_version.is_empty()
                    && !current_ctx.model_version.is_empty()
                    && task.context.model_version != current_ctx.model_version))
        {
            task.status = TaskStatus::Superseded;
            self.push_history(task);
            return TaskCompletionDisposition::DiscardStale {
                reason: "模型已變更，已捨棄過期結果",
            };
        }

        if check.require_dataset_match
            && (task.context.dataset_id != current_ctx.dataset_id
                || task.context.dataset_revision != current_ctx.dataset_revision)
        {
            task.status = TaskStatus::Superseded;
            self.push_history(task);
            return TaskCompletionDisposition::DiscardStale {
                reason: "資料集或修訂版本已變更，已捨棄過期結果",
            };
        }

        if timed_out {
            task.status = TaskStatus::TimedOut;
            task.structured_error = outcome_error;
        } else if let Some(err) = outcome_error {
            task.status = TaskStatus::Failed;
            task.structured_error = Some(err);
        } else {
            task.status = TaskStatus::Completed;
        }
        self.push_history(task);
        TaskCompletionDisposition::Accept
    }

    pub fn is_kind_busy(&self, kind: TaskKind) -> bool {
        self.active
            .values()
            .any(|t| t.kind == kind && t.status.is_active())
    }

    pub fn has_any_busy(&self) -> bool {
        self.active.values().any(|t| t.status.is_active())
    }

    pub fn active_shutdown_blockers(&self) -> Vec<String> {
        self.active
            .values()
            .filter(|t| t.status.is_active() && t.kind.blocks_clean_shutdown())
            .map(|t| format!("{}（{}）", t.kind.label_zh(), t.label))
            .collect()
    }

    pub fn primary_busy_message(&self) -> Option<String> {
        self.active
            .values()
            .rev()
            .find(|t| t.status.is_active())
            .map(|t| t.label.clone())
    }

    pub fn active_count(&self) -> usize {
        self.active
            .values()
            .filter(|t| t.status.is_active())
            .count()
    }

    pub fn history(&self) -> &[TaskHandle] {
        &self.history
    }

    fn push_history(&mut self, task: TaskHandle) {
        self.history.push(task);
        if self.history.len() > self.max_history {
            self.history.remove(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(ds_id: Option<&str>, rev: Option<u64>, model: &str) -> TaskContextSnapshot {
        TaskContextSnapshot {
            dataset_id: ds_id.map(ToOwned::to_owned),
            dataset_revision: rev,
            model_id: model.into(),
            model_version: "1.0".into(),
        }
    }

    #[test]
    fn stale_model_switch_releases_busy_without_overwriting_result() {
        let mut coord = TaskCoordinator::new();
        let c1 = ctx(Some("ds-1"), Some(1), "demo");
        let t1 = coord.start_task(TaskKind::SinglePredict, "預測中", c1);
        assert!(coord.is_kind_busy(TaskKind::SinglePredict));

        // User switches model mid-flight without starting a second prediction
        let c2 = ctx(Some("ds-1"), Some(1), "r4-model");
        let disp = coord.finish_task(
            t1.task_id,
            &c2,
            TaskContextCheck::DATASET_AND_MODEL,
            None,
            false,
        );
        assert!(matches!(
            disp,
            TaskCompletionDisposition::DiscardStale { .. }
        ));
        // CRITICAL P0-5 INVARIANT: busy MUST be cleared so UI never stays stuck!
        assert!(!coord.is_kind_busy(TaskKind::SinglePredict));
        assert!(!coord.has_any_busy());
    }

    #[test]
    fn superseded_old_task_does_not_clear_new_task_busy_state() {
        let mut coord = TaskCoordinator::new();
        let c = ctx(Some("ds-1"), Some(1), "demo");
        let t1 = coord.start_task(TaskKind::SinglePredict, "第一次預測", c.clone());
        let t2 = coord.start_task(TaskKind::SinglePredict, "第二次預測", c.clone());
        assert!(t1.cancellation_token.load(Ordering::SeqCst));
        assert!(!t2.cancellation_token.load(Ordering::SeqCst));

        // Old task t1 returns first -> MUST discard AND keep t2 busy!
        let d1 = coord.finish_task(
            t1.task_id,
            &c,
            TaskContextCheck::DATASET_AND_MODEL,
            None,
            false,
        );
        assert!(matches!(d1, TaskCompletionDisposition::DiscardStale { .. }));
        assert!(coord.is_kind_busy(TaskKind::SinglePredict));

        // Newer task t2 completes -> accepted AND clears busy!
        let d2 = coord.finish_task(
            t2.task_id,
            &c,
            TaskContextCheck::DATASET_AND_MODEL,
            None,
            false,
        );
        assert_eq!(d2, TaskCompletionDisposition::Accept);
        assert!(!coord.is_kind_busy(TaskKind::SinglePredict));
    }

    #[test]
    fn same_revision_different_dataset_id_rejected_as_stale() {
        let mut coord = TaskCoordinator::new();
        let ds_a = ctx(Some("ds-A"), Some(1), "demo");
        let ds_b = ctx(Some("ds-B"), Some(1), "demo"); // same rev=1, different dataset_id!
        let t = coord.start_task(TaskKind::BatchPredict, "批次 A", ds_a);
        let disp = coord.finish_task(
            t.task_id,
            &ds_b,
            TaskContextCheck::DATASET_AND_MODEL,
            None,
            false,
        );
        assert!(matches!(
            disp,
            TaskCompletionDisposition::DiscardStale { .. }
        ));
        assert!(!coord.is_kind_busy(TaskKind::BatchPredict));
    }

    #[test]
    fn twenty_rapid_predictions_and_cancel_retry_never_leak_state() {
        let mut coord = TaskCoordinator::new();
        let c = ctx(Some("ds-1"), Some(1), "demo");
        let mut handles = Vec::new();
        for i in 0..20 {
            handles.push(coord.start_task(TaskKind::SinglePredict, format!("pred-{i}"), c.clone()));
        }
        assert_eq!(coord.active_count(), 1); // only last is active; prior 19 are Superseded
        // Complete first 19 out of order
        for h in &handles[..19] {
            let d = coord.finish_task(
                h.task_id,
                &c,
                TaskContextCheck::DATASET_AND_MODEL,
                None,
                false,
            );
            assert!(matches!(d, TaskCompletionDisposition::DiscardStale { .. }));
            assert!(coord.is_kind_busy(TaskKind::SinglePredict));
        }
        // Cancel #20 and retry immediately
        assert_eq!(coord.cancel_kind(TaskKind::SinglePredict), 1);
        assert!(!coord.is_kind_busy(TaskKind::SinglePredict));

        let retry = coord.start_task(TaskKind::SinglePredict, "retry", c.clone());
        let d = coord.finish_task(
            retry.task_id,
            &c,
            TaskContextCheck::DATASET_AND_MODEL,
            None,
            false,
        );
        assert_eq!(d, TaskCompletionDisposition::Accept);
        assert!(!coord.has_any_busy());
    }
}
