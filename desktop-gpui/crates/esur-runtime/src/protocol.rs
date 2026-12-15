//! Versioned JSON-Lines IPC protocol for the ESUR GPUI Persistent Python Worker.

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const PROTOCOL_VERSION: &str = "1.0";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum WorkerLifecycleState {
    NotStarted,
    Starting,
    InitializingEnv,
    LoadingModel,
    Ready,
    Inferring,
    Idle,
    UnloadingModel,
    Stopping,
    Faulted,
}

impl WorkerLifecycleState {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::NotStarted => "未啟動（按需啟動）",
            Self::Starting => "啟動 Python Worker 中",
            Self::InitializingEnv => "初始化執行環境中",
            Self::LoadingModel => "載入模型權重中",
            Self::Ready => "Python Worker 就緒",
            Self::Inferring => "模型推論執行中",
            Self::Idle => "閒置待命中",
            Self::UnloadingModel => "釋放模型快取中",
            Self::Stopping => "正在結束 Worker",
            Self::Faulted => "Worker 異常（下次呼叫將自動重啟）",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerRequest {
    pub protocol_version: &'static str,
    pub request_id: u64,
    pub operation: String,
    pub params: serde_json::Value,
}

impl WorkerRequest {
    pub fn new(request_id: u64, operation: impl Into<String>, params: serde_json::Value) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            request_id,
            operation: operation.into(),
            params,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerResponse {
    pub protocol_version: String,
    pub request_id: Option<u64>,
    pub ok: bool,
    #[serde(default)]
    pub result: Option<serde_json::Value>,
    #[serde(default)]
    pub error_code: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub worker_elapsed_ms: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerEvent {
    pub event: String,
    #[serde(default)]
    pub data: serde_json::Value,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerHealth {
    pub ready: bool,
    pub pid: u32,
    pub python_version: String,
    pub workbench_initialized: bool,
    #[serde(default)]
    pub loaded_models: Vec<String>,
    #[serde(default)]
    pub active_model_id: Option<String>,
    pub request_count: u64,
    pub uptime_sec: f64,
}

#[derive(Debug, Error, Clone)]
pub enum WorkerError {
    #[error("Python 執行環境不存在：{0}")]
    MissingPython(String),
    #[error("Worker 腳本不存在：{0}")]
    MissingScript(String),
    #[error("無法啟動 Python Worker：{0}")]
    SpawnFailed(String),
    #[error("作業已取消")]
    Cancelled,
    #[error("作業逾時（超過 {0} 秒），已自動終止 Worker")]
    Timeout(u64),
    #[error("IPC 協定版本不符：{0}")]
    ProtocolMismatch(String),
    #[error("回應識別碼不符（預期 {expected}，實際 {actual:?}）")]
    RequestIdMismatch { expected: u64, actual: Option<u64> },
    #[error("拒絕未授權的操作：{0}")]
    ForbiddenOperation(String),
    #[error("Python Worker 意外中斷：{0}")]
    Crashed(String),
    #[error("{0}")]
    Backend(String),
    #[error("IPC 通訊錯誤：{0}")]
    Io(String),
}

#[cfg(test)]
mod tests {
    #[test]
    fn json_preserves_formal_threshold_precision() {
        let value: serde_json::Value = serde_json::from_str("0.47455111313165477").unwrap();
        assert_eq!(value.as_f64().unwrap().to_bits(), 0.47455111313165477_f64.to_bits());
    }
}
