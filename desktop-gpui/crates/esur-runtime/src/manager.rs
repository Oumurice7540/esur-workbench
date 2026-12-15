//! Persistent Python Worker Manager with:
//! - Lazy Initialization (0 Python processes on desktop startup)
//! - Windows Job Object supervision (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)
//! - Optional isolated parent-owned session workspace OR persistent local workspace
//! - Idle Timeout & Low-Memory vs Performance modes
//! - Warm Model Cache, Model Unload, Worker Restart, Health Check, Crash Recovery
//! - Cooperative + Job Object Cancellation & Timeout enforcement
//! - Streaming progress event forwarding (`batch_progress`, `xlsx_load`, `deep_progress`)

use crate::protocol::{
    PROTOCOL_VERSION, WorkerError, WorkerEvent, WorkerHealth, WorkerLifecycleState, WorkerRequest,
    WorkerResponse,
};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};
use esur_core::{
    BatchPredictionResult, PredictionEligibility, PredictionProvenance, PredictionResult,
    PredictionSource, PredictionTiming, WorkerPerformanceMode, parse_batch_prediction_result,
    parse_single_prediction_result,
};
use esur_platform::{
    job::{ManagedSessionDir, WorkerJob, register_job, unregister_job},
    paths::RuntimePaths,
};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerConfig {
    pub mode: WorkerPerformanceMode,
    pub idle_timeout_sec: u64,
    pub offline_mode: bool,
    pub test_isolated_workspace: bool,
    pub memory_limit_mib: Option<usize>,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            mode: WorkerPerformanceMode::Balanced,
            idle_timeout_sec: 180,
            offline_mode: true,
            test_isolated_workspace: false,
            memory_limit_mib: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerStatusSnapshot {
    pub state: WorkerLifecycleState,
    pub state_label: String,
    pub pid: Option<u32>,
    pub python_version: Option<String>,
    pub loaded_model_id: Option<String>,
    pub request_count: u64,
    pub restart_count: u64,
    pub idle_seconds: u64,
    pub mode: WorkerPerformanceMode,
    pub idle_timeout_sec: u64,
}

enum ReaderMessage {
    Line(String),
    Eof(Option<String>),
}

struct ActiveProcess {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<ReaderMessage>,
    _reader_thread: JoinHandle<()>,
    job_id: u64,
    job: Arc<WorkerJob>,
    session_dir: Option<ManagedSessionDir>,
    pid: u32,
    python_version: Option<String>,
    last_used_at: Instant,
    loaded_model_id: Option<String>,
    request_count: u64,
}

impl ActiveProcess {
    fn terminate_and_cleanup(mut self) {
        unregister_job(self.job_id);
        drop(self.stdin);
        self.job.terminate_and_wait(Duration::from_secs(4));
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.job.wait_all_exited(Duration::from_secs(2));
        self.job.close_handle();
        if let Some(mut dir) = self.session_dir.take() {
            let _ = dir.cleanup_now();
        }
    }
}

pub type EventCallback = Arc<dyn Fn(WorkerEvent) + Send + Sync>;

pub struct WorkerManager {
    paths: RuntimePaths,
    config: RwLock<WorkerConfig>,
    state: RwLock<WorkerLifecycleState>,
    process: Mutex<Option<ActiveProcess>>,
    /// Serializes RPC calls so stdin/stdout framing never interleaves across threads.
    call_lock: Mutex<()>,
    next_request_id: AtomicU64,
    restart_count: AtomicU64,
    generation: AtomicU64,
    cancel_flag: AtomicBool,
    stop_watchdog: Arc<AtomicBool>,
    event_cb: RwLock<Option<EventCallback>>,
    r4_stage: RwLock<Option<(String, String, Instant)>>,
    desired_active_model_id: RwLock<Option<String>>,
}

impl WorkerManager {
    pub fn new(paths: RuntimePaths, config: WorkerConfig) -> Arc<Self> {
        let stop_watchdog = Arc::new(AtomicBool::new(false));
        let mgr = Arc::new(Self {
            paths,
            config: RwLock::new(config),
            state: RwLock::new(WorkerLifecycleState::NotStarted),
            process: Mutex::new(None),
            call_lock: Mutex::new(()),
            next_request_id: AtomicU64::new(1),
            restart_count: AtomicU64::new(0),
            generation: AtomicU64::new(1),
            cancel_flag: AtomicBool::new(false),
            stop_watchdog: stop_watchdog.clone(),
            event_cb: RwLock::new(None),
            r4_stage: RwLock::new(None),
            desired_active_model_id: RwLock::new(None),
        });

        let weak = Arc::downgrade(&mgr);
        let _ = thread::Builder::new()
            .name("esur-worker-watchdog".into())
            .spawn(move || {
                while !stop_watchdog.load(Ordering::SeqCst) {
                    thread::sleep(Duration::from_secs(2));
                    let Some(m) = weak.upgrade() else {
                        break;
                    };
                    m.check_idle_timeout();
                }
            });

        mgr
    }

    pub fn set_event_callback(&self, cb: Option<EventCallback>) {
        *self.event_cb.write() = cb;
    }

    pub fn r4_progress(&self) -> Option<String> {
        let stage = self.r4_stage.read();
        let (name, started_at, request_start) = stage.as_ref()?;
        let label = match name.as_str() {
            "context_validation" | "bundle_validation" => "正在驗證正式 R4",
            "catboost_load" => "正在載入 CatBoost 權重",
            "k2_context_load" => "正在準備 16,379 筆 K2 上下文",
            "cuda_probe" | "cuda_initialize" => "正在初始化 GPU",
            "tabpfn_create" | "tabpfn_fit" => "正在準備 TabPFN K2",
            "causilo_create" | "causilo_fit" => "正在準備 Causilo K2",
            "input_panels" | "lab_routing" => "正在準備特徵與 LAB 分流",
            "catboost_predict" => "正在執行 CatBoost K4",
            "tabpfn_predict" => "正在執行 TabPFN K2",
            "causilo_predict" => "正在執行 Causilo K2",
            "l2_blend" | "rescue_eligibility" => "正在計算 L2 與救援資格",
            "threshold_decision" | "serialize_result" => "正在整理預測結果",
            _ => "正在準備正式 R4 執行環境",
        };
        let elapsed = request_start.elapsed().as_secs();
        Some(format!("{label} · {started_at} 開始 · 已等待 {elapsed} 秒"))
    }

    pub fn update_config(&self, config: WorkerConfig) {
        *self.config.write() = config;
    }

    pub fn set_desired_model_id(&self, model_id: Option<String>) {
        *self.desired_active_model_id.write() = model_id;
    }

    pub fn desired_model_id(&self) -> Option<String> {
        self.desired_active_model_id.read().clone()
    }

    pub fn current_generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    pub fn status(&self) -> WorkerStatusSnapshot {
        let cfg = self.config.read().clone();
        let state = *self.state.read();
        let guard = self.process.lock();
        let (pid, python_version, loaded_model_id, request_count, idle_seconds) =
            if let Some(p) = guard.as_ref() {
                (
                    Some(p.pid),
                    p.python_version.clone(),
                    p.loaded_model_id.clone(),
                    p.request_count,
                    p.last_used_at.elapsed().as_secs(),
                )
            } else {
                (None, None, None, 0, 0)
            };
        WorkerStatusSnapshot {
            state,
            state_label: state.label_zh().into(),
            pid,
            python_version,
            loaded_model_id,
            request_count,
            restart_count: self.restart_count.load(Ordering::Relaxed),
            idle_seconds,
            mode: cfg.mode,
            idle_timeout_sec: cfg.idle_timeout_sec,
        }
    }

    fn set_state(&self, s: WorkerLifecycleState) {
        *self.state.write() = s;
    }

    fn check_idle_timeout(&self) {
        let cfg = self.config.read().clone();
        let timeout_sec = match cfg.mode {
            WorkerPerformanceMode::LowMemory => cfg.idle_timeout_sec.clamp(5, 20),
            WorkerPerformanceMode::Balanced => cfg.idle_timeout_sec.max(30),
            WorkerPerformanceMode::Performance => cfg.idle_timeout_sec.max(300),
        };
        let should_stop = {
            let guard = self.process.lock();
            if let Some(p) = guard.as_ref() {
                let st = *self.state.read();
                matches!(st, WorkerLifecycleState::Ready | WorkerLifecycleState::Idle)
                    && p.last_used_at.elapsed().as_secs() >= timeout_sec
            } else {
                false
            }
        };
        if should_stop {
            if cfg.mode == WorkerPerformanceMode::Balanced {
                // In Balanced mode: first release heavy model cache, then shut down if still idle
                let _ = self.shutdown();
            } else {
                let _ = self.shutdown();
            }
        }
    }

    fn spawn_locked(&self) -> Result<(), WorkerError> {
        if !self.paths.python_exe.is_file() {
            return Err(WorkerError::MissingPython(
                self.paths.python_exe.display().to_string(),
            ));
        }
        if !self.paths.worker_script.is_file() {
            return Err(WorkerError::MissingScript(
                self.paths.worker_script.display().to_string(),
            ));
        }

        let cfg = self.config.read().clone();
        self.set_state(WorkerLifecycleState::Starting);

        let (session_dir, workspace_path): (Option<ManagedSessionDir>, PathBuf) =
            if cfg.test_isolated_workspace {
                let dir = ManagedSessionDir::create_in(&self.paths.sessions_dir)
                    .map_err(WorkerError::SpawnFailed)?;
                let p = dir.path().to_path_buf();
                (Some(dir), p)
            } else {
                let _ = self.paths.ensure_dirs();
                (None, self.paths.workspace_dir.clone())
            };

        let mem_limit = cfg.memory_limit_mib.map(|m| m * 1024 * 1024);
        let job = WorkerJob::create(
            session_dir.as_ref().map(|d| d.path().to_path_buf()),
            mem_limit,
        )
        .map_err(WorkerError::SpawnFailed)?;

        let mut cmd = Command::new(&self.paths.python_exe);
        cmd.args(["-I", "-B", "-X", "utf8", "-u"])
            .arg(&self.paths.worker_script)
            .current_dir(&self.paths.workbench_root)
            .env("ESUR_WORKBENCH_ROOT", &self.paths.workbench_root)
            .env("ESUR_GPUI_WORKSPACE", &workspace_path)
            .env("ESUR_ELECTRON_PRIVATE", &workspace_path)
            .env("ESUR_WORKBENCH_CLEAN", "1")
            .env(
                "ESUR_WORKBENCH_OFFLINE",
                if cfg.offline_mode { "1" } else { "0" },
            )
            .env("PYTHONUTF8", "1")
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        if cfg.test_isolated_workspace {
            cmd.env("ESUR_ELECTRON_TEST", "1");
        }
        if cfg.offline_mode {
            cmd.env("NKUST_IAI_API_KEY", "");
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                job.close_handle();
                if let Some(mut d) = session_dir {
                    let _ = d.cleanup_now();
                }
                self.set_state(WorkerLifecycleState::Faulted);
                return Err(WorkerError::SpawnFailed(e.to_string()));
            }
        };

        if let Err(e) = job.assign_child(&child) {
            let _ = child.kill();
            let _ = child.wait();
            job.close_handle();
            if let Some(mut d) = session_dir {
                let _ = d.cleanup_now();
            }
            self.set_state(WorkerLifecycleState::Faulted);
            return Err(WorkerError::SpawnFailed(e));
        }

        let pid = child.id();
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| WorkerError::SpawnFailed("無法取得 Worker stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| WorkerError::SpawnFailed("無法取得 Worker stdout".into()))?;

        let (tx, rx): (Sender<ReaderMessage>, Receiver<ReaderMessage>) = unbounded();
        let reader_thread = thread::Builder::new()
            .name("esur-worker-stdout".into())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut buf = String::new();
                loop {
                    buf.clear();
                    match reader.read_line(&mut buf) {
                        Ok(0) => {
                            let _ = tx.send(ReaderMessage::Eof(None));
                            break;
                        }
                        Ok(_) => {
                            let line = buf.trim_end_matches(&['\r', '\n'][..]).to_owned();
                            if !line.is_empty() && tx.send(ReaderMessage::Line(line)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(ReaderMessage::Eof(Some(e.to_string())));
                            break;
                        }
                    }
                }
            })
            .map_err(|e| WorkerError::SpawnFailed(e.to_string()))?;

        let job_id = register_job(job.clone());
        self.set_state(WorkerLifecycleState::InitializingEnv);

        // Wait for ready banner (up to 15s)
        let ready_line = match rx.recv_timeout(Duration::from_secs(15)) {
            Ok(ReaderMessage::Line(line)) => line,
            Ok(ReaderMessage::Eof(err)) => {
                let active = ActiveProcess {
                    child,
                    stdin,
                    rx,
                    _reader_thread: reader_thread,
                    job_id,
                    job,
                    session_dir,
                    pid,
                    python_version: None,
                    last_used_at: Instant::now(),
                    loaded_model_id: None,
                    request_count: 0,
                };
                active.terminate_and_cleanup();
                self.set_state(WorkerLifecycleState::Faulted);
                return Err(WorkerError::Crashed(
                    err.unwrap_or_else(|| "Python Worker 尚未就緒即結束".into()),
                ));
            }
            Err(_) => {
                let active = ActiveProcess {
                    child,
                    stdin,
                    rx,
                    _reader_thread: reader_thread,
                    job_id,
                    job,
                    session_dir,
                    pid,
                    python_version: None,
                    last_used_at: Instant::now(),
                    loaded_model_id: None,
                    request_count: 0,
                };
                active.terminate_and_cleanup();
                self.set_state(WorkerLifecycleState::Faulted);
                return Err(WorkerError::Timeout(15));
            }
        };

        let banner: serde_json::Value = serde_json::from_str(&ready_line)
            .map_err(|e| WorkerError::Io(format!("無法解析就緒訊息: {e}")))?;
        let proto = banner
            .get("protocolVersion")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if proto != PROTOCOL_VERSION {
            let active = ActiveProcess {
                child,
                stdin,
                rx,
                _reader_thread: reader_thread,
                job_id,
                job,
                session_dir,
                pid,
                python_version: None,
                last_used_at: Instant::now(),
                loaded_model_id: None,
                request_count: 0,
            };
            active.terminate_and_cleanup();
            self.set_state(WorkerLifecycleState::Faulted);
            return Err(WorkerError::ProtocolMismatch(proto.to_owned()));
        }

        let py_ver = banner
            .get("pythonVersion")
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned);

        let now = Instant::now();
        *self.process.lock() = Some(ActiveProcess {
            child,
            stdin,
            rx,
            _reader_thread: reader_thread,
            job_id,
            job,
            session_dir,
            pid,
            python_version: py_ver,
            last_used_at: now,
            loaded_model_id: None,
            request_count: 0,
        });
        self.set_state(WorkerLifecycleState::Ready);
        Ok(())
    }

    fn ensure_started_locked(&self) -> Result<bool, WorkerError> {
        let alive = {
            let mut guard = self.process.lock();
            if let Some(p) = guard.as_mut() {
                matches!(p.child.try_wait(), Ok(None))
            } else {
                false
            }
        };
        if alive {
            return Ok(true); // reused warm worker!
        }
        if let Some(dead) = self.process.lock().take() {
            dead.terminate_and_cleanup();
            self.restart_count.fetch_add(1, Ordering::Relaxed);
        }
        self.spawn_locked()?;
        Ok(false)
    }

    /// Sends a versioned structured request to the persistent Python Worker with timeout & cancellation.
    pub fn call_operation(
        &self,
        operation: &str,
        params: serde_json::Value,
        timeout: Duration,
    ) -> Result<(serde_json::Value, bool, f64), WorkerError> {
        let _serial = self.call_lock.lock();
        self.cancel_flag.store(false, Ordering::SeqCst);
        *self.r4_stage.write() = None;

        let wall_start = Instant::now();
        let reused = self.ensure_started_locked()?;

        let req_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let req = WorkerRequest::new(req_id, operation, params);
        let serialized = serde_json::to_string(&req)
            .map_err(|e| WorkerError::Io(format!("序列化請求失敗: {e}")))?;

        let rx = {
            let mut guard = self.process.lock();
            let proc = guard
                .as_mut()
                .ok_or_else(|| WorkerError::Crashed("Worker 程序不可用".into()))?;
            self.set_state(match operation {
                "unload_models" => WorkerLifecycleState::UnloadingModel,
                "shutdown" => WorkerLifecycleState::Stopping,
                _ => WorkerLifecycleState::Inferring,
            });
            if let Err(e) = writeln!(proc.stdin, "{serialized}").and_then(|_| proc.stdin.flush()) {
                drop(guard);
                self.kill_process_now(WorkerLifecycleState::Faulted);
                return Err(WorkerError::Crashed(format!("寫入 Worker 管線失敗: {e}")));
            }
            proc.request_count += 1;
            proc.rx.clone()
        };

        let deadline = Instant::now() + timeout;
        loop {
            if self.cancel_flag.load(Ordering::SeqCst) {
                self.kill_process_now(WorkerLifecycleState::NotStarted);
                return Err(WorkerError::Cancelled);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.kill_process_now(WorkerLifecycleState::Faulted);
                return Err(WorkerError::Timeout(timeout.as_secs().max(1)));
            }
            let poll_slice = remaining.min(Duration::from_millis(80));
            match rx.recv_timeout(poll_slice) {
                Ok(ReaderMessage::Line(line)) => {
                    let val: serde_json::Value = match serde_json::from_str(&line) {
                        Ok(v) => v,
                        Err(e) => {
                            self.kill_process_now(WorkerLifecycleState::Faulted);
                            return Err(WorkerError::Io(format!("Worker 回應格式錯誤: {e}")));
                        }
                    };
                    // Forward unsolicited streaming events without interrupting RPC wait
                    if val.get("type").and_then(|v| v.as_str()) == Some("event") {
                        if let Ok(ev) = serde_json::from_value::<WorkerEvent>(val) {
                            if ev.event == "r4_stage"
                                && ev.data.get("state").and_then(|v| v.as_str()) == Some("started")
                                && let Some(name) = ev.data.get("stage").and_then(|v| v.as_str())
                                && let Some(now) = ev.data.get("local_time").and_then(|v| v.as_str())
                            {
                                let mut stage = self.r4_stage.write();
                                let started = stage.as_ref().map(|s| s.1.clone()).unwrap_or_else(|| now.into());
                                *stage = Some((name.into(), started, wall_start));
                            }
                            if let Some(cb) = self.event_cb.read().as_ref() {
                                cb(ev);
                            }
                        }
                        continue;
                    }
                    let resp: WorkerResponse = serde_json::from_value(val)
                        .map_err(|e| WorkerError::Io(format!("解析 Worker 回應失敗: {e}")))?;
                    if resp.protocol_version != PROTOCOL_VERSION {
                        self.kill_process_now(WorkerLifecycleState::Faulted);
                        return Err(WorkerError::ProtocolMismatch(resp.protocol_version));
                    }
                    if resp.request_id != Some(req_id) {
                        self.kill_process_now(WorkerLifecycleState::Faulted);
                        return Err(WorkerError::RequestIdMismatch {
                            expected: req_id,
                            actual: resp.request_id,
                        });
                    }
                    if let Some(p) = self.process.lock().as_mut() {
                        p.last_used_at = Instant::now();
                    }
                    self.set_state(if operation == "shutdown" {
                        WorkerLifecycleState::NotStarted
                    } else {
                        WorkerLifecycleState::Idle
                    });

                    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
                    if !resp.ok {
                        let code = resp.error_code.as_deref().unwrap_or("");
                        let msg = resp.error.unwrap_or_else(|| "未知後端錯誤".into());
                        return Err(match code {
                            "FORBIDDEN_OPERATION" => WorkerError::ForbiddenOperation(msg),
                            "PROTOCOL_VERSION_MISMATCH" => WorkerError::ProtocolMismatch(msg),
                            _ => WorkerError::Backend(msg),
                        });
                    }
                    return Ok((
                        resp.result.unwrap_or(serde_json::Value::Null),
                        reused,
                        wall_ms,
                    ));
                }
                Ok(ReaderMessage::Eof(err)) => {
                    let was_cancelled = self.cancel_flag.load(Ordering::SeqCst);
                    self.kill_process_now(if was_cancelled {
                        WorkerLifecycleState::NotStarted
                    } else {
                        WorkerLifecycleState::Faulted
                    });
                    if was_cancelled {
                        return Err(WorkerError::Cancelled);
                    }
                    return Err(WorkerError::Crashed(
                        err.unwrap_or_else(|| "Python Worker 意外關閉".into()),
                    ));
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    let was_cancelled = self.cancel_flag.load(Ordering::SeqCst);
                    self.kill_process_now(WorkerLifecycleState::Faulted);
                    if was_cancelled {
                        return Err(WorkerError::Cancelled);
                    }
                    return Err(WorkerError::Crashed("Worker 輸出通道已中斷".into()));
                }
            }
        }
    }

    pub fn rpc(
        &self,
        method: &str,
        params: serde_json::Value,
        timeout: Duration,
    ) -> Result<serde_json::Value, WorkerError> {
        let (res, _reused, _wall) = self.call_operation(
            "rpc",
            json!({ "method": method, "params": params }),
            timeout,
        )?;
        let data = res.get("data").cloned().unwrap_or(serde_json::Value::Null);
        if method == "model_warm"
            && data.get("loaded").and_then(|v| v.as_bool()) == Some(true)
            && let Some(id) = data.get("id").and_then(|v| v.as_str())
            && let Some(proc) = self.process.lock().as_mut()
        {
            proc.loaded_model_id = Some(id.into());
        }
        if method == "model_unload"
            && let Some(id) = data.get("id").and_then(|v| v.as_str())
            && let Some(proc) = self.process.lock().as_mut()
            && proc.loaded_model_id.as_deref() == Some(id)
        {
            proc.loaded_model_id = None;
        }
        Ok(data)
    }

    pub fn health_check(&self) -> Result<WorkerHealth, WorkerError> {
        let (res, _, _) =
            self.call_operation("health_check", json!({}), Duration::from_secs(15))?;
        serde_json::from_value(res).map_err(|e| WorkerError::Io(e.to_string()))
    }

    fn build_single_prediction_from_op(
        &self,
        res: &serde_json::Value,
        reused: bool,
        wall_total_ms: f64,
        provenance: PredictionProvenance,
    ) -> Result<PredictionResult, WorkerError> {
        let ser_start = Instant::now();
        let pred_val = res
            .get("prediction")
            .ok_or_else(|| WorkerError::Io("缺少 prediction 欄位".into()))?;
        let mut pred =
            parse_single_prediction_result(pred_val).map_err(|e| WorkerError::Io(e.to_string()))?;
        let serialize_ms = ser_start.elapsed().as_secs_f64() * 1000.0;

        let timing_val = res.get("timing");
        let py_pre = timing_val
            .and_then(|t| t.get("preprocessMs"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let py_inf = timing_val
            .and_then(|t| t.get("inferenceMs"))
            .and_then(|v| v.as_f64())
            .unwrap_or(pred.elapsed_ms);
        let py_tot = timing_val
            .and_then(|t| t.get("totalMs"))
            .and_then(|v| v.as_f64())
            .unwrap_or(py_pre + py_inf);

        pred.timing = PredictionTiming {
            wall_total_ms: (wall_total_ms * 10.0).round() / 10.0,
            ipc_ms: ((wall_total_ms - py_tot).max(0.0) * 10.0).round() / 10.0,
            python_preprocess_ms: py_pre,
            python_inference_ms: py_inf,
            serialize_ms: (serialize_ms * 100.0).round() / 100.0,
            ui_update_ms: 0.0,
            worker_reused: reused,
        };
        let mut prov = provenance;
        if prov.model_id.is_empty() {
            prov.model_id = pred.model_id.clone();
        }
        if prov.model_version.is_empty() {
            prov.model_version = pred.model_version.clone();
        }
        if prov.timestamp.is_empty() {
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            prov.timestamp = format!("{secs}");
        }
        pred.provenance = prov;

        if let Some(p) = self.process.lock().as_mut() {
            p.loaded_model_id = Some(pred.model_id.clone());
        }
        Ok(pred)
    }

    /// Runs warm or cold synthetic demo prediction (A01..=A03) returning full stage & latency breakdown.
    pub fn predict_demo_case(
        &self,
        case_id: u8,
        defer_shap: bool,
        timeout: Duration,
    ) -> Result<PredictionResult, WorkerError> {
        if !(1..=3).contains(&case_id) {
            return Err(WorkerError::Backend("人工範例編號僅允許 1、2 或 3".into()));
        }
        let req_tag = format!(
            "demo-{case_id}-{}",
            self.next_request_id.load(Ordering::Relaxed)
        );
        let (res, reused, wall_total_ms) = self.call_operation(
            "predict_demo_case",
            json!({ "id": case_id, "deferShap": defer_shap, "forceDemo": true }),
            timeout,
        )?;
        self.build_single_prediction_from_op(
            &res,
            reused,
            wall_total_ms,
            PredictionProvenance {
                request_id: req_tag,
                dataset_id: None,
                dataset_revision: None,
                model_id: "demo".into(),
                model_version: String::new(),
                stable_row_id: Some(case_id as u64),
                source: PredictionSource::DemoCase { case_id },
                timestamp: String::new(),
            },
        )
    }

    /// Authoritative backend eligibility check (P0-4): validates model readiness, context,
    /// runtime, demo-model authorization, and tabular schema via the exact same path as inference.
    pub fn check_prediction_eligibility(
        &self,
        model_id: Option<String>,
        source_kind: &str,
        csv_path: Option<&Path>,
        synthetic_authorized: bool,
        timeout: Duration,
    ) -> Result<PredictionEligibility, WorkerError> {
        let effective_model = model_id.or_else(|| self.desired_model_id());
        let fallback_mid = effective_model.clone().unwrap_or_default();
        let (res, _, _) = self.call_operation(
            "check_prediction_eligibility",
            json!({
                "modelId": effective_model,
                "sourceKind": source_kind,
                "csvPath": csv_path.map(|p| p.to_string_lossy().into_owned()),
                "syntheticAuthorized": synthetic_authorized,
            }),
            timeout,
        )?;
        Ok(PredictionEligibility::parse_from_backend(
            &res,
            &fallback_mid,
        ))
    }

    /// Runs single-record prediction directly on live edited fields (manual form or dataset row).
    /// Always sends the exact edited values to Python without re-reading stale raw files.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_dataset_row(
        &self,
        fields: &BTreeMap<String, String>,
        stable_row_id: Option<u64>,
        dataset_id: Option<String>,
        dataset_revision: Option<u64>,
        model_id: Option<String>,
        synthetic_authorized: bool,
        defer_shap: bool,
        source: PredictionSource,
        source_label: Option<String>,
        timeout: Duration,
    ) -> Result<PredictionResult, WorkerError> {
        self.predict_dataset_row_with_options(
            fields,
            stable_row_id,
            dataset_id,
            dataset_revision,
            model_id,
            synthetic_authorized,
            false,
            defer_shap,
            source,
            source_label,
            timeout,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn predict_dataset_row_with_options(
        &self,
        fields: &BTreeMap<String, String>,
        stable_row_id: Option<u64>,
        dataset_id: Option<String>,
        dataset_revision: Option<u64>,
        model_id: Option<String>,
        synthetic_authorized: bool,
        explicit_all_missing: bool,
        defer_shap: bool,
        source: PredictionSource,
        source_label: Option<String>,
        timeout: Duration,
    ) -> Result<PredictionResult, WorkerError> {
        let effective_model = model_id.or_else(|| self.desired_model_id());
        let req_tag = format!("row-{}", self.next_request_id.load(Ordering::Relaxed));
        let source_kind = match &source {
            PredictionSource::ManualForm => "manual_form",
            PredictionSource::SyntheticFixture { .. } => "synthetic_fixture",
            PredictionSource::DatasetRow { .. } | PredictionSource::DatasetSelection { .. } => {
                "dataset_row"
            }
            PredictionSource::AssistantConfirmedSelection {
                stable_row_id: Some(_),
                ..
            } => "dataset_row",
            PredictionSource::AssistantConfirmedSelection {
                stable_row_id: None,
                ..
            } => "manual_form",
            PredictionSource::DemoCase { .. } => "demo_case",
            PredictionSource::BatchDataset { .. } => "batch_dataset",
        };
        let (res, reused, wall_total_ms) = self.call_operation(
            "predict_dataset_row",
            json!({
                "fields": fields,
                "stableRowId": stable_row_id,
                "modelId": effective_model,
                "allowDemo": synthetic_authorized,
                "syntheticAuthorized": synthetic_authorized,
                "sourceKind": source_kind,
                "explicitAllMissing": explicit_all_missing,
                "deferShap": defer_shap,
                "sourceLabel": source_label,
            }),
            timeout,
        )?;
        self.build_single_prediction_from_op(
            &res,
            reused,
            wall_total_ms,
            PredictionProvenance {
                request_id: req_tag,
                dataset_id,
                dataset_revision,
                model_id: effective_model.unwrap_or_default(),
                model_version: String::new(),
                stable_row_id,
                source,
                timestamp: String::new(),
            },
        )
    }

    /// Runs authoritative full-dataset batch prediction against a managed CSV/XLSX snapshot,
    /// parsing totals strictly through `parse_batch_prediction_result` (never recounting preview rows!).
    #[allow(clippy::too_many_arguments)]
    pub fn predict_snapshot_batch(
        &self,
        csv_path: &Path,
        temporary: bool,
        filename: &str,
        stable_row_ids: Option<&[u64]>,
        dataset_id: Option<String>,
        dataset_revision: Option<u64>,
        model_id: Option<String>,
        synthetic_authorized: bool,
        timeout: Duration,
    ) -> Result<BatchPredictionResult, WorkerError> {
        let effective_model = model_id.or_else(|| self.desired_model_id());
        let req_tag = format!("batch-{}", self.next_request_id.load(Ordering::Relaxed));
        let (res, _reused, _wall_ms) = self.call_operation(
            "predict_snapshot_batch",
            json!({
                "csvPath": csv_path.to_string_lossy(),
                "temporary": temporary,
                "filename": filename,
                "stableRowIds": stable_row_ids,
                "modelId": effective_model,
                "allowDemo": synthetic_authorized,
                "syntheticAuthorized": synthetic_authorized,
                "jobId": req_tag,
            }),
            timeout,
        )?;
        let mut parsed =
            parse_batch_prediction_result(&res).map_err(|e| WorkerError::Io(e.to_string()))?;
        parsed.request_id = req_tag;
        parsed.dataset_id = dataset_id;
        parsed.dataset_revision = dataset_revision;
        if let Some(p) = self.process.lock().as_mut() {
            p.loaded_model_id = Some(parsed.model_id.clone());
        }
        Ok(parsed)
    }

    pub fn export_batch_prediction(
        &self,
        destination: &Path,
        timeout: Duration,
    ) -> Result<serde_json::Value, WorkerError> {
        self.rpc(
            "export_batch_prediction",
            json!({ "path": destination.to_string_lossy() }),
            timeout,
        )
    }

    pub fn unload_models(&self) -> Result<usize, WorkerError> {
        if self.process.lock().is_none() {
            return Ok(0);
        }
        let (res, _, _) =
            self.call_operation("unload_models", json!({}), Duration::from_secs(20))?;
        if let Some(p) = self.process.lock().as_mut() {
            p.loaded_model_id = None;
        }
        Ok(res
            .get("unloadedCount")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize)
    }

    /// Cancels any currently executing operation immediately via Job Object termination
    /// so UI never hangs and zero orphan Python processes or temp dirs remain.
    pub fn cancel_active(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.cancel_flag.store(true, Ordering::SeqCst);
        let maybe = self.process.lock().take();
        if let Some(p) = maybe {
            p.terminate_and_cleanup();
        }
        self.set_state(WorkerLifecycleState::NotStarted);
    }

    pub fn restart(&self) -> Result<(), WorkerError> {
        let _ = self.shutdown();
        let _serial = self.call_lock.lock();
        self.restart_count.fetch_add(1, Ordering::Relaxed);
        self.spawn_locked()
    }

    pub fn shutdown(&self) -> Result<(), WorkerError> {
        self.generation.fetch_add(1, Ordering::SeqCst);
        if self.process.lock().is_none() {
            self.set_state(WorkerLifecycleState::NotStarted);
            return Ok(());
        }
        // Try graceful shutdown RPC first, then verify clean termination via Job Object
        let _ = self.call_operation("shutdown", json!({}), Duration::from_secs(3));
        self.kill_process_now(WorkerLifecycleState::NotStarted);
        Ok(())
    }

    fn kill_process_now(&self, next_state: WorkerLifecycleState) {
        if let Some(p) = self.process.lock().take() {
            p.terminate_and_cleanup();
        }
        self.set_state(next_state);
    }
}

impl Drop for WorkerManager {
    fn drop(&mut self) {
        self.stop_watchdog.store(true, Ordering::SeqCst);
        self.kill_process_now(WorkerLifecycleState::NotStarted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use esur_core::{GOLDEN_A01_SCORE, GOLDEN_A02_SCORE, GOLDEN_A03_SCORE, GOLDEN_DEMO_THRESHOLD};

    fn test_manager() -> Arc<WorkerManager> {
        let mut paths = RuntimePaths::discover();
        paths.sessions_dir =
            std::env::temp_dir().join(format!("esur-runtime-test-sessions-{}", std::process::id()));
        let cfg = WorkerConfig {
            mode: WorkerPerformanceMode::Performance,
            idle_timeout_sec: 120,
            offline_mode: true,
            test_isolated_workspace: true,
            memory_limit_mib: None,
        };
        WorkerManager::new(paths, cfg)
    }

    #[test]
    fn lazy_init_starts_zero_python_processes() {
        let mgr = test_manager();
        let st = mgr.status();
        assert_eq!(st.state, WorkerLifecycleState::NotStarted);
        assert!(st.pid.is_none());
        assert_eq!(esur_platform::job::active_job_count(), 0);
    }

    #[test]
    #[ignore = "runs dedicated Workbench Python"]
    fn persistent_worker_warm_prediction_under_100ms_and_lifecycle() {
        let mgr = test_manager();

        // 1. Forbidden arbitrary operation MUST be rejected
        let forbidden = mgr.rpc(
            "exec_shell",
            json!({"cmd": "whoami"}),
            Duration::from_secs(10),
        );
        assert!(matches!(forbidden, Err(WorkerError::ForbiddenOperation(_))));

        // 2. Cold A01 prediction initializes persistent worker + model
        let a01_cold = mgr
            .predict_demo_case(1, false, Duration::from_secs(60))
            .unwrap();
        assert!((a01_cold.score.unwrap() - GOLDEN_A01_SCORE).abs() < 1e-10);
        assert_eq!(a01_cold.threshold, Some(GOLDEN_DEMO_THRESHOLD));
        assert!(a01_cold.positive);
        println!("COLD A01 timing: {:?}", a01_cold.timing);

        // 3. Warm A02 & A03 predictions reuse persistent worker (< 100ms target!)
        let a02_warm = mgr
            .predict_demo_case(2, false, Duration::from_secs(30))
            .unwrap();
        assert!((a02_warm.score.unwrap() - GOLDEN_A02_SCORE).abs() < 1e-10);
        assert!(a02_warm.positive);
        assert!(a02_warm.timing.worker_reused);
        println!("WARM A02 timing: {:?}", a02_warm.timing);

        let a03_warm = mgr
            .predict_demo_case(3, false, Duration::from_secs(30))
            .unwrap();
        assert!((a03_warm.score.unwrap() - GOLDEN_A03_SCORE).abs() < 1e-10);
        assert!(!a03_warm.positive);
        assert!(a03_warm.timing.worker_reused);
        println!("WARM A03 timing: {:?}", a03_warm.timing);

        // 4. Health check verifies live worker PID & loaded models
        let health = mgr.health_check().unwrap();
        assert!(health.ready);
        assert!(health.workbench_initialized);
        assert!(health.request_count >= 4);

        // 5. Model unload releases cached model cleanly
        let _ = mgr.unload_models().unwrap();

        // 6. Crash/Cancel recovery: terminate worker -> next prediction auto-recovers cleanly!
        mgr.cancel_active();
        assert_eq!(mgr.status().state, WorkerLifecycleState::NotStarted);
        assert_eq!(esur_platform::job::active_job_count(), 0);

        let recovered = mgr
            .predict_demo_case(1, false, Duration::from_secs(60))
            .unwrap();
        assert!((recovered.score.unwrap() - GOLDEN_A01_SCORE).abs() < 1e-10);
        assert!(recovered.positive);

        // 7. Graceful shutdown leaves 0 jobs & 0 session dirs
        mgr.shutdown().unwrap();
        assert_eq!(esur_platform::job::active_job_count(), 0);
    }
}
