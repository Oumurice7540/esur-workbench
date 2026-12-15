//! Windows Job Object process-tree management and parent-owned temporary workspace cleanup.
//!
//! Guarantees:
//! - Every spawned Python worker lives inside a dedicated Windows Job Object with
//!   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
//! - Optional Job-wide memory caps can be enforced for low-memory safety.
//! - Cancellation targets the exact Job Object handle (zero PID reuse risk; unrelated
//!   Python processes on the machine are never touched).
//! - Cleanup waits until `ActiveProcesses == 0` before deleting ONLY the exact
//!   parent-created directory verified by `.esur-managed-session`.

use parking_lot::Mutex;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    process::Child,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub const SESSION_MARKER_FILE: &str = ".esur-managed-session";
static WORKER_SEQ: AtomicU64 = AtomicU64::new(1);

pub struct ManagedSessionDir {
    path: PathBuf,
    cleaned: bool,
}

impl ManagedSessionDir {
    pub fn create_in(base_dir: &Path) -> Result<Self, String> {
        fs::create_dir_all(base_dir)
            .map_err(|e| format!("無法建立暫存工作根目錄 ({}): {e}", base_dir.display()))?;
        let pid = std::process::id();
        let seq = WORKER_SEQ.fetch_add(1, Ordering::Relaxed);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let path = base_dir.join(format!("esur-session-{pid}-{seq}-{ts}"));
        fs::create_dir(&path)
            .map_err(|e| format!("無法建立隔離暫存工作區 ({}): {e}", path.display()))?;
        let marker = path.join(SESSION_MARKER_FILE);
        if let Err(e) = fs::write(&marker, format!("pid={pid}\nseq={seq}\nts_ms={ts}\n")) {
            let _ = fs::remove_dir_all(&path);
            return Err(format!("無法寫入工作區識別標記: {e}"));
        }
        Ok(Self {
            path,
            cleaned: false,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn cleanup_now(&mut self) -> Result<(), String> {
        if self.cleaned {
            return Ok(());
        }
        self.cleaned = true;
        cleanup_managed_dir(&self.path)
    }
}

impl Drop for ManagedSessionDir {
    fn drop(&mut self) {
        if !self.cleaned {
            self.cleaned = true;
            let _ = cleanup_managed_dir(&self.path);
        }
    }
}

pub fn cleanup_managed_dir(dir: &Path) -> Result<(), String> {
    if !dir.exists() {
        return Ok(());
    }
    let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or_default();
    if !name.starts_with("esur-session-") {
        return Err("拒絕清理非受控暫存目錄（名稱不符）".into());
    }
    if !dir.join(SESSION_MARKER_FILE).is_file() {
        return Err("拒絕清理缺少受控識別標記的目錄".into());
    }
    let mut last_err = None;
    for attempt in 0..25 {
        match fs::remove_dir_all(dir) {
            Ok(()) => return Ok(()),
            Err(e) => {
                if !dir.exists() {
                    return Ok(());
                }
                last_err = Some(e);
                thread::sleep(Duration::from_millis(if attempt < 10 { 25 } else { 80 }));
            }
        }
    }
    if !dir.exists() {
        return Ok(());
    }
    Err(format!(
        "清理受控暫存目錄失敗 ({}): {}",
        dir.display(),
        last_err.map(|e| e.to_string()).unwrap_or_default()
    ))
}

#[cfg(windows)]
#[allow(clippy::upper_case_acronyms)]
mod win32 {
    use std::ffi::c_void;

    pub type HANDLE = *mut c_void;
    pub type BOOL = i32;
    pub type DWORD = u32;
    pub type UINT = u32;

    pub const JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS: u32 = 1;
    pub const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    pub const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: DWORD = 0x0000_2000;
    pub const JOB_OBJECT_LIMIT_JOB_MEMORY: DWORD = 0x0000_0200;

    #[repr(C)]
    #[derive(Default)]
    pub struct JobObjectBasicAccountingInformation {
        pub total_user_time: i64,
        pub total_kernel_time: i64,
        pub this_period_total_user_time: i64,
        pub this_period_total_kernel_time: i64,
        pub total_page_fault_count: DWORD,
        pub total_processes: DWORD,
        pub active_processes: DWORD,
        pub total_terminated_processes: DWORD,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct JobObjectBasicLimitInformation {
        pub per_process_user_time_limit: i64,
        pub per_job_user_time_limit: i64,
        pub limit_flags: DWORD,
        pub minimum_working_set_size: usize,
        pub maximum_working_set_size: usize,
        pub active_process_limit: DWORD,
        pub affinity: usize,
        pub priority_class: DWORD,
        pub scheduling_class: DWORD,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct IoCounters {
        pub read_operation_count: u64,
        pub write_operation_count: u64,
        pub other_operation_count: u64,
        pub read_transfer_count: u64,
        pub write_transfer_count: u64,
        pub other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct JobObjectExtendedLimitInformation {
        pub basic_limit_information: JobObjectBasicLimitInformation,
        pub io_info: IoCounters,
        pub process_memory_limit: usize,
        pub job_memory_limit: usize,
        pub peak_process_memory_used: usize,
        pub peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> HANDLE;
        pub fn SetInformationJobObject(
            h_job: HANDLE,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: DWORD,
        ) -> BOOL;
        pub fn AssignProcessToJobObject(h_job: HANDLE, h_process: HANDLE) -> BOOL;
        pub fn TerminateJobObject(h_job: HANDLE, u_exit_code: UINT) -> BOOL;
        pub fn QueryInformationJobObject(
            h_job: HANDLE,
            job_object_information_class: u32,
            lp_job_object_information: *mut c_void,
            cb_job_object_information_length: DWORD,
            lp_return_length: *mut DWORD,
        ) -> BOOL;
        pub fn CloseHandle(h_object: HANDLE) -> BOOL;
    }
}

pub struct WorkerJob {
    #[cfg(windows)]
    handle: Mutex<Option<win32::HANDLE>>,
    cancelled: AtomicBool,
    session_dir: Option<PathBuf>,
}

unsafe impl Send for WorkerJob {}
unsafe impl Sync for WorkerJob {}

impl WorkerJob {
    pub fn create(
        session_dir: Option<PathBuf>,
        job_memory_limit_bytes: Option<usize>,
    ) -> Result<Arc<Self>, String> {
        #[cfg(windows)]
        {
            let h = unsafe { win32::CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
            if h.is_null() {
                return Err("無法建立 Windows Job Object".into());
            }
            let mut info = win32::JobObjectExtendedLimitInformation::default();
            info.basic_limit_information.limit_flags = win32::JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if let Some(limit) = job_memory_limit_bytes
                && limit > 0
            {
                info.basic_limit_information.limit_flags |= win32::JOB_OBJECT_LIMIT_JOB_MEMORY;
                info.job_memory_limit = limit;
            }
            let ok = unsafe {
                win32::SetInformationJobObject(
                    h,
                    win32::JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&raw const info).cast(),
                    std::mem::size_of::<win32::JobObjectExtendedLimitInformation>() as u32,
                )
            };
            if ok == 0 {
                unsafe {
                    win32::CloseHandle(h);
                }
                return Err("無法套用 Job Object 資源與生命週期旗標".into());
            }
            Ok(Arc::new(Self {
                handle: Mutex::new(Some(h)),
                cancelled: AtomicBool::new(false),
                session_dir,
            }))
        }
        #[cfg(not(windows))]
        {
            let _ = job_memory_limit_bytes;
            Ok(Arc::new(Self {
                cancelled: AtomicBool::new(false),
                session_dir,
            }))
        }
    }

    pub fn assign_child(&self, child: &Child) -> Result<(), String> {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            let guard = self.handle.lock();
            let Some(h_job) = *guard else {
                return Err("Job Object 已關閉".into());
            };
            let ok = unsafe { win32::AssignProcessToJobObject(h_job, child.as_raw_handle()) };
            if ok == 0 {
                return Err("無法將 Python 子程序加入 Job Object".into());
            }
        }
        #[cfg(not(windows))]
        let _ = child;
        Ok(())
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub fn active_process_count(&self) -> u32 {
        #[cfg(windows)]
        {
            let guard = self.handle.lock();
            let Some(h_job) = *guard else {
                return 0;
            };
            let mut info = win32::JobObjectBasicAccountingInformation::default();
            let mut ret = 0u32;
            let ok = unsafe {
                win32::QueryInformationJobObject(
                    h_job,
                    win32::JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS,
                    (&raw mut info).cast(),
                    std::mem::size_of::<win32::JobObjectBasicAccountingInformation>() as u32,
                    &raw mut ret,
                )
            };
            if ok != 0 { info.active_processes } else { 0 }
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    pub fn terminate_and_wait(&self, max_wait: Duration) {
        self.cancelled.store(true, Ordering::SeqCst);
        #[cfg(windows)]
        {
            let guard = self.handle.lock();
            if let Some(h_job) = *guard {
                unsafe {
                    win32::TerminateJobObject(h_job, 1);
                }
            }
        }
        self.wait_all_exited(max_wait);
    }

    pub fn wait_all_exited(&self, max_wait: Duration) {
        let deadline = Instant::now() + max_wait;
        while Instant::now() < deadline {
            if self.active_process_count() == 0 {
                return;
            }
            thread::sleep(Duration::from_millis(15));
        }
    }

    pub fn close_handle(&self) {
        #[cfg(windows)]
        {
            let mut guard = self.handle.lock();
            if let Some(h_job) = guard.take() {
                unsafe {
                    win32::CloseHandle(h_job);
                }
            }
        }
    }

    pub fn session_dir(&self) -> Option<&Path> {
        self.session_dir.as_deref()
    }
}

impl Drop for WorkerJob {
    fn drop(&mut self) {
        self.close_handle();
    }
}

static ACTIVE_JOBS: OnceLock<Mutex<HashMap<u64, Arc<WorkerJob>>>> = OnceLock::new();

fn active_jobs() -> &'static Mutex<HashMap<u64, Arc<WorkerJob>>> {
    ACTIVE_JOBS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn register_job(job: Arc<WorkerJob>) -> u64 {
    let id = WORKER_SEQ.fetch_add(1, Ordering::Relaxed);
    active_jobs().lock().insert(id, job);
    id
}

pub fn unregister_job(id: u64) {
    active_jobs().lock().remove(&id);
}

pub fn active_job_count() -> usize {
    active_jobs().lock().len()
}

pub fn terminate_all_jobs() -> usize {
    let jobs: Vec<Arc<WorkerJob>> = active_jobs().lock().drain().map(|(_, j)| j).collect();
    let n = jobs.len();
    for job in jobs {
        job.terminate_and_wait(Duration::from_secs(4));
        job.close_handle();
        if let Some(dir) = job.session_dir() {
            let _ = cleanup_managed_dir(dir);
        }
    }
    n
}
