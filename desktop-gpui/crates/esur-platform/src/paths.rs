//! Portable deployment path resolution — zero dependency on compile-time `CARGO_MANIFEST_DIR`,
//! fixed usernames, or fixed drive letters. Supports CJK/Unicode, spaces, and OneDrive paths.

use serde::{Deserialize, Serialize};
use std::{
    env,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimePaths {
    pub workbench_root: PathBuf,
    pub python_exe: PathBuf,
    pub worker_script: PathBuf,
    pub electron_backend_dir: Option<PathBuf>,
    pub trainer_src_dir: Option<PathBuf>,
    pub workspace_dir: PathBuf,
    pub sessions_dir: PathBuf,
    pub examples_dir: Option<PathBuf>,
    pub logs_dir: PathBuf,
    pub settings_file: PathBuf,
    pub is_portable_layout: bool,
}

impl RuntimePaths {
    /// Discovers paths at runtime using priority order:
    /// 1. Explicit environment overrides (`ESUR_WORKBENCH_ROOT`, `ESUR_WORKBENCH_PYTHON`, `ESUR_GPUI_WORKSPACE`)
    /// 2. Portable bundle layout adjacent to the executable (`<exe_dir>/python/...`)
    /// 3. Repository layout walking ancestors of `current_exe()` and `current_dir()`
    /// 4. Standard `%LOCALAPPDATA%\ESURWorkbench\` runtime & workspace layout
    pub fn discover() -> Self {
        let exe_dir = env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        // 1. Check standalone RC1 deployment layout (`<exe_dir>/runtime/python/python.exe` +
        //    `<exe_dir>/backend/worker/esur_gpui_worker.py`) OR legacy portable layout (`<exe_dir>/python/...`)
        let rc1_py = exe_dir.join("runtime").join("python").join("python.exe");
        let rc1_worker = exe_dir
            .join("backend")
            .join("worker")
            .join("esur_gpui_worker.py");
        let legacy_py = exe_dir.join("python").join("python.exe");
        let legacy_worker = exe_dir.join("python").join("esur_gpui_worker.py");
        let is_portable_layout = (rc1_py.is_file() && rc1_worker.is_file())
            || (legacy_py.is_file() && legacy_worker.is_file());

        // 2. Discover repository / deployment root
        // In standalone RC1 layout, NEVER accidentally climb into a developer repo!
        let workbench_root = if rc1_py.is_file() && rc1_worker.is_file() {
            exe_dir.clone()
        } else {
            find_workbench_root(&exe_dir).unwrap_or_else(|| exe_dir.clone())
        };

        // 3. Resolve Python executable
        let python_exe = resolve_python_exe(&exe_dir, &workbench_root, is_portable_layout);

        // 4. Resolve GPUI persistent worker script
        let worker_script = resolve_worker_script(&exe_dir, &workbench_root);

        // 5. Companion directories for Python backend & trainer imports
        let electron_backend_dir = [
            exe_dir.join("backend"),
            workbench_root.join("backend"),
        ]
        .into_iter()
        .find(|p| p.join("backend.py").is_file());

        let trainer_src_dir = [
            exe_dir.join("backend").join("required_trainer_modules"),
            exe_dir.join("python-trainer").join("src"),
            workbench_root.join("python-trainer").join("src"),
        ]
        .into_iter()
        .find(|p| p.is_dir());

        let examples_dir = [
            exe_dir.join("examples"),
            exe_dir.join("resources").join("examples"),
            workbench_root.join("examples"),
        ]
        .into_iter()
        .find(|p| p.is_dir());

        // 6. User-private workspace, logs, sessions, and settings
        // NEVER write user data into Program Files! Default to `%LOCALAPPDATA%\ESURWorkbench\gpui-workspace`.
        let local_app_data = env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(env::temp_dir);

        let workspace_dir = env::var_os("ESUR_GPUI_WORKSPACE")
            .or_else(|| env::var_os("ESUR_ELECTRON_PRIVATE"))
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                if exe_dir.join("portable-workspace.marker").is_file() {
                    exe_dir.join("workspace")
                } else {
                    local_app_data.join("ESURWorkbench").join("gpui-workspace")
                }
            });

        let sessions_dir = env::var_os("ESUR_GPUI_SESSIONS")
            .map(PathBuf::from)
            .unwrap_or_else(|| workspace_dir.join("sessions"));

        let logs_dir = workspace_dir.join("logs");
        let settings_file = workspace_dir.join("gpui-settings.json");

        Self {
            workbench_root,
            python_exe,
            worker_script,
            electron_backend_dir,
            trainer_src_dir,
            workspace_dir,
            sessions_dir,
            examples_dir,
            logs_dir,
            settings_file,
            is_portable_layout,
        }
    }

    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.workspace_dir)?;
        std::fs::create_dir_all(&self.sessions_dir)?;
        std::fs::create_dir_all(&self.logs_dir)?;
        Ok(())
    }
}

fn looks_like_workbench_root(dir: &Path) -> bool {
    (dir.join("backend").join("backend.py").is_file() && dir.join("esur_desktop").is_dir())
        || dir
            .join("desktop-gpui")
            .join("python")
            .join("esur_gpui_worker.py")
            .is_file()
}

fn find_workbench_root(exe_dir: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = env::var("ESUR_WORKBENCH_ROOT") {
        let p = PathBuf::from(explicit);
        if looks_like_workbench_root(&p) {
            return Some(p);
        }
    }
    // Check ancestors of executable
    for anc in exe_dir.ancestors() {
        if looks_like_workbench_root(anc) {
            return Some(anc.to_path_buf());
        }
        let child = anc.join("esur-workbench");
        if looks_like_workbench_root(&child) {
            return Some(child);
        }
    }
    // Check ancestors of current working directory
    if let Ok(cwd) = env::current_dir() {
        for anc in cwd.ancestors() {
            if looks_like_workbench_root(anc) {
                return Some(anc.to_path_buf());
            }
            let child = anc.join("esur-workbench");
            if looks_like_workbench_root(&child) {
                return Some(child);
            }
        }
    }
    None
}

fn resolve_python_exe(exe_dir: &Path, workbench_root: &Path, is_portable: bool) -> PathBuf {
    if let Ok(override_py) = env::var("ESUR_WORKBENCH_PYTHON") {
        let p = PathBuf::from(override_py);
        if p.is_file() {
            return p;
        }
    }
    let rc1_py = exe_dir.join("runtime").join("python").join("python.exe");
    if rc1_py.is_file() {
        return rc1_py;
    }
    let rc1_venv_py = exe_dir
        .join("runtime")
        .join("python")
        .join("Scripts")
        .join("python.exe");
    if rc1_venv_py.is_file() {
        return rc1_venv_py;
    }
    if is_portable {
        let legacy = exe_dir.join("python").join("python.exe");
        if legacy.is_file() {
            return legacy;
        }
    }
    let bundled = exe_dir.join("python").join("python.exe");
    if bundled.is_file() {
        return bundled;
    }
    let local_app = env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir);
    let dedicated = local_app
        .join("ESURWorkbench")
        .join("python-runtime")
        .join("Scripts")
        .join("python.exe");
    if dedicated.is_file() {
        return dedicated;
    }
    let repo_venv = workbench_root
        .join(".venv")
        .join("Scripts")
        .join("python.exe");
    if repo_venv.is_file() {
        return repo_venv;
    }
    dedicated
}

fn resolve_worker_script(exe_dir: &Path, workbench_root: &Path) -> PathBuf {
    if let Ok(explicit) = env::var("ESUR_GPUI_WORKER_SCRIPT") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    let candidates = [
        exe_dir
            .join("backend")
            .join("worker")
            .join("esur_gpui_worker.py"),
        exe_dir.join("python").join("esur_gpui_worker.py"),
        exe_dir.join("esur_gpui_worker.py"),
        workbench_root
            .join("desktop-gpui")
            .join("python")
            .join("esur_gpui_worker.py"),
    ];
    for c in &candidates {
        if c.is_file() {
            return c.clone();
        }
    }
    candidates[3].clone()
}
