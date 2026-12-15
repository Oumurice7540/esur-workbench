//! Windows hardware, DPI, memory, D3D11/DXGI GPU adapter, and runtime environment diagnostics.

use crate::paths::RuntimePaths;
use serde::{Deserialize, Serialize};
use std::thread;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemDiagnostics {
    pub os: String,
    pub arch: String,
    pub logical_cpus: usize,
    pub total_ram_mib: u64,
    pub available_ram_mib: u64,
    pub system_dpi: u32,
    pub dpi_scale_percent: u32,
    pub python_available: bool,
    pub python_path: String,
    pub worker_script_available: bool,
    pub worker_script_path: String,
    pub workspace_dir: String,
    pub non_ascii_path_detected: bool,
    pub space_in_path_detected: bool,
    pub portable_mode: bool,
    pub d3d11_dll_present: bool,
    pub warp_software_dll_present: bool,
    pub remote_session: bool,
    pub system_dark_theme: bool,
}

impl SystemDiagnostics {
    pub fn collect(paths: &RuntimePaths) -> Self {
        let logical_cpus = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let (total_ram_mib, available_ram_mib) = query_memory_mib();
        let system_dpi = query_system_dpi();
        let dpi_scale_percent = ((system_dpi as f64 / 96.0) * 100.0).round() as u32;
        let root_str = paths.workbench_root.to_string_lossy();
        let non_ascii_path_detected = !root_str.is_ascii();
        let space_in_path_detected = root_str.contains(' ');

        let sys32 = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"))
            .join("System32");

        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            logical_cpus,
            total_ram_mib,
            available_ram_mib,
            system_dpi,
            dpi_scale_percent,
            python_available: paths.python_exe.is_file(),
            python_path: paths.python_exe.to_string_lossy().into_owned(),
            worker_script_available: paths.worker_script.is_file(),
            worker_script_path: paths.worker_script.to_string_lossy().into_owned(),
            workspace_dir: paths.workspace_dir.to_string_lossy().into_owned(),
            non_ascii_path_detected,
            space_in_path_detected,
            portable_mode: paths.is_portable_layout,
            d3d11_dll_present: sys32.join("d3d11.dll").is_file(),
            warp_software_dll_present: sys32.join("d3d10warp.dll").is_file(),
            remote_session: is_remote_session(),
            system_dark_theme: query_windows_dark_theme(),
        }
    }
}

#[cfg(windows)]
fn query_memory_mib() -> (u64, u64) {
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut st = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    if unsafe { GlobalMemoryStatusEx(&raw mut st) } != 0 {
        (st.ull_total_phys / 1_048_576, st.ull_avail_phys / 1_048_576)
    } else {
        (0, 0)
    }
}

#[cfg(not(windows))]
fn query_memory_mib() -> (u64, u64) {
    (0, 0)
}

#[cfg(windows)]
fn query_system_dpi() -> u32 {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetDpiForSystem() -> u32;
    }
    let dpi = unsafe { GetDpiForSystem() };
    if dpi >= 72 { dpi } else { 96 }
}

#[cfg(not(windows))]
fn query_system_dpi() -> u32 {
    96
}

#[cfg(windows)]
fn is_remote_session() -> bool {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetSystemMetrics(n_index: i32) -> i32;
    }
    unsafe { GetSystemMetrics(0x1000) != 0 } // SM_REMOTESESSION
}

#[cfg(not(windows))]
fn is_remote_session() -> bool {
    false
}

/// Decodes Windows Big5 (Code Page 950) bytes into UTF-8 using Win32 `MultiByteToWideChar`.
/// Zero external crate required.
#[cfg(windows)]
pub fn decode_codepage(bytes: &[u8], codepage: u32) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MultiByteToWideChar(
            code_page: u32,
            dw_flags: u32,
            lp_multi_byte_str: *const u8,
            cb_multi_byte: i32,
            lp_wide_char_str: *mut u16,
            cch_wide_char: i32,
        ) -> i32;
    }
    let len = bytes.len().min(i32::MAX as usize) as i32;
    let wide_len =
        unsafe { MultiByteToWideChar(codepage, 0, bytes.as_ptr(), len, std::ptr::null_mut(), 0) };
    if wide_len <= 0 {
        return String::from_utf8_lossy(bytes).into_owned();
    }
    let mut wide = vec![0u16; wide_len as usize];
    let written = unsafe {
        MultiByteToWideChar(
            codepage,
            0,
            bytes.as_ptr(),
            len,
            wide.as_mut_ptr(),
            wide_len,
        )
    };
    if written <= 0 {
        return String::from_utf8_lossy(bytes).into_owned();
    }
    String::from_utf16_lossy(&wide[..written as usize])
}

#[cfg(not(windows))]
pub fn decode_codepage(bytes: &[u8], _codepage: u32) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Queries Windows registry `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize\AppsUseLightTheme`.
/// Returns `true` when Windows Apps are configured to Dark Mode (`AppsUseLightTheme == 0`).
#[cfg(windows)]
pub fn query_windows_dark_theme() -> bool {
    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegGetValueW(
            hkey: isize,
            lp_sub_key: *const u16,
            lp_value: *const u16,
            dw_flags: u32,
            pdw_type: *mut u32,
            pv_data: *mut core::ffi::c_void,
            pcb_data: *mut u32,
        ) -> i32;
    }
    const HKEY_CURRENT_USER: isize = -2147483647isize; // 0x80000001
    const RRF_RT_REG_DWORD: u32 = 0x0000_0010;
    let subkey: Vec<u16> = "Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize\0"
        .encode_utf16()
        .collect();
    let value: Vec<u16> = "AppsUseLightTheme\0".encode_utf16().collect();
    let mut data: u32 = 1;
    let mut size: u32 = std::mem::size_of::<u32>() as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            subkey.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&raw mut data) as *mut core::ffi::c_void,
            &raw mut size,
        )
    };
    status == 0 && data == 0
}

#[cfg(not(windows))]
pub fn query_windows_dark_theme() -> bool {
    false
}
