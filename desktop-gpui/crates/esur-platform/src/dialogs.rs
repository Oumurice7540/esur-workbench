//! Native Windows Open/Save File and Folder Pickers supporting Unicode/CJK paths and spaces.
//! Zero extra crate dependencies (direct `comdlg32` / `shell32` FFI).

use std::path::PathBuf;

pub struct FileFilter<'a> {
    pub label: &'a str,
    pub pattern: &'a str, // e.g. "*.csv;*.xlsx"
}

pub fn pick_open_file(title: &str, filters: &[FileFilter<'_>]) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        win32::open_or_save_file(title, filters, None, false)
    }
    #[cfg(not(windows))]
    {
        let _ = (title, filters);
        None
    }
}

pub fn pick_save_file(
    title: &str,
    default_name: &str,
    filters: &[FileFilter<'_>],
) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        win32::open_or_save_file(title, filters, Some(default_name), true)
    }
    #[cfg(not(windows))]
    {
        let _ = (title, default_name, filters);
        None
    }
}

pub fn pick_folder(title: &str) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        win32::browse_folder(title)
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        None
    }
}

pub fn open_folder_in_explorer(path: &std::path::Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        std::process::Command::new("explorer.exe")
            .arg(path)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("無法開啟資料夾: {e}"))
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        Err("僅支援 Windows 檔案總管".into())
    }
}

#[cfg(windows)]
#[allow(clippy::upper_case_acronyms)]
mod win32 {
    use super::FileFilter;
    use std::{ffi::c_void, path::PathBuf};

    type HWND = *mut c_void;
    type HINSTANCE = *mut c_void;
    type BOOL = i32;
    type DWORD = u32;
    type UINT = u32;
    type WORD = u16;
    type LPARAM = isize;

    const OFN_EXPLORER: DWORD = 0x0008_0000;
    const OFN_FILEMUSTEXIST: DWORD = 0x0000_1000;
    const OFN_PATHMUSTEXIST: DWORD = 0x0000_0800;
    const OFN_OVERWRITEPROMPT: DWORD = 0x0000_0002;
    const OFN_NOCHANGEDIR: DWORD = 0x0000_0008;

    const BIF_RETURNONLYFSDIRS: UINT = 0x0000_0001;
    const BIF_NEWDIALOGSTYLE: UINT = 0x0000_0040;

    #[repr(C)]
    struct OpenFileNameW {
        l_struct_size: DWORD,
        hwnd_owner: HWND,
        h_instance: HINSTANCE,
        lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16,
        n_max_cust_filter: DWORD,
        n_filter_index: DWORD,
        lpstr_file: *mut u16,
        n_max_file: DWORD,
        lpstr_file_title: *mut u16,
        n_max_file_title: DWORD,
        lpstr_initial_dir: *const u16,
        lpstr_title: *const u16,
        flags: DWORD,
        n_file_offset: WORD,
        n_file_extension: WORD,
        lpstr_def_ext: *const u16,
        l_cust_data: LPARAM,
        lpfn_hook: *const c_void,
        lp_template_name: *const u16,
        pv_reserved: *mut c_void,
        dw_reserved: DWORD,
        flags_ex: DWORD,
    }

    #[repr(C)]
    struct BrowseInfoW {
        hwnd_owner: HWND,
        pidl_root: *const c_void,
        psz_display_name: *mut u16,
        lpsz_title: *const u16,
        ul_flags: UINT,
        lpfn: *const c_void,
        l_param: LPARAM,
        i_image: i32,
    }

    #[link(name = "comdlg32")]
    unsafe extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> BOOL;
        fn GetSaveFileNameW(lpofn: *mut OpenFileNameW) -> BOOL;
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn SHBrowseForFolderW(lpbi: *mut BrowseInfoW) -> *mut c_void;
        fn SHGetPathFromIDListW(pidl: *const c_void, psz_path: *mut u16) -> BOOL;
    }

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoTaskMemFree(pv: *mut c_void);
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn open_or_save_file(
        title: &str,
        filters: &[FileFilter<'_>],
        default_name: Option<&str>,
        save: bool,
    ) -> Option<PathBuf> {
        let mut filter_buf: Vec<u16> = Vec::new();
        for f in filters {
            filter_buf.extend(f.label.encode_utf16());
            filter_buf.push(0);
            filter_buf.extend(f.pattern.encode_utf16());
            filter_buf.push(0);
        }
        if filter_buf.is_empty() {
            filter_buf.extend("所有檔案 (*.*)\0*.*\0".encode_utf16());
        }
        filter_buf.push(0);

        let title_w = to_wide_null(title);
        let mut file_buf = vec![0u16; 32768];
        if let Some(def) = default_name {
            let def_w: Vec<u16> = def.encode_utf16().collect();
            let n = def_w.len().min(file_buf.len() - 1);
            file_buf[..n].copy_from_slice(&def_w[..n]);
        }

        let flags = if save {
            OFN_EXPLORER | OFN_PATHMUSTEXIST | OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR
        } else {
            OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR
        };

        let mut ofn = OpenFileNameW {
            l_struct_size: std::mem::size_of::<OpenFileNameW>() as DWORD,
            hwnd_owner: std::ptr::null_mut(),
            h_instance: std::ptr::null_mut(),
            lpstr_filter: filter_buf.as_ptr(),
            lpstr_custom_filter: std::ptr::null_mut(),
            n_max_cust_filter: 0,
            n_filter_index: 1,
            lpstr_file: file_buf.as_mut_ptr(),
            n_max_file: file_buf.len() as DWORD,
            lpstr_file_title: std::ptr::null_mut(),
            n_max_file_title: 0,
            lpstr_initial_dir: std::ptr::null(),
            lpstr_title: title_w.as_ptr(),
            flags,
            n_file_offset: 0,
            n_file_extension: 0,
            lpstr_def_ext: std::ptr::null(),
            l_cust_data: 0,
            lpfn_hook: std::ptr::null(),
            lp_template_name: std::ptr::null(),
            pv_reserved: std::ptr::null_mut(),
            dw_reserved: 0,
            flags_ex: 0,
        };

        let ok = unsafe {
            if save {
                GetSaveFileNameW(&raw mut ofn)
            } else {
                GetOpenFileNameW(&raw mut ofn)
            }
        };
        if ok == 0 {
            return None;
        }
        let end = file_buf.iter().position(|&c| c == 0).unwrap_or(0);
        if end == 0 {
            return None;
        }
        Some(PathBuf::from(String::from_utf16_lossy(&file_buf[..end])))
    }

    pub fn browse_folder(title: &str) -> Option<PathBuf> {
        let title_w = to_wide_null(title);
        let mut display_buf = vec![0u16; 260];
        let mut bi = BrowseInfoW {
            hwnd_owner: std::ptr::null_mut(),
            pidl_root: std::ptr::null(),
            psz_display_name: display_buf.as_mut_ptr(),
            lpsz_title: title_w.as_ptr(),
            ul_flags: BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE,
            lpfn: std::ptr::null(),
            l_param: 0,
            i_image: 0,
        };
        let pidl = unsafe { SHBrowseForFolderW(&raw mut bi) };
        if pidl.is_null() {
            return None;
        }
        let mut path_buf = vec![0u16; 32768];
        let ok = unsafe { SHGetPathFromIDListW(pidl, path_buf.as_mut_ptr()) };
        unsafe {
            CoTaskMemFree(pidl);
        }
        if ok == 0 {
            return None;
        }
        let end = path_buf.iter().position(|&c| c == 0).unwrap_or(0);
        if end == 0 {
            return None;
        }
        Some(PathBuf::from(String::from_utf16_lossy(&path_buf[..end])))
    }
}
