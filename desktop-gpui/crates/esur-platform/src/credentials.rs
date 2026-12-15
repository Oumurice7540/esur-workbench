//! Secure OS-native credential storage for API keys (Phase 4 Section 12).
//!
//! Uses Windows Credential Manager (`advapi32.dll`: `CredWriteW`, `CredReadW`, `CredDeleteW`, `CredFree`)
//! with `CRED_TYPE_GENERIC` + `CRED_PERSIST_LOCAL_MACHINE` (per-user encrypted vault, no admin required).
//! API keys are NEVER written in plaintext to settings files, logs, or screenshots.

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;

const CRED_TYPE_GENERIC: u32 = 1;
const CRED_PERSIST_LOCAL_MACHINE: u32 = 2;

#[repr(C)]
struct FileTime {
    dw_low_date_time: u32,
    dw_high_date_time: u32,
}

#[repr(C)]
struct CredentialW {
    flags: u32,
    cred_type: u32,
    target_name: *mut u16,
    comment: *mut u16,
    last_written: FileTime,
    credential_blob_size: u32,
    credential_blob: *mut u8,
    persist: u32,
    attribute_count: u32,
    attributes: *mut core::ffi::c_void,
    target_alias: *mut u16,
    user_name: *mut u16,
}

#[cfg(windows)]
#[link(name = "advapi32")]
unsafe extern "system" {
    fn CredWriteW(credential: *const CredentialW, flags: u32) -> i32;
    fn CredReadW(
        target_name: *const u16,
        cred_type: u32,
        flags: u32,
        credential: *mut *mut CredentialW,
    ) -> i32;
    fn CredDeleteW(target_name: *const u16, cred_type: u32, flags: u32) -> i32;
    fn CredFree(buffer: *mut core::ffi::c_void);
}

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

pub fn provider_credential_target(provider: &str) -> String {
    let safe: String = provider
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("ESUR-Workbench/ai-api-key/{safe}")
}

/// Stores an API secret securely in Windows Credential Manager (never plaintext on disk).
pub fn store_secret(target: &str, secret: &str) -> Result<(), String> {
    if target.trim().is_empty() {
        return Err("憑證目標名稱不可為空白。".into());
    }
    let trimmed = secret.trim();
    if trimmed.is_empty() {
        return delete_secret(target);
    }
    #[cfg(windows)]
    {
        let mut target_w = to_wide_null(target);
        let mut user_w = to_wide_null("ESUR-Workbench");
        let mut blob = trimmed.as_bytes().to_vec();
        let cred = CredentialW {
            flags: 0,
            cred_type: CRED_TYPE_GENERIC,
            target_name: target_w.as_mut_ptr(),
            comment: std::ptr::null_mut(),
            last_written: FileTime {
                dw_low_date_time: 0,
                dw_high_date_time: 0,
            },
            credential_blob_size: blob.len() as u32,
            credential_blob: blob.as_mut_ptr(),
            persist: CRED_PERSIST_LOCAL_MACHINE,
            attribute_count: 0,
            attributes: std::ptr::null_mut(),
            target_alias: std::ptr::null_mut(),
            user_name: user_w.as_mut_ptr(),
        };
        let ok = unsafe { CredWriteW(&cred, 0) };
        // Zeroize temporary secret buffer in memory
        blob.fill(0);
        if ok != 0 {
            Ok(())
        } else {
            Err(format!(
                "寫入 Windows 認證管理員失敗：{}",
                std::io::Error::last_os_error()
            ))
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (target, trimmed);
        Err("目前平台不支援 Windows 認證管理員。".into())
    }
}

/// Reads an API secret from Windows Credential Manager; returns `Ok(None)` if not stored.
pub fn load_secret(target: &str) -> Result<Option<String>, String> {
    #[cfg(windows)]
    {
        let target_w = to_wide_null(target);
        let mut ptr: *mut CredentialW = std::ptr::null_mut();
        let ok = unsafe { CredReadW(target_w.as_ptr(), CRED_TYPE_GENERIC, 0, &mut ptr) };
        if ok == 0 {
            let err = std::io::Error::last_os_error();
            // ERROR_NOT_FOUND = 1168
            if err.raw_os_error() == Some(1168) {
                return Ok(None);
            }
            return Err(format!("讀取 Windows 認證管理員失敗：{err}"));
        }
        if ptr.is_null() {
            return Ok(None);
        }
        let secret = unsafe {
            let cred = &*ptr;
            if cred.credential_blob.is_null() || cred.credential_blob_size == 0 {
                String::new()
            } else {
                let slice = std::slice::from_raw_parts(
                    cred.credential_blob,
                    cred.credential_blob_size as usize,
                );
                String::from_utf8_lossy(slice).into_owned()
            }
        };
        unsafe { CredFree(ptr.cast()) };
        if secret.is_empty() {
            Ok(None)
        } else {
            Ok(Some(secret))
        }
    }
    #[cfg(not(windows))]
    {
        let _ = target;
        Ok(None)
    }
}

/// Deletes an API secret from Windows Credential Manager (idempotent if already absent).
pub fn delete_secret(target: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        let target_w = to_wide_null(target);
        let ok = unsafe { CredDeleteW(target_w.as_ptr(), CRED_TYPE_GENERIC, 0) };
        if ok != 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(1168) {
            return Ok(());
        }
        Err(format!("刪除 Windows 認證管理員金鑰失敗：{err}"))
    }
    #[cfg(not(windows))]
    {
        let _ = target;
        Ok(())
    }
}

pub fn has_secret(target: &str) -> bool {
    load_secret(target).ok().flatten().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_credential_manager_roundtrip_and_cleanup() {
        let target = format!("ESUR-Workbench/unit-test-secret-{}", std::process::id());
        let _ = delete_secret(&target);
        assert_eq!(load_secret(&target).unwrap(), None);

        store_secret(&target, "sk-test-local-only-98765").unwrap();
        assert_eq!(
            load_secret(&target).unwrap().as_deref(),
            Some("sk-test-local-only-98765")
        );
        assert!(has_secret(&target));

        store_secret(&target, "sk-updated-0001").unwrap();
        assert_eq!(
            load_secret(&target).unwrap().as_deref(),
            Some("sk-updated-0001")
        );

        delete_secret(&target).unwrap();
        assert_eq!(load_secret(&target).unwrap(), None);
        assert!(!has_secret(&target));
    }
}
