//! Native Windows WinHTTP (`winhttp.dll`) HTTP/HTTPS + SSE Streaming client (Phase 4 Section 12).
//!
//! Zero external crates required — keeps `Cargo.lock` 100% locked/offline!
//! Features:
//! - Strict offline & loopback security enforcement (blocks external hosts when offline or cloud_allowed=false).
//! - GET/POST over HTTP & HTTPS with Bearer auth headers.
//! - True incremental Server-Sent Events (`text/event-stream`) streaming + standard JSON fallback.
//! - Bounded retry on transient 429/502/503/504 errors.
//! - Real-time user cancellation (`Arc<AtomicBool>`) + configurable connect/send/receive timeouts.
//! - Mid-stream abrupt disconnect detection.

use std::ffi::{OsStr, c_void};
use std::os::windows::ffi::OsStrExt;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

type HInternet = *mut c_void;

const WINHTTP_ACCESS_TYPE_DEFAULT_PROXY: u32 = 0;
const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;
const WINHTTP_ADDREQ_FLAG_ADD: u32 = 0x2000_0000;
const WINHTTP_ADDREQ_FLAG_REPLACE: u32 = 0x8000_0000;
const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
const WINHTTP_QUERY_CONTENT_TYPE: u32 = 1;
const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;
const WINHTTP_OPTION_RECEIVE_TIMEOUT: u32 = 6;
const WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT: u32 = 7;

#[cfg(windows)]
#[link(name = "winhttp")]
unsafe extern "system" {
    fn WinHttpOpen(
        user_agent: *const u16,
        access_type: u32,
        proxy: *const u16,
        proxy_bypass: *const u16,
        flags: u32,
    ) -> HInternet;
    fn WinHttpSetTimeouts(
        handle: HInternet,
        resolve_ms: i32,
        connect_ms: i32,
        send_ms: i32,
        receive_ms: i32,
    ) -> i32;
    fn WinHttpSetOption(
        handle: HInternet,
        option: u32,
        buffer: *const c_void,
        buffer_len: u32,
    ) -> i32;
    fn WinHttpConnect(
        session: HInternet,
        server_name: *const u16,
        server_port: u16,
        reserved: u32,
    ) -> HInternet;
    fn WinHttpOpenRequest(
        connect: HInternet,
        verb: *const u16,
        object_name: *const u16,
        version: *const u16,
        referrer: *const u16,
        accept_types: *const *const u16,
        flags: u32,
    ) -> HInternet;
    fn WinHttpAddRequestHeaders(
        request: HInternet,
        headers: *const u16,
        headers_len: u32,
        modifiers: u32,
    ) -> i32;
    fn WinHttpSendRequest(
        request: HInternet,
        headers: *const u16,
        headers_len: u32,
        optional: *const c_void,
        optional_len: u32,
        total_len: u32,
        context: usize,
    ) -> i32;
    fn WinHttpReceiveResponse(request: HInternet, reserved: *mut c_void) -> i32;
    fn WinHttpQueryHeaders(
        request: HInternet,
        info_level: u32,
        name: *const u16,
        buffer: *mut c_void,
        buffer_len: *mut u32,
        index: *mut u32,
    ) -> i32;
    fn WinHttpQueryDataAvailable(request: HInternet, bytes_available: *mut u32) -> i32;
    fn WinHttpReadData(
        request: HInternet,
        buffer: *mut c_void,
        bytes_to_read: u32,
        bytes_read: *mut u32,
    ) -> i32;
    fn WinHttpCloseHandle(handle: HInternet) -> i32;
}

struct WinHttpGuard(HInternet);
impl Drop for WinHttpGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if !self.0.is_null() {
            unsafe {
                WinHttpCloseHandle(self.0);
            }
        }
    }
}

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedUrl {
    pub https: bool,
    pub host: String,
    pub port: u16,
    pub path: String,
}

impl ParsedUrl {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let (https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
            (true, r)
        } else if let Some(r) = trimmed.strip_prefix("http://") {
            (false, r)
        } else {
            return Err("端點網址必須以 http:// 或 https:// 開頭。".into());
        };
        let (authority, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
            None => (rest, "/".to_owned()),
        };
        if authority.is_empty() {
            return Err("端點網址缺少主機名稱。".into());
        }
        let (host, port) = if let Some(bracket_end) = authority.find(']') {
            let h = authority[..=bracket_end].to_owned();
            let p = authority[bracket_end + 1..]
                .strip_prefix(':')
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(if https { 443 } else { 80 });
            (h, p)
        } else if let Some((h, p_str)) = authority.rsplit_once(':') {
            let p = p_str
                .parse::<u16>()
                .map_err(|_| format!("無效連接埠：{p_str}"))?;
            (h.to_owned(), p)
        } else {
            (authority.to_owned(), if https { 443 } else { 80 })
        };
        if host.is_empty() {
            return Err("端點主機名稱不可為空白。".into());
        }
        Ok(Self {
            https,
            host,
            port,
            path,
        })
    }

    pub fn is_loopback(&self) -> bool {
        let h = self.host.to_ascii_lowercase();
        h == "127.0.0.1" || h == "localhost" || h == "[::1]" || h == "::1"
    }
}

#[derive(Clone, Debug)]
pub struct HttpRequestSpec {
    pub method: String,
    pub url: String,
    pub bearer_token: Option<String>,
    pub body: Option<String>,
    pub timeout_ms: u32,
    pub max_retries: u32,
    pub offline_mode: bool,
    pub cloud_allowed: bool,
}

#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status_code: u16,
    pub content_type: String,
    pub body: String,
    pub was_sse: bool,
    pub sse_events: Vec<String>,
    pub saw_done: bool,
    pub truncated_stream: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpError {
    PolicyBlocked(String),
    InvalidUrl(String),
    Cancelled,
    Timeout(String),
    HttpStatus {
        status: u16,
        body: String,
    },
    StreamInterrupted {
        partial_events: usize,
        detail: String,
    },
    Transport(String),
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PolicyBlocked(m) => write!(f, "連線已依安全原則攔截：{m}"),
            Self::InvalidUrl(m) => write!(f, "網址格式無效：{m}"),
            Self::Cancelled => write!(f, "使用者已中止連線請求。"),
            Self::Timeout(m) => write!(f, "連線逾時：{m}"),
            Self::HttpStatus { status, body } => {
                let preview: String = body.chars().take(180).collect();
                write!(f, "伺服器回應 HTTP {status}：{preview}")
            }
            Self::StreamInterrupted {
                partial_events,
                detail,
            } => write!(f, "串流連線於第 {partial_events} 段事件後中斷：{detail}"),
            Self::Transport(m) => write!(f, "網路傳輸失敗：{m}"),
        }
    }
}

pub fn enforce_network_policy(
    url: &ParsedUrl,
    offline_mode: bool,
    cloud_allowed: bool,
) -> Result<(), HttpError> {
    if url.is_loopback() {
        return Ok(());
    }
    if offline_mode {
        return Err(HttpError::PolicyBlocked(format!(
            "目前為嚴格本機離線模式，禁止連線至外部主機 {}（僅允許 127.0.0.1 / localhost）。",
            url.host
        )));
    }
    if !cloud_allowed {
        return Err(HttpError::PolicyBlocked(format!(
            "尚未開啟允許外部 API 連線，已阻擋送往 {} 的請求。",
            url.host
        )));
    }
    Ok(())
}

/// Executes an HTTP/HTTPS request with bounded transient retry, timeout, cancellation, and
/// live SSE `data:` event callbacks.
pub fn execute_http_stream<F>(
    spec: &HttpRequestSpec,
    cancel: &Arc<AtomicBool>,
    mut on_sse_data: F,
) -> Result<HttpResponse, HttpError>
where
    F: FnMut(&str),
{
    let parsed = ParsedUrl::parse(&spec.url).map_err(HttpError::InvalidUrl)?;
    enforce_network_policy(&parsed, spec.offline_mode, spec.cloud_allowed)?;

    let attempts = spec.max_retries.saturating_add(1);
    let mut last_err = HttpError::Transport("未知連線錯誤".into());

    for attempt in 0..attempts {
        if cancel.load(Ordering::SeqCst) {
            return Err(HttpError::Cancelled);
        }
        match execute_once(&parsed, spec, cancel, &mut on_sse_data) {
            Ok(resp) => {
                if matches!(resp.status_code, 429 | 502 | 503 | 504) && attempt + 1 < attempts {
                    last_err = HttpError::HttpStatus {
                        status: resp.status_code,
                        body: resp.body,
                    };
                    let backoff_ms = 150u64 * (1u64 << attempt.min(3));
                    std::thread::sleep(Duration::from_millis(backoff_ms));
                    continue;
                }
                if resp.status_code >= 400 {
                    return Err(HttpError::HttpStatus {
                        status: resp.status_code,
                        body: resp.body,
                    });
                }
                return Ok(resp);
            }
            Err(HttpError::Cancelled) => return Err(HttpError::Cancelled),
            Err(e) => {
                let retryable = matches!(e, HttpError::Transport(_) | HttpError::Timeout(_));
                last_err = e;
                if retryable && attempt + 1 < attempts {
                    let backoff_ms = 150u64 * (1u64 << attempt.min(3));
                    std::thread::sleep(Duration::from_millis(backoff_ms));
                    continue;
                }
                return Err(last_err);
            }
        }
    }
    Err(last_err)
}

#[cfg(windows)]
fn execute_once<F>(
    parsed: &ParsedUrl,
    spec: &HttpRequestSpec,
    cancel: &Arc<AtomicBool>,
    on_sse_data: &mut F,
) -> Result<HttpResponse, HttpError>
where
    F: FnMut(&str),
{
    let ua = to_wide_null("ESUR-Workbench-GPUI/0.4.0-rc1");
    let session = unsafe {
        WinHttpOpen(
            ua.as_ptr(),
            WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
    };
    if session.is_null() {
        return Err(HttpError::Transport(format!(
            "WinHttpOpen 失敗：{}",
            std::io::Error::last_os_error()
        )));
    }
    let _s_guard = WinHttpGuard(session);

    let t_ms = spec.timeout_ms.clamp(200, 120_000) as i32;
    unsafe {
        WinHttpSetTimeouts(session, t_ms, t_ms, t_ms, t_ms);
    }

    let host_w = to_wide_null(&parsed.host);
    let conn = unsafe { WinHttpConnect(session, host_w.as_ptr(), parsed.port, 0) };
    if conn.is_null() {
        return Err(HttpError::Transport(format!(
            "WinHttpConnect 失敗：{}",
            std::io::Error::last_os_error()
        )));
    }
    let _c_guard = WinHttpGuard(conn);

    let verb_w = to_wide_null(&spec.method);
    let path_w = to_wide_null(&parsed.path);
    let flags = if parsed.https { WINHTTP_FLAG_SECURE } else { 0 };
    let req = unsafe {
        WinHttpOpenRequest(
            conn,
            verb_w.as_ptr(),
            path_w.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            flags,
        )
    };
    if req.is_null() {
        return Err(HttpError::Transport(format!(
            "WinHttpOpenRequest 失敗：{}",
            std::io::Error::last_os_error()
        )));
    }
    // Synchronized single-close handle slot so a watchdog thread can cancel a blocked
    // WinHttpReceiveResponse/WinHttpReadData cleanly on user cancel OR exact timeout deadline!
    let req_slot = Arc::new(Mutex::new(Some(req as usize)));
    struct SlotGuard(Arc<Mutex<Option<usize>>>);
    impl Drop for SlotGuard {
        fn drop(&mut self) {
            if let Ok(mut g) = self.0.lock()
                && let Some(raw) = g.take()
            {
                unsafe {
                    WinHttpCloseHandle(raw as HInternet);
                }
            }
        }
    }
    let _r_guard = SlotGuard(req_slot.clone());

    let done_flag = Arc::new(AtomicBool::new(false));
    let timed_out_flag = Arc::new(AtomicBool::new(false));
    let deadline =
        Instant::now() + Duration::from_millis(spec.timeout_ms.clamp(200, 120_000) as u64);
    let wd_done = done_flag.clone();
    let wd_cancel = cancel.clone();
    let wd_timeout = timed_out_flag.clone();
    let wd_slot = req_slot.clone();
    let watchdog = std::thread::spawn(move || {
        while !wd_done.load(Ordering::SeqCst) {
            if wd_cancel.load(Ordering::SeqCst) {
                if let Ok(mut g) = wd_slot.lock()
                    && let Some(raw) = g.take()
                {
                    unsafe {
                        WinHttpCloseHandle(raw as HInternet);
                    }
                }
                break;
            }
            if Instant::now() >= deadline {
                wd_timeout.store(true, Ordering::SeqCst);
                if let Ok(mut g) = wd_slot.lock()
                    && let Some(raw) = g.take()
                {
                    unsafe {
                        WinHttpCloseHandle(raw as HInternet);
                    }
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    });
    struct WatchdogJoin {
        done: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }
    impl Drop for WatchdogJoin {
        fn drop(&mut self) {
            self.done.store(true, Ordering::SeqCst);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
    let _wd_guard = WatchdogJoin {
        done: done_flag,
        handle: Some(watchdog),
    };

    let t_u32 = t_ms as u32;
    unsafe {
        WinHttpSetTimeouts(req, t_ms, t_ms, t_ms, t_ms);
        WinHttpSetOption(
            req,
            WINHTTP_OPTION_RECEIVE_TIMEOUT,
            (&t_u32 as *const u32).cast(),
            std::mem::size_of::<u32>() as u32,
        );
        WinHttpSetOption(
            req,
            WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT,
            (&t_u32 as *const u32).cast(),
            std::mem::size_of::<u32>() as u32,
        );
    }

    let mut hdrs = String::from("Accept: text/event-stream, application/json\r\n");
    if spec.body.is_some() {
        hdrs.push_str("Content-Type: application/json; charset=utf-8\r\n");
    }
    if let Some(tok) = &spec.bearer_token
        && !tok.trim().is_empty()
    {
        hdrs.push_str(&format!("Authorization: Bearer {}\r\n", tok.trim()));
    }
    let hdrs_w = to_wide_null(&hdrs);
    unsafe {
        WinHttpAddRequestHeaders(
            req,
            hdrs_w.as_ptr(),
            u32::MAX,
            WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE,
        );
    }

    if cancel.load(Ordering::SeqCst) {
        return Err(HttpError::Cancelled);
    }

    let body_bytes = spec.body.as_deref().unwrap_or("").as_bytes();
    let sent = unsafe {
        WinHttpSendRequest(
            req,
            std::ptr::null(),
            0,
            if body_bytes.is_empty() {
                std::ptr::null()
            } else {
                body_bytes.as_ptr().cast()
            },
            body_bytes.len() as u32,
            body_bytes.len() as u32,
            0,
        )
    };
    if sent == 0 {
        if cancel.load(Ordering::SeqCst) {
            return Err(HttpError::Cancelled);
        }
        if timed_out_flag.load(Ordering::SeqCst) {
            return Err(HttpError::Timeout(format!(
                "傳送請求超過 {} ms 逾時",
                spec.timeout_ms
            )));
        }
        return Err(classify_winhttp_error(std::io::Error::last_os_error()));
    }

    if cancel.load(Ordering::SeqCst) {
        return Err(HttpError::Cancelled);
    }

    let recvd = unsafe { WinHttpReceiveResponse(req, std::ptr::null_mut()) };
    if recvd == 0 {
        if cancel.load(Ordering::SeqCst) {
            return Err(HttpError::Cancelled);
        }
        if timed_out_flag.load(Ordering::SeqCst) {
            return Err(HttpError::Timeout(format!(
                "超過 {} ms 仍未收到回應",
                spec.timeout_ms
            )));
        }
        return Err(classify_winhttp_error(std::io::Error::last_os_error()));
    }

    let mut status_code: u32 = 0;
    let mut status_len = std::mem::size_of::<u32>() as u32;
    let mut idx: u32 = 0;
    unsafe {
        WinHttpQueryHeaders(
            req,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            std::ptr::null(),
            (&mut status_code as *mut u32).cast(),
            &mut status_len,
            &mut idx,
        );
    }

    let mut ct_buf = vec![0u16; 256];
    let mut ct_bytes = (ct_buf.len() * 2) as u32;
    let mut ct_idx: u32 = 0;
    let ct_ok = unsafe {
        WinHttpQueryHeaders(
            req,
            WINHTTP_QUERY_CONTENT_TYPE,
            std::ptr::null(),
            ct_buf.as_mut_ptr().cast(),
            &mut ct_bytes,
            &mut ct_idx,
        )
    };
    let content_type = if ct_ok != 0 && ct_bytes > 0 {
        let len_u16 = (ct_bytes as usize / 2).min(ct_buf.len());
        String::from_utf16_lossy(&ct_buf[..len_u16])
            .trim_end_matches('\0')
            .to_owned()
    } else {
        String::new()
    };

    let was_sse = content_type
        .to_ascii_lowercase()
        .contains("text/event-stream");
    let mut full_body = Vec::new();
    let mut sse_buf = String::new();
    let mut sse_events = Vec::new();
    let mut saw_done = false;
    let mut read_error: Option<std::io::Error> = None;

    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(HttpError::Cancelled);
        }
        let mut avail: u32 = 0;
        let q_ok = unsafe { WinHttpQueryDataAvailable(req, &mut avail) };
        if q_ok == 0 {
            read_error = Some(std::io::Error::last_os_error());
            break;
        }
        if avail == 0 {
            break;
        }
        let to_read = avail.min(16_384);
        let mut chunk = vec![0u8; to_read as usize];
        let mut read_n: u32 = 0;
        let r_ok = unsafe { WinHttpReadData(req, chunk.as_mut_ptr().cast(), to_read, &mut read_n) };
        if r_ok == 0 {
            read_error = Some(std::io::Error::last_os_error());
            break;
        }
        if read_n == 0 {
            break;
        }
        chunk.truncate(read_n as usize);
        full_body.extend_from_slice(&chunk);

        if was_sse {
            sse_buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = sse_buf.find('\n') {
                let line = sse_buf[..nl].trim_end_matches('\r').to_owned();
                sse_buf.drain(..=nl);
                if let Some(payload) = line.strip_prefix("data:") {
                    let data = payload.trim();
                    if data == "[DONE]" {
                        saw_done = true;
                    } else if !data.is_empty() {
                        sse_events.push(data.to_owned());
                        on_sse_data(data);
                    }
                }
            }
        }
    }

    if let Some(err) = read_error {
        if cancel.load(Ordering::SeqCst) {
            return Err(HttpError::Cancelled);
        }
        if timed_out_flag.load(Ordering::SeqCst) {
            return Err(HttpError::Timeout(format!(
                "串流讀取超過 {} ms 逾時",
                spec.timeout_ms
            )));
        }
        if was_sse && saw_done {
            // Cleanly received `data: [DONE]` before server closed/reset socket
        } else if was_sse && !saw_done {
            return Err(HttpError::StreamInterrupted {
                partial_events: sse_events.len(),
                detail: err.to_string(),
            });
        } else {
            return Err(classify_winhttp_error(err));
        }
    }

    if was_sse && !sse_buf.trim().is_empty() {
        let line = sse_buf.trim();
        if let Some(payload) = line.strip_prefix("data:") {
            let data = payload.trim();
            if data == "[DONE]" {
                saw_done = true;
            } else if !data.is_empty() {
                sse_events.push(data.to_owned());
                on_sse_data(data);
            }
        }
    }

    if timed_out_flag.load(Ordering::SeqCst) {
        return Err(HttpError::Timeout(format!(
            "請求總耗時超過 {} ms 逾時",
            spec.timeout_ms
        )));
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(HttpError::Cancelled);
    }

    let truncated_stream = was_sse && status_code < 400 && !saw_done;
    if truncated_stream {
        return Err(HttpError::StreamInterrupted {
            partial_events: sse_events.len(),
            detail: "伺服器未送出 data: [DONE] 即關閉串流連線。".into(),
        });
    }

    Ok(HttpResponse {
        status_code: status_code as u16,
        content_type,
        body: String::from_utf8_lossy(&full_body).into_owned(),
        was_sse,
        sse_events,
        saw_done,
        truncated_stream,
    })
}

fn classify_winhttp_error(err: std::io::Error) -> HttpError {
    // ERROR_WINHTTP_TIMEOUT = 12002
    if err.raw_os_error() == Some(12002) {
        HttpError::Timeout(err.to_string())
    } else {
        HttpError::Transport(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;

    fn spawn_mock_server<H>(handler: H) -> (String, std::thread::JoinHandle<()>)
    where
        H: Fn(std::net::TcpStream) + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                handler(stream);
            }
        });
        (format!("http://127.0.0.1:{}", addr.port()), handle)
    }

    fn drain_request(stream: &mut std::net::TcpStream) {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let mut content_len: Option<usize> = None;
        let mut header_end: Option<usize> = None;
        for _ in 0..8 {
            match stream.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    raw.extend_from_slice(&buf[..n]);
                    if header_end.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let hdr_txt = String::from_utf8_lossy(&raw[..pos]);
                        for line in hdr_txt.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse::<usize>().ok();
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        let need = content_len.unwrap_or(0);
                        if raw.len() >= he + need {
                            break;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn offline_policy_blocks_external_hosts_but_allows_loopback() {
        let ext = ParsedUrl::parse("https://api.openai.com/v1/chat/completions").unwrap();
        assert!(enforce_network_policy(&ext, true, false).is_err());
        assert!(enforce_network_policy(&ext, false, false).is_err());
        assert!(enforce_network_policy(&ext, false, true).is_ok());

        let local = ParsedUrl::parse("http://127.0.0.1:11434/v1/models").unwrap();
        assert!(enforce_network_policy(&local, true, false).is_ok());
    }

    #[test]
    fn mock_server_sse_streaming_receives_all_deltas_and_done() {
        let (base, h) = spawn_mock_server(|mut s| {
            drain_request(&mut s);
            let hdr =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            let _ = s.write_all(hdr.as_bytes());
            for tok in ["你好", "，這是", "串流回應"] {
                let ev =
                    format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{tok}\"}}}}]}}\n\n");
                let _ = s.write_all(ev.as_bytes());
                let _ = s.flush();
                std::thread::sleep(Duration::from_millis(15));
            }
            let _ = s.write_all(b"data: [DONE]\n\n");
            let _ = s.flush();
        });

        let cancel = Arc::new(AtomicBool::new(false));
        let mut received = Vec::new();
        let resp = execute_http_stream(
            &HttpRequestSpec {
                method: "POST".into(),
                url: format!("{base}/v1/chat/completions"),
                bearer_token: Some("test-local-token".into()),
                body: Some(r#"{"stream":true}"#.into()),
                timeout_ms: 5000,
                max_retries: 0,
                offline_mode: true,
                cloud_allowed: false,
            },
            &cancel,
            |ev| received.push(ev.to_owned()),
        )
        .expect("SSE stream succeeds");

        h.join().unwrap();
        assert!(resp.was_sse);
        assert!(resp.saw_done);
        assert_eq!(received.len(), 3);
        assert!(received[0].contains("你好"));
        assert!(received[2].contains("串流回應"));
    }

    #[test]
    fn mock_server_json_response_and_retry_on_503() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_c = hits.clone();
        let h = std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut s, _)) = listener.accept() {
                    drain_request(&mut s);
                    let n = hits_c.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        let _ = s.write_all(
                            b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 18\r\nConnection: close\r\n\r\n{\"error\":\"busy\"}  ",
                        );
                    } else {
                        let body = r#"{"choices":[{"message":{"content":"JSON OK"}}]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = s.write_all(resp.as_bytes());
                    }
                    let _ = s.flush();
                }
            }
        });

        let cancel = Arc::new(AtomicBool::new(false));
        let resp = execute_http_stream(
            &HttpRequestSpec {
                method: "POST".into(),
                url: format!("http://127.0.0.1:{}/v1/chat/completions", addr.port()),
                bearer_token: None,
                body: Some(r#"{"stream":false}"#.into()),
                timeout_ms: 5000,
                max_retries: 2,
                offline_mode: true,
                cloud_allowed: false,
            },
            &cancel,
            |_| {},
        )
        .expect("retry succeeds on 2nd attempt");

        h.join().unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        assert_eq!(resp.status_code, 200);
        assert!(!resp.was_sse);
        assert!(resp.body.contains("JSON OK"));
    }

    #[test]
    fn mock_server_timeout_cancel_and_abrupt_disconnect() {
        // 1. Abrupt mid-stream disconnect (no data: [DONE])
        let (base_drop, h_drop) = spawn_mock_server(|mut s| {
            drain_request(&mut s);
            let _ = s.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
            );
            let _ = s.flush();
            // Intentionally drop socket WITHOUT [DONE]
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let drop_err = execute_http_stream(
            &HttpRequestSpec {
                method: "POST".into(),
                url: format!("{base_drop}/v1/chat/completions"),
                bearer_token: None,
                body: Some("{}".into()),
                timeout_ms: 3000,
                max_retries: 0,
                offline_mode: true,
                cloud_allowed: false,
            },
            &cancel,
            |_| {},
        )
        .unwrap_err();
        h_drop.join().unwrap();
        assert!(matches!(
            drop_err,
            HttpError::StreamInterrupted {
                partial_events: 1,
                ..
            }
        ));

        // 2. Mid-stream user cancel
        let (base_c, h_c) = spawn_mock_server(|mut s| {
            drain_request(&mut s);
            let _ = s.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            );
            for i in 0..8 {
                let ev = format!("data: {{\"idx\":{i}}}\n\n");
                if s.write_all(ev.as_bytes()).is_err() {
                    break;
                }
                let _ = s.flush();
                std::thread::sleep(Duration::from_millis(30));
            }
        });
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cf_cb = cancel_flag.clone();
        let cancel_err = execute_http_stream(
            &HttpRequestSpec {
                method: "POST".into(),
                url: format!("{base_c}/v1/chat/completions"),
                bearer_token: None,
                body: Some("{}".into()),
                timeout_ms: 4000,
                max_retries: 0,
                offline_mode: true,
                cloud_allowed: false,
            },
            &cancel_flag,
            move |_| {
                cf_cb.store(true, Ordering::SeqCst);
            },
        )
        .unwrap_err();
        h_c.join().unwrap();
        assert_eq!(cancel_err, HttpError::Cancelled);

        // 3. Timeout (server stalls > 2s while receive timeout is 300ms)
        let (base_t, h_t) = spawn_mock_server(|mut s| {
            drain_request(&mut s);
            std::thread::sleep(Duration::from_millis(2200));
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        });
        let timeout_err = execute_http_stream(
            &HttpRequestSpec {
                method: "GET".into(),
                url: format!("{base_t}/v1/models"),
                bearer_token: None,
                body: None,
                timeout_ms: 300,
                max_retries: 0,
                offline_mode: true,
                cloud_allowed: false,
            },
            &Arc::new(AtomicBool::new(false)),
            |_| {},
        )
        .unwrap_err();
        h_t.join().unwrap();
        assert!(matches!(timeout_err, HttpError::Timeout(_)));
    }
}
