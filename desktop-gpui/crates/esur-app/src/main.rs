#![windows_subsystem = "windows"]

mod actions;
mod chrome;
mod shutdown;
mod state;
mod views;

use esur_ui::EsurAssets;
use gpui::{App, Bounds, TitlebarOptions, WindowBounds, WindowOptions, prelude::*, px, size};

fn window_size_from_env() -> (f32, f32) {
    let w = std::env::var("ESUR_GPUI_WIDTH")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| (880.0..=3840.0).contains(v))
        .unwrap_or(1366.0);
    let h = std::env::var("ESUR_GPUI_HEIGHT")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| (600.0..=2160.0).contains(v))
        .unwrap_or(768.0);
    (w, h)
}

// GPUI's DWM backdrop requires Windows 11 22H2 or later.
fn mica_supported() -> bool {
    #[cfg(windows)]
    {
        static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            #[link(name = "ntdll")]
            unsafe extern "system" {
                fn RtlGetNtVersionNumbers(major: *mut u32, minor: *mut u32, build: *mut u32);
            }
            let (mut major, mut minor, mut build) = (0, 0, 0);
            // SAFETY: all output pointers are valid for the entire call.
            unsafe { RtlGetNtVersionNumbers(&mut major, &mut minor, &mut build) };
            (build & 0xffff) >= 22621
        })
    }
    #[cfg(not(windows))]
    false
}

// GPUI follows Windows by default, but the workbench may override the system theme.
#[cfg(windows)]
fn sync_mica_theme(window: &gpui::Window, dark: bool) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    #[link(name = "dwmapi.dll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn DwmSetWindowAttribute(hwnd: isize, attr: u32, value: *const i32, size: u32) -> i32;
    }
    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    if let Ok(handle) = HasWindowHandle::window_handle(window)
        && let RawWindowHandle::Win32(win) = handle.as_raw()
    {
        let value = i32::from(dark);
        // SAFETY: the borrowed window and BOOL remain valid for this synchronous call.
        unsafe {
            DwmSetWindowAttribute(
                win.hwnd.get(),
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                &value,
                std::mem::size_of_val(&value) as u32,
            );
        }
    }
}

fn main() {
    gpui_platform::application()
        .with_assets(EsurAssets)
        .run(|cx: &mut App| {
            let (w, h) = window_size_from_env();
            let bounds = Bounds::centered(None, size(px(w), px(h)), cx);

            cx.on_window_closed(|cx, _| {
                // Post-close final guarantee: zero orphan Python workers or unmanaged child jobs.
                // (Reached ONLY after `on_window_should_close` approved closing!)
                esur_platform::job::terminate_all_jobs();
                if cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();

            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    window_min_size: Some(size(px(880.0), px(620.0))),
                    window_background: if mica_supported() {
                        gpui::WindowBackgroundAppearance::MicaBackdrop
                    } else {
                        gpui::WindowBackgroundAppearance::Opaque
                    },
                    titlebar: Some(TitlebarOptions {
                        appears_transparent: cfg!(windows),
                        title: Some("ESUR".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                |window, cx| {
                    let app_entity = cx.new(|cx| state::WorkbenchApp::new(window, cx));
                    let app_for_close = app_entity.clone();
                    // P0-2: Intercept WM_CLOSE / X button / Alt+F4 BEFORE window destruction!
                    window.on_window_should_close(cx, move |window, cx| {
                        app_for_close
                            .update(cx, |app, cx| app.handle_window_should_close(window, cx))
                    });
                    app_entity
                },
            )
            .detach_and_log_err(cx);
            cx.activate(true);
        });
}
