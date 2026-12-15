//! Exact Electron Workbench Light & Dark Design Tokens (`desktop-electron/src/styles.css`).

use esur_core::ThemeMode;
use gpui::{Pixels, Rgba, rgb};
use std::sync::atomic::{AtomicU32, Ordering};

static UI_SCALE_BITS: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());

/// Updates the global UI zoom factor (clamped to `0.80..=1.50`).
#[inline]
pub fn set_ui_scale(scale: f32) {
    let clamped = if scale.is_finite() {
        scale.clamp(0.80, 1.50)
    } else {
        1.0
    };
    UI_SCALE_BITS.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Returns the active global UI zoom factor (`0.80..=1.50`).
#[inline]
pub fn ui_scale() -> f32 {
    f32::from_bits(UI_SCALE_BITS.load(Ordering::Relaxed))
}

/// Scaled UI pixels respecting `AppSettings::ui_zoom_percent` (80%–150%).
/// At 100% (`scale == 1.0`), returns `gpui::px(value)` identically.
#[inline]
pub fn spx(value: f32) -> Pixels {
    gpui::px(value * ui_scale())
}

pub const FONT_UI: &str = "Microsoft JhengHei UI";
pub const FONT_MONO: &str = "Cascadia Mono";

/// Spacing scale (pixels at 100% zoom)
pub mod space {
    pub const XS: f32 = 4.0;
    pub const SM: f32 = 8.0;
    pub const MD: f32 = 12.0;
    pub const LG: f32 = 16.0;
    pub const XL: f32 = 24.0;
    pub const XXL: f32 = 28.0;
}

/// Border radius scale
pub mod radius {
    pub const XS: f32 = 4.0;
    pub const SM: f32 = 6.0;
    pub const MD: f32 = 8.0;
    pub const LG: f32 = 10.0;
    pub const XL: f32 = 14.0;
    pub const PILL: f32 = 999.0;
}

/// Typography scale (pixels at 100% zoom)
pub mod text {
    pub const XS: f32 = 11.0;
    pub const SM: f32 = 12.0;
    pub const BASE: f32 = 13.0;
    pub const BODY: f32 = 14.5;
    pub const H3: f32 = 15.0;
    pub const H2: f32 = 17.0;
    pub const H1: f32 = 25.0;
    pub const HERO: f32 = 22.0;
}

#[derive(Clone, Copy, Debug)]
pub struct ThemeTokens {
    pub dark: bool,
    pub chrome: u32,
    pub surface: u32,
    pub subtle: u32,
    pub assistant_surface: u32,
    pub hover: u32,
    pub line: u32,
    pub line_soft: u32,
    pub ink: u32,
    pub muted: u32,
    pub brand: u32,
    pub brand_pale: u32,
    pub on_brand: u32,
    pub pressed: u32,
    pub teal: u32,
    pub warm: u32,
    pub warn_surface: u32,
    pub warn_border: u32,
    pub gold: u32,
    pub purple: u32,
    pub down_bar: u32,
    pub up_bar: u32,
    pub active_dot: u32,
    pub idle_dot: u32,
    pub user_bubble: u32,
    pub user_bubble_text: u32,
    pub scroll_thumb: u32,
}

impl ThemeTokens {
    pub const LIGHT: Self = Self {
        dark: false,
        chrome: 0xe9edf2,
        surface: 0xffffff,
        subtle: 0xf5f8f6,
        assistant_surface: 0xfdfefd,
        hover: 0xedf3f0,
        line: 0xdde5e1,
        line_soft: 0xedf0ee,
        ink: 0x202e2a,
        muted: 0x546560,
        brand: 0x25675c,
        brand_pale: 0xe8f2ee,
        on_brand: 0xffffff,
        pressed: 0x1b5148,
        teal: 0x15766b,
        warm: 0xad4e32,
        warn_surface: 0xfff4ee,
        warn_border: 0xe0b5a6,
        gold: 0xae6200,
        purple: 0x9072da,
        down_bar: 0x3b998b,
        up_bar: 0xd87a5f,
        active_dot: 0x26917d,
        idle_dot: 0xa4afbd,
        user_bubble: 0xdff2e6,
        user_bubble_text: 0x245443,
        scroll_thumb: 0xc2ccc8,
    };

    pub const DARK: Self = Self {
        dark: true,
        chrome: 0x202124,
        surface: 0x191919,
        subtle: 0x242424,
        assistant_surface: 0x1e1e1e,
        hover: 0x303030,
        line: 0x383838,
        line_soft: 0x2b2b2b,
        ink: 0xededed,
        muted: 0xb3b3b3,
        brand: 0x9abfff,
        brand_pale: 0x292f39,
        on_brand: 0x132441,
        pressed: 0xb8d2ff,
        teal: 0x9abfff,
        warm: 0xefaa92,
        warn_surface: 0x3b2923,
        warn_border: 0x7a483a,
        gold: 0xffbd53,
        purple: 0xb89ef2,
        down_bar: 0x7199d3,
        up_bar: 0xe0896f,
        active_dot: 0x9eb6d9,
        idle_dot: 0x7d8896,
        user_bubble: 0x23487a,
        user_bubble_text: 0xf0f6ff,
        scroll_thumb: 0x4b4f56,
    };

    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Dark => Self::DARK,
            ThemeMode::Light => Self::LIGHT,
            ThemeMode::System => {
                if system_prefers_dark() {
                    Self::DARK
                } else {
                    Self::LIGHT
                }
            }
        }
    }
}

#[cfg(windows)]
fn system_prefers_dark() -> bool {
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
    const HKEY_CURRENT_USER: isize = -2147483647isize;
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
fn system_prefers_dark() -> bool {
    false
}

#[derive(Clone, Copy, Debug)]
pub struct Theme {
    pub tokens: ThemeTokens,
    pub zoom: f32,
}

impl Theme {
    pub fn new(mode: ThemeMode, zoom_percent: u32) -> Self {
        Self {
            tokens: ThemeTokens::for_mode(mode),
            zoom: (zoom_percent.clamp(80, 150) as f32) / 100.0,
        }
    }

    #[inline]
    pub fn s(&self, v: f32) -> f32 {
        (v * self.zoom).round()
    }

    #[inline]
    pub fn c(hex: u32) -> Rgba {
        rgb(hex)
    }
}

#[inline]
pub fn c(hex: u32) -> Rgba {
    rgb(hex)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_scale_clamps_and_scales_spx() {
        set_ui_scale(1.0);
        assert_eq!(ui_scale(), 1.0);
        assert_eq!(f32::from(spx(20.0)), 20.0);

        set_ui_scale(1.3);
        assert!((ui_scale() - 1.3).abs() < 1e-5);
        assert!((f32::from(spx(20.0)) - 26.0).abs() < 1e-4);

        set_ui_scale(0.5);
        assert!((ui_scale() - 0.80).abs() < 1e-5);

        set_ui_scale(2.5);
        assert!((ui_scale() - 1.50).abs() < 1e-5);

        set_ui_scale(f32::NAN);
        assert_eq!(ui_scale(), 1.0);
    }
}
