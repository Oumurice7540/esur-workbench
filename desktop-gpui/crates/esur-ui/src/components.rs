//! Complete ESUR GPUI Design System primitives matching Electron Workbench:
//! Button, IconButton, Badge, Dropdown, Checkbox, Radio, Toggle, Slider, Tabs, Tooltip,
//! ProgressBar, EmptyState, LoadingState, ErrorState, TreeView, FilePickerTrigger, ShortcutKey.

use crate::{
    icons::{Icon, icon_svg},
    theme::{ThemeTokens, c, radius, spx as px},
};
use gpui::{
    AnyElement, Div, ElementId, FontWeight, ParentElement, SharedString, Stateful, Styled, div,
    prelude::*,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonVariant {
    Primary,
    Secondary,
    Ghost,
    Danger,
}

pub fn button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    icon: Option<Icon>,
    variant: ButtonVariant,
    disabled: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    let (bg, fg, border, hover_bg) = match variant {
        ButtonVariant::Primary => (t.brand, t.on_brand, t.brand, t.pressed),
        ButtonVariant::Secondary => (t.surface, t.ink, t.line, t.hover),
        ButtonVariant::Ghost => (t.chrome, t.ink, t.chrome, t.hover),
        ButtonVariant::Danger => (t.warn_surface, t.warm, t.warn_border, t.warn_surface),
    };

    let mut el = div()
        .id(id)
        .tab_stop(!disabled)
        .min_h(px(35.0))
        .px(px(12.0))
        .py(px(6.0))
        .rounded(px(radius::SM))
        .flex()
        .items_center()
        .justify_center()
        .gap(px(7.0))
        .border_1()
        .border_color(c(border))
        .bg(c(bg))
        .text_size(px(13.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(c(if disabled { t.muted } else { fg }));

    if disabled {
        el = el.opacity(0.55);
    } else {
        el = el.cursor_pointer().hover(move |s| s.bg(c(hover_bg)));
    }
    if let Some(ic) = icon {
        el = el.child(icon_svg(ic, 14.5, c(if disabled { t.muted } else { fg })));
    }
    el.child(label.into())
}

pub fn icon_button(
    id: impl Into<ElementId>,
    icon: Icon,
    active: bool,
    disabled: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    let bg = if active { t.brand_pale } else { t.surface };
    let fg = if active { t.brand } else { t.ink };
    let mut el = div()
        .id(id)
        .tab_stop(!disabled)
        .w(px(32.0))
        .h(px(32.0))
        .rounded(px(radius::SM))
        .flex()
        .items_center()
        .justify_center()
        .border_1()
        .border_color(c(if active { t.brand } else { t.line }))
        .bg(c(bg));
    if disabled {
        el = el.opacity(0.5);
    } else {
        el = el.cursor_pointer().hover(move |s| s.bg(c(t.hover)));
    }
    el.child(icon_svg(icon, 15.0, c(if disabled { t.muted } else { fg })))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadgeTone {
    Neutral,
    Brand,
    Teal,
    Warm,
    Gold,
    Purple,
}

pub fn badge(label: impl Into<SharedString>, tone: BadgeTone, t: ThemeTokens) -> Div {
    let (bg, fg, border) = match tone {
        BadgeTone::Neutral => (t.subtle, t.muted, t.line),
        BadgeTone::Brand => (t.brand_pale, t.brand, t.brand),
        BadgeTone::Teal => (t.brand_pale, t.teal, t.teal),
        BadgeTone::Warm => (t.warn_surface, t.warm, t.warn_border),
        BadgeTone::Gold => (t.warn_surface, t.gold, t.warn_border),
        BadgeTone::Purple => (t.subtle, t.purple, t.line),
    };
    div()
        .px(px(8.0))
        .py(px(2.0))
        .rounded(px(radius::PILL))
        .bg(c(bg))
        .border_1()
        .border_color(c(border))
        .text_size(px(11.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(c(fg))
        .child(label.into())
}

pub fn checkbox(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    checked: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    div()
        .id(id)
        .tab_stop(true)
        .cursor_pointer()
        .flex()
        .items_center()
        .gap(px(8.0))
        .text_size(px(13.0))
        .text_color(c(t.ink))
        .child(
            div()
                .w(px(16.0))
                .h(px(16.0))
                .rounded(px(4.0))
                .border_1()
                .border_color(c(if checked { t.brand } else { t.line }))
                .bg(c(if checked { t.brand } else { t.surface }))
                .flex()
                .items_center()
                .justify_center()
                .when(checked, |el| {
                    el.child(icon_svg(Icon::Check, 11.5, c(t.on_brand)))
                }),
        )
        .child(label.into())
}

pub fn radio_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    selected: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    div()
        .id(id)
        .tab_stop(true)
        .cursor_pointer()
        .flex()
        .items_center()
        .gap(px(8.0))
        .text_size(px(13.0))
        .text_color(c(t.ink))
        .child(
            div()
                .w(px(16.0))
                .h(px(16.0))
                .rounded(px(radius::PILL))
                .border_1()
                .border_color(c(if selected { t.brand } else { t.line }))
                .bg(c(t.surface))
                .flex()
                .items_center()
                .justify_center()
                .when(selected, |el| {
                    el.child(
                        div()
                            .w(px(8.0))
                            .h(px(8.0))
                            .rounded(px(radius::PILL))
                            .bg(c(t.brand)),
                    )
                }),
        )
        .child(label.into())
}

pub fn toggle_switch(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    enabled: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    div()
        .id(id)
        .tab_stop(true)
        .cursor_pointer()
        .flex()
        .items_center()
        .gap(px(9.0))
        .text_size(px(13.0))
        .text_color(c(t.ink))
        .child(
            div()
                .w(px(36.0))
                .h(px(20.0))
                .rounded(px(radius::PILL))
                .bg(c(if enabled { t.brand } else { t.line }))
                .px(px(2.0))
                .flex()
                .items_center()
                .when(enabled, |el| el.justify_end())
                .child(
                    div()
                        .w(px(16.0))
                        .h(px(16.0))
                        .rounded(px(radius::PILL))
                        .bg(c(t.surface)),
                ),
        )
        .child(label.into())
}

pub fn tab_item(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    icon: Option<Icon>,
    active: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    let mut el = div()
        .id(id)
        .tab_stop(true)
        .cursor_pointer()
        .px(px(12.0))
        .py(px(7.0))
        .rounded(px(radius::SM))
        .border_1()
        .border_color(c(if active { t.brand } else { t.line }))
        .bg(c(if active { t.brand_pale } else { t.surface }))
        .hover(move |s| s.bg(c(if active { t.brand_pale } else { t.hover })))
        .flex()
        .items_center()
        .gap(px(6.0))
        .text_size(px(13.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(c(if active { t.brand } else { t.ink }));
    if let Some(ic) = icon {
        el = el.child(icon_svg(
            ic,
            14.0,
            c(if active { t.brand } else { t.muted }),
        ));
    }
    el.child(label.into())
}

/// 1:1 Electron underline tab (`desktop-electron/src/styles.css` `.field-tabs button` / `.mode-tabs`).
/// Clean bottom border indicator — ZERO heavy surrounding box borders!
pub fn underline_tab_item(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    icon: Option<Icon>,
    active: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    let mut el = div()
        .id(id)
        .tab_stop(true)
        .cursor_pointer()
        .min_h(px(33.0))
        .px(px(10.0))
        .pt(px(5.0))
        .pb(px(7.0))
        .rounded_t(px(radius::SM))
        .border_b_2()
        .border_color(c(if active { t.brand } else { t.surface }))
        .hover(move |s| s.bg(c(t.hover)))
        .flex()
        .items_center()
        .gap(px(6.0))
        .text_size(px(13.0))
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .text_color(c(if active { t.brand } else { t.muted }));
    if let Some(ic) = icon {
        el = el.child(icon_svg(
            ic,
            14.0,
            c(if active { t.brand } else { t.muted }),
        ));
    }
    el.child(label.into())
}

pub fn dropdown_trigger(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    open: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    div()
        .id(id)
        .tab_stop(true)
        .cursor_pointer()
        .h(px(34.0))
        .px(px(10.0))
        .rounded(px(radius::SM))
        .border_1()
        .border_color(c(if open { t.brand } else { t.line }))
        .bg(c(t.surface))
        .hover(move |s| s.bg(c(t.hover)))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .text_size(px(13.0))
        .text_color(c(t.ink))
        .child(label.into())
        .child(icon_svg(
            if open {
                Icon::ChevronUp
            } else {
                Icon::ChevronDown
            },
            14.0,
            c(t.muted),
        ))
}

pub fn progress_bar(ratio: f32, label: Option<SharedString>, t: ThemeTokens) -> Div {
    let clamped = ratio.clamp(0.0, 1.0);
    let mut wrap = div().w_full().flex().flex_col().gap(px(4.0));
    if let Some(lbl) = label {
        wrap = wrap.child(
            div()
                .flex()
                .justify_between()
                .text_size(px(12.0))
                .text_color(c(t.muted))
                .child(lbl)
                .child(format!("{:.0}%", clamped * 100.0)),
        );
    }
    wrap.child(
        div()
            .w_full()
            .h(px(7.0))
            .rounded(px(radius::PILL))
            .bg(c(t.line_soft))
            .overflow_hidden()
            .child(
                div()
                    .h_full()
                    .w(gpui::relative(clamped))
                    .rounded(px(radius::PILL))
                    .bg(c(t.brand)),
            ),
    )
}

pub fn slider_track(value_ratio: f32, width_px: f32, t: ThemeTokens) -> Div {
    let clamped = value_ratio.clamp(0.0, 1.0);
    let thumb_x = (clamped * width_px - 7.0).clamp(0.0, (width_px - 14.0).max(0.0));
    div()
        .relative()
        .w(px(width_px))
        .h(px(22.0))
        .flex()
        .items_center()
        .cursor_pointer()
        .child(
            div()
                .w_full()
                .h(px(6.0))
                .rounded(px(radius::PILL))
                .bg(c(t.line))
                .overflow_hidden()
                .child(div().h_full().w(gpui::relative(clamped)).bg(c(t.brand))),
        )
        .child(
            div()
                .absolute()
                .left(px(thumb_x))
                .top(px(4.0))
                .w(px(14.0))
                .h(px(14.0))
                .rounded(px(radius::PILL))
                .bg(c(t.brand))
                .border_2()
                .border_color(c(t.surface)),
        )
}

pub fn tooltip_chip(text: impl Into<SharedString>, t: ThemeTokens) -> Div {
    div()
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(radius::SM))
        .bg(c(t.ink))
        .text_size(px(11.5))
        .text_color(c(t.surface))
        .child(text.into())
}

pub fn shortcut_chip(keys: impl Into<SharedString>, t: ThemeTokens) -> Div {
    div()
        .px(px(6.0))
        .py(px(1.5))
        .rounded(px(4.0))
        .bg(c(t.subtle))
        .border_1()
        .border_color(c(t.line))
        .text_size(px(10.5))
        .text_color(c(t.muted))
        .child(keys.into())
}

pub fn empty_state(
    icon: Icon,
    title: impl Into<SharedString>,
    detail: impl Into<SharedString>,
    t: ThemeTokens,
) -> Div {
    div()
        .w_full()
        .p(px(20.0))
        .rounded(px(radius::MD))
        .bg(c(t.subtle))
        .border_1()
        .border_color(c(t.line))
        .flex()
        .flex_col()
        .items_center()
        .gap(px(6.0))
        .child(icon_svg(icon, 22.0, c(t.muted)))
        .child(
            div()
                .text_size(px(14.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(c(t.ink))
                .child(title.into()),
        )
        .child(
            div()
                .text_size(px(12.5))
                .text_color(c(t.muted))
                .child(detail.into()),
        )
}

pub fn loading_state(label: impl Into<SharedString>, t: ThemeTokens) -> Div {
    div()
        .w_full()
        .px(px(14.0))
        .py(px(12.0))
        .rounded(px(radius::MD))
        .bg(c(t.brand_pale))
        .border_1()
        .border_color(c(t.line))
        .flex()
        .items_center()
        .gap(px(10.0))
        .child(icon_svg(Icon::Refresh, 15.0, c(t.brand)))
        .child(
            div()
                .text_size(px(13.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(c(t.brand))
                .child(label.into()),
        )
}

pub fn error_banner(
    message: impl Into<SharedString>,
    action: Option<AnyElement>,
    t: ThemeTokens,
) -> Div {
    let mut el = div()
        .w_full()
        .px(px(12.0))
        .py(px(9.0))
        .rounded(px(radius::SM))
        .bg(c(t.warn_surface))
        .border_l_2()
        .border_color(c(t.warm))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(10.0))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_start()
                .gap(px(8.0))
                .child(div().pt(px(2.0)).flex_shrink_0().child(icon_svg(
                    Icon::AlertTriangle,
                    15.0,
                    c(t.warm),
                )))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_size(px(13.0))
                        .text_color(c(t.warm))
                        .child(message.into()),
                ),
        );
    if let Some(act) = action {
        el = el.child(act);
    }
    el
}

pub fn section_panel(t: ThemeTokens) -> Div {
    div()
        .w_full()
        .pt(px(14.0))
        .border_t_1()
        .border_color(c(t.line))
        .flex()
        .flex_col()
        .gap(px(10.0))
}

pub fn card(t: ThemeTokens) -> Div {
    div()
        .w_full()
        .p(px(14.0))
        .rounded(px(radius::LG))
        .bg(c(t.surface))
        .border_1()
        .border_color(c(t.line))
        .flex()
        .flex_col()
        .gap(px(10.0))
}

pub fn tree_node(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    depth: usize,
    expanded: Option<bool>,
    selected: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    let indent = 8.0 + (depth as f32) * 16.0;
    let mut row = div()
        .id(id)
        .tab_stop(true)
        .cursor_pointer()
        .w_full()
        .pl(px(indent))
        .pr(px(8.0))
        .py(px(5.0))
        .rounded(px(radius::SM))
        .bg(c(if selected { t.brand_pale } else { t.surface }))
        .hover(move |s| s.bg(c(if selected { t.brand_pale } else { t.hover })))
        .flex()
        .items_center()
        .gap(px(6.0))
        .text_size(px(12.5))
        .text_color(c(if selected { t.brand } else { t.ink }));
    if let Some(is_exp) = expanded {
        row = row.child(icon_svg(
            if is_exp {
                Icon::ChevronDown
            } else {
                Icon::ChevronRight
            },
            13.0,
            c(t.muted),
        ));
    }
    row.child(label.into())
}

pub fn file_picker_bar(
    id: impl Into<ElementId>,
    button_label: impl Into<SharedString>,
    selected_path: Option<SharedString>,
    t: ThemeTokens,
) -> Div {
    div()
        .w_full()
        .p(px(10.0))
        .rounded(px(radius::MD))
        .bg(c(t.subtle))
        .border_1()
        .border_color(c(t.line))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(10.0))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(icon_svg(Icon::FolderOpen, 15.0, c(t.muted)))
                .child(
                    div()
                        .text_size(px(12.5))
                        .text_color(c(if selected_path.is_some() {
                            t.ink
                        } else {
                            t.muted
                        }))
                        .child(
                            selected_path
                                .unwrap_or_else(|| SharedString::from("尚未選擇本機檔案或資料夾")),
                        ),
                ),
        )
        .child(button(
            id,
            button_label,
            Some(Icon::Upload),
            ButtonVariant::Secondary,
            false,
            t,
        ))
}
