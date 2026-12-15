//! Overlay components: Modal Dialog, Confirmation Dialog, Toast Stack, Context Menu, Split Pane handle.

use crate::{
    components::{ButtonVariant, button},
    icons::{Icon, icon_svg},
    theme::{ThemeTokens, c, radius, spx as px},
};
use esur_core::{ToastLevel, ToastMessage};
use gpui::{
    AnyElement, Div, ElementId, FontWeight, ParentElement, SharedString, Stateful, Styled, div,
    hsla, prelude::*,
};

pub fn modal_shell(
    title: impl Into<SharedString>,
    subtitle: Option<SharedString>,
    max_width: f32,
    close_btn: AnyElement,
    body: AnyElement,
    footer: Option<AnyElement>,
    t: ThemeTokens,
) -> Div {
    let mut card = div()
        .w_full()
        .max_w(px(max_width))
        .max_h(px(680.0))
        .rounded(px(radius::XL))
        .bg(c(t.surface))
        .border_1()
        .border_color(c(t.line))
        .flex()
        .flex_col()
        .overflow_hidden()
        .child(
            div()
                .px(px(18.0))
                .py(px(13.0))
                .border_b_1()
                .border_color(c(t.line))
                .bg(c(t.subtle))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(10.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(px(16.0))
                                .font_weight(FontWeight::BOLD)
                                .text_color(c(t.ink))
                                .child(title.into()),
                        )
                        .when_some(subtitle, |el, sub| {
                            el.child(div().text_size(px(12.0)).text_color(c(t.muted)).child(sub))
                        }),
                )
                .child(close_btn),
        )
        .child(
            div()
                .id("modal-body-scroll")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .p(px(18.0))
                .child(body),
        );

    if let Some(foot) = footer {
        card = card.child(
            div()
                .px(px(18.0))
                .py(px(12.0))
                .border_t_1()
                .border_color(c(t.line))
                .bg(c(t.subtle))
                .flex()
                .items_center()
                .justify_end()
                .gap(px(8.0))
                .child(foot),
        );
    }

    div()
        .absolute()
        .inset_0()
        .bg(hsla(200.0 / 360.0, 0.35, 0.08, 0.44))
        .flex()
        .items_center()
        .justify_center()
        .p(px(24.0))
        .child(card)
}

pub fn confirm_dialog_footer(cancel_btn: AnyElement, confirm_btn: AnyElement) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(8.0))
        .child(cancel_btn)
        .child(confirm_btn)
}

pub fn toast_stack(toasts: &[ToastMessage], t: ThemeTokens) -> Div {
    let mut stack = div()
        .absolute()
        .right(px(14.0))
        .bottom(px(36.0))
        .w(px(290.0))
        .flex()
        .flex_col()
        .gap(px(6.0));

    // Cap to 2 compact toasts so KPI cards and primary actions are never obscured
    for item in toasts.iter().rev().take(2) {
        let (accent, bg, icon) = match item.level {
            ToastLevel::Success => (t.teal, t.surface, Icon::CheckCircle),
            ToastLevel::Warning => (t.gold, t.warn_surface, Icon::AlertTriangle),
            ToastLevel::Error => (t.warm, t.warn_surface, Icon::AlertTriangle),
            ToastLevel::Info => (t.brand, t.surface, Icon::Sparkles),
        };
        stack = stack.child(
            div()
                .w_full()
                .px(px(10.0))
                .py(px(7.0))
                .rounded(px(radius::SM))
                .bg(c(bg))
                .border_1()
                .border_color(c(t.line))
                .border_l_2()
                .border_color(c(accent))
                .flex()
                .items_start()
                .gap(px(7.0))
                .child(icon_svg(icon, 14.0, c(accent)))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(px(1.0))
                        .child(
                            div()
                                .text_size(px(12.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(c(t.ink))
                                .child(item.title.clone()),
                        )
                        .when(!item.detail.is_empty(), |el| {
                            el.child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(c(t.muted))
                                    .child(item.detail.clone()),
                            )
                        }),
                ),
        );
    }
    stack
}

pub fn context_menu_item(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    icon: Option<Icon>,
    danger: bool,
    t: ThemeTokens,
) -> Stateful<Div> {
    let fg = if danger { t.warm } else { t.ink };
    let mut row = div()
        .id(id)
        .cursor_pointer()
        .w_full()
        .px(px(10.0))
        .py(px(6.0))
        .rounded(px(radius::XS))
        .hover(move |s| s.bg(c(if danger { t.warn_surface } else { t.hover })))
        .flex()
        .items_center()
        .gap(px(8.0))
        .text_size(px(12.5))
        .text_color(c(fg));
    if let Some(ic) = icon {
        row = row.child(icon_svg(ic, 13.5, c(fg)));
    }
    row.child(label.into())
}

pub fn split_pane_handle(id: impl Into<ElementId>, t: ThemeTokens) -> Stateful<Div> {
    div()
        .id(id)
        .w(px(6.0))
        .h_full()
        .flex_shrink_0()
        .cursor_col_resize()
        .flex()
        .items_center()
        .justify_center()
        .hover(move |s| s.bg(c(t.brand_pale)))
        .child(div().w(px(1.0)).h(px(36.0)).bg(c(t.line)))
}

pub fn modal_close_button(id: impl Into<ElementId>, t: ThemeTokens) -> Stateful<Div> {
    button(
        id,
        "關閉",
        Some(Icon::X),
        ButtonVariant::Secondary,
        false,
        t,
    )
}
