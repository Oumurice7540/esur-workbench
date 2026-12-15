//! Production GPUI TextInput / NumericInput / SearchInput with full Windows Traditional Chinese IME,
//! accurate caret candidate-window positioning, selection, Cut/Copy/Paste, Undo/Redo, and strict
//! global-shortcut isolation during typing & IME composition.

use crate::{
    icons::{Icon, icon_svg},
    theme::{FONT_UI, ThemeTokens, c, radius, spx as px},
};
use gpui::{
    App, Bounds, ClipboardItem, Context, ElementId, ElementInputHandler, Entity,
    EntityInputHandler, EventEmitter, FocusHandle, Focusable, InteractiveElement, IntoElement,
    KeyDownEvent, MouseButton, MouseDownEvent, ParentElement, Pixels, Point, Render, SharedString,
    Styled, TextAlign, TextRun, UTF16Selection, Window, canvas, div, font, hsla, point, quad, size,
};
use std::{cell::Cell, ops::Range, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputMode {
    Text,
    Numeric,
    Search,
    Multiline,
}

#[derive(Clone, Debug)]
pub enum TextInputEvent {
    Changed(String),
    Submit(String),
    Escape,
}

pub struct TextInput {
    id: SharedString,
    placeholder: SharedString,
    mode: InputMode,
    value: String,
    cursor_utf8: usize,
    anchor_utf8: usize,
    marked_utf8: Option<Range<usize>>,
    undo_stack: Vec<String>,
    redo_stack: Vec<String>,
    last_caret_x: Rc<Cell<f32>>,
    disabled: bool,
    compact: bool,
    has_error: bool,
    masked: bool,
    tokens: ThemeTokens,
    focus_handle: FocusHandle,
}

impl EventEmitter<TextInputEvent> for TextInput {}

impl Focusable for TextInput {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl TextInput {
    pub fn new(
        id: impl Into<SharedString>,
        placeholder: impl Into<SharedString>,
        mode: InputMode,
        cx: &mut Context<Self>,
    ) -> Self {
        Self {
            id: id.into(),
            placeholder: placeholder.into(),
            mode,
            value: String::new(),
            cursor_utf8: 0,
            anchor_utf8: 0,
            marked_utf8: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            last_caret_x: Rc::new(Cell::new(8.0)),
            disabled: false,
            compact: false,
            has_error: false,
            masked: false,
            tokens: ThemeTokens::LIGHT,
            focus_handle: cx.focus_handle(),
        }
    }

    pub fn set_compact(&mut self, compact: bool) {
        self.compact = compact;
    }

    pub fn set_has_error(&mut self, has_error: bool) {
        self.has_error = has_error;
    }

    pub fn set_masked(&mut self, masked: bool) {
        self.masked = masked;
    }

    pub fn set_tokens(&mut self, tokens: ThemeTokens) {
        self.tokens = tokens;
    }

    pub fn set_disabled(&mut self, disabled: bool, cx: &mut Context<Self>) {
        self.disabled = disabled;
        cx.notify();
    }

    pub fn text(&self) -> &str {
        &self.value
    }

    pub fn is_composing(&self) -> bool {
        self.marked_utf8.is_some()
    }

    pub fn set_text(&mut self, text: impl Into<String>, cx: &mut Context<Self>) {
        self.value = text.into();
        self.cursor_utf8 = self.value.len();
        self.anchor_utf8 = self.cursor_utf8;
        self.marked_utf8 = None;
        cx.notify();
    }

    pub fn parse_f64(&self) -> Option<f64> {
        let trimmed = self.value.trim();
        if trimmed.is_empty() {
            return None;
        }
        trimmed.parse::<f64>().ok().filter(|v| v.is_finite())
    }

    fn filter_input(&self, text: &str) -> String {
        if self.mode == InputMode::Multiline {
            return text.replace("\r\n", "\n").replace('\r', "\n");
        }
        let no_nl = text.replace(['\r', '\n'], "");
        if self.mode == InputMode::Numeric {
            no_nl
                .chars()
                .filter(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
                .collect()
        } else {
            no_nl
        }
    }

    fn selection_range(&self) -> Range<usize> {
        let a = self.anchor_utf8.min(self.value.len());
        let b = self.cursor_utf8.min(self.value.len());
        if a <= b { a..b } else { b..a }
    }

    fn push_undo(&mut self) {
        if self.undo_stack.last().map(String::as_str) != Some(self.value.as_str()) {
            self.undo_stack.push(self.value.clone());
            if self.undo_stack.len() > 64 {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();
        }
    }

    fn utf16_to_utf8(&self, utf16_offset: usize) -> usize {
        let mut count = 0usize;
        for (idx, ch) in self.value.char_indices() {
            if count >= utf16_offset {
                return idx;
            }
            count += ch.len_utf16();
        }
        self.value.len()
    }

    fn utf8_to_utf16(&self, utf8_offset: usize) -> usize {
        let clamped = utf8_offset.min(self.value.len());
        self.value[..clamped].encode_utf16().count()
    }

    fn prev_char_boundary(&self, pos: usize) -> usize {
        if pos == 0 {
            return 0;
        }
        let mut p = pos.min(self.value.len()) - 1;
        while p > 0 && !self.value.is_char_boundary(p) {
            p -= 1;
        }
        p
    }

    fn next_char_boundary(&self, pos: usize) -> usize {
        if pos >= self.value.len() {
            return self.value.len();
        }
        let mut p = pos + 1;
        while p < self.value.len() && !self.value.is_char_boundary(p) {
            p += 1;
        }
        p
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.disabled {
            return;
        }
        let key = event.keystroke.key.as_str();
        let mods = event.keystroke.modifiers;

        if self.marked_utf8.is_some() {
            cx.stop_propagation();
            return;
        }

        if key == "tab" {
            if mods.shift {
                window.focus_prev(cx);
            } else {
                window.focus_next(cx);
            }
            cx.stop_propagation();
            return;
        }

        if mods.control || mods.platform {
            match key {
                "c" => {
                    let sel = self.selection_range();
                    let text = if sel.is_empty() {
                        self.value.clone()
                    } else {
                        self.value[sel].to_owned()
                    };
                    if !text.is_empty() {
                        cx.write_to_clipboard(ClipboardItem::new_string(text));
                    }
                    cx.stop_propagation();
                    return;
                }
                "x" => {
                    let sel = self.selection_range();
                    let cut = if sel.is_empty() {
                        let all = self.value.clone();
                        if !all.is_empty() {
                            self.push_undo();
                            self.value.clear();
                            self.cursor_utf8 = 0;
                            self.anchor_utf8 = 0;
                            cx.emit(TextInputEvent::Changed(String::new()));
                            cx.notify();
                        }
                        all
                    } else {
                        let piece = self.value[sel.clone()].to_owned();
                        self.push_undo();
                        self.value.replace_range(sel.clone(), "");
                        self.cursor_utf8 = sel.start;
                        self.anchor_utf8 = sel.start;
                        cx.emit(TextInputEvent::Changed(self.value.clone()));
                        cx.notify();
                        piece
                    };
                    if !cut.is_empty() {
                        cx.write_to_clipboard(ClipboardItem::new_string(cut));
                    }
                    cx.stop_propagation();
                    return;
                }
                "v" => {
                    if let Some(item) = cx.read_from_clipboard()
                        && let Some(pasted) = item.text()
                    {
                        self.replace_text_in_range(None, &pasted, window, cx);
                    }
                    cx.stop_propagation();
                    return;
                }
                "a" => {
                    self.anchor_utf8 = 0;
                    self.cursor_utf8 = self.value.len();
                    cx.notify();
                    cx.stop_propagation();
                    return;
                }
                "z" => {
                    if let Some(prev) = self.undo_stack.pop() {
                        self.redo_stack.push(self.value.clone());
                        self.value = prev;
                        self.cursor_utf8 = self.value.len();
                        self.anchor_utf8 = self.cursor_utf8;
                        cx.emit(TextInputEvent::Changed(self.value.clone()));
                        cx.notify();
                    }
                    cx.stop_propagation();
                    return;
                }
                "y" => {
                    if let Some(next) = self.redo_stack.pop() {
                        self.undo_stack.push(self.value.clone());
                        self.value = next;
                        self.cursor_utf8 = self.value.len();
                        self.anchor_utf8 = self.cursor_utf8;
                        cx.emit(TextInputEvent::Changed(self.value.clone()));
                        cx.notify();
                    }
                    cx.stop_propagation();
                    return;
                }
                _ => return,
            }
        }

        if mods.alt {
            cx.stop_propagation();
            return;
        }

        match key {
            "backspace" => {
                let sel = self.selection_range();
                if !sel.is_empty() {
                    self.push_undo();
                    self.value.replace_range(sel.clone(), "");
                    self.cursor_utf8 = sel.start;
                    self.anchor_utf8 = sel.start;
                    cx.emit(TextInputEvent::Changed(self.value.clone()));
                    cx.notify();
                } else if self.cursor_utf8 > 0 {
                    self.push_undo();
                    let prev = self.prev_char_boundary(self.cursor_utf8);
                    self.value.replace_range(prev..self.cursor_utf8, "");
                    self.cursor_utf8 = prev;
                    self.anchor_utf8 = prev;
                    cx.emit(TextInputEvent::Changed(self.value.clone()));
                    cx.notify();
                }
                cx.stop_propagation();
            }
            "delete" => {
                let sel = self.selection_range();
                if !sel.is_empty() {
                    self.push_undo();
                    self.value.replace_range(sel.clone(), "");
                    self.cursor_utf8 = sel.start;
                    self.anchor_utf8 = sel.start;
                    cx.emit(TextInputEvent::Changed(self.value.clone()));
                    cx.notify();
                } else if self.cursor_utf8 < self.value.len() {
                    self.push_undo();
                    let next = self.next_char_boundary(self.cursor_utf8);
                    self.value.replace_range(self.cursor_utf8..next, "");
                    cx.emit(TextInputEvent::Changed(self.value.clone()));
                    cx.notify();
                }
                cx.stop_propagation();
            }
            "left" => {
                self.cursor_utf8 = self.prev_char_boundary(self.cursor_utf8);
                if !mods.shift {
                    self.anchor_utf8 = self.cursor_utf8;
                }
                cx.notify();
                cx.stop_propagation();
            }
            "right" => {
                self.cursor_utf8 = self.next_char_boundary(self.cursor_utf8);
                if !mods.shift {
                    self.anchor_utf8 = self.cursor_utf8;
                }
                cx.notify();
                cx.stop_propagation();
            }
            "home" => {
                self.cursor_utf8 = 0;
                if !mods.shift {
                    self.anchor_utf8 = 0;
                }
                cx.notify();
                cx.stop_propagation();
            }
            "end" => {
                self.cursor_utf8 = self.value.len();
                if !mods.shift {
                    self.anchor_utf8 = self.cursor_utf8;
                }
                cx.notify();
                cx.stop_propagation();
            }
            "enter" => {
                if self.mode == InputMode::Multiline && mods.shift {
                    self.push_undo();
                    let sel = self.selection_range();
                    self.value.replace_range(sel.clone(), "\n");
                    self.cursor_utf8 = sel.start + 1;
                    self.anchor_utf8 = self.cursor_utf8;
                    cx.emit(TextInputEvent::Changed(self.value.clone()));
                    cx.notify();
                } else if !self.is_composing() {
                    cx.emit(TextInputEvent::Submit(self.value.clone()));
                }
                cx.stop_propagation();
            }
            "escape" => {
                if !self.value.is_empty() {
                    self.push_undo();
                    self.value.clear();
                    self.cursor_utf8 = 0;
                    self.anchor_utf8 = 0;
                    cx.emit(TextInputEvent::Changed(String::new()));
                    cx.notify();
                } else {
                    cx.emit(TextInputEvent::Escape);
                }
                cx.stop_propagation();
            }
            _ => {
                cx.stop_propagation();
            }
        }
    }
}

impl EntityInputHandler for TextInput {
    fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        adjusted_range: &mut Option<Range<usize>>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<String> {
        let start = self.utf16_to_utf8(range_utf16.start);
        let end = self.utf16_to_utf8(range_utf16.end).max(start);
        adjusted_range.replace(self.utf8_to_utf16(start)..self.utf8_to_utf16(end));
        Some(self.value[start..end].to_owned())
    }

    fn selected_text_range(
        &mut self,
        _ignore_disabled_input: bool,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        let sel = self.selection_range();
        Some(UTF16Selection {
            range: self.utf8_to_utf16(sel.start)..self.utf8_to_utf16(sel.end),
            reversed: self.cursor_utf8 < self.anchor_utf8,
        })
    }

    fn marked_text_range(
        &self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Range<usize>> {
        self.marked_utf8
            .as_ref()
            .map(|r| self.utf8_to_utf16(r.start)..self.utf8_to_utf16(r.end))
    }

    fn unmark_text(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        self.marked_utf8 = None;
        cx.notify();
    }

    fn replace_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        text: &str,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.disabled {
            return;
        }
        let clean = self.filter_input(text);
        self.push_undo();
        let target = if let Some(r) = range_utf16 {
            let s = self.utf16_to_utf8(r.start);
            let e = self.utf16_to_utf8(r.end).max(s);
            s..e
        } else if let Some(m) = self.marked_utf8.take() {
            m.start.min(self.value.len())..m.end.min(self.value.len())
        } else {
            self.selection_range()
        };
        let s = target.start.min(self.value.len());
        let e = target.end.min(self.value.len()).max(s);
        self.value.replace_range(s..e, &clean);
        self.cursor_utf8 = s + clean.len();
        self.anchor_utf8 = self.cursor_utf8;
        self.marked_utf8 = None;
        cx.emit(TextInputEvent::Changed(self.value.clone()));
        cx.notify();
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range_utf16: Option<Range<usize>>,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.disabled {
            return;
        }
        let target = if let Some(r) = range_utf16 {
            let s = self.utf16_to_utf8(r.start);
            let e = self.utf16_to_utf8(r.end).max(s);
            s..e
        } else if let Some(m) = self.marked_utf8.clone() {
            m.start.min(self.value.len())..m.end.min(self.value.len())
        } else {
            self.selection_range()
        };
        let s = target.start.min(self.value.len());
        let e = target.end.min(self.value.len()).max(s);
        self.value.replace_range(s..e, new_text);
        if new_text.is_empty() {
            self.marked_utf8 = None;
            self.cursor_utf8 = s;
            self.anchor_utf8 = s;
        } else {
            self.marked_utf8 = Some(s..(s + new_text.len()));
            if let Some(sel) = new_selected_range_utf16 {
                let rel_utf8 = new_text
                    .char_indices()
                    .scan(0usize, |acc, (i, ch)| {
                        let cur = *acc;
                        *acc += ch.len_utf16();
                        Some((cur, i))
                    })
                    .find(|(u16, _)| *u16 >= sel.end)
                    .map(|(_, i)| i)
                    .unwrap_or(new_text.len());
                self.cursor_utf8 = s + rel_utf8;
                self.anchor_utf8 = self.cursor_utf8;
            } else {
                self.cursor_utf8 = s + new_text.len();
                self.anchor_utf8 = self.cursor_utf8;
            }
        }
        cx.notify();
    }

    fn bounds_for_range(
        &mut self,
        _range_utf16: Range<usize>,
        element_bounds: Bounds<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let caret_offset = self
            .last_caret_x
            .get()
            .clamp(4.0, (f32::from(element_bounds.size.width) - 8.0).max(4.0));
        Some(Bounds::new(
            point(
                element_bounds.origin.x + gpui::px(caret_offset),
                element_bounds.origin.y + px(4.0),
            ),
            size(px(2.0), px(22.0)),
        ))
    }

    fn character_index_for_point(
        &mut self,
        _point: Point<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        Some(self.utf8_to_utf16(self.cursor_utf8))
    }
}

impl Render for TextInput {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let focused = self.focus_handle.is_focused(window);
        let focus_handle = self.focus_handle.clone();
        let entity: Entity<Self> = cx.entity();
        let t = self.tokens;
        let is_placeholder = self.value.is_empty();
        let display_text = if is_placeholder {
            self.placeholder.clone()
        } else if self.masked {
            SharedString::from("•".repeat(self.value.chars().count().min(32)))
        } else {
            SharedString::from(self.value.clone())
        };
        let cursor_utf8 = if self.masked {
            display_text.len()
        } else {
            self.cursor_utf8.min(self.value.len())
        };
        let sel = if self.masked {
            0..0
        } else {
            self.selection_range()
        };
        let has_marked = self.marked_utf8.is_some();
        let caret_x_slot = self.last_caret_x.clone();
        let is_search = self.mode == InputMode::Search;
        let is_multiline = self.mode == InputMode::Multiline;
        let has_value = !self.value.is_empty();
        let line_count = if is_multiline {
            self.value.split('\n').count().clamp(2, 6)
        } else {
            1
        };
        let box_height = if is_multiline {
            (line_count as f32) * 20.0 + 16.0
        } else if self.compact {
            31.0
        } else {
            34.0
        };

        let mut row = div()
            .id(ElementId::Name(self.id.clone()))
            .track_focus(&self.focus_handle)
            .tab_stop(!self.disabled)
            .key_context("TextInput")
            .on_key_down(cx.listener(Self::on_key_down))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, window, cx| {
                    if !this.disabled {
                        window.focus(&this.focus_handle, cx);
                        this.cursor_utf8 = this.value.len();
                        this.anchor_utf8 = this.cursor_utf8;
                        cx.notify();
                    }
                }),
            )
            .h(px(box_height))
            .w_full()
            .px(px(if self.compact { 8.0 } else { 9.0 }))
            .py(if is_multiline { px(6.0) } else { px(0.0) })
            .flex()
            .items_center()
            .gap(px(6.0))
            .rounded(px(radius::SM))
            .bg(c(if self.disabled { t.subtle } else { t.surface }))
            .border(if focused { px(2.0) } else { px(1.0) })
            .border_color(c(if self.has_error {
                t.warm
            } else if focused {
                t.brand
            } else {
                t.line
            }))
            .cursor_text()
            .overflow_hidden();

        if is_search {
            row = row.child(icon_svg(Icon::Search, 14.0, c(t.muted)));
        }

        row = row.child(
            div().flex_1().h_full().min_w_0().child(
                canvas(
                    move |_bounds, _window, _cx| (),
                    move |bounds, _, window, cx| {
                        window.handle_input(
                            &focus_handle,
                            ElementInputHandler::new(bounds, entity.clone()),
                            cx,
                        );
                        let color = if is_placeholder {
                            if t.dark {
                                hsla(0.0, 0.0, 0.70, 0.65)
                            } else {
                                hsla(163.0 / 360.0, 0.09, 0.37, 0.72)
                            }
                        } else {
                            c(t.ink).into()
                        };
                        let font_size = px(13.0);
                        let line_height = px(20.0);

                        if is_multiline && !is_placeholder {
                            let mut byte_offset = 0usize;
                            let mut caret_drawn = false;
                            for (line_idx, seg) in display_text.split('\n').enumerate() {
                                let seg_shared = SharedString::from(seg.to_owned());
                                let run = TextRun {
                                    len: seg_shared.len(),
                                    font: font(FONT_UI),
                                    color,
                                    background_color: None,
                                    underline: if has_marked {
                                        Some(gpui::UnderlineStyle {
                                            color: Some(c(t.brand).into()),
                                            thickness: px(1.5),
                                            wavy: false,
                                        })
                                    } else {
                                        None
                                    },
                                    strikethrough: None,
                                };
                                let shaped = window.text_system().shape_line(
                                    seg_shared,
                                    font_size,
                                    &[run],
                                    None,
                                );
                                let y = bounds.origin.y + px((line_idx as f32) * 20.0);
                                let _ = shaped.paint(
                                    point(bounds.origin.x, y),
                                    line_height,
                                    TextAlign::Left,
                                    None,
                                    window,
                                    cx,
                                );
                                let line_end = byte_offset + seg.len();
                                if focused
                                    && !caret_drawn
                                    && cursor_utf8 >= byte_offset
                                    && cursor_utf8 <= line_end
                                {
                                    let cx_pos = shaped.x_for_index(cursor_utf8 - byte_offset);
                                    caret_x_slot.set(f32::from(cx_pos));
                                    window.paint_quad(quad(
                                        Bounds::new(
                                            point(bounds.origin.x + cx_pos, y + px(2.0)),
                                            size(px(1.5), px(16.0)),
                                        ),
                                        px(0.0),
                                        c(t.brand),
                                        px(0.0),
                                        c(t.brand),
                                        gpui::BorderStyle::Solid,
                                    ));
                                    caret_drawn = true;
                                }
                                byte_offset = line_end + 1;
                            }
                            return;
                        }

                        let run = TextRun {
                            len: display_text.len(),
                            font: font(FONT_UI),
                            color,
                            background_color: None,
                            underline: if has_marked {
                                Some(gpui::UnderlineStyle {
                                    color: Some(c(t.brand).into()),
                                    thickness: px(1.5),
                                    wavy: false,
                                })
                            } else {
                                None
                            },
                            strikethrough: None,
                        };
                        let shaped = window.text_system().shape_line(
                            display_text.clone(),
                            font_size,
                            &[run],
                            None,
                        );
                        let text_y = if is_multiline {
                            bounds.origin.y
                        } else {
                            bounds.origin.y + (bounds.size.height - line_height) * 0.5
                        };
                        let origin = point(bounds.origin.x, text_y);

                        if focused && !is_placeholder && !sel.is_empty() {
                            let sx0 = shaped.x_for_index(sel.start);
                            let sx1 = shaped.x_for_index(sel.end);
                            if sx1 > sx0 {
                                window.paint_quad(quad(
                                    Bounds::new(
                                        point(bounds.origin.x + sx0, bounds.origin.y + px(5.0)),
                                        size(sx1 - sx0, bounds.size.height - px(10.0)),
                                    ),
                                    px(3.0),
                                    c(t.brand_pale),
                                    px(0.0),
                                    c(t.brand_pale),
                                    gpui::BorderStyle::Solid,
                                ));
                            }
                        }

                        let _ =
                            shaped.paint(origin, line_height, TextAlign::Left, None, window, cx);
                        let caret_x = if is_placeholder {
                            px(0.0)
                        } else {
                            shaped.x_for_index(cursor_utf8)
                        };
                        caret_x_slot.set(f32::from(caret_x));

                        if focused {
                            window.paint_quad(quad(
                                Bounds::new(
                                    point(
                                        bounds.origin.x + caret_x,
                                        if is_multiline {
                                            bounds.origin.y + px(2.0)
                                        } else {
                                            bounds.origin.y + px(6.0)
                                        },
                                    ),
                                    size(
                                        px(1.5),
                                        if is_multiline {
                                            px(16.0)
                                        } else {
                                            bounds.size.height - px(12.0)
                                        },
                                    ),
                                ),
                                px(0.0),
                                c(t.brand),
                                px(0.0),
                                c(t.brand),
                                gpui::BorderStyle::Solid,
                            ));
                        }
                    },
                )
                .size_full(),
            ),
        );

        if is_search && has_value && !self.disabled {
            row = row.child(
                div()
                    .id(ElementId::Name(SharedString::from(format!(
                        "{}-clear",
                        self.id
                    ))))
                    .cursor_pointer()
                    .p(px(2.0))
                    .rounded(px(4.0))
                    .hover(move |s| s.bg(c(t.hover)))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.push_undo();
                            this.value.clear();
                            this.cursor_utf8 = 0;
                            this.anchor_utf8 = 0;
                            this.marked_utf8 = None;
                            cx.emit(TextInputEvent::Changed(String::new()));
                            cx.notify();
                        }),
                    )
                    .child(icon_svg(Icon::X, 13.0, c(t.muted))),
            );
        }

        row
    }
}
