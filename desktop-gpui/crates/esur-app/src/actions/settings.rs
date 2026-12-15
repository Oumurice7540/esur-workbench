//! Settings & layout preference actions.

use crate::state::WorkbenchApp;
use esur_core::ToastLevel;
use esur_platform::diagnostics::SystemDiagnostics;
use gpui::Context;

impl WorkbenchApp {
    pub fn reset_pane_widths(&mut self, cx: &mut Context<Self>) {
        self.settings.sidebar_width = 192.0;
        self.settings.assistant_width = 328.0;
        self.settings.preview_width = 420.0;
        self.save_settings();
        self.push_toast(
            ToastLevel::Info,
            "已還原預設欄寬",
            "側欄 192px · AI 助理 328px · 預覽 420px。",
        );
        cx.notify();
    }

    pub fn refresh_system_diagnostics(&mut self, cx: &mut Context<Self>) {
        self.diagnostics = SystemDiagnostics::collect(&self.paths);
        self.worker_status = self.worker.status();
        cx.notify();
    }
}
