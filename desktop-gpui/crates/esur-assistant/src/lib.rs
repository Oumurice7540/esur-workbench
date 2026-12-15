//! Single Unified AI Assistant Domain:
//! - Persistent local conversation history (JSON store in private workspace)
//! - Conversation search, rename, delete-with-confirm, attachments, and tool execution log
//! - Strictly whitelisted structured desktop commands (ZERO arbitrary shell, ZERO arbitrary Python,
//!   ZERO arbitrary file read/write, ZERO external cloud upload during offline/test mode!)
//! - Permission & confirmation gating for state-changing operations.

pub mod provider;

use chrono::Utc;
use esur_core::WorkspacePage;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};
use uuid::Uuid;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AssistantCommand {
    Navigate { page: WorkspacePage },
    SelectCase { id: u8 },
    SelectDatasetRow { stable_row_id: u64 },
    SummarizeDataset,
    ListColumns,
    SwitchModel { query: String },
    RunPredict,
    ShowLastPrediction,
    ShowModelInfo,
    ShowModelStructure,
    CheckEnvironment,
    LoadSyntheticData { rows: usize },
    FilterTable { query: String },
    GetTrainingStatus,
    ShowWorkerStatus,
}

impl AssistantCommand {
    pub fn requires_confirmation(&self) -> bool {
        matches!(self, Self::RunPredict | Self::SwitchModel { .. })
    }

    pub fn description_zh(&self) -> String {
        match self {
            Self::Navigate { page } => format!("導覽至「{}」頁面", page.section_title()),
            Self::SelectCase { id } => format!("選取人工範例案例 A0{id}"),
            Self::SelectDatasetRow { stable_row_id } => {
                format!("選取目前資料集的第 #{stable_row_id} 筆資料（StableRowId）")
            }
            Self::SummarizeDataset => "讀取並摘要目前載入資料集與編輯狀態".into(),
            Self::ListColumns => "查看目前資料集的欄位名稱與型態".into(),
            Self::SwitchModel { query } => format!("切換使用中的預測模型（關鍵字：{query}）"),
            Self::RunPredict => {
                "執行目前選取資料／案例的模型預測（將使用本機 Python Worker）".into()
            }
            Self::ShowLastPrediction => "查看最近一次預測結果與推論來源".into(),
            Self::ShowModelInfo => "查詢目前啟用與本機可用模型摘要資訊".into(),
            Self::ShowModelStructure => "開啟目前模型的推論結構圖（不載入大型權重）".into(),
            Self::CheckEnvironment => "檢查本機 Python 與執行環境狀態".into(),
            Self::LoadSyntheticData { rows } => format!("載入 {rows} 列固定種子人工資料至資料表"),
            Self::FilterTable { query } => format!("於資料表篩選關鍵字「{query}」"),
            Self::GetTrainingStatus => "回報目前手動／AI 自主訓練工作狀態".into(),
            Self::ShowWorkerStatus => "回報 Python Worker 生命週期與記憶體狀態".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandParseOutcome {
    Allowed(AssistantCommand),
    RejectedUnsafe(String),
    PlainChat,
}

fn extract_positive_u64_after(s: &str, markers: &[&str]) -> Option<u64> {
    for marker in markers {
        if let Some(pos) = s.find(marker) {
            let tail = &s[pos + marker.len()..];
            let digits: String = tail
                .trim_start_matches([' ', '#', '：', ':', '第'])
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(n) = digits.parse::<u64>()
                && n >= 1
            {
                return Some(n);
            }
        }
    }
    None
}

/// Strictly parses natural-language or slash-command requests into ONLY whitelisted commands.
/// Explicitly blocks shell execution, arbitrary Python code, filesystem tampering, or external uploads!
pub fn parse_safe_assistant_command(input: &str) -> CommandParseOutcome {
    let trimmed = input.trim();
    let lower = trimmed.to_lowercase();

    // Hard security blocklist for arbitrary shell / code / file / network exfiltration attempts
    let unsafe_patterns = [
        "powershell",
        "cmd.exe",
        "rm -rf",
        "del /f",
        "exec(",
        "eval(",
        "os.system",
        "subprocess",
        "curl ",
        "wget ",
        "upload ",
        "上傳",
        "執行 shell",
        "執行任意",
        "讀取真實病患",
    ];
    for pat in unsafe_patterns {
        if lower.contains(pat) {
            return CommandParseOutcome::RejectedUnsafe(format!(
                "安全原則攔截：助理禁止執行任意 Shell、任意 Python 程式碼、未授權檔案讀寫或外部資料上傳（觸發規則：{pat}）。"
            ));
        }
    }

    if lower.contains("a01") || trimmed.contains("案例 1") || trimmed.contains("案例1") {
        if trimmed.contains("預測") {
            return CommandParseOutcome::Allowed(AssistantCommand::RunPredict);
        }
        return CommandParseOutcome::Allowed(AssistantCommand::SelectCase { id: 1 });
    }
    if lower.contains("a02") || trimmed.contains("案例 2") || trimmed.contains("案例2") {
        return CommandParseOutcome::Allowed(AssistantCommand::SelectCase { id: 2 });
    }
    if lower.contains("a03") || trimmed.contains("案例 3") || trimmed.contains("案例3") {
        return CommandParseOutcome::Allowed(AssistantCommand::SelectCase { id: 3 });
    }
    if (trimmed.contains("選取第") || trimmed.contains("跳至第") || lower.contains("row #"))
        && let Some(rid) =
            extract_positive_u64_after(trimmed, &["選取第", "跳至第", "row #", "Row #", "資料列"])
    {
        return CommandParseOutcome::Allowed(AssistantCommand::SelectDatasetRow {
            stable_row_id: rid,
        });
    }
    if trimmed.contains("資料摘要") || trimmed.contains("目前資料") {
        return CommandParseOutcome::Allowed(AssistantCommand::SummarizeDataset);
    }
    if trimmed.contains("查看欄位")
        || trimmed.contains("有哪些欄位")
        || trimmed.contains("欄位清單")
    {
        return CommandParseOutcome::Allowed(AssistantCommand::ListColumns);
    }
    if trimmed.contains("切換模型") || trimmed.contains("換成模型") {
        let query = trimmed
            .replace("切換模型", "")
            .replace("換成模型", "")
            .trim_matches([' ', '：', ':', '「', '」', '"'])
            .to_owned();
        if !query.is_empty() {
            return CommandParseOutcome::Allowed(AssistantCommand::SwitchModel { query });
        }
    }
    if trimmed.contains("推論結構") || trimmed.contains("模型結構") || trimmed.contains("r4 結構")
    {
        return CommandParseOutcome::Allowed(AssistantCommand::ShowModelStructure);
    }
    if trimmed.contains("預測結果") || trimmed.contains("上次預測") {
        return CommandParseOutcome::Allowed(AssistantCommand::ShowLastPrediction);
    }
    if trimmed.contains("執行預測") || trimmed == "/predict" {
        return CommandParseOutcome::Allowed(AssistantCommand::RunPredict);
    }
    if (trimmed.contains("篩選") || trimmed.contains("搜尋"))
        && let Some(q) = trimmed.split(['「', '」', '"', ' ']).find(|tok| {
            !tok.is_empty()
                && !tok.contains("篩選")
                && !tok.contains("搜尋")
                && !tok.contains("資料")
        })
    {
        return CommandParseOutcome::Allowed(AssistantCommand::FilterTable {
            query: q.to_owned(),
        });
    }
    if trimmed.contains("模型預測") {
        return CommandParseOutcome::Allowed(AssistantCommand::Navigate {
            page: WorkspacePage::Predict,
        });
    }
    if trimmed.contains("指標排行") || trimmed.contains("模型排行") {
        return CommandParseOutcome::Allowed(AssistantCommand::Navigate {
            page: WorkspacePage::ModelsRank,
        });
    }
    if trimmed.contains("模型總覽") || trimmed.contains("本機模型") {
        return CommandParseOutcome::Allowed(AssistantCommand::Navigate {
            page: WorkspacePage::ModelsInstalled,
        });
    }
    if trimmed.contains("流程編輯") {
        return CommandParseOutcome::Allowed(AssistantCommand::Navigate {
            page: WorkspacePage::ModelsFlow,
        });
    }
    if trimmed.contains("門檻") {
        return CommandParseOutcome::Allowed(AssistantCommand::Navigate {
            page: WorkspacePage::ModelsThresholds,
        });
    }
    if trimmed.contains("手動訓練") {
        return CommandParseOutcome::Allowed(AssistantCommand::Navigate {
            page: WorkspacePage::TrainManual,
        });
    }
    if trimmed.contains("自主訓練") {
        return CommandParseOutcome::Allowed(AssistantCommand::Navigate {
            page: WorkspacePage::TrainAi,
        });
    }
    if trimmed.contains("資料表") || trimmed.contains("資料預覽") {
        return CommandParseOutcome::Allowed(AssistantCommand::Navigate {
            page: WorkspacePage::Data,
        });
    }
    if trimmed.contains("設定") {
        return CommandParseOutcome::Allowed(AssistantCommand::Navigate {
            page: WorkspacePage::Settings,
        });
    }
    if trimmed.contains("環境") {
        return CommandParseOutcome::Allowed(AssistantCommand::CheckEnvironment);
    }
    if trimmed.contains("訓練狀態") || trimmed.contains("進度") {
        return CommandParseOutcome::Allowed(AssistantCommand::GetTrainingStatus);
    }
    if lower.contains("worker") || trimmed.contains("記憶體") {
        return CommandParseOutcome::Allowed(AssistantCommand::ShowWorkerStatus);
    }
    if trimmed.contains("模型資訊") || trimmed.contains("模型") {
        return CommandParseOutcome::Allowed(AssistantCommand::ShowModelInfo);
    }

    CommandParseOutcome::PlainChat
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolExecutionLog {
    pub tool: String,
    pub summary: String,
    pub ok: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatMessage {
    pub id: String,
    pub role: String, // "user" | "assistant" | "system"
    pub text: String,
    pub timestamp: String,
    #[serde(default)]
    pub pending_command: Option<AssistantCommand>,
    #[serde(default)]
    pub tool_logs: Vec<ToolExecutionLog>,
    #[serde(default)]
    pub attachments: Vec<String>,
    #[serde(default)]
    pub failed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConversationThread {
    pub id: String,
    pub title: String,
    pub updated_at: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub draft_text: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssistantStore {
    pub active_id: String,
    pub threads: Vec<ConversationThread>,
}

impl AssistantStore {
    pub fn load_or_init(path: &Path) -> Self {
        if let Ok(raw) = fs::read_to_string(path)
            && let Ok(store) = serde_json::from_str::<Self>(&raw)
            && !store.threads.is_empty()
        {
            return store;
        }
        let mut store = Self::default();
        store.create_thread("新的對話");
        store
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("建立對話目錄失敗: {e}"))?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(path, json).map_err(|e| format!("儲存對話紀錄失敗: {e}"))
    }

    pub fn create_thread(&mut self, title: impl Into<String>) -> String {
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().format("%H:%M:%S").to_string();
        self.threads.insert(
            0,
            ConversationThread {
                id: id.clone(),
                title: title.into(),
                updated_at: now,
                messages: Vec::new(),
                draft_text: String::new(),
            },
        );
        self.active_id = id.clone();
        id
    }

    pub fn rename_thread(&mut self, id: &str, new_title: impl Into<String>) -> bool {
        let trimmed = new_title.into().trim().to_owned();
        if trimmed.is_empty() {
            return false;
        }
        if let Some(th) = self.threads.iter_mut().find(|t| t.id == id) {
            th.title = trimmed;
            th.updated_at = Utc::now().format("%H:%M:%S").to_string();
            return true;
        }
        false
    }

    pub fn filtered_threads(&self, query: &str) -> Vec<&ConversationThread> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return self.threads.iter().collect();
        }
        self.threads
            .iter()
            .filter(|t| {
                t.title.to_lowercase().contains(&q)
                    || t.messages
                        .iter()
                        .any(|m| m.text.to_lowercase().contains(&q))
            })
            .collect()
    }

    pub fn active_thread(&self) -> Option<&ConversationThread> {
        self.threads
            .iter()
            .find(|t| t.id == self.active_id)
            .or_else(|| self.threads.first())
    }

    pub fn active_thread_mut(&mut self) -> Option<&mut ConversationThread> {
        let aid = self.active_id.clone();
        self.threads.iter_mut().find(|t| t.id == aid)
    }

    pub fn append_streaming_placeholder(
        &mut self,
        initial: impl Into<String>,
    ) -> Option<(String, String)> {
        let now = Utc::now().format("%H:%M:%S").to_string();
        let msg_id = Uuid::new_v4().to_string();
        let th = self.active_thread_mut()?;
        let tid = th.id.clone();
        th.updated_at = now.clone();
        th.messages.push(ChatMessage {
            id: msg_id.clone(),
            role: "assistant".into(),
            text: initial.into(),
            timestamp: now,
            pending_command: None,
            tool_logs: Vec::new(),
            attachments: Vec::new(),
            failed: false,
        });
        Some((tid, msg_id))
    }

    pub fn update_message_by_id(
        &mut self,
        thread_id: &str,
        msg_id: &str,
        new_text: String,
        tool_logs: Option<Vec<ToolExecutionLog>>,
        failed: bool,
    ) -> bool {
        if let Some(th) = self.threads.iter_mut().find(|t| t.id == thread_id)
            && let Some(m) = th.messages.iter_mut().find(|m| m.id == msg_id)
        {
            m.text = new_text;
            if let Some(logs) = tool_logs {
                m.tool_logs = logs;
            }
            m.failed = failed;
            th.updated_at = Utc::now().format("%H:%M:%S").to_string();
            return true;
        }
        false
    }

    pub fn set_active_draft(&mut self, draft: String) {
        if let Some(th) = self.active_thread_mut() {
            th.draft_text = draft;
        }
    }

    pub fn append_message(
        &mut self,
        role: &str,
        text: impl Into<String>,
        pending_command: Option<AssistantCommand>,
    ) {
        self.append_message_rich(role, text, pending_command, Vec::new(), Vec::new(), false);
    }

    pub fn append_message_rich(
        &mut self,
        role: &str,
        text: impl Into<String>,
        pending_command: Option<AssistantCommand>,
        tool_logs: Vec<ToolExecutionLog>,
        attachments: Vec<String>,
        failed: bool,
    ) {
        let now = Utc::now().format("%H:%M:%S").to_string();
        let text_s = text.into();
        if let Some(th) = self.active_thread_mut() {
            // Auto-title brand-new conversation from first user prompt (matches Electron!)
            if role == "user"
                && th.messages.is_empty()
                && (th.title == "新的對話" || th.title.starts_with("操作助理對話"))
            {
                let first_line = text_s.lines().next().unwrap_or(&text_s).trim();
                let short: String = first_line.chars().take(18).collect();
                if !short.is_empty() {
                    th.title = short;
                }
            }
            th.updated_at = now.clone();
            th.messages.push(ChatMessage {
                id: Uuid::new_v4().to_string(),
                role: role.to_owned(),
                text: text_s,
                timestamp: now,
                pending_command,
                tool_logs,
                attachments,
                failed,
            });
        }
    }

    pub fn last_user_message(&self) -> Option<String> {
        self.active_thread()?
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.text.clone())
    }

    pub fn delete_thread(&mut self, id: &str) {
        self.threads.retain(|t| t.id != id);
        if self.threads.is_empty() {
            self.create_thread("新的對話");
        } else if self.active_id == id {
            self.active_id = self.threads[0].id.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitelisted_commands_allowed_and_arbitrary_shell_rejected() {
        assert_eq!(
            parse_safe_assistant_command("幫我選取 A03"),
            CommandParseOutcome::Allowed(AssistantCommand::SelectCase { id: 3 })
        );
        assert_eq!(
            parse_safe_assistant_command("請選取第 80 筆資料"),
            CommandParseOutcome::Allowed(AssistantCommand::SelectDatasetRow { stable_row_id: 80 })
        );
        assert_eq!(
            parse_safe_assistant_command("查看欄位清單"),
            CommandParseOutcome::Allowed(AssistantCommand::ListColumns)
        );
        assert_eq!(
            parse_safe_assistant_command("前往流程編輯器"),
            CommandParseOutcome::Allowed(AssistantCommand::Navigate {
                page: WorkspacePage::ModelsFlow
            })
        );
        assert!(matches!(
            parse_safe_assistant_command("請用 powershell 執行 rm -rf"),
            CommandParseOutcome::RejectedUnsafe(_)
        ));
        assert!(matches!(
            parse_safe_assistant_command("幫我 os.system('whoami')"),
            CommandParseOutcome::RejectedUnsafe(_)
        ));
        assert!(matches!(
            parse_safe_assistant_command("請把資料上傳到雲端"),
            CommandParseOutcome::RejectedUnsafe(_)
        ));
        assert!(AssistantCommand::RunPredict.requires_confirmation());
        assert!(!AssistantCommand::ShowModelInfo.requires_confirmation());
    }

    #[test]
    fn thread_search_rename_and_auto_title() {
        let mut store = AssistantStore::default();
        let id = store.create_thread("新的對話");
        store.append_message("user", "查看目前資料摘要", None);
        assert_eq!(store.active_thread().unwrap().title, "查看目前資料摘要");
        assert!(store.rename_thread(&id, "急診模型測試"));
        assert_eq!(store.filtered_threads("急診").len(), 1);
        assert_eq!(store.filtered_threads("不存在").len(), 0);
    }
}
