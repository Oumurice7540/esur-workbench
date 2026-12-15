//! OpenAI-compatible & NKUST iAI JSON / SSE payload parsing helpers (Phase 4 Section 12).

use serde_json::{Value, json};

/// Builds a standard `/chat/completions` JSON request body (OpenAI-compatible / Ollama / NKUST iAI).
pub fn build_chat_completion_body(
    model: &str,
    system_prompt: &str,
    history: &[(String, String)], // (role, content)
    stream: bool,
) -> String {
    let mut messages = Vec::with_capacity(history.len() + 1);
    if !system_prompt.trim().is_empty() {
        messages.push(json!({ "role": "system", "content": system_prompt }));
    }
    for (role, content) in history {
        messages.push(json!({ "role": role, "content": content }));
    }
    json!({
        "model": if model.trim().is_empty() { "gpt-4o-mini" } else { model.trim() },
        "messages": messages,
        "stream": stream,
    })
    .to_string()
}

/// Extracts incremental text delta from one SSE `data:` JSON line.
pub fn extract_sse_delta_text(raw_json: &str) -> Option<String> {
    let v: Value = serde_json::from_str(raw_json).ok()?;
    let choices = v.get("choices")?.as_array()?;
    let first = choices.first()?;
    if let Some(delta) = first
        .get("delta")
        .and_then(|d| d.get("content"))
        .and_then(|c| c.as_str())
    {
        return Some(delta.to_owned());
    }
    first
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .map(ToOwned::to_owned)
}

/// Extracts full assistant reply text from a non-streaming `/chat/completions` JSON response.
pub fn extract_non_streaming_text(raw_json: &str) -> Option<String> {
    let v: Value = serde_json::from_str(raw_json).ok()?;
    v.get("choices")?
        .as_array()?
        .first()?
        .get("message")?
        .get("content")?
        .as_str()
        .map(ToOwned::to_owned)
}

/// Extracts model IDs from a `/models` JSON response (`{"data":[{"id":"..."}]}`).
pub fn extract_model_ids(raw_json: &str) -> Vec<String> {
    let Ok(v) = serde_json::from_str::<Value>(raw_json) else {
        return Vec::new();
    };
    v.get("data")
        .and_then(|d| d.as_array())
        .or_else(|| v.get("models").and_then(|m| m.as_array()))
        .map(|arr| {
            arr.iter()
                .filter_map(|item| {
                    item.get("id")
                        .or_else(|| item.get("name"))
                        .and_then(|x| x.as_str())
                        .map(ToOwned::to_owned)
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_sse_delta_non_streaming_and_models_list() {
        assert_eq!(
            extract_sse_delta_text(r#"{"choices":[{"delta":{"content":"測試"}}]}"#).as_deref(),
            Some("測試")
        );
        assert_eq!(
            extract_non_streaming_text(r#"{"choices":[{"message":{"content":"完整回答"}}]}"#)
                .as_deref(),
            Some("完整回答")
        );
        let models = extract_model_ids(r#"{"data":[{"id":"llama3.1"},{"id":"gpt-4o-mini"}]}"#);
        assert_eq!(models, vec!["llama3.1", "gpt-4o-mini"]);
    }
}
