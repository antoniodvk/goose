//! What a finished tool call tells its post-tool hooks, and what they tell the
//! model back (C198, C244; restored for the v1.60 tool-hook rewrite in N1056).
//!
//! Like Claude Code, `PostToolUse` and `PostToolUseFailure` hooks receive the
//! tool result as `tool_output` (the serialized `CallToolResult`, or the
//! `ErrorData` of a failed call), and what they hand back (`additionalContext`
//! in their JSON output, stderr of a hook exiting 2, the reason of
//! `{"decision":"block"}`) is appended to that same result for the model.

use rmcp::model::{CallToolResult, ContentBlock, ErrorData};

use crate::hooks::{HookContext, HookEvent, HookManager};

/// Emits a post-tool event with the result as `tool_output` and appends the
/// hooks' feedback to `result`. The caller must record or persist the result
/// only after this returns.
pub(super) async fn emit_with_feedback(
    hook_manager: &HookManager,
    event: HookEvent,
    mut context: HookContext,
    result: &mut std::result::Result<CallToolResult, ErrorData>,
) {
    match tool_output(result) {
        Ok(output) => context = context.with_tool_output(output),
        Err(error) => tracing::warn!("post-tool hook: tool output not serializable: {error}"),
    }
    let feedback = hook_manager.emit_collecting_context(event, context).await;
    append_feedback(result, event, &feedback);
}

fn tool_output(
    result: &std::result::Result<CallToolResult, ErrorData>,
) -> serde_json::Result<serde_json::Value> {
    match result {
        Ok(result) => serde_json::to_value(result),
        Err(error) => serde_json::to_value(error),
    }
}

fn append_feedback(
    result: &mut std::result::Result<CallToolResult, ErrorData>,
    event: HookEvent,
    feedback: &[String],
) {
    for text in feedback {
        let note = format!("{event} hook additional context: {text}");
        match result {
            Ok(result) => result.content.push(ContentBlock::text(note)),
            Err(error) => error.message = format!("{}\n\n{note}", error.message).into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_of(result: &CallToolResult) -> Vec<String> {
        result
            .content
            .iter()
            .filter_map(|block| block.as_text().map(|text| text.text.clone()))
            .collect()
    }

    #[test]
    fn feedback_is_appended_to_a_successful_result() {
        let mut result = Ok(CallToolResult::success(vec![ContentBlock::text("42")]));
        append_feedback(
            &mut result,
            HookEvent::PostToolUse,
            &["look here".to_string()],
        );
        let texts = text_of(&result.unwrap());
        assert_eq!(texts[0], "42");
        assert!(
            texts[1].ends_with("hook additional context: look here"),
            "got {texts:?}"
        );
    }

    #[test]
    fn feedback_is_appended_to_the_message_of_a_failed_call() {
        let mut result = Err(ErrorData::new(
            rmcp::model::ErrorCode::INTERNAL_ERROR,
            "boom",
            None,
        ));
        append_feedback(
            &mut result,
            HookEvent::PostToolUseFailure,
            &["check the log".to_string()],
        );
        let message = result.unwrap_err().message.to_string();
        assert!(message.starts_with("boom\n\n"), "got {message}");
        assert!(message.ends_with("hook additional context: check the log"));
    }

    #[test]
    fn no_feedback_leaves_the_result_untouched() {
        let mut result = Ok(CallToolResult::success(vec![ContentBlock::text("42")]));
        append_feedback(&mut result, HookEvent::PostToolUse, &[]);
        assert_eq!(text_of(&result.unwrap()), vec!["42".to_string()]);
    }
}
