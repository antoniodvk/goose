//! Default hand-in schema of a delegated helper (`recipe__final_output`), used where goose itself
//! provides the schema (recipes with their own `response` keep theirs). Besides the `summary` the
//! helper states whether it finished (`status`) and what is still open (`open`), so the main agent
//! sees the state of the work in the result instead of guessing it from prose.

use serde_json::{json, Value};

pub(crate) fn default_delegate_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "status": {
                "type": "string",
                "enum": ["done", "partial", "blocked"],
                "description": "done: the whole task is finished; partial: part of it is finished and the rest is open; blocked: you could not make progress."
            },
            "open": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional. Short sentences: what is still open, or what the main agent has to decide."
            }
        },
        "required": ["summary", "status"]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::final_output_tool::{FinalOutputTool, FINAL_OUTPUT_TOOL_NAME};
    use crate::recipe::Response;
    use rmcp::model::CallToolRequestParams;
    use rmcp::object;

    fn tool() -> FinalOutputTool {
        FinalOutputTool::try_new(Response {
            json_schema: Some(default_delegate_schema()),
        })
        .unwrap()
    }

    async fn accepts(arguments: rmcp::model::JsonObject) -> bool {
        let mut tool = tool();
        let call = CallToolRequestParams::new(FINAL_OUTPUT_TOOL_NAME).with_arguments(arguments);
        tool.execute_tool_call(call).await.result.await.is_ok()
    }

    #[tokio::test]
    async fn summon_hand_in_without_status_is_rejected() {
        assert!(!accepts(object!({"summary": "done it"})).await);
    }

    #[tokio::test]
    async fn summon_hand_in_accepts_the_three_statuses() {
        for status in ["done", "partial", "blocked"] {
            assert!(
                accepts(object!({"summary": "s", "status": status, "open": ["one thing"]})).await,
                "{status}"
            );
        }
        assert!(accepts(object!({"summary": "s", "status": "done"})).await);
    }

    #[tokio::test]
    async fn summon_hand_in_rejects_unknown_status_and_bad_open() {
        assert!(!accepts(object!({"summary": "s", "status": "finished"})).await);
        assert!(!accepts(object!({"summary": "s", "status": "done", "open": "text"})).await);
    }

    #[test]
    fn summon_schema_names_the_statuses_for_the_helper() {
        let instructions = tool().tool().description.unwrap().to_string();
        for status in ["done", "partial", "blocked"] {
            assert!(instructions.contains(status), "{status}");
        }
    }
}
