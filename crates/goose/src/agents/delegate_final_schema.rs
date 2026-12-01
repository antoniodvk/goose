//! Default hand-in schema of a delegated helper (`final_output`), used where goose itself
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
    use oi_kit_agent::final_output::FinalOutputTool;
    use rmcp::object;

    fn tool() -> FinalOutputTool {
        FinalOutputTool::try_new(default_delegate_schema()).unwrap()
    }

    fn accepts(arguments: rmcp::model::JsonObject) -> bool {
        tool().validate(Some(arguments)).is_ok()
    }

    #[test]
    fn summon_hand_in_without_status_is_rejected() {
        assert!(!accepts(object!({"summary": "done it"})));
    }

    #[test]
    fn summon_hand_in_accepts_the_three_statuses() {
        for status in ["done", "partial", "blocked"] {
            assert!(
                accepts(object!({"summary": "s", "status": status, "open": ["one thing"]})),
                "{status}"
            );
        }
        assert!(accepts(object!({"summary": "s", "status": "done"})));
    }

    #[test]
    fn summon_hand_in_rejects_unknown_status_and_bad_open() {
        assert!(!accepts(object!({"summary": "s", "status": "finished"})));
        assert!(!accepts(
            object!({"summary": "s", "status": "done", "open": "text"})
        ));
    }

    #[test]
    fn summon_schema_names_the_statuses_for_the_helper() {
        let instructions = tool().tool().description.unwrap().to_string();
        for status in ["done", "partial", "blocked"] {
            assert!(instructions.contains(status), "{status}");
        }
    }
}
